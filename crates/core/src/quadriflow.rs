//! Strict QuadriFlow OBJ validation, quad preservation, and optional limited texture projection.
//!
//! GLB can only store triangle primitives. Keep the QuadriFlow OBJ as the editable
//! quad-topology artifact and use the GLB produced here only as a viewer preview.

use std::{
    collections::{HashMap, HashSet},
    fmt::Write as FmtWrite,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use meshharbor_atlas_baker::{
    AtlasBakeOptions, ProjectedMeshBakeReport, bake_projected_mesh, encode_projected_mesh_glb,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use crate::{
    CoreError, CoreResult, RemeshRequest, RetopologyOptions, glb::extract_retopology_geometry,
    job_execution::JobExecution, validate_remesh_request,
};

const MAX_OBJ_BYTES: usize = 64 * 1024 * 1024;
const MAX_OBJ_LINE_BYTES: usize = 4 * 1024;
const MAX_RECORDS: usize = 751_000;
const MAX_VERTICES: usize = 250_000;
const MAX_QUADS: usize = 500_000;
const MAX_PREVIEW_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct QuadMesh {
    positions: Vec<[f32; 3]>,
    quads: Vec<[u32; 4]>,
}

impl QuadMesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn quad_count(&self) -> usize {
        self.quads.len()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct QuadMeshReport {
    pub output_vertices: u64,
    pub output_quads: u64,
    pub preview_triangles: u64,
    pub warnings: Vec<String>,
}

struct QuadPreviewGeometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

/// Parses only the geometry-only OBJ emitted by the pinned QuadriFlow CLI.
///
/// It rejects materials, UVs, normals, groups, negative indices, non-quad faces,
/// open/non-manifold topology, degenerate faces, and outputs outside a broad
/// source-bounds envelope. It does not certify self-intersection or surface error.
pub fn parse_quad_obj_output(
    bytes: &[u8],
    source_positions: &[[f32; 3]],
) -> CoreResult<(QuadMesh, QuadMeshReport)> {
    if bytes.is_empty() || bytes.len() > MAX_OBJ_BYTES {
        return Err(output_error(
            "QuadriFlow OBJ output is empty or exceeds 64 MiB.",
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| output_error("QuadriFlow OBJ output is not UTF-8."))?;
    let source_bounds = bounds(source_positions)
        .map_err(|_| output_error("Source mesh bounds are invalid for QuadriFlow output."))?;

    let mut positions = Vec::new();
    let mut quads = Vec::new();
    let mut record_count = 0usize;

    for (line_number, raw_line) in text.lines().enumerate() {
        record_count += 1;
        if record_count > MAX_RECORDS {
            return Err(output_error("QuadriFlow OBJ output has too many records."));
        }
        if raw_line.len() > MAX_OBJ_LINE_BYTES {
            return Err(output_error(format!(
                "QuadriFlow OBJ line {} exceeds the record-size limit.",
                line_number + 1
            )));
        }
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut fields = line.split_whitespace();
        match fields.next().unwrap_or_default() {
            "v" => {
                if positions.len() >= MAX_VERTICES {
                    return Err(output_error("QuadriFlow output exceeds 250,000 vertices."));
                }
                let x = parse_float(fields.next(), line_number + 1)?;
                let y = parse_float(fields.next(), line_number + 1)?;
                let z = parse_float(fields.next(), line_number + 1)?;
                if fields.next().is_some() {
                    return Err(output_error(format!(
                        "QuadriFlow OBJ vertex on line {} must have exactly three coordinates.",
                        line_number + 1
                    )));
                }
                positions.push([x, y, z]);
            }
            "f" => {
                if quads.len() >= MAX_QUADS {
                    return Err(output_error(
                        "QuadriFlow output exceeds 500,000 quad faces.",
                    ));
                }
                let mut face = [0u32; 4];
                for index in &mut face {
                    let token = fields.next().ok_or_else(|| {
                        output_error(format!(
                            "QuadriFlow OBJ face on line {} must have four vertices.",
                            line_number + 1
                        ))
                    })?;
                    let one_based = token.parse::<u32>().map_err(|_| {
                        output_error(format!(
                            "QuadriFlow OBJ face on line {} contains an unsupported index.",
                            line_number + 1
                        ))
                    })?;
                    if one_based == 0 {
                        return Err(output_error(format!(
                            "QuadriFlow OBJ face on line {} contains a zero index.",
                            line_number + 1
                        )));
                    }
                    *index = one_based - 1;
                }
                if fields.next().is_some() {
                    return Err(output_error(format!(
                        "QuadriFlow OBJ face on line {} must contain exactly four indices.",
                        line_number + 1
                    )));
                }
                quads.push(face);
            }
            _ => {
                return Err(output_error(format!(
                    "QuadriFlow OBJ contains an unsupported record on line {}.",
                    line_number + 1
                )));
            }
        }
    }

    let mesh = QuadMesh { positions, quads };
    validate_quad_mesh(&mesh, source_bounds)?;
    let report = QuadMeshReport {
        output_vertices: mesh.positions.len() as u64,
        output_quads: mesh.quads.len() as u64,
        preview_triangles: (mesh.quads.len() * 2) as u64,
        warnings: vec![
            "Keep the QuadriFlow OBJ artifact to preserve editable quad topology; the GLB is a triangulated viewer preview.".into(),
            "This validator does not test self-intersections or certify a geometric-error tolerance.".into(),
        ],
    };
    Ok((mesh, report))
}

/// Creates a triangle-only GLB preview from a validated QuadMesh.
///
/// This does not replace the original OBJ artifact: glTF/GLB has no quad-face
/// primitive mode, so the editable quad topology would otherwise be lost.
pub fn quad_mesh_preview_glb(mesh: &QuadMesh) -> CoreResult<Vec<u8>> {
    let QuadPreviewGeometry {
        positions,
        normals: packed_normals,
        indices: triangle_indices,
    } = quad_mesh_preview_geometry(mesh)?;

    let mut minimum = [f32::INFINITY; 3];
    let mut maximum = [f32::NEG_INFINITY; 3];
    for position in &positions {
        for (axis, component) in position.iter().enumerate() {
            minimum[axis] = minimum[axis].min(*component);
            maximum[axis] = maximum[axis].max(*component);
        }
    }

    let position_byte_length = positions.len() * 12;
    let normal_byte_offset = position_byte_length;
    let normal_byte_length = packed_normals.len() * 12;
    let index_byte_offset = normal_byte_offset + normal_byte_length;
    let index_byte_length = triangle_indices.len() * 4;
    let mut binary = Vec::with_capacity(index_byte_offset + index_byte_length);

    for position in &positions {
        for component in position {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    for normal in &packed_normals {
        for component in normal {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    for index in &triangle_indices {
        binary.extend_from_slice(&index.to_le_bytes());
    }

    let document = json!({
        "asset": { "version": "2.0", "generator": "MeshHarbor QuadriFlow preview" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": binary.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": position_byte_length, "target": 34962 },
            { "buffer": 0, "byteOffset": normal_byte_offset, "byteLength": normal_byte_length, "target": 34962 },
            { "buffer": 0, "byteOffset": index_byte_offset, "byteLength": index_byte_length, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": minimum,
                "max": maximum
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5126,
                "count": packed_normals.len(),
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "byteOffset": 0,
                "componentType": 5125,
                "count": triangle_indices.len(),
                "type": "SCALAR",
                "min": [0],
                "max": [positions.len() - 1]
            }
        ]
    });
    let mut json_chunk = serde_json::to_vec(&document)
        .map_err(|error| output_error(format!("Could not encode quad preview GLB: {error}")))?;
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }
    while !binary.len().is_multiple_of(4) {
        binary.push(0);
    }

    let total_length = 12usize + 8 + json_chunk.len() + 8 + binary.len();
    if total_length > MAX_PREVIEW_BYTES {
        return Err(output_error("Quad preview GLB exceeds 128 MiB."));
    }
    let total_length =
        u32::try_from(total_length).map_err(|_| output_error("Quad preview GLB is too large."))?;
    let mut glb = Vec::with_capacity(total_length as usize);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total_length.to_le_bytes());
    glb.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_chunk);
    glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&binary);
    Ok(glb)
}

fn quad_mesh_preview_geometry(mesh: &QuadMesh) -> CoreResult<QuadPreviewGeometry> {
    let mesh_bounds = bounds(&mesh.positions)
        .map_err(|_| output_error("Quad preview has invalid mesh bounds."))?;
    let mut triangle_indices = Vec::with_capacity(mesh.quads.len() * 6);
    for quad in &mesh.quads {
        triangle_indices.extend(triangulate_quad(
            quad,
            &mesh.positions,
            mesh_bounds.diagonal,
        )?);
    }
    let mut accumulated = vec![[0.0f64; 3]; mesh.positions.len()];
    for triangle in triangle_indices.chunks_exact(3) {
        let a = point(mesh.positions[triangle[0] as usize]);
        let b = point(mesh.positions[triangle[1] as usize]);
        let c = point(mesh.positions[triangle[2] as usize]);
        let normal = cross(sub(b, a), sub(c, a));
        for index in triangle {
            for axis in 0..3 {
                accumulated[*index as usize][axis] += normal[axis];
            }
        }
    }
    let mut normals = Vec::with_capacity(mesh.positions.len());
    for normal in accumulated {
        let length = dot(normal, normal).sqrt();
        if !length.is_finite() || length <= 1.0e-18 {
            return Err(output_error(
                "Quad preview contains a vertex with an undefined normal.",
            ));
        }
        normals.push([
            (normal[0] / length) as f32,
            (normal[1] / length) as f32,
            (normal[2] / length) as f32,
        ]);
    }
    Ok(QuadPreviewGeometry {
        positions: mesh.positions.clone(),
        normals,
        indices: triangle_indices,
    })
}

#[derive(Clone, Copy)]
struct Bounds {
    center: [f64; 3],
    diagonal: f64,
}

fn validate_quad_mesh(mesh: &QuadMesh, source_bounds: Bounds) -> CoreResult<()> {
    if mesh.positions.is_empty()
        || mesh.positions.len() > MAX_VERTICES
        || mesh.quads.is_empty()
        || mesh.quads.len() > MAX_QUADS
    {
        return Err(output_error(
            "QuadriFlow returned an empty or oversized quad mesh.",
        ));
    }
    for position in &mesh.positions {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(output_error("QuadriFlow returned non-finite positions."));
        }
        let relative = [
            position[0] as f64 - source_bounds.center[0],
            position[1] as f64 - source_bounds.center[1],
            position[2] as f64 - source_bounds.center[2],
        ];
        if dot(relative, relative) > (2.0 * source_bounds.diagonal).powi(2) {
            return Err(output_error(
                "QuadriFlow output exceeded the broad 2x source-bounds-diagonal envelope.",
            ));
        }
    }

    let mesh_bounds = bounds(&mesh.positions)
        .map_err(|_| output_error("QuadriFlow returned degenerate output bounds."))?;
    let mut edge_faces = HashMap::<(u32, u32), (u8, i8)>::new();
    let mut unique_faces = HashSet::<[u32; 4]>::new();
    for quad in &mesh.quads {
        if quad
            .iter()
            .any(|index| *index as usize >= mesh.positions.len())
        {
            return Err(output_error(
                "QuadriFlow returned an out-of-range quad index.",
            ));
        }
        if (0..4).any(|index| quad[index] == quad[(index + 1) % 4]) {
            return Err(output_error("QuadriFlow returned a degenerate quad."));
        }
        let mut face_key = *quad;
        face_key.sort_unstable();
        if !unique_faces.insert(face_key) {
            return Err(output_error("QuadriFlow returned duplicate quad faces."));
        }
        triangulate_quad(quad, &mesh.positions, mesh_bounds.diagonal)?;

        for edge in 0..4 {
            let u = quad[edge];
            let v = quad[(edge + 1) % 4];
            let key = if u < v { (u, v) } else { (v, u) };
            let (count, winding) = edge_faces.entry(key).or_default();
            *count = count.saturating_add(1);
            *winding += if u < v { 1 } else { -1 };
            if *count > 2 {
                return Err(output_error("QuadriFlow returned a non-manifold edge."));
            }
        }
    }

    if edge_faces.values().any(|(count, _)| *count != 2) {
        return Err(output_error(
            "QuadriFlow returned an open or non-watertight quad mesh.",
        ));
    }
    if edge_faces.values().any(|(_, winding)| *winding != 0) {
        return Err(output_error(
            "QuadriFlow returned inconsistently oriented quad faces.",
        ));
    }
    if !closed_quad_vertex_links_are_manifold(&mesh.quads, mesh.positions.len()) {
        return Err(output_error(
            "QuadriFlow returned a vertex-non-manifold quad mesh.",
        ));
    }
    Ok(())
}

fn closed_quad_vertex_links_are_manifold(quads: &[[u32; 4]], vertex_count: usize) -> bool {
    let mut links = vec![Vec::<(u32, u32)>::new(); vertex_count];
    for [a, b, c, d] in quads {
        links[*a as usize].extend([(*d, *b), (*b, *d)]);
        links[*b as usize].extend([(*a, *c), (*c, *a)]);
        links[*c as usize].extend([(*b, *d), (*d, *b)]);
        links[*d as usize].extend([(*c, *a), (*a, *c)]);
    }

    for link in &mut links {
        if link.len() < 6 || !link.len().is_multiple_of(2) {
            return false;
        }
        link.sort_unstable();

        let mut unique_neighbors = 0usize;
        let mut position = 0usize;
        while position < link.len() {
            let neighbor = link[position].0;
            let start = position;
            while position < link.len() && link[position].0 == neighbor {
                position += 1;
            }
            if position - start != 2 {
                return false;
            }
            unique_neighbors += 1;
        }

        let start = link[0].0;
        let mut previous = u32::MAX;
        let mut current = start;
        let mut visited = 0usize;
        loop {
            if visited >= unique_neighbors {
                return false;
            }
            let offset = link.partition_point(|(neighbor, _)| *neighbor < current);
            if offset + 1 >= link.len() || link[offset].0 != current {
                return false;
            }
            let next = if link[offset].1 != previous {
                link[offset].1
            } else {
                link[offset + 1].1
            };
            previous = current;
            current = next;
            visited += 1;
            if current == start {
                break;
            }
        }
        if visited != unique_neighbors {
            return false;
        }
    }
    true
}

fn triangulate_quad(
    quad: &[u32; 4],
    positions: &[[f32; 3]],
    diagonal: f64,
) -> CoreResult<[u32; 6]> {
    let [a, b, c, d] = *quad;
    let first = [a, b, c, a, c, d];
    let second = [a, b, d, b, c, d];
    let first_valid = valid_triangulation(&first, positions, diagonal);
    let second_valid = valid_triangulation(&second, positions, diagonal);

    match (first_valid, second_valid) {
        (true, true) => {
            let diagonal_ac = squared_distance(positions[a as usize], positions[c as usize]);
            let diagonal_bd = squared_distance(positions[b as usize], positions[d as usize]);
            Ok(if diagonal_ac <= diagonal_bd {
                first
            } else {
                second
            })
        }
        (true, false) => Ok(first),
        (false, true) => Ok(second),
        (false, false) => Err(output_error(
            "QuadriFlow returned a zero-area, folded, or self-crossing quad.",
        )),
    }
}

fn valid_triangulation(triangles: &[u32; 6], positions: &[[f32; 3]], diagonal: f64) -> bool {
    let [a, b, c, d, e, f] = *triangles;
    let first = normalized_triangle_normal(
        positions[a as usize],
        positions[b as usize],
        positions[c as usize],
        diagonal,
    );
    let second = normalized_triangle_normal(
        positions[d as usize],
        positions[e as usize],
        positions[f as usize],
        diagonal,
    );
    let first_length = dot(first, first);
    let second_length = dot(second, second);
    first_length.is_finite()
        && second_length.is_finite()
        && first_length > 1.0e-20
        && second_length > 1.0e-20
        && dot(first, second) > 0.0
}

fn normalized_triangle_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3], diagonal: f64) -> [f64; 3] {
    let a = point(a);
    let b = point(b);
    let c = point(c);
    let edge_a = scale(sub(b, a), 1.0 / diagonal);
    let edge_b = scale(sub(c, a), 1.0 / diagonal);
    cross(edge_a, edge_b)
}

fn squared_distance(a: [f32; 3], b: [f32; 3]) -> f64 {
    let difference = sub(point(a), point(b));
    dot(difference, difference)
}

fn parse_float(token: Option<&str>, line_number: usize) -> CoreResult<f32> {
    let value = token
        .ok_or_else(|| {
            output_error(format!(
                "QuadriFlow OBJ vertex on line {line_number} is incomplete."
            ))
        })?
        .parse::<f32>()
        .map_err(|_| {
            output_error(format!(
                "QuadriFlow OBJ vertex on line {line_number} contains an invalid coordinate."
            ))
        })?;
    if !value.is_finite() {
        return Err(output_error(format!(
            "QuadriFlow OBJ vertex on line {line_number} is non-finite."
        )));
    }
    Ok(value)
}

fn bounds(positions: &[[f32; 3]]) -> CoreResult<Bounds> {
    if positions.is_empty() {
        return Err(output_error("Mesh positions are empty."));
    }
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for position in positions {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(output_error("Mesh positions must be finite."));
        }
        for (axis, component) in position.iter().enumerate() {
            minimum[axis] = minimum[axis].min(*component as f64);
            maximum[axis] = maximum[axis].max(*component as f64);
        }
    }
    let mut span = [0.0; 3];
    let mut center = [0.0; 3];
    for axis in 0..3 {
        span[axis] = maximum[axis] - minimum[axis];
        center[axis] = minimum[axis] + span[axis] * 0.5;
    }
    let diagonal = dot(span, span).sqrt();
    if !diagonal.is_finite() || diagonal <= 1.0e-12 {
        return Err(output_error("Mesh bounds are degenerate."));
    }
    Ok(Bounds { center, diagonal })
}

fn point(value: [f32; 3]) -> [f64; 3] {
    [value[0] as f64, value[1] as f64, value[2] as f64]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], scalar: f64) -> [f64; 3] {
    [a[0] * scalar, a[1] * scalar, a[2] * scalar]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn output_error(message: impl Into<String>) -> CoreError {
    CoreError::OperationUnavailable(message.into())
}

pub(crate) const MAX_QUADRIFLOW_INPUT_GLB_BYTES: usize = 64 * 1024 * 1024;
const MAX_INPUT_OBJ_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_QUAD_TARGET: u32 = 50_000;
pub const LINKED_QUADRIFLOW_WORKER_ARG: &str = "--internal-quadriflow-worker";
pub const MAX_LINKED_QUADRIFLOW_REQUEST_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct QuadRetopologyOptions {
    /// Approximate requested output quad count, or None for QuadriFlow's automatic density.
    pub target_quads: Option<u32>,
}

/// Eligibility of the source mesh alone. This is not backend readiness,
/// a guarantee of solver success, or a texture quality forecast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct QuadRetopologyPreflight {
    pub input_vertices: u64,
    pub input_triangles: u64,
    pub solver_vertices: u64,
    pub requested_quads: Option<u32>,
    pub coincident_boundary_vertices_joined: bool,
    pub appearance_projection_required: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct QuadRetopologyReport {
    pub algorithm: String,
    pub input_vertices: u64,
    pub input_triangles: u64,
    pub requested_quads: Option<u32>,
    pub output_vertices: u64,
    pub output_quads: u64,
    pub preview_triangles: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub appearance_projection: Option<ProjectedMeshBakeReport>,
    pub warnings: Vec<String>,
}

fn build_quad_preview(
    source_glb: &[u8],
    mesh: &QuadMesh,
    project_appearance: bool,
) -> CoreResult<(Vec<u8>, Option<ProjectedMeshBakeReport>)> {
    if !project_appearance {
        return Ok((quad_mesh_preview_glb(mesh)?, None));
    }

    let target = quad_mesh_preview_geometry(mesh)?;
    let projected = bake_projected_mesh(
        source_glb,
        &target.positions,
        &target.normals,
        &target.indices,
        AtlasBakeOptions::default(),
        0.02,
    )
    .map_err(|error| {
        CoreError::OperationUnavailable(format!(
            "Retopology appearance projection failed closed: {error}"
        ))
    })?;
    let report = projected.report.clone();
    let preview = encode_projected_mesh_glb(&projected).map_err(|error| {
        CoreError::OperationUnavailable(format!(
            "Could not encode projected retopology preview: {error}"
        ))
    })?;
    if preview.len() > MAX_PREVIEW_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Projected retopology preview exceeds 128 MiB.".into(),
        ));
    }
    Ok((preview, Some(report)))
}

/// Checks for a signature-verified, manifest-matched managed sidecar without executing it.
pub fn quadriflow_sidecar_available() -> bool {
    quadriflow_sidecar_available_at(&crate::quadriflow_installer::default_data_root())
}

pub(crate) fn quadriflow_sidecar_available_at(data_root: &Path) -> bool {
    quadriflow_sidecar_path(data_root).is_some()
}

pub(crate) fn validate_quad_target(target_quads: Option<u32>) -> CoreResult<()> {
    if target_quads.is_some_and(|target| !(4..=MAX_QUAD_TARGET).contains(&target)) {
        return Err(CoreError::InvalidInput(format!(
            "target_quads must be between 4 and {MAX_QUAD_TARGET}."
        )));
    }
    Ok(())
}

pub fn quadriflow_retopology_glb(
    bytes: &[u8],
    options: QuadRetopologyOptions,
) -> CoreResult<(Vec<u8>, Vec<u8>, QuadRetopologyReport)> {
    let data_root = crate::quadriflow_installer::default_data_root();
    quadriflow_retopology_glb_at(bytes, options, &data_root, None, JobExecution::default())
}

enum QuadriFlowWorker<'worker> {
    Linked(&'worker Path),
    Managed(PathBuf),
}

pub(crate) fn quadriflow_retopology_glb_at(
    bytes: &[u8],
    options: QuadRetopologyOptions,
    data_root: &Path,
    linked_worker: Option<&Path>,
    execution: JobExecution<'_>,
) -> CoreResult<(Vec<u8>, Vec<u8>, QuadRetopologyReport)> {
    quadriflow_retopology_glb_with_runner(bytes, options, || {
        let worker = match linked_worker {
            Some(path) => QuadriFlowWorker::Linked(path),
            None => QuadriFlowWorker::Managed(quadriflow_sidecar_path(data_root)?),
        };
        Some(
            move |request: &RemeshRequest, output_path: &Path, target_quads| match worker {
                QuadriFlowWorker::Linked(path) => execute_linked_quadriflow_worker(
                    path,
                    request,
                    output_path,
                    target_quads,
                    execution,
                ),
                QuadriFlowWorker::Managed(path) => execute_managed_quadriflow_job(
                    &path,
                    request,
                    output_path,
                    target_quads,
                    execution,
                ),
            },
        )
    })
}

// A GLB vertex index identifies an entire attribute tuple. UV or normal seams
// can therefore expose coincident boundary edges even when the shape is closed.
// Rejoin only exact positions on boundary vertices, in the worker copy only.
// This neither moves vertices nor removes faces, and the caller must run the
// full topology validator again before using the result.
fn rejoin_coincident_boundary_vertices(request: &mut RemeshRequest) -> bool {
    if request
        .positions
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
        || request
            .indices
            .iter()
            .any(|&index| index as usize >= request.positions.len())
        || !request.indices.len().is_multiple_of(3)
    {
        return false;
    }
    let mut edge_counts = HashMap::<(u32, u32), u8>::new();
    for triangle in request.indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        for (a, b) in [(a, b), (b, c), (c, a)] {
            let count = edge_counts.entry((a.min(b), a.max(b))).or_default();
            *count += 1;
            if *count > 2 {
                return false;
            }
        }
    }
    let mut boundary_vertices = vec![false; request.positions.len()];
    for ((a, b), count) in edge_counts {
        if count == 1 {
            boundary_vertices[a as usize] = true;
            boundary_vertices[b as usize] = true;
        }
    }
    let mut representatives = HashMap::<[u32; 3], u32>::new();
    let mut positions = Vec::with_capacity(request.positions.len());
    let mut remap = Vec::with_capacity(request.positions.len());
    for (&position, is_boundary) in request.positions.iter().zip(boundary_vertices) {
        let old_next = positions.len() as u32;
        let (position, new_index) = if is_boundary {
            let normalized = position.map(|value| if value == 0.0 { 0.0 } else { value });
            let index = *representatives
                .entry(normalized.map(f32::to_bits))
                .or_insert(old_next);
            (normalized, index)
        } else {
            (position, old_next)
        };
        if new_index == old_next {
            positions.push(position);
        }
        remap.push(new_index);
    }
    if positions.len() == request.positions.len() {
        return false;
    }
    request.positions = positions;
    for index in &mut request.indices {
        *index = remap[*index as usize];
    }
    true
}

struct PreparedQuadriFlowInput {
    validation: RemeshRequest,
    report: QuadRetopologyPreflight,
}

pub(crate) fn quadriflow_validation_request(
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
) -> RemeshRequest {
    RemeshRequest {
        protocol_version: crate::REMESH_PROTOCOL_VERSION,
        positions,
        indices,
        // This conservative validation budget is independent of the QuadriFlow face target.
        // It rejects pathological input surface density before starting a native process.
        options: RetopologyOptions {
            target_edge_ratio: 0.25,
            iterations: 1,
        },
    }
}

fn prepare_quadriflow_input(
    bytes: &[u8],
    options: QuadRetopologyOptions,
) -> CoreResult<PreparedQuadriFlowInput> {
    validate_quad_target(options.target_quads)?;
    if bytes.len() > MAX_QUADRIFLOW_INPUT_GLB_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts GLB files up to 64 MiB.".into(),
        ));
    }
    let (positions, indices, project_appearance) = match extract_retopology_geometry(bytes) {
        Ok((positions, indices)) => (positions, indices, false),
        Err(geometry_error) => {
            let source = meshharbor_atlas_baker::extract_projection_source_mesh(bytes).map_err(
                |error| {
                    let geometry_error = match geometry_error {
                        CoreError::InvalidInput(message)
                        | CoreError::OperationUnavailable(message) => message,
                        other => other.to_string(),
                    };
                    CoreError::OperationUnavailable(format!(
                        "Retopology accepts either supported untextured geometry or one static embedded PNG PBR mesh for projection: {error}. As untextured geometry: {geometry_error}"
                    ))
                },
            )?;
            (source.positions, source.indices, true)
        }
    };
    let input_vertices = positions.len() as u64;
    let mut validation = quadriflow_validation_request(positions, indices);
    let mut joined_seam_vertices = false;
    if let Err(original_error) = validate_remesh_request(&validation) {
        if !project_appearance || !rejoin_coincident_boundary_vertices(&mut validation) {
            return Err(original_error);
        }
        validate_remesh_request(&validation)?;
        joined_seam_vertices = true;
    }
    let report = QuadRetopologyPreflight {
        input_vertices,
        input_triangles: (validation.indices.len() / 3) as u64,
        solver_vertices: validation.positions.len() as u64,
        requested_quads: options.target_quads,
        coincident_boundary_vertices_joined: joined_seam_vertices,
        appearance_projection_required: project_appearance,
    };
    Ok(PreparedQuadriFlowInput { validation, report })
}

/// Validate the same geometry and source appearance rules as the actual
/// Retopology operation without resolving, starting or installing a backend.
pub fn quadriflow_preflight_glb(
    bytes: &[u8],
    options: QuadRetopologyOptions,
) -> CoreResult<QuadRetopologyPreflight> {
    Ok(prepare_quadriflow_input(bytes, options)?.report)
}

fn quadriflow_retopology_glb_with_runner<F>(
    bytes: &[u8],
    options: QuadRetopologyOptions,
    resolve_runner: impl FnOnce() -> Option<F>,
) -> CoreResult<(Vec<u8>, Vec<u8>, QuadRetopologyReport)>
where
    F: FnOnce(&RemeshRequest, &Path, Option<u32>) -> CoreResult<()>,
{
    let PreparedQuadriFlowInput { validation, report } = prepare_quadriflow_input(bytes, options)?;
    let QuadRetopologyPreflight {
        input_vertices,
        input_triangles,
        coincident_boundary_vertices_joined: joined_seam_vertices,
        appearance_projection_required: project_appearance,
        ..
    } = report;
    let run_worker = resolve_runner().ok_or_else(|| {
        CoreError::OperationUnavailable(
            "No signature-verified, manifest-matched managed QuadriFlow sidecar is available."
                .into(),
        )
    })?;
    let temp = QuadriflowTempDir::create()?;
    let output_path = temp.0.join("output.obj");

    run_worker(&validation, &output_path, options.target_quads)?;

    let output_size = fs::metadata(&output_path)?.len();
    if output_size == 0 || output_size > MAX_OBJ_BYTES as u64 {
        return Err(CoreError::OperationUnavailable(
            "QuadriFlow output is empty or exceeds 64 MiB.".into(),
        ));
    }
    let quad_obj = fs::read(&output_path)?;
    let (mesh, parsed_report) = parse_quad_obj_output(&quad_obj, &validation.positions)?;
    let (preview_glb, appearance_projection) =
        build_quad_preview(bytes, &mesh, project_appearance)?;

    let mut warnings = parsed_report.warnings;
    warnings.push(
        "The OBJ preserves editable quad topology only; the GLB is a triangulated viewer preview."
            .into(),
    );
    if joined_seam_vertices {
        warnings.push(
            "Coincident boundary vertices were joined only in the solver geometry; projection used the original UVs and textures.".into(),
        );
    }
    if project_appearance {
        warnings.extend([
            "The preview projects only embedded base-color and metallic-roughness PNGs; UVs, colors, and other vertex streams are not transferred to the OBJ.".into(),
            "Projection is nearest-surface with a 2% source-bounds distance cap, similarly-facing normal gate, 99.5% coverage threshold, and thin-shell ambiguity rejection; passing does not certify visual texture quality.".into(),
        ]);
    } else {
        warnings.push("This geometry-only input has no appearance maps to project.".into());
    }
    warnings.extend([
        "This candidate does not certify self-intersection freedom or a measured surface-error tolerance; inspect the result before production use.".into(),
        "Native QuadriFlow validation is limited to selected QA fixtures; broad model quality and platform packaging remain unverified.".into(),
    ]);
    if let Some(target_quads) = options.target_quads
        && parsed_report.output_quads != u64::from(target_quads)
    {
        warnings.push(format!(
            "The solver returned {} quads for a target of {target_quads}; the target is approximate.",
            parsed_report.output_quads
        ));
    }
    let report = QuadRetopologyReport {
        algorithm: "quadriflow_quad_retopology".into(),
        input_vertices,
        input_triangles,
        requested_quads: options.target_quads,
        output_vertices: parsed_report.output_vertices,
        output_quads: parsed_report.output_quads,
        preview_triangles: parsed_report.preview_triangles,
        appearance_projection,
        warnings,
    };
    Ok((preview_glb, quad_obj, report))
}

#[cfg(test)]
pub(crate) fn execute_archive_rehearsal_cube(
    worker: &Path,
    input_path: &Path,
    output_path: &Path,
) -> CoreResult<()> {
    // Reuse production subprocess arguments and environment filtering.
    execute_quadriflow_worker(
        worker,
        input_path,
        output_path,
        Some(12),
        JobExecution::default(),
    )
}

#[cfg(test)]
pub(crate) fn rehearse_textured_cube_with_worker(
    worker: &Path,
) -> CoreResult<(Vec<u8>, Vec<u8>, QuadRetopologyReport)> {
    quadriflow_retopology_glb_with_runner(
        &tests::closed_textured_cube_glb(true),
        QuadRetopologyOptions {
            target_quads: Some(384),
        },
        || {
            Some(|request: &RemeshRequest, output: &Path, target| {
                execute_managed_quadriflow_job(
                    worker,
                    request,
                    output,
                    target,
                    JobExecution::default(),
                )
            })
        },
    )
}

fn execute_managed_quadriflow_job(
    worker: &Path,
    request: &RemeshRequest,
    output_path: &Path,
    target_quads: Option<u32>,
    execution: JobExecution<'_>,
) -> CoreResult<()> {
    let input_path = output_path.with_file_name("input.obj");
    fs::write(
        &input_path,
        triangle_geometry_obj(&request.positions, &request.indices)?,
    )?;
    execute_quadriflow_worker(worker, &input_path, output_path, target_quads, execution)
}

fn execute_linked_quadriflow_worker(
    worker: &Path,
    request: &RemeshRequest,
    output_path: &Path,
    target_quads: Option<u32>,
    execution: JobExecution<'_>,
) -> CoreResult<()> {
    let input_path = output_path.with_file_name("input.json");
    let bytes = serde_json::to_vec(request)?;
    if bytes.len() > MAX_LINKED_QUADRIFLOW_REQUEST_BYTES {
        return Err(CoreError::OperationUnavailable(
            "QuadriFlow worker request exceeds 64 MiB.".into(),
        ));
    }
    fs::write(&input_path, bytes)?;
    let mut command = Command::new(worker);
    command.arg(LINKED_QUADRIFLOW_WORKER_ARG);
    if let Some(target_quads) = target_quads {
        command.arg(target_quads.to_string());
    }
    command
        .current_dir(output_path.parent().expect("worker output directory"))
        .stdin(fs::File::open(input_path)?);
    wait_for_quadriflow_worker(command, execution)
}

fn execute_quadriflow_worker(
    worker: &Path,
    input_path: &Path,
    output_path: &Path,
    target_quads: Option<u32>,
    execution: JobExecution<'_>,
) -> CoreResult<()> {
    wait_for_quadriflow_worker(
        quadriflow_worker_command(worker, input_path, output_path, target_quads),
        execution,
    )
}

fn quadriflow_worker_command(
    worker: &Path,
    input_path: &Path,
    output_path: &Path,
    target_quads: Option<u32>,
) -> Command {
    let mut command = Command::new(worker);
    command.arg("-i").arg(input_path).arg("-o").arg(output_path);
    if let Some(target_quads) = target_quads {
        command.arg("-f").arg(target_quads.to_string());
    }
    command.arg("-seed").arg("0").stdin(Stdio::null());
    command
}

fn wait_for_quadriflow_worker(mut command: Command, execution: JobExecution<'_>) -> CoreResult<()> {
    execution.checkpoint()?;
    #[cfg(unix)]
    if execution.is_tracked() {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command
        .env_clear()
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| {
            CoreError::OperationUnavailable(format!(
                "Could not start the QuadriFlow worker: {error}"
            ))
        })?;

    let status = execution.wait_for_child(&mut child)?;
    if status.success() {
        Ok(())
    } else {
        Err(CoreError::OperationUnavailable(format!(
            "QuadriFlow worker exited with {status}."
        )))
    }
}

fn quadriflow_sidecar_path(data_root: &Path) -> Option<PathBuf> {
    // Never auto-discover or execute an adjacent binary. Managed resolution
    // requires a private verifier-issued token and a manifest-matched digest.
    crate::quadriflow_installer::native_installed_sidecar(data_root)
}

struct QuadriflowTempDir(PathBuf);

impl QuadriflowTempDir {
    fn create() -> CoreResult<Self> {
        for _ in 0..4 {
            let path =
                std::env::temp_dir().join(format!("meshharbor-quadriflow-{}", Uuid::new_v4()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
        Err(CoreError::OperationUnavailable(
            "Could not allocate a private QuadriFlow working directory.".into(),
        ))
    }
}

impl Drop for QuadriflowTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn triangle_geometry_obj(positions: &[[f32; 3]], indices: &[u32]) -> CoreResult<String> {
    if positions.is_empty()
        || positions.len() > MAX_VERTICES
        || indices.is_empty()
        || !indices.len().is_multiple_of(3)
        || indices.len() / 3 > 200_000
    {
        return Err(CoreError::OperationUnavailable(
            "QuadriFlow input exceeds the static geometry limits.".into(),
        ));
    }
    let mut text = String::new();
    for position in positions {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(CoreError::InvalidInput(
                "QuadriFlow input positions must be finite.".into(),
            ));
        }
        writeln!(
            &mut text,
            "v {} {} {}",
            position[0], position[1], position[2]
        )
        .expect("writing to a String cannot fail");
        if text.len() > MAX_INPUT_OBJ_BYTES {
            return Err(CoreError::OperationUnavailable(
                "Generated QuadriFlow OBJ input exceeds 64 MiB.".into(),
            ));
        }
    }
    for triangle in indices.chunks_exact(3) {
        if triangle
            .iter()
            .any(|index| *index as usize >= positions.len())
        {
            return Err(CoreError::InvalidInput(
                "QuadriFlow input index references a missing position.".into(),
            ));
        }
        writeln!(
            &mut text,
            "f {} {} {}",
            triangle[0] + 1,
            triangle[1] + 1,
            triangle[2] + 1
        )
        .expect("writing to a String cannot fail");
        if text.len() > MAX_INPUT_OBJ_BYTES {
            return Err(CoreError::OperationUnavailable(
                "Generated QuadriFlow OBJ input exceeds 64 MiB.".into(),
            ));
        }
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE_OBJ: &str = "v -1 -1 -1\n\
v 1 -1 -1\n\
v 1 1 -1\n\
v -1 1 -1\n\
v -1 -1 1\n\
v 1 -1 1\n\
v 1 1 1\n\
v -1 1 1\n\
f 1 4 3 2\n\
f 5 6 7 8\n\
f 1 2 6 5\n\
f 2 3 7 6\n\
f 3 4 8 7\n\
f 4 1 5 8\n";

    fn cube_positions() -> [[f32; 3]; 8] {
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    }

    #[test]
    #[ignore = "requires an explicitly selected locally built QuadriFlow executable"]
    fn validates_locally_built_worker_on_textured_cube() {
        let worker = PathBuf::from(
            std::env::var_os("MESHHARBOR_QUADRIFLOW_LOCAL_BINARY")
                .expect("set the absolute path to the locally built executable"),
        );
        let output_dir = PathBuf::from(
            std::env::var_os("MESHHARBOR_QUADRIFLOW_LOCAL_OUTPUT_DIR")
                .expect("set the absolute path to a new scratch output directory"),
        );
        assert!(worker.is_absolute() && worker.is_file());
        assert!(output_dir.is_absolute() && !output_dir.exists());

        let (preview_glb, quad_obj, report) = rehearse_textured_cube_with_worker(&worker)
            .expect("locally built worker must produce textured retopology for the fixture");
        let (_, obj_report) = parse_quad_obj_output(&quad_obj, &cube_positions())
            .expect("the separate OBJ must contain only quad geometry");
        assert!(obj_report.output_quads > 0);
        assert_eq!(obj_report.output_quads, report.output_quads);
        assert_eq!(report.preview_triangles, report.output_quads * 2);
        let preview = meshharbor_atlas_baker::extract_projection_source_mesh(&preview_glb)
            .expect("the GLB preview must contain both supported embedded PNG bindings");
        assert_eq!(preview.indices.len() as u64 / 3, report.preview_triangles);
        let projection = report.appearance_projection.as_ref().unwrap();
        assert!(projection.projection_coverage >= 0.995);
        assert_eq!(
            projection.rebaked_maps,
            ["baseColorTexture", "metallicRoughnessTexture"]
        );

        fs::create_dir(&output_dir).expect("create a fresh fixture output directory");
        fs::write(
            output_dir.join("textured-cube-source.glb"),
            closed_textured_cube_glb(true),
        )
        .unwrap();
        fs::write(output_dir.join("textured-cube-preview.glb"), preview_glb).unwrap();
        fs::write(output_dir.join("textured-cube-quads.obj"), quad_obj).unwrap();
        fs::write(
            output_dir.join("retopology-report.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        println!(
            "Local source build: {} quad OBJ faces, {} GLB triangles, {:.2}% texture projection coverage",
            report.output_quads,
            report.preview_triangles,
            projection.projection_coverage * 100.0
        );
    }

    fn cube_triangle_glb(open: bool) -> Vec<u8> {
        let positions = cube_positions();
        let triangle_indices = [
            0u16, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2,
            7, 6, 3, 0, 4, 3, 4, 7,
        ];
        let index_count = if open {
            triangle_indices.len() - 3
        } else {
            triangle_indices.len()
        };
        let mut binary = Vec::new();
        let mut views = Vec::new();
        let position_values: Vec<f32> = positions.into_iter().flatten().collect();
        let position_view = append_view(
            &mut binary,
            &mut views,
            &floats(&position_values),
            Some(34962),
        );
        let index_bytes: Vec<u8> = triangle_indices
            .into_iter()
            .take(index_count)
            .flat_map(u16::to_le_bytes)
            .collect();
        let index_view = append_view(&mut binary, &mut views, &index_bytes, Some(34963));
        let document = json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":binary.len()}],
            "bufferViews":views,
            "accessors":[
                {"bufferView":position_view,"componentType":5126,"count":8,"type":"VEC3","min":[-1.0,-1.0,-1.0],"max":[1.0,1.0,1.0]},
                {"bufferView":index_view,"componentType":5123,"count":index_count,"type":"SCALAR","min":[0],"max":[7]}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":4}]}],
            "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
        });
        let mut json_bytes = serde_json::to_vec(&document).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let total_length = 12 + 8 + json_bytes.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    pub(super) fn closed_textured_cube_glb(split_uv_seam: bool) -> Vec<u8> {
        let positions = cube_positions();
        let mut position_values: Vec<f32> = positions.into_iter().flatten().collect();
        let mut normal_values: Vec<f32> = cube_positions()
            .iter()
            .flat_map(|position| {
                let length = (position[0] * position[0]
                    + position[1] * position[1]
                    + position[2] * position[2])
                    .sqrt();
                [
                    position[0] / length,
                    position[1] / length,
                    position[2] / length,
                ]
            })
            .collect();
        let mut uv_values: Vec<f32> = cube_positions()
            .iter()
            .flat_map(|position| {
                [
                    (position[0] + 2.0 * position[1] + 3.0 * position[2] + 6.0) / 12.0,
                    (2.0 * position[0] - 3.0 * position[1] + position[2] + 6.0) / 12.0,
                ]
            })
            .collect();
        let mut triangle_indices = [
            0u16, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2,
            7, 6, 3, 0, 4, 3, 4, 7,
        ];
        if split_uv_seam {
            for index in 0..4 {
                position_values.extend_from_within(3 * index..3 * index + 3);
                normal_values.extend_from_within(3 * index..3 * index + 3);
                let [u, v] = [uv_values[2 * index], uv_values[2 * index + 1]];
                uv_values.extend([0.1 + 0.8 * u, 0.1 + 0.8 * v]);
            }
            for index in &mut triangle_indices[..6] {
                *index += 8;
            }
        }
        let vertex_count = position_values.len() / 3;
        let max_index = vertex_count - 1;
        let mut binary = Vec::new();
        let mut views = Vec::new();
        let position_view = append_view(
            &mut binary,
            &mut views,
            &floats(&position_values),
            Some(34962),
        );
        let normal_view = append_view(
            &mut binary,
            &mut views,
            &floats(&normal_values),
            Some(34962),
        );
        let uv_view = append_view(&mut binary, &mut views, &floats(&uv_values), Some(34962));
        let index_bytes: Vec<u8> = triangle_indices
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let index_view = append_view(&mut binary, &mut views, &index_bytes, Some(34963));
        let base_view = append_view(&mut binary, &mut views, BASE_PNG, None);
        let mr_view = append_view(&mut binary, &mut views, MR_PNG, None);
        let document = json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":binary.len()}],
            "bufferViews":views,
            "accessors":[
                {"bufferView":position_view,"componentType":5126,"count":vertex_count,"type":"VEC3","min":[-1.0,-1.0,-1.0],"max":[1.0,1.0,1.0]},
                {"bufferView":normal_view,"componentType":5126,"count":vertex_count,"type":"VEC3"},
                {"bufferView":uv_view,"componentType":5126,"count":vertex_count,"type":"VEC2"},
                {"bufferView":index_view,"componentType":5123,"count":36,"type":"SCALAR","min":[0],"max":[max_index]}
            ],
            "images":[{"bufferView":base_view,"mimeType":"image/png"},{"bufferView":mr_view,"mimeType":"image/png"}],
            "textures":[{"source":0},{"source":1}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0,"mode":4}]}],
            "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
        });
        let mut json_bytes = serde_json::to_vec(&document).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let total_length = 12 + 8 + json_bytes.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    const BASE_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 6,
        0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 218, 99, 252, 47, 199, 245,
        159, 129, 129, 129, 129, 137, 1, 10, 0, 33, 141, 2, 42, 48, 155, 50, 207, 0, 0, 0, 0, 73,
        69, 78, 68, 174, 66, 96, 130,
    ];
    const MR_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 6,
        0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 218, 99, 100, 104, 248, 255,
        159, 129, 129, 129, 129, 137, 1, 10, 0, 37, 25, 2, 130, 79, 188, 53, 61, 0, 0, 0, 0, 73,
        69, 78, 68, 174, 66, 96, 130,
    ];

    fn append_view(
        binary: &mut Vec<u8>,
        views: &mut Vec<serde_json::Value>,
        bytes: &[u8],
        target: Option<u64>,
    ) -> usize {
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let offset = binary.len();
        binary.extend_from_slice(bytes);
        let mut view = json!({"buffer":0,"byteOffset":offset,"byteLength":bytes.len()});
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        views.push(view);
        views.len() - 1
    }

    fn floats(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn textured_square_glb() -> Vec<u8> {
        let mut binary = Vec::new();
        let mut views = Vec::new();
        let positions = [
            0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let normals = [
            0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let uv = [0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let position_view = append_view(&mut binary, &mut views, &floats(&positions), Some(34962));
        let normal_view = append_view(&mut binary, &mut views, &floats(&normals), Some(34962));
        let uv_view = append_view(&mut binary, &mut views, &floats(&uv), Some(34962));
        let index_bytes: Vec<u8> = [0u16, 1, 2, 0, 2, 3]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let index_view = append_view(&mut binary, &mut views, &index_bytes, Some(34963));
        let base_view = append_view(&mut binary, &mut views, BASE_PNG, None);
        let mr_view = append_view(&mut binary, &mut views, MR_PNG, None);
        let document = json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":binary.len()}],
            "bufferViews":views,
            "accessors":[
                {"bufferView":position_view,"componentType":5126,"count":4,"type":"VEC3"},
                {"bufferView":normal_view,"componentType":5126,"count":4,"type":"VEC3"},
                {"bufferView":uv_view,"componentType":5126,"count":4,"type":"VEC2"},
                {"bufferView":index_view,"componentType":5123,"count":6,"type":"SCALAR"}
            ],
            "images":[{"bufferView":base_view,"mimeType":"image/png"},{"bufferView":mr_view,"mimeType":"image/png"}],
            "textures":[{"source":0},{"source":1}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0,"mode":4}]}],
            "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
        });
        let mut json_bytes = serde_json::to_vec(&document).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        let total_length = 12 + 8 + json_bytes.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    fn preview_json(bytes: &[u8]) -> serde_json::Value {
        assert_eq!(&bytes[..4], b"glTF");
        let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + length]).unwrap()
    }

    #[test]
    fn unmanaged_sidecar_file_is_not_auto_discovered() {
        let root = std::env::temp_dir().join(format!("meshharbor-qf-unmanaged-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let original_status = crate::quadriflow_installer::quadriflow_backend_status(&root);
        let sidecar = root.join(format!("quadriflow{}", std::env::consts::EXE_SUFFIX));
        fs::write(&sidecar, b"not a trusted executable").unwrap();

        assert!(!quadriflow_sidecar_available_at(&root));
        let status = crate::quadriflow_installer::quadriflow_backend_status(&root);
        assert!(!status.available);
        assert_eq!(status, original_status);
        assert!(status.sidecar_source.is_none());

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn bounds_quad_target_and_rejects_unknown_parameters() {
        assert!(validate_quad_target(None).is_ok());
        assert!(validate_quad_target(Some(4)).is_ok());
        assert!(validate_quad_target(Some(MAX_QUAD_TARGET)).is_ok());
        assert!(validate_quad_target(Some(3)).is_err());
        assert!(validate_quad_target(Some(MAX_QUAD_TARGET + 1)).is_err());
        assert_eq!(
            serde_json::from_value::<QuadRetopologyOptions>(json!({}))
                .unwrap()
                .target_quads,
            None
        );
        assert!(
            serde_json::from_value::<QuadRetopologyOptions>(
                json!({"target_quads": 12, "arbitrary_flag": true})
            )
            .is_err()
        );
    }

    #[test]
    #[cfg(unix)]
    fn tracked_quadriflow_worker_can_be_cancelled_while_running() {
        let temp = QuadriflowTempDir::create().unwrap();
        let store = crate::Store::open(&temp.0).unwrap();
        let job = store
            .create_running_job("mesh.retopology", None, &json!({}))
            .unwrap();
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", ": > started; exec /bin/sleep 10"])
            .current_dir(&temp.0);
        let execution = JobExecution::for_job(&store, &job.id);
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || wait_for_quadriflow_worker(command, execution));
            let marker = temp.0.join("started");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while !marker.is_file() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            store.request_job_cancellation(&job.id, false).unwrap();
            assert!(marker.is_file());
            assert!(matches!(worker.join().unwrap(), Err(CoreError::Cancelled)));
        });
    }

    #[test]
    fn managed_worker_only_gets_face_flag_for_an_explicit_target() {
        let automatic = quadriflow_worker_command(
            Path::new("quadriflow"),
            Path::new("input.obj"),
            Path::new("output.obj"),
            None,
        );
        assert!(
            automatic
                .get_args()
                .eq(["-i", "input.obj", "-o", "output.obj", "-seed", "0"])
        );
        let manual = quadriflow_worker_command(
            Path::new("quadriflow"),
            Path::new("input.obj"),
            Path::new("output.obj"),
            Some(432),
        );
        assert!(manual.get_args().eq([
            "-i",
            "input.obj",
            "-o",
            "output.obj",
            "-f",
            "432",
            "-seed",
            "0"
        ]));
    }

    #[test]
    fn generates_only_geometry_records_for_the_native_input() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        let obj = triangle_geometry_obj(&positions, &indices).unwrap();
        assert_eq!(obj.lines().filter(|line| line.starts_with("v ")).count(), 4);
        assert_eq!(obj.lines().filter(|line| line.starts_with("f ")).count(), 4);
        assert!(obj.contains("f 1 3 2\n"));
        assert!(!obj.contains("vt "));
        assert!(!obj.contains("vn "));
    }

    #[test]
    fn parses_closed_quad_obj_and_writes_triangle_preview_glb() {
        let (mesh, report) = parse_quad_obj_output(CUBE_OBJ.as_bytes(), &cube_positions()).unwrap();
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.quad_count(), 6);
        assert_eq!(report.preview_triangles, 12);

        let preview = quad_mesh_preview_glb(&mesh).unwrap();
        let inspected = crate::inspect_asset("cube-preview.glb", &preview).unwrap();
        assert_eq!(inspected.kind, crate::AssetKind::Mesh);
        assert_eq!(inspected.metadata["triangles"], 12);
    }

    #[test]
    fn fixture_runner_exercises_the_complete_quad_result_pipeline_without_a_native_binary() {
        let source = cube_triangle_glb(false);
        let original_source = source.clone();
        let (preview, quad_obj, report) = quadriflow_retopology_glb_with_runner(
            &source,
            QuadRetopologyOptions {
                target_quads: Some(6),
            },
            || {
                Some(
                    |request: &RemeshRequest, output_path: &Path, target_quads| {
                        assert_eq!(target_quads, Some(6));
                        let input =
                            triangle_geometry_obj(&request.positions, &request.indices).unwrap();
                        assert_eq!(
                            input.lines().filter(|line| line.starts_with("v ")).count(),
                            8
                        );
                        assert_eq!(
                            input.lines().filter(|line| line.starts_with("f ")).count(),
                            12
                        );
                        assert!(!input.contains("vt "));
                        assert!(!input.contains("vn "));
                        fs::write(output_path, CUBE_OBJ).unwrap();
                        Ok(())
                    },
                )
            },
        )
        .unwrap();

        assert_eq!(source, original_source);
        assert_eq!(quad_obj, CUBE_OBJ.as_bytes());
        assert_eq!(report.algorithm, "quadriflow_quad_retopology");
        assert_eq!(report.input_vertices, 8);
        assert_eq!(report.input_triangles, 12);
        assert_eq!(report.requested_quads, Some(6));
        assert_eq!(report.output_quads, 6);
        assert_eq!(report.preview_triangles, 12);
        assert!(report.appearance_projection.is_none());

        let descriptor = crate::inspect_asset("quadriflow-fixture-preview.glb", &preview).unwrap();
        assert_eq!(descriptor.kind, crate::AssetKind::Mesh);
        assert_eq!(descriptor.metadata["triangles"], 12);
    }

    #[test]
    fn automatic_retopology_reports_no_requested_count_or_target_warning() {
        let (_, _, report) = quadriflow_retopology_glb_with_runner(
            &cube_triangle_glb(false),
            QuadRetopologyOptions::default(),
            || {
                Some(|_: &RemeshRequest, output_path: &Path, target_quads| {
                    assert_eq!(target_quads, None);
                    fs::write(output_path, CUBE_OBJ)?;
                    Ok(())
                })
            },
        )
        .unwrap();
        assert_eq!(report.requested_quads, None);
        assert_eq!(report.output_quads, 6);
        assert!(
            !report
                .warnings
                .iter()
                .any(|warning| warning.contains("target"))
        );
    }

    #[test]
    fn preflight_checks_matching_geometry_without_a_backend() {
        let flat =
            quadriflow_preflight_glb(&cube_triangle_glb(false), QuadRetopologyOptions::default())
                .unwrap();
        assert_eq!(
            flat,
            QuadRetopologyPreflight {
                input_vertices: 8,
                input_triangles: 12,
                solver_vertices: 8,
                requested_quads: None,
                coincident_boundary_vertices_joined: false,
                appearance_projection_required: false,
            },
        );
        let with_seams = quadriflow_preflight_glb(
            &closed_textured_cube_glb(true),
            QuadRetopologyOptions::default(),
        )
        .unwrap();
        assert_eq!(with_seams.input_vertices, 12);
        assert_eq!(with_seams.input_triangles, 12);
        assert_eq!(with_seams.solver_vertices, 8);
        assert!(with_seams.coincident_boundary_vertices_joined);
        assert!(with_seams.appearance_projection_required);
    }

    #[test]
    fn preflight_repeats_actual_input_rejection_before_worker_resolution() {
        let open = cube_triangle_glb(true);
        let options = QuadRetopologyOptions {
            target_quads: Some(6),
        };
        let preflight_error = quadriflow_preflight_glb(&open, options)
            .unwrap_err()
            .to_string();
        let worker_error = quadriflow_retopology_glb_with_runner::<
            fn(&RemeshRequest, &Path, Option<u32>) -> CoreResult<()>,
        >(&open, options, || {
            panic!("invalid geometry cannot resolve the native worker")
        })
        .unwrap_err()
        .to_string();
        assert_eq!(preflight_error, worker_error);
        assert!(preflight_error.contains("closed, watertight"));
    }

    #[test]
    fn open_geometry_only_input_does_not_resolve_a_runner() {
        let error = quadriflow_retopology_glb_with_runner::<
            fn(&RemeshRequest, &Path, Option<u32>) -> CoreResult<()>,
        >(
            &cube_triangle_glb(true),
            QuadRetopologyOptions::default(),
            || panic!("open geometry-only input must not resolve a sidecar"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("closed, watertight"));
    }

    #[test]
    fn texture_seam_splits_only_the_appearance_geometry() {
        let source = closed_textured_cube_glb(true);
        let original_source = source.clone();
        let original_projection =
            meshharbor_atlas_baker::extract_projection_source_mesh(&source).unwrap();
        assert_eq!(original_projection.positions.len(), 12);
        assert_ne!(original_projection.uv[0], original_projection.uv[8]);

        let (_, quad_obj, report) = quadriflow_retopology_glb_with_runner(
            &source,
            QuadRetopologyOptions {
                target_quads: Some(6),
            },
            || {
                Some(|request: &RemeshRequest, output_path: &Path, _| {
                    let obj = triangle_geometry_obj(&request.positions, &request.indices).unwrap();
                    assert_eq!(obj.lines().filter(|line| line.starts_with("v ")).count(), 8);
                    assert_eq!(
                        obj.lines().filter(|line| line.starts_with("f ")).count(),
                        12
                    );
                    assert!(obj.contains("f 1 4 3\n"));
                    assert!(!obj.contains("vt "));
                    fs::write(output_path, CUBE_OBJ).unwrap();
                    Ok(())
                })
            },
        )
        .unwrap();
        assert_eq!(source, original_source);
        assert_eq!(quad_obj, CUBE_OBJ.as_bytes());
        assert_eq!(report.input_vertices, 12);
        assert_eq!(report.input_triangles, 12);
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("original UVs"))
        );
        let projection = report.appearance_projection.unwrap();
        assert!(projection.projection_coverage >= 0.995);
        assert_eq!(
            projection.rebaked_maps,
            ["baseColorTexture", "metallicRoughnessTexture"]
        );
    }

    fn seam_request(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> RemeshRequest {
        RemeshRequest {
            protocol_version: crate::REMESH_PROTOCOL_VERSION,
            positions,
            indices,
            options: RetopologyOptions {
                target_edge_ratio: 0.25,
                iterations: 1,
            },
        }
    }

    #[test]
    fn joins_signed_zero_but_not_nearby_cracks() {
        let positions = vec![
            [-0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.0, -0.0, 0.0],
            [1.0, 0.0, -0.0],
            [0.0, 1.0, 0.0],
        ];
        let indices = vec![4, 6, 5, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        let mut request = seam_request(positions.clone(), indices.clone());
        assert!(validate_remesh_request(&request).is_err());
        assert!(rejoin_coincident_boundary_vertices(&mut request));
        assert!(validate_remesh_request(&request).is_ok());
        assert_eq!(request.positions, positions[..4]);
        assert_eq!(request.positions[0][0].to_bits(), 0);
        assert_eq!(request.indices, [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]);

        let mut positions = positions;
        positions[5][0] = 1.0_f32.next_up();
        let mut request = seam_request(positions, indices);
        assert!(rejoin_coincident_boundary_vertices(&mut request));
        assert_eq!(request.positions.len(), 5);
        assert!(validate_remesh_request(&request).is_err());
    }

    #[test]
    fn merging_will_not_make_duplicate_faces_valid() {
        let mut request = seam_request(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![0, 1, 2, 3, 5, 4],
        );
        assert!(rejoin_coincident_boundary_vertices(&mut request));
        assert!(
            validate_remesh_request(&request)
                .unwrap_err()
                .to_string()
                .contains("duplicate triangles")
        );
    }

    #[test]
    fn textured_closed_mesh_keeps_quad_obj_separate_and_rebakes_preview_maps() {
        let (preview, quad_obj, report) = quadriflow_retopology_glb_with_runner(
            &closed_textured_cube_glb(false),
            QuadRetopologyOptions {
                target_quads: Some(6),
            },
            || {
                Some(
                    |_request: &RemeshRequest, output_path: &Path, target_quads| {
                        assert_eq!(target_quads, Some(6));
                        fs::write(output_path, CUBE_OBJ).unwrap();
                        Ok(())
                    },
                )
            },
        )
        .unwrap();

        assert_eq!(quad_obj, CUBE_OBJ.as_bytes());
        assert_eq!(report.output_quads, 6);
        let projection = report.appearance_projection.unwrap();
        assert!(projection.projection_coverage >= 0.995);
        assert_eq!(
            projection.rebaked_maps,
            ["baseColorTexture", "metallicRoughnessTexture"]
        );

        let document = preview_json(&preview);
        assert_eq!(document["images"].as_array().unwrap().len(), 2);
        assert_eq!(document["textures"].as_array().unwrap().len(), 2);
        assert_eq!(document["meshes"][0]["primitives"][0]["mode"], 4);
        let descriptor = crate::inspect_asset("quadriflow-textured-preview.glb", &preview).unwrap();
        assert_eq!(descriptor.kind, crate::AssetKind::Mesh);
        assert_eq!(descriptor.metadata["triangles"], report.preview_triangles);
        let quad_text = std::str::from_utf8(&quad_obj).unwrap();
        assert_eq!(
            quad_text
                .lines()
                .filter(|line| line.starts_with("f "))
                .count(),
            6
        );
        assert!(!quad_text.contains("vt "));
        assert!(!quad_text.contains("vn "));
    }

    #[test]
    fn textured_quad_preview_projects_supported_maps_and_reports_coverage() {
        let source = textured_square_glb();
        let mesh = QuadMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            quads: vec![[0, 1, 2, 3]],
        };

        let (preview, report) = build_quad_preview(&source, &mesh, true).unwrap();
        let report = report.unwrap();
        assert!(report.projection_coverage >= 0.995);
        assert_eq!(report.ambiguous_texels, 0);
        assert_eq!(
            report.rebaked_maps,
            ["baseColorTexture", "metallicRoughnessTexture"]
        );
        let document = preview_json(&preview);
        assert_eq!(document["images"].as_array().unwrap().len(), 2);
        assert_eq!(document["textures"].as_array().unwrap().len(), 2);
        assert_eq!(document["meshes"][0]["primitives"][0]["mode"], 4);
        assert!(preview.len() <= MAX_PREVIEW_BYTES);
    }

    #[test]
    fn projection_failure_does_not_fall_back_to_an_untextured_preview() {
        let source = textured_square_glb();
        let mesh = QuadMesh {
            positions: vec![
                [0.0, 0.0, 0.2],
                [1.0, 0.0, 0.2],
                [1.0, 1.0, 0.2],
                [0.0, 1.0, 0.2],
            ],
            quads: vec![[0, 1, 2, 3]],
        };

        let error = build_quad_preview(&source, &mesh, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("appearance projection failed closed")
        );
    }

    #[test]
    fn rejects_non_quad_or_open_output() {
        let non_quad = CUBE_OBJ.replacen("f 1 4 3 2", "f 1 4 3", 1);
        assert!(
            parse_quad_obj_output(non_quad.as_bytes(), &cube_positions())
                .unwrap_err()
                .to_string()
                .contains("four")
        );

        let open = CUBE_OBJ.replacen("f 4 1 5 8\n", "", 1);
        assert!(
            parse_quad_obj_output(open.as_bytes(), &cube_positions())
                .unwrap_err()
                .to_string()
                .contains("open or non-watertight")
        );
    }

    #[test]
    fn rejects_unsupported_obj_records_and_bad_indices() {
        let with_uv = CUBE_OBJ.replace("v -1 -1 -1", "vt 0 0\nv -1 -1 -1");
        assert!(
            parse_quad_obj_output(with_uv.as_bytes(), &cube_positions())
                .unwrap_err()
                .to_string()
                .contains("unsupported record")
        );

        let bad_index = CUBE_OBJ.replacen("f 1 4 3 2", "f 1 4 3 0", 1);
        assert!(
            parse_quad_obj_output(bad_index.as_bytes(), &cube_positions())
                .unwrap_err()
                .to_string()
                .contains("zero index")
        );
    }

    #[test]
    fn rejects_output_far_outside_source_bounds() {
        let far = CUBE_OBJ.replace("v 1 1 1", "v 100 100 100");
        assert!(
            parse_quad_obj_output(far.as_bytes(), &cube_positions())
                .unwrap_err()
                .to_string()
                .contains("envelope")
        );
    }
}

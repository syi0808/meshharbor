//! Checks of indexed triangle geometry before and after remeshing.
//!
//! QuadriFlow, Voxel Remesh and LATO.2 share them.

use serde::{Deserialize, Serialize};

use crate::{
    CoreError, CoreResult,
    topology::{EdgeUses, vertices_are_manifold},
};

pub const REMESH_PROTOCOL_VERSION: u32 = 1;
pub(crate) const MAX_VERTICES: usize = 100_000;
pub(crate) const MAX_TRIANGLES: usize = 200_000;
const MAX_OUTPUT_VERTICES: usize = 250_000;
const MAX_OUTPUT_TRIANGLES: usize = 500_000;
const MAX_ESTIMATED_OUTPUT_TRIANGLES: f64 = 100_000.0;
const OUTPUT_ESTIMATE_SAFETY_FACTOR: f64 = 4.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RetopologyOptions {
    /// Edge length as a fraction of the input bounding-box diagonal. Inputs whose
    /// surface would need too many triangles of this size are refused.
    pub target_edge_ratio: f32,
}

impl Default for RetopologyOptions {
    fn default() -> Self {
        Self {
            target_edge_ratio: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemeshRequest {
    pub protocol_version: u32,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub options: RetopologyOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemeshResponse {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Bounds {
    center: [f32; 3],
    diagonal: f32,
}

pub fn validate_remesh_request(request: &RemeshRequest) -> CoreResult<()> {
    if request.protocol_version != REMESH_PROTOCOL_VERSION {
        return Err(CoreError::InvalidInput(format!(
            "Unsupported remesh-worker protocol version {}.",
            request.protocol_version
        )));
    }
    if !request.options.target_edge_ratio.is_finite()
        || !(0.005..=0.25).contains(&request.options.target_edge_ratio)
    {
        return Err(CoreError::InvalidInput(
            "target_edge_ratio must be finite and between 0.005 and 0.25.".into(),
        ));
    }
    if request.positions.is_empty() || request.positions.len() > MAX_VERTICES {
        return Err(CoreError::OperationUnavailable(format!(
            "Remesh accepts 1 to {MAX_VERTICES} positions."
        )));
    }
    if request.indices.is_empty()
        || !request.indices.len().is_multiple_of(3)
        || request.indices.len() / 3 > MAX_TRIANGLES
    {
        return Err(CoreError::InvalidInput(format!(
            "Remesh requires 1 to {MAX_TRIANGLES} indexed triangles."
        )));
    }
    for position in &request.positions {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(CoreError::InvalidInput(
                "Remesh positions must be finite.".into(),
            ));
        }
    }
    for index in &request.indices {
        if *index as usize >= request.positions.len() {
            return Err(CoreError::InvalidInput(
                "Remesh index references a missing position.".into(),
            ));
        }
    }

    let bounds = geometry_bounds(&request.positions)?;
    let area = closed_surface_area(&request.positions, &request.indices, bounds.diagonal).map_err(
        |fault| match fault {
            SurfaceFault::DegenerateFace => {
                CoreError::InvalidInput("Remesh input contains a degenerate triangle.".into())
            }
            SurfaceFault::DuplicateFace => {
                CoreError::InvalidInput("Remesh input contains duplicate triangles.".into())
            }
            SurfaceFault::ZeroArea => CoreError::InvalidInput(
                "Remesh input contains a zero-area or near-degenerate triangle.".into(),
            ),
            SurfaceFault::NonManifoldEdge => CoreError::OperationUnavailable(
                "Remeshing only accepts edge-manifold triangle meshes.".into(),
            ),
            SurfaceFault::Open => CoreError::OperationUnavailable(
                "Remeshing only accepts closed, watertight triangle meshes.".into(),
            ),
            SurfaceFault::Orientation => CoreError::OperationUnavailable(
                "Remeshing requires consistently oriented triangle faces.".into(),
            ),
        },
    )?;
    let estimated_triangles = area / (request.options.target_edge_ratio as f64).powi(2)
        * (4.0 / 3.0f64.sqrt())
        * OUTPUT_ESTIMATE_SAFETY_FACTOR;
    if !estimated_triangles.is_finite() || estimated_triangles > MAX_ESTIMATED_OUTPUT_TRIANGLES {
        return Err(CoreError::OperationUnavailable(
            "The surface is too large for its bounds; the result would exceed the output budget."
                .into(),
        ));
    }
    if !vertices_are_manifold(request.indices.as_chunks::<3>().0, request.positions.len()) {
        return Err(CoreError::OperationUnavailable(
            "Remeshing only accepts vertex-manifold triangle meshes.".into(),
        ));
    }
    Ok(())
}

pub fn validate_remesh_response(
    response: &RemeshResponse,
    request: &RemeshRequest,
) -> CoreResult<()> {
    if response.positions.is_empty()
        || response.positions.len() > MAX_OUTPUT_VERTICES
        || response.indices.is_empty()
        || !response.indices.len().is_multiple_of(3)
        || response.indices.len() / 3 > MAX_OUTPUT_TRIANGLES
    {
        return Err(CoreError::OperationUnavailable(
            "Remesh worker returned an empty or oversized mesh.".into(),
        ));
    }
    let bounds = geometry_bounds(&request.positions)?;
    for position in &response.positions {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(CoreError::OperationUnavailable(
                "Remesh worker returned non-finite positions.".into(),
            ));
        }
        let relative = scale(sub(*position, bounds.center), 1.0 / bounds.diagonal);
        if dot(relative, relative) > 4.0 {
            return Err(CoreError::OperationUnavailable(
                "Remesh worker output exceeded the broad 2x source-bounds-diagonal envelope."
                    .into(),
            ));
        }
    }
    for index in &response.indices {
        if *index as usize >= response.positions.len() {
            return Err(CoreError::OperationUnavailable(
                "Remesh worker returned an out-of-range index.".into(),
            ));
        }
    }

    closed_surface_area(&response.positions, &response.indices, bounds.diagonal).map_err(
        |fault| {
            CoreError::OperationUnavailable(
                match fault {
                    SurfaceFault::DegenerateFace => "Remesh worker returned a degenerate triangle.",
                    SurfaceFault::DuplicateFace => "Remesh worker returned duplicate triangles.",
                    SurfaceFault::ZeroArea => {
                        "Remesh worker returned a zero-area or near-degenerate triangle."
                    }
                    SurfaceFault::NonManifoldEdge => "Remesh worker returned a non-manifold edge.",
                    SurfaceFault::Open => "Remesh worker returned an open or non-watertight mesh.",
                    SurfaceFault::Orientation => {
                        "Remesh worker returned inconsistently oriented faces."
                    }
                }
                .into(),
            )
        },
    )?;
    if !vertices_are_manifold(
        response.indices.as_chunks::<3>().0,
        response.positions.len(),
    ) {
        return Err(CoreError::OperationUnavailable(
            "Remesh worker returned a vertex-non-manifold mesh.".into(),
        ));
    }
    Ok(())
}

enum SurfaceFault {
    DegenerateFace,
    DuplicateFace,
    ZeroArea,
    NonManifoldEdge,
    Open,
    Orientation,
}

/// Check that triangles form a closed, consistently oriented surface, and
/// return its area in units of the squared diagonal.
fn closed_surface_area(
    positions: &[[f32; 3]],
    indices: &[u32],
    diagonal: f32,
) -> Result<f64, SurfaceFault> {
    let inverse_diagonal = 1.0 / diagonal;
    let mut area = 0.0f64;
    let mut edges = EdgeUses::default();
    let mut unique_faces = std::collections::HashSet::<[u32; 3]>::new();
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = *triangle;
        if a == b || b == c || c == a {
            return Err(SurfaceFault::DegenerateFace);
        }
        let mut face_key = [a, b, c];
        face_key.sort_unstable();
        if !unique_faces.insert(face_key) {
            return Err(SurfaceFault::DuplicateFace);
        }
        let [pa, pb, pc] = triangle.map(|index| positions[index as usize]);
        let edge_a = scale(sub(pb, pa), inverse_diagonal);
        let edge_b = scale(sub(pc, pa), inverse_diagonal);
        let cross_product = cross(edge_a, edge_b);
        let double_area_squared = dot(cross_product, cross_product);
        if !double_area_squared.is_finite() || double_area_squared <= 1.0e-16 {
            return Err(SurfaceFault::ZeroArea);
        }
        area += (double_area_squared as f64).sqrt() * 0.5;
        if !edges.add_face(triangle) {
            return Err(SurfaceFault::NonManifoldEdge);
        }
    }
    if !edges.is_closed() {
        return Err(SurfaceFault::Open);
    }
    if !edges.is_oriented() {
        return Err(SurfaceFault::Orientation);
    }
    Ok(area)
}

fn geometry_bounds(positions: &[[f32; 3]]) -> CoreResult<Bounds> {
    if positions.is_empty() {
        return Err(CoreError::InvalidInput("Mesh positions are empty.".into()));
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in positions {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    let span = sub(max, min);
    let center = [
        min[0] + span[0] * 0.5,
        min[1] + span[1] * 0.5,
        min[2] + span[2] * 0.5,
    ];
    let diagonal = dot(span, span).sqrt();
    if !diagonal.is_finite() || diagonal <= 1.0e-12 {
        return Err(CoreError::InvalidInput(
            "Mesh bounds are degenerate.".into(),
        ));
    }
    Ok(Bounds { center, diagonal })
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f32; 3], scalar: f32) -> [f32; 3] {
    [a[0] * scalar, a[1] * scalar, a[2] * scalar]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_request() -> RemeshRequest {
        RemeshRequest {
            protocol_version: REMESH_PROTOCOL_VERSION,
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            indices: vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
            options: RetopologyOptions::default(),
        }
    }

    #[test]
    fn validates_finite_parameters_and_indexed_geometry() {
        assert!(validate_remesh_request(&valid_request()).is_ok());
        let mut bad = valid_request();
        bad.options.target_edge_ratio = f32::NAN;
        assert!(validate_remesh_request(&bad).is_err());
        let mut bad = valid_request();
        bad.indices[2] = 99;
        assert!(validate_remesh_request(&bad).is_err());
    }

    #[test]
    fn rejects_non_manifold_edges() {
        let mut request = valid_request();
        request.positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ];
        request.indices = vec![0, 1, 2, 1, 0, 3, 0, 1, 4];
        assert!(validate_remesh_request(&request).is_err());
    }

    #[test]
    fn rejects_duplicate_input_faces() {
        for duplicate in [[0, 2, 1], [0, 1, 2]] {
            let mut request = valid_request();
            request.indices.extend(duplicate);
            assert!(
                validate_remesh_request(&request)
                    .unwrap_err()
                    .to_string()
                    .contains("duplicate triangles")
            );
        }
    }

    #[test]
    fn rejects_a_closed_edge_manifold_with_a_bow_tie_vertex() {
        let mut request = valid_request();
        request
            .positions
            .extend([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]);
        request.indices.extend([0, 4, 5, 0, 6, 4, 0, 5, 6, 4, 6, 5]);
        assert!(validate_remesh_request(&request).is_err());
    }

    #[test]
    fn rejects_duplicate_degenerate_and_non_manifold_worker_output() {
        let request = valid_request();
        let duplicated = RemeshResponse {
            positions: request.positions.clone(),
            indices: vec![0, 1, 2, 0, 2, 1],
        };
        assert!(validate_remesh_response(&duplicated, &request).is_err());

        let degenerate = RemeshResponse {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            indices: vec![0, 1, 2],
        };
        assert!(validate_remesh_response(&degenerate, &request).is_err());

        let non_manifold = RemeshResponse {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            indices: vec![0, 1, 2, 1, 0, 3, 0, 1, 4],
        };
        assert!(validate_remesh_response(&non_manifold, &request).is_err());
    }
}

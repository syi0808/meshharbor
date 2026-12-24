//! Remove redundant triangles without touching vertex streams.

use super::{
    GlbFile,
    access::*,
    array,
    indices::{read_primitive_indices, rewrite_indices},
    optimize::primitive_uses_blending,
    simplify::*,
    triangle_has_zero_area,
};
use crate::CoreError;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MeshCleanupReport {
    pub triangles_before: u64,
    pub triangles_after: u64,
    pub repeated_index_triangles_removed: u64,
    pub zero_area_triangles_removed: u64,
    pub duplicate_triangles_removed: u64,
    #[serde(default)]
    pub simplified_triangles_removed: u64,
    pub modified_primitives: u64,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

/// Removes repeated-index and exactly zero-area triangles plus duplicate
/// same-winding faces from indexed, static GLB triangle primitives, then tries
/// low-error simplification within supported primitives without welding or
/// compacting vertex streams.
pub fn cleanup_glb(bytes: &[u8]) -> Result<(Vec<u8>, MeshCleanupReport), CoreError> {
    cleanup_glb_with_options(bytes, MeshCleanupOptions::default())
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct MeshCleanupOptions {
    pub(crate) for_retopology: bool,
}

pub(crate) fn cleanup_glb_with_options(
    bytes: &[u8],
    options: MeshCleanupOptions,
) -> Result<(Vec<u8>, MeshCleanupReport), CoreError> {
    const CLEANUP_MAX_ERROR: f32 = 0.001;
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let binary = glb
        .binary
        .as_mut()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;

    let meshes = glb
        .document
        .get("meshes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut total_before = 0u64;
    let mut repeated_removed = 0u64;
    let mut zero_area_removed = 0u64;
    let mut duplicate_removed = 0u64;
    let mut reversed_removed = 0u64;
    let mut simplified_removed = 0u64;
    let mut per_primitive = Vec::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; cleanup supports triangles only."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            total_before = total_before
                .checked_add((indices.len() / 3) as u64)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            let positions = read_primitive_positions(&glb.document, binary, primitive)?;
            if indices
                .iter()
                .any(|index| *index as usize >= positions.len())
            {
                return Err(CoreError::InvalidInput(
                    "Primitive index refers to a vertex outside POSITION.".into(),
                ));
            }

            let mut seen_faces = HashSet::with_capacity(indices.len() / 3);
            let mut cleaned = Vec::with_capacity(indices.len());
            let mut has_opposite_winding = false;
            for face in indices.as_chunks::<3>().0 {
                let [a, b, c] = [face[0], face[1], face[2]];
                if a == b || b == c || c == a {
                    repeated_removed += 1;
                    continue;
                }
                if triangle_has_zero_area(
                    positions[a as usize],
                    positions[b as usize],
                    positions[c as usize],
                ) {
                    zero_area_removed += 1;
                    continue;
                }
                if !seen_faces.insert(canonical_oriented_triangle(a, b, c)) {
                    duplicate_removed += 1;
                    continue;
                }
                has_opposite_winding |= has_reversed_face([a, b, c], &seen_faces);
                cleaned.extend_from_slice(&[a, b, c]);
            }
            if options.for_retopology && has_opposite_winding {
                reversed_removed +=
                    remove_resolvable_reversed_duplicates(&mut cleaned, &seen_faces);
            }
            if cleaned.is_empty() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Cleanup would remove every triangle from mesh {mesh_index} primitive {primitive_index}; the source asset was left unchanged."
                )));
            }
            if cleaned.len() > 3
                && !options.for_retopology
                && !has_opposite_winding
                && primitive["attributes"]
                    .as_object()
                    .is_some_and(|attributes| {
                        attributes.keys().all(|semantic| {
                            matches!(semantic.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0")
                        })
                    })
                && !primitive_uses_blending(&glb.document, primitive)?
            {
                match reduce_primitive_indices(
                    &glb.document,
                    binary,
                    primitive,
                    &positions,
                    &cleaned,
                    ReductionGoal {
                        triangles: 0,
                        max_error: CLEANUP_MAX_ERROR,
                        guide_colors: false,
                    },
                ) {
                    Ok(Some(reduction)) => {
                        simplified_removed +=
                            ((cleaned.len() - reduction.indices.len()) / 3) as u64;
                        cleaned = reduction.indices;
                    }
                    Ok(None) | Err(CoreError::OperationUnavailable(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            if cleaned.len() != indices.len() {
                per_primitive.push((mesh_index, primitive_index, cleaned));
            }
        }
    }
    if total_before == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to clean.".into(),
        ));
    }

    let modified_primitives = per_primitive.len() as u64;

    let total_removed = repeated_removed
        + zero_area_removed
        + duplicate_removed
        + reversed_removed
        + simplified_removed;
    let encoded = if total_removed == 0 {
        bytes.to_vec()
    } else {
        rewrite_indices(&mut glb, per_primitive)?;
        glb.write()?
    };
    let mut preserved = vec![
        "vertex streams, including UV seams".into(),
        "materials and texture references".into(),
        "mesh and node hierarchy".into(),
    ];
    if reversed_removed == 0 {
        preserved.push("opposite-winding faces".into());
    }
    let mut warnings = vec![
        "Cleanup intentionally does not weld vertices or compact unused vertex data.".into(),
        "Defect removal detects exact zero area in decoded FLOAT POSITION space, not near-zero area.".into(),
    ];
    if options.for_retopology {
        warnings.push("Retopology cleanup only removes reversed duplicates with matching indices and unambiguous neighboring winding; it does not simplify the mesh.".into());
    }
    Ok((
        encoded,
        MeshCleanupReport {
            triangles_before: total_before,
            triangles_after: total_before - total_removed,
            repeated_index_triangles_removed: repeated_removed,
            zero_area_triangles_removed: zero_area_removed,
            duplicate_triangles_removed: duplicate_removed + reversed_removed,
            simplified_triangles_removed: simplified_removed,
            modified_primitives,
            preserved,
            warnings,
        },
    ))
}

fn canonical_oriented_triangle(a: u32, b: u32, c: u32) -> [u32; 3] {
    if a <= b && a <= c {
        [a, b, c]
    } else if b <= a && b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    }
}

fn remove_resolvable_reversed_duplicates(
    indices: &mut Vec<u32>,
    oriented_faces: &HashSet<[u32; 3]>,
) -> u64 {
    let mut edge_faces = HashMap::<[u32; 2], [u8; 2]>::new();
    for triangle in indices.as_chunks::<3>().0 {
        let face = [triangle[0], triangle[1], triangle[2]];
        if has_reversed_face(face, oriented_faces) {
            for (edge, _) in directed_triangle_edges(face) {
                edge_faces.entry(edge).or_default();
            }
        }
    }
    for triangle in indices.as_chunks::<3>().0 {
        for (edge, direction) in directed_triangle_edges([triangle[0], triangle[1], triangle[2]]) {
            if let Some(count) = edge_faces.get_mut(&edge) {
                count[direction] = count[direction].saturating_add(1);
            }
        }
    }

    let mut retained = 0;
    for offset in (0..indices.len()).step_by(3) {
        let face = [indices[offset], indices[offset + 1], indices[offset + 2]];
        let wrong_winding_on_all_edges = has_reversed_face(face, oriented_faces)
            && directed_triangle_edges(face).all(|(edge, direction)| {
                let counts = edge_faces[&edge];
                counts[direction] == 2 && counts[1 - direction] == 1
            });
        if !wrong_winding_on_all_edges {
            indices[retained..retained + 3].copy_from_slice(&face);
            retained += 3;
        }
    }
    let removed = (indices.len() - retained) / 3;
    indices.truncate(retained);
    removed as u64
}

fn has_reversed_face([first, second, third]: [u32; 3], faces: &HashSet<[u32; 3]>) -> bool {
    faces.contains(&canonical_oriented_triangle(first, third, second))
}

fn directed_triangle_edges(
    [first, second, third]: [u32; 3],
) -> impl Iterator<Item = ([u32; 2], usize)> {
    [(first, second), (second, third), (third, first)]
        .into_iter()
        .map(|(start, end)| {
            if start < end {
                ([start, end], 0)
            } else {
                ([end, start], 1)
            }
        })
}

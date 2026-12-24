//! Reorder triangles for the GPU vertex cache and overdraw.

use super::{
    GlbFile,
    access::*,
    array,
    indices::{read_primitive_indices, rewrite_indices},
};
use crate::CoreError;
use meshopt::VertexDataAdapter;
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RenderOptimizationReport {
    pub triangles: u64,
    pub processed_primitives: u64,
    pub reordered_primitives: u64,
    pub skipped_translucent_primitives: u64,
    pub vertex_cache_size: usize,
    pub vertex_cache_misses_before: u64,
    pub vertex_cache_misses_after: u64,
    pub overdraw_threshold: f32,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

pub(crate) fn validate_overdraw_threshold(overdraw_threshold: f32) -> Result<(), CoreError> {
    if !overdraw_threshold.is_finite() || !(1.0..=1.5).contains(&overdraw_threshold) {
        return Err(CoreError::InvalidInput(
            "overdraw_threshold must be finite and between 1.0 and 1.5.".into(),
        ));
    }
    Ok(())
}

/// Reorders opaque and alpha-masked indexed triangle primitives for the GPU
/// vertex cache and overdraw, without changing vertex streams or triangle count.
/// Translucent primitives are preserved byte-for-byte because their order can
/// affect blending.
pub fn optimize_render_glb(
    bytes: &[u8],
    overdraw_threshold: f32,
) -> Result<(Vec<u8>, RenderOptimizationReport), CoreError> {
    const CACHE_SIZE: usize = 16;
    validate_overdraw_threshold(overdraw_threshold)?;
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
    let mut triangles = 0u64;
    let mut processed_primitives = 0u64;
    let mut reordered_primitives = 0u64;
    let mut skipped_translucent_primitives = 0u64;
    let mut cache_misses_before = 0u64;
    let mut cache_misses_after = 0u64;
    let mut per_primitive = Vec::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; render optimization supports triangles only."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            if !indices.len().is_multiple_of(3) {
                return Err(CoreError::InvalidInput(
                    "Triangle index count is not divisible by three.".into(),
                ));
            }
            triangles = triangles
                .checked_add((indices.len() / 3) as u64)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            let misses_before = simulate_vertex_cache_misses(&indices, CACHE_SIZE);
            cache_misses_before += misses_before;
            if primitive_uses_blending(&glb.document, primitive)? {
                skipped_translucent_primitives += 1;
                cache_misses_after += misses_before;
                continue;
            }

            let positions = read_primitive_positions(&glb.document, binary, primitive)?;
            if indices
                .iter()
                .any(|index| *index as usize >= positions.len())
            {
                return Err(CoreError::InvalidInput(
                    "Primitive index refers to a vertex outside POSITION.".into(),
                ));
            }
            let mut position_bytes = Vec::with_capacity(positions.len() * 12);
            for position in &positions {
                for component in position {
                    position_bytes.extend_from_slice(&component.to_le_bytes());
                }
            }
            let adapter = VertexDataAdapter::new(&position_bytes, 12, 0).map_err(|error| {
                CoreError::InvalidInput(format!("Invalid POSITION data: {error}"))
            })?;
            let mut optimized = meshopt::optimize_vertex_cache(&indices, positions.len());
            meshopt::optimize_overdraw_in_place(&mut optimized, &adapter, overdraw_threshold);
            let misses_after = simulate_vertex_cache_misses(&optimized, CACHE_SIZE);
            cache_misses_after += misses_after;
            processed_primitives += 1;
            if optimized != indices {
                reordered_primitives += 1;
                per_primitive.push((mesh_index, primitive_index, optimized));
            }
        }
    }
    if triangles == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to optimize.".into(),
        ));
    }

    let encoded = if reordered_primitives == 0 {
        bytes.to_vec()
    } else {
        rewrite_indices(&mut glb, per_primitive)?;
        glb.write()?
    };
    let mut warnings = Vec::new();
    if skipped_translucent_primitives > 0 {
        warnings.push(format!(
            "Skipped {skipped_translucent_primitives} BLEND primitive(s) because triangle order affects alpha blending."
        ));
    }
    if cache_misses_after > cache_misses_before {
        warnings.push("The selected overdraw threshold traded vertex-cache efficiency for front-to-back order; inspect the report before using this asset in a vertex-bound workload.".into());
    }
    Ok((
        encoded,
        RenderOptimizationReport {
            triangles,
            processed_primitives,
            reordered_primitives,
            skipped_translucent_primitives,
            vertex_cache_size: CACHE_SIZE,
            vertex_cache_misses_before: cache_misses_before,
            vertex_cache_misses_after: cache_misses_after,
            overdraw_threshold,
            preserved: vec![
                "triangle count and vertex references".into(),
                "vertex attributes, materials, and textures".into(),
                "primitive and node hierarchy".into(),
                "translucent primitive order".into(),
            ],
            warnings,
        },
    ))
}

pub(super) fn primitive_uses_blending(
    document: &Value,
    primitive: &Value,
) -> Result<bool, CoreError> {
    let Some(material_index) = primitive.get("material").and_then(Value::as_u64) else {
        return Ok(false);
    };
    let material = array(document, "materials")
        .get(material_index as usize)
        .ok_or_else(|| {
            CoreError::InvalidInput("Primitive references a missing material.".into())
        })?;
    Ok(material
        .get("alphaMode")
        .and_then(Value::as_str)
        .is_some_and(|mode| mode == "BLEND"))
}

fn simulate_vertex_cache_misses(indices: &[u32], cache_size: usize) -> u64 {
    let mut cache = VecDeque::with_capacity(cache_size);
    let mut misses = 0u64;
    for index in indices {
        if let Some(position) = cache.iter().position(|cached| cached == index) {
            let _ = cache.remove(position);
            cache.push_front(*index);
        } else {
            misses += 1;
            cache.push_front(*index);
            if cache.len() > cache_size {
                cache.pop_back();
            }
        }
    }
    misses
}

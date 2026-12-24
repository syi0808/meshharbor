//! Reduce triangle counts with meshoptimizer.

use super::{
    GlbFile,
    access::*,
    array,
    indices::{read_primitive_indices, rewrite_indices},
};
use crate::CoreError;
use meshharbor_atlas_baker::glb::component_count;
use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SimplificationReport {
    pub triangles_before: u64,
    pub triangles_after: u64,
    pub target_triangles: u64,
    pub geometric_error: f32,
    pub optimized_primitives: u64,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

pub(crate) fn validate_simplify_options(
    target_triangles: u64,
    max_error: f32,
) -> Result<(), CoreError> {
    if target_triangles == 0 {
        return Err(CoreError::InvalidInput(
            "target_triangles must be greater than zero.".into(),
        ));
    }
    if !max_error.is_finite() || !(0.0..=1.0).contains(&max_error) {
        return Err(CoreError::InvalidInput(
            "max_error must be a finite value from 0 to 1.".into(),
        ));
    }

    Ok(())
}

pub(crate) fn validate_triangle_budget(
    target_triangles: u64,
    total_triangles: u64,
    primitive_count: u64,
) -> Result<(), CoreError> {
    if target_triangles >= total_triangles {
        return Err(CoreError::InvalidInput(format!(
            "target_triangles ({target_triangles}) must be lower than the input triangle count ({total_triangles})."
        )));
    }
    if target_triangles < primitive_count {
        return Err(CoreError::InvalidInput(format!(
            "The {target_triangles}-triangle limit is below the minimum of {primitive_count} needed to keep every primitive. Increase the triangle limit. No result was saved."
        )));
    }

    Ok(())
}

/// Simplifies triangle primitives in a GLB with meshoptimizer and returns an
/// independently encoded derived GLB plus an auditable summary. Returns an
/// error if the hard triangle limit across all primitives cannot be met.
/// Vertex streams, materials, and textures stay byte-for-byte unchanged;
/// only primitive index references are replaced.
pub fn simplify_glb(
    bytes: &[u8],
    target_triangles: u64,
    max_error: f32,
) -> Result<(Vec<u8>, SimplificationReport), CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    let reduction = simplify(&mut glb, target_triangles, max_error, true)?;
    rewrite_indices(&mut glb, reduction.updates)?;
    Ok((glb.write()?, reduction.report))
}

/// New triangles for a model, without a copy of its other data.
pub(crate) struct TriangleReduction {
    /// Mesh, primitive and new indices.
    updates: Vec<(usize, usize, Vec<u32>)>,
    pub(crate) report: SimplificationReport,
}

impl TriangleReduction {
    /// Like [`simplify_glb`], but comes as close to the triangle target as the error
    /// tolerance allows instead of failing. Returns `None` if nothing was reduced.
    pub(crate) fn new(
        bytes: &[u8],
        target_triangles: u64,
        max_error: f32,
    ) -> Result<Option<Self>, CoreError> {
        let mut glb = GlbFile::parse(bytes)?;
        let reduction = simplify(&mut glb, target_triangles, max_error, false)?;
        let report = &reduction.report;
        Ok((report.triangles_after < report.triangles_before).then_some(reduction))
    }

    /// `bytes` must be the GLB that the reduction was made from.
    pub(crate) fn apply(self, bytes: &[u8]) -> Result<(Vec<u8>, SimplificationReport), CoreError> {
        let mut glb = GlbFile::parse(bytes)?;
        rewrite_indices(&mut glb, self.updates)?;
        Ok((glb.write()?, self.report))
    }
}

fn simplify(
    glb: &mut GlbFile,
    mut target_triangles: u64,
    max_error: f32,
    hard_limit: bool,
) -> Result<TriangleReduction, CoreError> {
    validate_simplify_options(target_triangles, max_error)?;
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
    let mut primitives = Vec::new();
    let mut total_triangles = 0u64;
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; only triangles are supported by simplification."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            let count = (indices.len() / 3) as u64;
            if count == 0 {
                return Err(CoreError::InvalidInput(
                    "Cannot simplify an empty triangle primitive.".into(),
                ));
            }
            total_triangles = total_triangles
                .checked_add(count)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            primitives.push((mesh_index, primitive_index, count));
        }
    }
    if primitives.is_empty() || total_triangles == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to simplify.".into(),
        ));
    }
    let primitive_count = primitives.len() as u64;
    if !hard_limit {
        target_triangles = target_triangles.max(primitive_count);
    }
    validate_triangle_budget(target_triangles, total_triangles, primitive_count)?;
    let simplify_primitive = |mesh_index, primitive_index, triangles, guide_colors| {
        let primitive = &array(&meshes[mesh_index], "primitives")[primitive_index];
        let indices = read_primitive_indices(&glb.document, binary, primitive)?;
        let positions = read_primitive_positions(&glb.document, binary, primitive)?;
        reduce_primitive_indices(
            &glb.document,
            binary,
            primitive,
            &positions,
            &indices,
            ReductionGoal {
                triangles,
                max_error,
                guide_colors,
            },
        )
    };
    let extra_budget = u128::from(target_triangles - primitive_count);
    let extra_triangles = u128::from(total_triangles - primitive_count);
    let reduce_primitives = |guide_colors| -> Result<_, CoreError> {
        let mut accumulated_triangles = 0u128;
        let mut allocated_budget = 0u128;
        let mut actual_triangles = 0u64;
        let mut per_primitive = Vec::with_capacity(primitives.len());
        for &(mesh_index, primitive_index, original_count) in &primitives {
            accumulated_triangles += u128::from(original_count - 1);
            let cumulative_budget = accumulated_triangles * extra_budget / extra_triangles;
            let budget = (1 + cumulative_budget - allocated_budget) as usize;
            allocated_budget = cumulative_budget;
            let result = simplify_primitive(mesh_index, primitive_index, budget, guide_colors)?;
            let actual = result.as_ref().map_or(original_count, Reduction::triangles);
            actual_triangles += actual;
            per_primitive.push((mesh_index, primitive_index, budget, actual, result));
        }

        for (mesh_index, primitive_index, budget, actual, result) in &mut per_primitive {
            if actual_triangles <= target_triangles {
                break;
            }
            let revised_budget = actual
                .saturating_sub(actual_triangles - target_triangles)
                .max(1);
            if revised_budget >= *actual || revised_budget >= *budget as u64 {
                continue;
            }
            if let Some(reduced) = simplify_primitive(
                *mesh_index,
                *primitive_index,
                revised_budget as usize,
                guide_colors,
            )? && reduced.triangles() < *actual
            {
                actual_triangles -= *actual - reduced.triangles();
                *result = Some(reduced);
            }
        }
        Ok((actual_triangles, per_primitive))
    };
    let (mut actual_triangles, mut per_primitive) = reduce_primitives(true)?;
    // The error tolerance also covers vertex colors. Meet the triangle limit
    // without them rather than refuse it.
    if actual_triangles > target_triangles
        && meshes
            .iter()
            .flat_map(|mesh| array(mesh, "primitives"))
            .any(|primitive| primitive["attributes"].get("COLOR_0").is_some())
    {
        (actual_triangles, per_primitive) = reduce_primitives(false)?;
    }
    if hard_limit && actual_triangles > target_triangles {
        return Err(CoreError::OperationUnavailable(format!(
            "Could not meet the {target_triangles}-triangle limit with the current error tolerance and locked borders (reached {actual_triangles}). Increase the triangle limit or the error tolerance. No result was saved."
        )));
    }

    let mut report_error = 0.0f32;
    let mut updates = Vec::new();
    let mut unguided = BTreeSet::new();
    for (mesh_index, primitive_index, _, _, result) in per_primitive {
        if let Some(reduction) = result {
            report_error = report_error.max(reduction.error);
            unguided.extend(reduction.unguided);
            updates.push((mesh_index, primitive_index, reduction.indices));
        }
    }
    let mut warnings = Vec::new();
    if actual_triangles > target_triangles {
        warnings.push(format!(
            "Stopped at {actual_triangles} triangles, above the target of {target_triangles}, to stay within the error tolerance and keep locked borders."
        ));
    }
    if !unguided.is_empty() {
        warnings.push(format!(
            "These vertex attributes did not guide the simplification and may look different: {}.",
            Vec::from_iter(unguided).join(", ")
        ));
    }
    let optimized_primitives = updates.len() as u64;
    Ok(TriangleReduction {
        updates,
        report: SimplificationReport {
            triangles_before: total_triangles,
            triangles_after: actual_triangles,
            target_triangles,
            geometric_error: report_error,
            optimized_primitives,
            preserved: vec![
                "vertex positions".into(),
                "vertex normals (where supported)".into(),
                "UV coordinates (where supported)".into(),
                "materials and textures".into(),
                "primitive and node hierarchy".into(),
            ],
            warnings,
        },
    })
}

#[derive(Clone, Copy)]
pub(super) struct ReductionGoal {
    pub(super) triangles: usize,
    pub(super) max_error: f32,
    pub(super) guide_colors: bool,
}

pub(super) struct Reduction {
    pub(super) indices: Vec<u32>,
    pub(super) error: f32,
    /// Vertex attributes left out of the error metric.
    pub(super) unguided: Vec<String>,
}

impl Reduction {
    fn triangles(&self) -> u64 {
        (self.indices.len() / 3) as u64
    }
}

pub(super) fn reduce_primitive_indices(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
    positions: &[[f32; 3]],
    indices: &[u32],
    goal: ReductionGoal,
) -> Result<Option<Reduction>, CoreError> {
    if indices
        .iter()
        .any(|index| *index as usize >= positions.len())
    {
        return Err(CoreError::InvalidInput(
            "Primitive index refers to a vertex outside POSITION.".into(),
        ));
    }
    let target_indices = goal.triangles * 3;
    if target_indices >= indices.len() {
        return Ok(None);
    }
    let mut position_bytes = Vec::with_capacity(positions.len() * 12);
    for position in positions {
        for component in position {
            position_bytes.extend_from_slice(&component.to_le_bytes());
        }
    }
    let adapter = VertexDataAdapter::new(&position_bytes, 12, 0)
        .map_err(|error| CoreError::InvalidInput(format!("Invalid POSITION data: {error}")))?;
    let guides = decode_simplification_attributes(
        document,
        binary,
        primitive,
        positions.len(),
        goal.guide_colors,
    )?;
    let mut error = 0.0;
    let reduced = if guides.values.is_empty() {
        meshopt::simplify(
            indices,
            &adapter,
            target_indices,
            goal.max_error,
            SimplifyOptions::LockBorder,
            Some(&mut error),
        )
    } else {
        meshopt::simplify_with_attributes_and_locks(
            indices,
            &adapter,
            &guides.values,
            &guides.weights,
            guides.weights.len() * size_of::<f32>(),
            &vec![SimplifyVertex::None; positions.len()],
            target_indices,
            goal.max_error,
            SimplifyOptions::LockBorder,
            Some(&mut error),
        )
    };
    Ok((!reduced.is_empty()
        && reduced.len() < indices.len()
        && reduced.len().is_multiple_of(3)
        && error <= goal.max_error)
        .then_some(Reduction {
            indices: reduced,
            error,
            unguided: guides.unguided,
        }))
}

/// Interleaved vertex attributes that guide a reduction beside the positions.
struct Guides {
    values: Vec<f32>,
    /// One weight per component of a vertex.
    weights: Vec<f32>,
    /// Vertex attributes left out of the error metric.
    unguided: Vec<String>,
}

fn decode_simplification_attributes(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
    vertex_count: usize,
    guide_colors: bool,
) -> Result<Guides, CoreError> {
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    let mut streams: Vec<(&str, usize, Vec<f32>, f32)> = Vec::new();
    for (semantic, shape, components, weight) in
        [("NORMAL", "VEC3", 3, 1.0), ("TEXCOORD_0", "VEC2", 2, 25.0)]
    {
        let Some(index) = attributes.get(semantic).and_then(Value::as_u64) else {
            continue;
        };
        let values = read_vertex_stream(document, binary, index as usize, shape, semantic)?;
        if values.len() != vertex_count * components {
            return Err(CoreError::InvalidInput(format!(
                "{semantic} count does not match POSITION count."
            )));
        }
        streams.push((semantic, components, values, weight));
    }
    if guide_colors
        && let Some((components, values)) =
            decode_vertex_colors(document, binary, attributes, vertex_count)
    {
        streams.push(("COLOR_0", components, values, 0.2));
    }
    let unguided = attributes
        .keys()
        .filter(|name| *name != "POSITION" && !streams.iter().any(|(used, ..)| name == used))
        .cloned()
        .collect();
    let weights: Vec<f32> = streams
        .iter()
        .flat_map(|(_, components, _, weight)| std::iter::repeat_n(*weight, *components))
        .collect();
    let mut values = Vec::with_capacity(vertex_count * weights.len());
    if !streams.is_empty() {
        for vertex in 0..vertex_count {
            for (_, components, stream, _) in &streams {
                values.extend_from_slice(&stream[vertex * components..][..*components]);
            }
        }
    }
    Ok(Guides {
        values,
        weights,
        unguided,
    })
}

/// Vertex colors on a 0 to 1 scale, or `None` if the accessor is not a usable
/// color stream. Colors only guide the reduction, so they never stop it.
fn decode_vertex_colors(
    document: &Value,
    binary: &[u8],
    attributes: &Map<String, Value>,
    vertex_count: usize,
) -> Option<(usize, Vec<f32>)> {
    let index = attributes.get("COLOR_0")?.as_u64()? as usize;
    let accessor = array(document, "accessors").get(index)?;
    let shape = accessor.get("type")?.as_str()?;
    let components = component_count(shape).filter(|components| *components >= 3)?;
    let normalized = accessor.get("normalized").and_then(Value::as_bool) == Some(true);
    let is_color = match accessor.get("componentType")?.as_u64()? {
        5126 => !normalized,
        5121 | 5123 => normalized,
        _ => false,
    };
    is_color
        .then(|| read_vertex_stream(document, binary, index, shape, "COLOR_0").ok())?
        .filter(|values| values.len() == vertex_count * components)
        .map(|values| (components, values))
}

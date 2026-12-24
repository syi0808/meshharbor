//! Extract bare geometry for remeshing and encode the results.

use super::{
    GlbFile,
    access::*,
    array,
    indices::{append_index_accessor, read_primitive_indices},
};
use crate::CoreError;
use meshharbor_atlas_baker::glb::{append_positions, is_untransformed_mesh_chain, write_glb};
use serde_json::{Value, json};

const MAX_RETOPOLOGY_INPUT_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn extract_voxel_remesh_geometry(
    bytes: &[u8],
) -> Result<(Vec<[f32; 3]>, Vec<u32>), CoreError> {
    use crate::retopology::{MAX_TRIANGLES, MAX_VERTICES};

    read_single_mesh(bytes, "Voxel Remesh", MAX_VERTICES, MAX_TRIANGLES)
}

/// The positions and indices of a GLB with nothing but one static, indexed and
/// untransformed mesh. `operation` is named in the errors for any other GLB.
pub(crate) fn read_single_mesh(
    bytes: &[u8],
    operation: &str,
    max_vertices: usize,
    max_triangles: usize,
) -> Result<(Vec<[f32; 3]>, Vec<u32>), CoreError> {
    let glb = GlbFile::parse(bytes)?;
    let binary = glb.binary.as_deref().ok_or_else(|| {
        CoreError::OperationUnavailable(format!("{operation} requires an embedded GLB buffer."))
    })?;
    let document = &glb.document;
    validate_static_glb(document)?;
    validate_single_embedded_buffer(document, binary.len())?;
    if !glb.other_chunks.is_empty() || !array(document, "extensionsRequired").is_empty() {
        return Err(CoreError::OperationUnavailable(format!(
            "{operation} does not support required extensions or unknown GLB chunks."
        )));
    }
    let geometry_error = || {
        CoreError::OperationUnavailable(format!(
            "{operation} requires one static indexed triangle primitive."
        ))
    };
    let [mesh] = array(document, "meshes") else {
        return Err(geometry_error());
    };
    let [primitive] = array(mesh, "primitives") else {
        return Err(geometry_error());
    };
    if primitive
        .get("mode")
        .is_some_and(|mode| mode.as_u64() != Some(4))
        || mesh.get("weights").is_some()
    {
        return Err(geometry_error());
    }
    if !is_untransformed_mesh_chain(document) {
        return Err(CoreError::OperationUnavailable(format!(
            "{operation} requires a single scene with one untransformed mesh node or parent chain."
        )));
    }

    let accessors = array(document, "accessors");
    for (reference, limit) in [
        (&primitive["attributes"]["POSITION"], max_vertices),
        (&primitive["indices"], max_triangles * 3),
    ] {
        let count = reference
            .as_u64()
            .and_then(|index| accessors.get(index as usize))
            .and_then(|accessor| accessor["count"].as_u64())
            .ok_or_else(geometry_error)?;
        if count == 0 || count > limit as u64 {
            return Err(CoreError::OperationUnavailable(format!(
                "{operation} accepts up to {max_vertices} vertices and {max_triangles} triangles."
            )));
        }
    }
    let positions = read_primitive_positions(document, binary, primitive)?;
    let indices = read_primitive_indices(document, binary, primitive)?;
    if indices
        .iter()
        .any(|index| *index as usize >= positions.len())
    {
        return Err(CoreError::InvalidInput(format!(
            "{operation} index references a missing position."
        )));
    }
    Ok((positions, indices))
}

pub(crate) fn encode_position_only_glb(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<u8>, CoreError> {
    encode_triangle_geometry_glb(positions, indices, "MeshHarbor Voxel Remesh")
}

pub(crate) fn encode_triangle_geometry_glb(
    positions: &[[f32; 3]],
    indices: &[u32],
    generator: &str,
) -> Result<Vec<u8>, CoreError> {
    if positions
        .as_flattened()
        .iter()
        .any(|axis| !axis.is_finite())
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology produced non-finite vertex data.".into(),
        ));
    }
    let mut document = json!({
        "asset": { "version": "2.0", "generator": generator },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [],
        "buffers": [],
        "bufferViews": [],
        "accessors": [],
    });
    let mut binary = Vec::new();
    let position_accessor = append_positions(&mut document, &mut binary, positions)?;
    let index_accessor = append_index_accessor(&mut document, &mut binary, indices)?;
    document["meshes"] = json!([{ "primitives": [{
        "attributes": { "POSITION": position_accessor },
        "indices": index_accessor,
        "mode": 4,
    }] }]);
    document["buffers"] = json!([{ "byteLength": binary.len() }]);
    Ok(write_glb(&document, Some(&binary), &[])?)
}

pub(crate) fn extract_retopology_geometry(
    bytes: &[u8],
) -> Result<(Vec<[f32; 3]>, Vec<u32>), CoreError> {
    if bytes.len() > MAX_RETOPOLOGY_INPUT_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts GLB files up to 64 MiB.".into(),
        ));
    }

    let glb = GlbFile::parse(bytes)?;
    let binary = glb.binary.as_ref().ok_or_else(|| {
        CoreError::OperationUnavailable("Retopology requires an embedded GLB buffer.".into())
    })?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;
    validate_retopology_glb_document(&glb.document)?;

    let primitive = &glb.document["meshes"][0]["primitives"][0];
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    let position_accessor_index = attributes
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION accessor is missing.".into()))?
        as usize;
    let accessors = array(&glb.document, "accessors");
    let position_accessor = accessors
        .get(position_accessor_index)
        .ok_or_else(|| CoreError::InvalidInput("POSITION references a missing accessor.".into()))?;
    if position_accessor
        .get("componentType")
        .and_then(Value::as_u64)
        != Some(5126)
        || position_accessor.get("normalized").and_then(Value::as_bool) == Some(true)
        || position_accessor.get("type").and_then(Value::as_str) != Some("VEC3")
        || position_accessor.get("sparse").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires a non-sparse float32 VEC3 POSITION accessor.".into(),
        ));
    }
    let position_count = position_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION count is missing.".into()))?
        as usize;
    if position_count == 0 || position_count > 100_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 100,000 POSITION vertices.".into(),
        ));
    }

    let index_accessor_index = primitive
        .get("indices")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable("Retopology requires indexed triangles.".into())
        })? as usize;
    let index_accessor = accessors.get(index_accessor_index).ok_or_else(|| {
        CoreError::InvalidInput("Primitive references a missing index accessor.".into())
    })?;
    let index_count = index_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index count is missing.".into()))?
        as usize;
    if index_count == 0 || !index_count.is_multiple_of(3) || index_count > 600_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 200,000 indexed triangles.".into(),
        ));
    }
    if index_accessor.get("normalized").and_then(Value::as_bool) == Some(true) {
        return Err(CoreError::OperationUnavailable(
            "Normalized index accessors are not supported.".into(),
        ));
    }

    let positions = read_primitive_positions(&glb.document, binary, primitive)?;
    let indices = read_primitive_indices(&glb.document, binary, primitive)?;
    Ok((positions, indices))
}

pub(super) fn validate_retopology_glb_document(document: &Value) -> Result<(), CoreError> {
    if !array(document, "animations").is_empty() || !array(document, "skins").is_empty() {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support animated or skinned GLB assets.".into(),
        ));
    }
    if !array(document, "extensionsUsed").is_empty()
        || !array(document, "extensionsRequired").is_empty()
        || has_nonempty_extensions(document)
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support GLB extensions.".into(),
        ));
    }
    if !array(document, "textures").is_empty()
        || !array(document, "images").is_empty()
        || !array(document, "samplers").is_empty()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology is geometry-only and does not support textures or images.".into(),
        ));
    }

    let meshes = array(document, "meshes");
    if meshes.len() != 1 || array(&meshes[0], "primitives").len() != 1 {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires exactly one mesh with one primitive.".into(),
        ));
    }
    if meshes[0].get("weights").is_some() {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support mesh morph weights.".into(),
        ));
    }
    let nodes = array(document, "nodes");
    let scenes = array(document, "scenes");
    if nodes.len() != 1
        || nodes[0].get("mesh").and_then(Value::as_u64) != Some(0)
        || nodes[0].get("skin").is_some()
        || nodes[0].get("camera").is_some()
        || !array(&nodes[0], "children").is_empty()
        || ["matrix", "translation", "rotation", "scale"]
            .iter()
            .any(|transform| nodes[0].get(*transform).is_some())
        || scenes.len() != 1
        || array(&scenes[0], "nodes").len() != 1
        || array(&scenes[0], "nodes")[0].as_u64() != Some(0)
        || document.get("scene").and_then(Value::as_u64).unwrap_or(0) != 0
        || !array(document, "cameras").is_empty()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires one scene containing a single node that references mesh 0 with no node transform; bake transforms into vertex positions first.".into(),
        ));
    }

    let primitive = &meshes[0]["primitives"][0];
    if primitive.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4
        || primitive.get("targets").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology supports static TRIANGLES primitives without morph targets.".into(),
        ));
    }
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    if attributes.len() != 1 || !attributes.contains_key("POSITION") {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts POSITION only; normals, UVs, colors, skinning, and custom attributes are not transferable.".into(),
        ));
    }

    let materials = array(document, "materials");
    if materials.len() > 1
        || primitive
            .get("material")
            .and_then(Value::as_u64)
            .is_some_and(|index| index as usize >= materials.len())
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts at most one supported untextured material.".into(),
        ));
    }
    if materials.iter().any(|material| {
        material.get("alphaMode").and_then(Value::as_str) == Some("BLEND")
            || contains_texture_reference(material)
    }) {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support textured or blended materials.".into(),
        ));
    }

    Ok(())
}

fn has_nonempty_extensions(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, value)| {
            (key == "extensions"
                && value
                    .as_object()
                    .is_some_and(|extensions| !extensions.is_empty()))
                || has_nonempty_extensions(value)
        }),
        Value::Array(values) => values.iter().any(has_nonempty_extensions),
        _ => false,
    }
}

fn contains_texture_reference(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, value)| {
            (key.ends_with("Texture") && !value.is_null()) || contains_texture_reference(value)
        }),
        Value::Array(values) => values.iter().any(contains_texture_reference),
        _ => false,
    }
}

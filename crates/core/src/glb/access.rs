//! Validated access to the container and its vertex streams.

use super::{COMPRESSED_GUIDANCE, compressed_geometry, has_skins};
use crate::CoreError;
use meshharbor_atlas_baker::glb::{
    Accessor, AccessorError, GlbError, MissingArray, array, view_range,
};
use serde_json::Value;
use std::ops::Range;

impl From<GlbError> for CoreError {
    fn from(error: GlbError) -> Self {
        match error {
            GlbError::Malformed(message) => Self::InvalidInput(format!("{message}.")),
            GlbError::Version => Self::InvalidInput(
                "Only complete glTF binary version 2 files are supported.".into(),
            ),
            GlbError::Json(error) => error.into(),
            GlbError::TooLarge => {
                Self::InvalidInput("Output GLB exceeds the 4 GiB format limit.".into())
            }
        }
    }
}

impl From<MissingArray> for CoreError {
    fn from(MissingArray(list): MissingArray) -> Self {
        Self::InvalidInput(format!("GLB {list} are missing."))
    }
}

pub(super) fn has_external_resources(document: &Value) -> bool {
    array(document, "buffers")
        .iter()
        .chain(array(document, "images"))
        .filter_map(|resource| resource.get("uri"))
        .any(|uri| !uri.as_str().is_some_and(|s| s.starts_with("data:")))
}

pub(super) fn read_primitive_positions(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
) -> Result<Vec<[f32; 3]>, CoreError> {
    let position_index = primitive
        .get("attributes")
        .and_then(|attributes| attributes.get("POSITION"))
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Triangle primitive is missing POSITION.".into()))?
        as usize;
    let accessor = array(document, "accessors")
        .get(position_index)
        .ok_or_else(|| CoreError::InvalidInput("POSITION accessor does not exist.".into()))?;
    if accessor.get("componentType").and_then(Value::as_u64) != Some(5126)
        || accessor
            .get("normalized")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return Err(CoreError::OperationUnavailable(
            "POSITION must use unnormalized FLOAT components.".into(),
        ));
    }
    let values = read_vertex_stream(document, binary, position_index, "VEC3", "POSITION")?;
    Ok(values.as_chunks().0.to_vec())
}

pub(super) fn validate_static_glb(document: &Value) -> Result<(), CoreError> {
    if compressed_geometry(document) {
        return Err(CoreError::OperationUnavailable(format!(
            "Compressed GLB geometry cannot be edited. {COMPRESSED_GUIDANCE}"
        )));
    }
    if !array(document, "animations").is_empty() {
        return Err(CoreError::OperationUnavailable(
            "Animated GLB assets are not supported by this mesh operation.".into(),
        ));
    }
    if has_skins(document) {
        return Err(CoreError::OperationUnavailable(
            "Skinned GLB assets are not supported by this mesh operation.".into(),
        ));
    }
    for (mesh_index, mesh) in array(document, "meshes").iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            if !array(primitive, "targets").is_empty() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} has morph targets, which are not supported."
                )));
            }
            if primitive.get("extensions").is_some() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses an extension that may encode vertex or index data; extension-bearing primitives are not supported."
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_single_embedded_buffer(
    document: &Value,
    binary_len: usize,
) -> Result<(), CoreError> {
    let buffers = array(document, "buffers");
    if buffers.len() != 1 || buffers[0].get("uri").is_some() {
        return Err(CoreError::OperationUnavailable(
            "Mesh processing supports one embedded GLB buffer and does not resolve external URIs."
                .into(),
        ));
    }
    let declared = buffers[0]
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::InvalidInput("Embedded buffer byteLength is missing or invalid.".into())
        })? as usize;
    if declared > binary_len {
        return Err(CoreError::InvalidInput(
            "Embedded buffer is shorter than its declared byteLength.".into(),
        ));
    }
    Ok(())
}

/// Read an accessor of the given type. `name` identifies it in errors.
pub(super) fn read_accessor<'a>(
    document: &Value,
    binary: &'a [u8],
    accessor: &Value,
    shape: &str,
    name: &str,
) -> Result<Accessor<'a>, CoreError> {
    let unsupported = |message| Err(CoreError::OperationUnavailable(message));
    let invalid = |message| Err(CoreError::InvalidInput(message));
    if accessor.get("type").and_then(Value::as_str) != Some(shape) {
        return unsupported(format!("{name} accessor must be a non-sparse {shape}."));
    }
    let error = match Accessor::read(document, binary, accessor) {
        Ok(accessor) => return Ok(accessor),
        Err(error) => error,
    };
    match error {
        AccessorError::Sparse | AccessorError::Type => {
            unsupported(format!("{name} accessor must be a non-sparse {shape}."))
        }
        AccessorError::UnsupportedComponent(component) => {
            unsupported(format!("Unsupported accessor component type {component}."))
        }
        AccessorError::NoBufferView => unsupported(format!("{name} accessor has no bufferView.")),
        AccessorError::ForeignBuffer => {
            unsupported(format!("{name} accessor references a non-GLB buffer."))
        }
        AccessorError::ComponentType => {
            invalid(format!("{name} accessor componentType is missing."))
        }
        AccessorError::MissingBufferView => {
            invalid(format!("{name} accessor references a missing bufferView."))
        }
        AccessorError::Count => invalid(format!("{name} accessor count is missing.")),
        AccessorError::Offset => invalid(format!("{name} byteOffset is invalid.")),
        AccessorError::Stride => invalid(format!("{name} byteStride is invalid.")),
        AccessorError::ByteLength => invalid(format!("{name} bufferView byteLength is missing.")),
        AccessorError::ViewRange => {
            invalid(format!("{name} bufferView exceeds the GLB binary chunk."))
        }
        AccessorError::Range => invalid(format!("{name} accessor exceeds the GLB binary chunk.")),
    }
}

/// Decode a vertex stream of the given vector type into consecutive components.
pub(super) fn read_vertex_stream(
    document: &Value,
    binary: &[u8],
    accessor_index: usize,
    shape: &str,
    semantic: &str,
) -> Result<Vec<f32>, CoreError> {
    let accessor = array(document, "accessors")
        .get(accessor_index)
        .ok_or_else(|| CoreError::InvalidInput(format!("{semantic} accessor does not exist.")))?;
    let values = read_accessor(document, binary, accessor, shape, semantic)?
        .floats()
        .ok_or_else(|| {
            CoreError::OperationUnavailable(format!(
                "{semantic} cannot use unsigned-int components."
            ))
        })?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CoreError::InvalidInput(
            "Vertex attributes contain a non-finite value.".into(),
        ));
    }
    Ok(values)
}

/// The bytes of a view that is copied as a whole.
pub(super) fn buffer_view_range(
    document: &Value,
    view_index: usize,
    binary_len: usize,
) -> Result<Range<usize>, CoreError> {
    view_range(document, view_index, binary_len).map_err(|error| match error {
        AccessorError::MissingBufferView => {
            CoreError::InvalidInput("bufferView does not exist.".into())
        }
        AccessorError::ForeignBuffer => CoreError::OperationUnavailable(
            "Compression supports bufferViews that reference the embedded GLB buffer only.".into(),
        ),
        AccessorError::ViewRange => {
            CoreError::InvalidInput("bufferView exceeds the embedded GLB buffer.".into())
        }
        AccessorError::Offset => {
            CoreError::InvalidInput("bufferView byteOffset is invalid.".into())
        }
        _ => CoreError::InvalidInput("bufferView byteLength is missing.".into()),
    })
}

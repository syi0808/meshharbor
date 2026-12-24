//! Compress geometry with KHR_meshopt_compression.

use super::{GlbFile, access::*, array};
use crate::CoreError;
use meshharbor_atlas_baker::glb::{component_count, component_size};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CompressionReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub compressed_buffer_views: u64,
    pub uncompressed_buffer_views: u64,
    pub bytes_saved: u64,
    pub extension: String,
    pub extension_required: bool,
    pub warnings: Vec<String>,
}

/// Compresses supported geometry bufferViews with the Khronos
/// KHR_meshopt_compression extension. The output requires consumers to support
/// that extension; uncompressed fallback geometry is intentionally not copied.
pub fn compress_mesh_glb(bytes: &[u8]) -> Result<(Vec<u8>, CompressionReport), CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let original_binary = glb
        .binary
        .as_ref()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, original_binary.len())?;
    let declared_original_length = array(&glb.document, "buffers")[0]
        .get("byteLength")
        .and_then(Value::as_u64)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or_else(|| {
            CoreError::InvalidInput("Embedded buffer byteLength is missing or invalid.".into())
        })?;
    if array(&glb.document, "bufferViews")
        .iter()
        .any(|view| view.get("extensions").is_some())
        || array(&glb.document, "buffers")
            .iter()
            .any(|buffer| buffer.get("extensions").is_some())
    {
        return Err(CoreError::OperationUnavailable(
            "Compression does not rewrite bufferView or buffer extensions.".into(),
        ));
    }

    let buffer_views = array(&glb.document, "bufferViews").to_vec();
    let accessors = array(&glb.document, "accessors").to_vec();
    let mut accessor_roles: HashMap<usize, u8> = HashMap::new();
    for (mesh_index, mesh) in array(&glb.document, "meshes").iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; compression currently supports indexed triangles only."
                )));
            }
            let index_accessor = primitive
                .get("indices")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    CoreError::OperationUnavailable(
                        "Compression requires indexed triangle primitives.".into(),
                    )
                })? as usize;
            mark_accessor_role(&mut accessor_roles, index_accessor, 2)?;
            let attributes = primitive
                .get("attributes")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    CoreError::InvalidInput("Triangle primitive has no attributes.".into())
                })?;
            for accessor in attributes.values() {
                let accessor_index = accessor.as_u64().ok_or_else(|| {
                    CoreError::InvalidInput("Primitive attribute accessor is invalid.".into())
                })? as usize;
                mark_accessor_role(&mut accessor_roles, accessor_index, 1)?;
            }
        }
    }

    let mut accessors_by_view = vec![Vec::<usize>::new(); buffer_views.len()];
    for (accessor_index, accessor) in accessors.iter().enumerate() {
        if let Some(view_index) = accessor.get("bufferView").and_then(Value::as_u64) {
            let view_index = view_index as usize;
            let by_view = accessors_by_view.get_mut(view_index).ok_or_else(|| {
                CoreError::InvalidInput("Accessor references a missing bufferView.".into())
            })?;
            by_view.push(accessor_index);
        }
    }
    let image_views: HashSet<usize> = array(&glb.document, "images")
        .iter()
        .filter_map(|image| image.get("bufferView").and_then(Value::as_u64))
        .map(|view| view as usize)
        .collect();
    let mut sparse_views = HashSet::new();
    for accessor in &accessors {
        if let Some(sparse) = accessor.get("sparse") {
            for sparse_view in ["indices", "values"]
                .iter()
                .copied()
                .filter_map(|key| sparse.get(key))
                .filter_map(|entry| entry.get("bufferView").and_then(Value::as_u64))
            {
                sparse_views.insert(sparse_view as usize);
            }
        }
    }

    let mut candidates = BTreeMap::<usize, MeshoptCandidate>::new();
    let mut warnings = Vec::new();
    for (view_index, view) in buffer_views.iter().enumerate() {
        if image_views.contains(&view_index)
            || sparse_views.contains(&view_index)
            || accessors_by_view[view_index].is_empty()
        {
            continue;
        }
        if accessors_by_view[view_index]
            .iter()
            .any(|accessor_index| !accessor_roles.contains_key(accessor_index))
        {
            continue;
        }
        let roles: HashSet<u8> = accessors_by_view[view_index]
            .iter()
            .filter_map(|accessor_index| accessor_roles.get(accessor_index).copied())
            .collect();
        if roles.len() != 1 {
            continue;
        }
        let range = buffer_view_range(&glb.document, view_index, declared_original_length)?;
        let (start, byte_length) = (range.start, range.len());
        let role = *roles.iter().next().expect("one accessor role");
        let candidate = if role == 1 {
            encode_attribute_buffer_view(
                view_index,
                view,
                &accessors_by_view[view_index],
                &accessors,
                start,
                byte_length,
                original_binary,
            )?
        } else {
            encode_triangle_buffer_view(
                view_index,
                view,
                &accessors_by_view[view_index],
                &accessors,
                start,
                byte_length,
                original_binary,
            )?
        };
        if let Some(candidate) = candidate {
            if candidate.encoded.len() < candidate.byte_length {
                candidates.insert(view_index, candidate);
            } else {
                warnings.push(format!(
                    "Kept bufferView {view_index} uncompressed because meshoptimizer did not reduce its size."
                ));
            }
        }
    }
    if candidates.is_empty() {
        return Err(CoreError::OperationUnavailable(
            "No supported mesh bufferView could be compressed with a net payload reduction.".into(),
        ));
    }

    let mut compressed_binary = Vec::new();
    for view_index in 0..buffer_views.len() {
        if candidates.contains_key(&view_index) {
            continue;
        }
        let range = buffer_view_range(&glb.document, view_index, declared_original_length)?;
        while !compressed_binary.len().is_multiple_of(4) {
            compressed_binary.push(0);
        }
        let new_offset = compressed_binary.len();
        compressed_binary.extend_from_slice(&original_binary[range]);
        glb.document["bufferViews"][view_index]["buffer"] = json!(0);
        glb.document["bufferViews"][view_index]["byteOffset"] = json!(new_offset);
    }

    let mut compressed_view_count = 0u64;
    for (view_index, candidate) in candidates {
        while !compressed_binary.len().is_multiple_of(4) {
            compressed_binary.push(0);
        }
        let encoded_offset = compressed_binary.len();
        compressed_binary.extend_from_slice(&candidate.encoded);
        compressed_view_count += 1;
        let view = &mut glb.document["bufferViews"][view_index];
        view["buffer"] = json!(1);
        view["byteOffset"] = json!(candidate.original_offset);
        view["extensions"]["KHR_meshopt_compression"] = json!({
            "buffer": 0,
            "byteOffset": encoded_offset,
            "byteLength": candidate.encoded.len(),
            "byteStride": candidate.byte_stride,
            "count": candidate.count,
            "mode": candidate.mode,
        });
    }

    ensure_extension(
        &mut glb.document,
        "extensionsUsed",
        "KHR_meshopt_compression",
    );
    ensure_extension(
        &mut glb.document,
        "extensionsRequired",
        "KHR_meshopt_compression",
    );
    let buffers = glb
        .document
        .get_mut("buffers")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB buffer metadata is missing.".into()))?;
    let original_buffer = buffers
        .first()
        .cloned()
        .ok_or_else(|| CoreError::InvalidInput("GLB buffer metadata is missing.".into()))?;
    let mut output_buffer = original_buffer.clone();
    output_buffer["byteLength"] = json!(compressed_binary.len());
    let mut fallback_buffer = original_buffer;
    fallback_buffer["byteLength"] = json!(declared_original_length);
    fallback_buffer["extensions"]["KHR_meshopt_compression"] = json!({ "fallback": true });
    *buffers = vec![output_buffer, fallback_buffer];
    glb.binary = Some(compressed_binary);
    let encoded = glb.write()?;
    let output_bytes = encoded.len();
    if output_bytes >= bytes.len() {
        return Err(CoreError::OperationUnavailable(
            "KHR_meshopt_compression payloads were generated, but extension metadata outweighed the savings; source asset was left unchanged.".into(),
        ));
    }
    Ok((
        encoded,
        CompressionReport {
            input_bytes: bytes.len() as u64,
            output_bytes: output_bytes as u64,
            compressed_buffer_views: compressed_view_count,
            uncompressed_buffer_views: buffer_views.len() as u64 - compressed_view_count,
            bytes_saved: bytes.len() as u64 - output_bytes as u64,
            extension: "KHR_meshopt_compression".into(),
            extension_required: true,
            warnings: {
                warnings.push(
                    "This GLB requires KHR_meshopt_compression support; uncompressed geometry fallback data is not embedded.".into(),
                );
                warnings
            },
        },
    ))
}

#[derive(Debug, Clone)]
struct MeshoptCandidate {
    original_offset: usize,
    byte_length: usize,
    byte_stride: usize,
    count: usize,
    mode: &'static str,
    encoded: Vec<u8>,
}

fn mark_accessor_role(
    roles: &mut HashMap<usize, u8>,
    accessor_index: usize,
    role: u8,
) -> Result<(), CoreError> {
    if let Some(previous) = roles.insert(accessor_index, role)
        && previous != role
    {
        return Err(CoreError::OperationUnavailable(
            "An accessor is used as both vertex attributes and indices.".into(),
        ));
    }
    Ok(())
}

fn encode_attribute_buffer_view(
    _view_index: usize,
    view: &Value,
    accessor_indices: &[usize],
    accessors: &[Value],
    start: usize,
    byte_length: usize,
    binary: &[u8],
) -> Result<Option<MeshoptCandidate>, CoreError> {
    let Some(first_accessor) = accessor_indices
        .first()
        .and_then(|index| accessors.get(*index))
    else {
        return Ok(None);
    };
    let count = first_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Attribute accessor count is missing.".into()))?
        as usize;
    if count == 0
        || accessor_indices.iter().any(|index| {
            accessors
                .get(*index)
                .and_then(|accessor| accessor.get("count"))
                .and_then(Value::as_u64)
                != Some(count as u64)
        })
    {
        return Ok(None);
    }
    let explicit_stride = view.get("byteStride").and_then(Value::as_u64);
    if accessor_indices.len() > 1 && explicit_stride.is_none() {
        return Ok(None);
    }
    let stride = explicit_stride
        .map(|stride| stride as usize)
        .unwrap_or_else(|| byte_length / count);
    if !(4..=256).contains(&stride)
        || !stride.is_multiple_of(4)
        || stride.checked_mul(count) != Some(byte_length)
    {
        return Ok(None);
    }
    for accessor_index in accessor_indices {
        let accessor = &accessors[*accessor_index];
        let Some(component_type) = accessor.get("componentType").and_then(Value::as_u64) else {
            return Ok(None);
        };
        let component_size = component_size(component_type).ok_or_else(|| {
            CoreError::OperationUnavailable(format!(
                "Unsupported accessor component type {component_type}."
            ))
        })?;
        let Some(dimensions) = accessor
            .get("type")
            .and_then(Value::as_str)
            .and_then(component_count)
        else {
            return Ok(None);
        };
        let element_length = component_size * dimensions;
        let accessor_offset = accessor
            .get("byteOffset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if accessor_offset
            .checked_add(element_length)
            .is_none_or(|end| end > stride)
        {
            return Ok(None);
        }
        if explicit_stride.is_none() && (element_length != stride || accessor_offset != 0) {
            return Ok(None);
        }
    }
    let Some(encoded) =
        encode_vertex_buffer_with_stride(&binary[start..start + byte_length], count, stride)?
    else {
        return Ok(None);
    };
    Ok(Some(MeshoptCandidate {
        original_offset: start,
        byte_length,
        byte_stride: stride,
        count,
        mode: "ATTRIBUTES",
        encoded,
    }))
}

fn encode_triangle_buffer_view(
    view_index: usize,
    _view: &Value,
    accessor_indices: &[usize],
    accessors: &[Value],
    start: usize,
    byte_length: usize,
    binary: &[u8],
) -> Result<Option<MeshoptCandidate>, CoreError> {
    if accessor_indices.len() != 1 {
        return Ok(None);
    }
    let accessor = &accessors[accessor_indices[0]];
    let component_type = accessor
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index componentType is missing.".into()))?;
    let byte_stride = match component_type {
        5123 => 2usize,
        5125 => 4,
        _ => return Ok(None),
    };
    let count = accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index accessor count is missing.".into()))?
        as usize;
    if count == 0
        || !count.is_multiple_of(3)
        || accessor.get("type").and_then(Value::as_str) != Some("SCALAR")
        || accessor.get("sparse").is_some()
        || accessor
            .get("byteOffset")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
        || count.checked_mul(byte_stride) != Some(byte_length)
    {
        return Ok(None);
    }
    let mut indices = Vec::with_capacity(count);
    for chunk in binary[start..start + byte_length].chunks_exact(byte_stride) {
        let index = if byte_stride == 2 {
            u16::from_le_bytes([chunk[0], chunk[1]]) as u32
        } else {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        indices.push(index);
    }
    let vertex_count = indices
        .iter()
        .max()
        .copied()
        .unwrap_or(0)
        .checked_add(1)
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| {
            CoreError::InvalidInput("Index vertex count is not representable.".into())
        })?;
    let encoded = meshopt::encode_index_buffer(&indices, vertex_count).map_err(|error| {
        CoreError::OperationUnavailable(format!(
            "meshoptimizer could not encode bufferView {view_index}: {error}"
        ))
    })?;
    Ok(Some(MeshoptCandidate {
        original_offset: start,
        byte_length,
        byte_stride,
        count,
        mode: "TRIANGLES",
        encoded,
    }))
}

fn encode_vertex_buffer_with_stride(
    bytes: &[u8],
    count: usize,
    stride: usize,
) -> Result<Option<Vec<u8>>, CoreError> {
    macro_rules! encode_stride {
        ($size:literal) => {{
            let records: Vec<[u8; $size]> = bytes
                .chunks_exact($size)
                .map(|chunk| {
                    let mut record = [0u8; $size];
                    record.copy_from_slice(chunk);
                    record
                })
                .collect();
            meshopt::encode_vertex_buffer(&records)
                .map(Some)
                .map_err(|error| {
                    CoreError::OperationUnavailable(format!(
                        "meshoptimizer could not encode vertex buffer: {error}"
                    ))
                })
        }};
    }
    if bytes.len() != count.saturating_mul(stride) {
        return Ok(None);
    }
    match stride {
        4 => encode_stride!(4),
        8 => encode_stride!(8),
        12 => encode_stride!(12),
        16 => encode_stride!(16),
        20 => encode_stride!(20),
        24 => encode_stride!(24),
        28 => encode_stride!(28),
        32 => encode_stride!(32),
        36 => encode_stride!(36),
        40 => encode_stride!(40),
        44 => encode_stride!(44),
        48 => encode_stride!(48),
        52 => encode_stride!(52),
        56 => encode_stride!(56),
        60 => encode_stride!(60),
        64 => encode_stride!(64),
        68 => encode_stride!(68),
        72 => encode_stride!(72),
        76 => encode_stride!(76),
        80 => encode_stride!(80),
        84 => encode_stride!(84),
        88 => encode_stride!(88),
        92 => encode_stride!(92),
        96 => encode_stride!(96),
        100 => encode_stride!(100),
        104 => encode_stride!(104),
        108 => encode_stride!(108),
        112 => encode_stride!(112),
        116 => encode_stride!(116),
        120 => encode_stride!(120),
        124 => encode_stride!(124),
        128 => encode_stride!(128),
        132 => encode_stride!(132),
        136 => encode_stride!(136),
        140 => encode_stride!(140),
        144 => encode_stride!(144),
        148 => encode_stride!(148),
        152 => encode_stride!(152),
        156 => encode_stride!(156),
        160 => encode_stride!(160),
        164 => encode_stride!(164),
        168 => encode_stride!(168),
        172 => encode_stride!(172),
        176 => encode_stride!(176),
        180 => encode_stride!(180),
        184 => encode_stride!(184),
        188 => encode_stride!(188),
        192 => encode_stride!(192),
        196 => encode_stride!(196),
        200 => encode_stride!(200),
        204 => encode_stride!(204),
        208 => encode_stride!(208),
        212 => encode_stride!(212),
        216 => encode_stride!(216),
        220 => encode_stride!(220),
        224 => encode_stride!(224),
        228 => encode_stride!(228),
        232 => encode_stride!(232),
        236 => encode_stride!(236),
        240 => encode_stride!(240),
        244 => encode_stride!(244),
        248 => encode_stride!(248),
        252 => encode_stride!(252),
        256 => encode_stride!(256),
        _ => Ok(None),
    }
}

fn ensure_extension(document: &mut Value, list_name: &str, extension: &str) {
    if !document[list_name].is_array() {
        document[list_name] = json!([]);
    }
    let list = document[list_name]
        .as_array_mut()
        .expect("extension list is an array");
    if !list.iter().any(|item| item.as_str() == Some(extension)) {
        list.push(json!(extension));
    }
}

//! Read and rewrite triangle indices without disturbing shared buffer data.
use super::{GlbFile, access::read_accessor, array};
use crate::CoreError;
use meshharbor_atlas_baker::glb::{
    UNSIGNED_BYTE, UNSIGNED_INT, UNSIGNED_SHORT, append_indices, index_size,
};
use serde_json::{Value, json};
use std::collections::HashSet;

pub(super) fn read_primitive_indices(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
) -> Result<Vec<u32>, CoreError> {
    let accessor_index = primitive
        .get("indices")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable(
                "Mesh processing requires indexed triangle primitives.".into(),
            )
        })? as usize;
    let accessor = array(document, "accessors")
        .get(accessor_index)
        .ok_or_else(|| {
            CoreError::InvalidInput("Primitive references a missing index accessor.".into())
        })?;
    let indices = read_accessor(document, binary, accessor, "SCALAR", "Index")?
        .indices()
        .ok_or_else(|| {
            CoreError::OperationUnavailable(
                "Index components must be unsigned byte, unsigned short, or unsigned int.".into(),
            )
        })?;
    if indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err(CoreError::InvalidInput(
            "Triangle index count must be nonzero and divisible by three.".into(),
        ));
    }
    Ok(indices)
}

pub(super) struct IndexEncoding {
    pub(super) component_type: u32,
    element_size: usize,
    pub(super) byte_length: usize,
    pub(super) minimum: u32,
    pub(super) maximum: u32,
}

impl IndexEncoding {
    pub(super) fn new(indices: &[u32]) -> Result<Self, CoreError> {
        let minimum = indices.iter().min().copied().unwrap_or(0);
        let maximum = indices.iter().max().copied().unwrap_or(0);
        // glTF reserves the largest value of each index type for primitive restart.
        let (component_type, element_size) = if maximum < u8::MAX as u32 {
            (UNSIGNED_BYTE, 1)
        } else if maximum < u16::MAX as u32 {
            (UNSIGNED_SHORT, 2)
        } else if maximum < u32::MAX {
            (UNSIGNED_INT, 4)
        } else {
            return Err(CoreError::InvalidInput(
                "Index exceeds the glTF vertex range.".into(),
            ));
        };
        let byte_length = indices
            .len()
            .checked_mul(element_size)
            .ok_or_else(|| CoreError::InvalidInput("Index buffer length overflowed.".into()))?;
        Ok(Self {
            component_type,
            element_size,
            byte_length,
            minimum,
            maximum,
        })
    }

    pub(super) fn write(&self, destination: &mut [u8], indices: &[u32]) {
        for (bytes, index) in destination.chunks_exact_mut(self.element_size).zip(indices) {
            bytes.copy_from_slice(&index.to_le_bytes()[..self.element_size]);
        }
    }
}

pub(super) fn append_index_accessor(
    document: &mut Value,
    binary: &mut Vec<u8>,
    indices: &[u32],
) -> Result<usize, CoreError> {
    let encoding = IndexEncoding::new(indices)?;
    let index = append_indices(document, binary, indices, encoding.component_type)?;
    let accessor = &mut document["accessors"][index];
    accessor["min"] = json!([encoding.minimum]);
    accessor["max"] = json!([encoding.maximum]);
    Ok(index)
}

// Static edits reject animations, skins and morph targets. Do not infer
// ownership when an extension may reference accessors or raw buffer offsets.
pub(super) fn has_extensions(value: &Value) -> bool {
    match value {
        Value::Object(fields) => {
            fields.contains_key("extensions") || fields.values().any(has_extensions)
        }
        Value::Array(items) => items.iter().any(has_extensions),
        _ => false,
    }
}

fn exclusive_indices(document: &Value) -> HashSet<usize> {
    if !array(document, "extensionsUsed").is_empty() || has_extensions(document) {
        return HashSet::new();
    }
    let accessors = array(document, "accessors");
    let views = array(document, "bufferViews");
    let mut accessor_uses = vec![0usize; accessors.len()];
    let mut view_uses = vec![0usize; views.len()];
    let count = |uses: &mut [usize], id: &Value| {
        if let Some(n) = id.as_u64().and_then(|id| uses.get_mut(id as usize)) {
            *n += 1;
        }
    };
    for primitive in array(document, "meshes")
        .iter()
        .flat_map(|m| array(m, "primitives"))
    {
        count(&mut accessor_uses, &primitive["indices"]);
        if let Some(attributes) = primitive["attributes"].as_object() {
            for id in attributes.values() {
                count(&mut accessor_uses, id);
            }
        }
    }
    for accessor in accessors {
        count(&mut view_uses, &accessor["bufferView"]);
        for key in ["indices", "values"] {
            count(&mut view_uses, &accessor["sparse"][key]["bufferView"]);
        }
    }
    for image in array(document, "images") {
        count(&mut view_uses, &image["bufferView"]);
    }

    // Distinct views can alias the same bytes. Fall back to appending if the
    // layout isn't disjoint, regardless of the order of the view descriptors.
    let mut ranges = Vec::with_capacity(views.len());
    for view in views {
        let start = view["byteOffset"].as_u64().unwrap_or(0);
        let Some(end) = view["byteLength"]
            .as_u64()
            .and_then(|n| start.checked_add(n))
        else {
            return HashSet::new();
        };
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return HashSet::new();
    }
    accessors
        .iter()
        .enumerate()
        .filter_map(|(id, accessor)| {
            let view_id = accessor["bufferView"].as_u64()? as usize;
            let view = views.get(view_id)?;
            let size = index_size(accessor["componentType"].as_u64()?)? as u64;
            (accessor_uses[id] == 1
                && view_uses[view_id] == 1
                && accessor["byteOffset"].as_u64().unwrap_or(0) == 0
                && view.get("byteStride").is_none()
                && view["byteOffset"].as_u64().unwrap_or(0).is_multiple_of(4)
                && accessor["count"].as_u64()?.checked_mul(size)? == view["byteLength"].as_u64()?)
            .then_some(id)
        })
        .collect()
}

/// Only called after reading and validating every updated primitive.
pub(super) fn rewrite_indices(
    glb: &mut GlbFile,
    updates: Vec<(usize, usize, Vec<u32>)>,
) -> Result<(), CoreError> {
    let document = &mut glb.document;
    let binary = glb.binary.as_mut().expect("validated embedded buffer");
    let exclusive = if glb.other_chunks.is_empty() {
        exclusive_indices(document)
    } else {
        HashSet::new()
    };
    let mut holes = Vec::new();
    for (mesh, primitive, indices) in updates {
        let id = document["meshes"][mesh]["primitives"][primitive]["indices"]
            .as_u64()
            .expect("validated index accessor") as usize;
        if exclusive.contains(&id) {
            let encoding = IndexEncoding::new(&indices)?;
            let view_id = document["accessors"][id]["bufferView"].as_u64().unwrap() as usize;
            let view = &mut document["bufferViews"][view_id];
            let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
            let old_len = view["byteLength"].as_u64().unwrap() as usize;
            if encoding.byte_length <= old_len {
                let end = start + encoding.byte_length;
                encoding.write(&mut binary[start..end], &indices);
                view["byteLength"] = json!(encoding.byte_length);
                let accessor = &mut document["accessors"][id];
                accessor["componentType"] = json!(encoding.component_type);
                accessor["count"] = json!(indices.len());
                if accessor.get("min").is_some() {
                    accessor["min"] = json!([encoding.minimum]);
                }
                if accessor.get("max").is_some() {
                    accessor["max"] = json!([encoding.maximum]);
                }
                // Shifting by whole words preserves alignment even if the
                // next bytes belong to an image or interleaved attributes.
                let spare = old_len - encoding.byte_length;
                binary[end..end + spare % 4].fill(0);
                if spare >= 4 {
                    holes.push((end + spare % 4, start + old_len));
                }
                continue;
            }
        }
        let replacement = append_index_accessor(document, binary, &indices)?;
        document["meshes"][mesh]["primitives"][primitive]["indices"] = json!(replacement);
    }

    if !holes.is_empty() {
        holes.sort_unstable();
        let mut source = 0;
        let mut removed = 0;
        let mut shifts = vec![(0, 0)];
        for (start, end) in holes {
            binary.copy_within(source..start, source - removed);
            removed += end - start;
            shifts.push((end, removed));
            source = end;
        }
        binary.copy_within(source.., source - removed);
        binary.truncate(binary.len() - removed);
        for view in document["bufferViews"].as_array_mut().unwrap() {
            let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
            let shift = shifts[shifts.partition_point(|&(end, _)| end <= offset) - 1].1;
            if shift != 0 {
                view["byteOffset"] = json!(offset - shift);
            }
        }
    }
    document["buffers"][0]["byteLength"] = json!(binary.len());
    Ok(())
}

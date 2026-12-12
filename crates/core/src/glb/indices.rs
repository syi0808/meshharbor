//! Read and rewrite triangle indices without disturbing shared buffer data.
use super::*;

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
    if accessor.get("type").and_then(Value::as_str) != Some("SCALAR")
        || accessor.get("sparse").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Index accessor must be a non-sparse SCALAR.".into(),
        ));
    }
    let view_index = accessor
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable("Index accessor has no bufferView.".into())
        })? as usize;
    let view = array(document, "bufferViews")
        .get(view_index)
        .ok_or_else(|| {
            CoreError::InvalidInput("Index accessor references a missing bufferView.".into())
        })?;
    if view.get("buffer").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return Err(CoreError::OperationUnavailable(
            "Index accessor references a non-GLB buffer.".into(),
        ));
    }
    let component_type = accessor
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::InvalidInput("Index accessor componentType is missing.".into())
        })?;
    let element_size = match component_type {
        5121 => 1usize,
        5123 => 2,
        5125 => 4,
        _ => {
            return Err(CoreError::OperationUnavailable(
                "Index components must be unsigned byte, unsigned short, or unsigned int.".into(),
            ));
        }
    };
    let count = accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index accessor count is missing.".into()))?
        as usize;
    if count == 0 || !count.is_multiple_of(3) {
        return Err(CoreError::InvalidInput(
            "Triangle index count must be nonzero and divisible by three.".into(),
        ));
    }
    let view_offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let view_length = view
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index bufferView byteLength is missing.".into()))?
        as usize;
    let view_end = view_offset
        .checked_add(view_length)
        .filter(|end| *end <= binary.len())
        .ok_or_else(|| {
            CoreError::InvalidInput("Index bufferView exceeds the GLB binary chunk.".into())
        })?;
    let accessor_offset = accessor
        .get("byteOffset")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let stride = view
        .get("byteStride")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(element_size);
    if stride < element_size || !stride.is_multiple_of(element_size) {
        return Err(CoreError::InvalidInput(
            "Index byteStride is invalid.".into(),
        ));
    }
    let start = view_offset
        .checked_add(accessor_offset)
        .ok_or_else(|| CoreError::InvalidInput("Index offset overflowed.".into()))?;
    // Bound allocation by the validated view, not an untrusted count.
    let required = (count - 1)
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(element_size));
    if required.is_none_or(|length| length > view_end.saturating_sub(start)) {
        return Err(CoreError::InvalidInput(
            "Index accessor exceeds the GLB binary chunk.".into(),
        ));
    }
    let mut result = Vec::with_capacity(count);
    for slice in binary[start..view_end].chunks(stride).take(count) {
        let slice = &slice[..element_size];
        result.push(match component_type {
            5121 => slice[0] as u32,
            5123 => u16::from_le_bytes([slice[0], slice[1]]) as u32,
            5125 => u32::from_le_bytes(slice.try_into().expect("4-byte index")),
            _ => unreachable!(),
        });
    }
    Ok(result)
}

struct IndexEncoding {
    component_type: u32,
    element_size: usize,
    byte_length: usize,
    minimum: u32,
    maximum: u32,
}

impl IndexEncoding {
    fn new(indices: &[u32]) -> Result<Self, CoreError> {
        let minimum = indices.iter().min().copied().unwrap_or(0);
        let maximum = indices.iter().max().copied().unwrap_or(0);
        // glTF reserves the largest value of each index type for primitive restart.
        let (component_type, element_size) = if maximum < u8::MAX as u32 {
            (5121u32, 1usize)
        } else if maximum < u16::MAX as u32 {
            (5123u32, 2usize)
        } else if maximum < u32::MAX {
            (5125u32, 4usize)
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

    fn write(&self, destination: &mut [u8], indices: &[u32]) {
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
    while !binary.len().is_multiple_of(4) {
        binary.push(0);
    }
    let byte_offset = binary.len();
    let encoding = IndexEncoding::new(indices)?;
    let byte_length = encoding.byte_length;
    let end = byte_offset
        .checked_add(byte_length)
        .ok_or_else(|| CoreError::InvalidInput("Index buffer length overflowed.".into()))?;
    binary.resize(end, 0);
    encoding.write(&mut binary[byte_offset..], indices);
    let views = document
        .get_mut("bufferViews")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB bufferViews are missing.".into()))?;
    let view_index = views.len();
    views.push(json!({ "buffer": 0, "byteOffset": byte_offset, "byteLength": byte_length, "target": 34963 }));
    let accessors = document
        .get_mut("accessors")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB accessors are missing.".into()))?;
    let accessor_index = accessors.len();
    accessors.push(json!({ "bufferView": view_index, "byteOffset": 0, "componentType": encoding.component_type, "count": indices.len(), "type": "SCALAR", "min": [encoding.minimum], "max": [encoding.maximum] }));
    Ok(accessor_index)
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
            let size = match accessor["componentType"].as_u64()? {
                5121 => 1,
                5123 => 2,
                5125 => 4,
                _ => return None,
            };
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

impl GlbFile {
    /// Only called after reading and validating every updated primitive.
    pub(super) fn rewrite_indices(
        &mut self,
        updates: Vec<(usize, usize, Vec<u32>)>,
    ) -> Result<(), CoreError> {
        let document = &mut self.document;
        let binary = self.binary.as_mut().expect("validated embedded buffer");
        let exclusive = if self.other_chunks.is_empty() {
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
}

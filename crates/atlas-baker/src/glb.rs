//! Checked access to binary glTF, shared by atlas baking and the core mesh
//! operations.
//!
//! Counts, offsets and strides come from untrusted files. [`Elements`] verifies
//! them against the data before anything is allocated or read.

use serde_json::{Value, json};
use std::ops::Range;

pub const MAGIC: &[u8; 4] = b"glTF";
const JSON_CHUNK: u32 = 0x4e4f_534a;
const BIN_CHUNK: u32 = 0x004e_4942;

pub const BYTE: u32 = 5120;
pub const UNSIGNED_BYTE: u32 = 5121;
pub const SHORT: u32 = 5122;
pub const UNSIGNED_SHORT: u32 = 5123;
pub const UNSIGNED_INT: u32 = 5125;
pub const FLOAT: u32 = 5126;

pub const ARRAY_BUFFER: u32 = 34962;
pub const ELEMENT_ARRAY_BUFFER: u32 = 34963;

#[derive(Debug)]
pub enum GlbError {
    /// The container breaks a rule of the format.
    Malformed(&'static str),
    /// The file is truncated, extended, or not glTF binary version 2.
    Version,
    Json(serde_json::Error),
    /// The output does not fit the 32-bit lengths of the format.
    TooLarge,
}

#[derive(Debug, Clone)]
pub struct GlbFile {
    pub document: Value,
    pub binary: Option<Vec<u8>>,
    /// Chunks of unknown types, kept in order.
    pub other_chunks: Vec<(u32, Vec<u8>)>,
}

impl GlbFile {
    pub fn parse(bytes: &[u8]) -> Result<Self, GlbError> {
        use GlbError::Malformed;

        if bytes.len() < 20 || !bytes.starts_with(MAGIC) {
            return Err(Malformed("GLB header is missing or truncated"));
        }
        if read_u32(bytes, 4) != Some(2) || read_u32(bytes, 8) != u32::try_from(bytes.len()).ok() {
            return Err(GlbError::Version);
        }
        let mut cursor = 12;
        let mut document = None;
        let mut binary = None;
        let mut other_chunks = Vec::new();
        while cursor < bytes.len() {
            let (Some(length), Some(kind)) = (read_u32(bytes, cursor), read_u32(bytes, cursor + 4))
            else {
                return Err(Malformed("GLB chunk header is truncated"));
            };
            if !length.is_multiple_of(4) {
                return Err(Malformed("GLB chunk length must be 4-byte aligned"));
            }
            let start = cursor + 8;
            let chunk = start
                .checked_add(length as usize)
                .and_then(|end| bytes.get(start..end))
                .ok_or(Malformed("GLB chunk exceeds file bounds"))?;
            cursor = start + chunk.len();
            match kind {
                JSON_CHUNK if document.is_none() => {
                    document = Some(
                        serde_json::from_slice(chunk)
                            .map_err(|_| Malformed("GLB JSON chunk is invalid"))?,
                    );
                }
                JSON_CHUNK => return Err(Malformed("GLB contains more than one JSON chunk")),
                _ if document.is_none() => {
                    return Err(Malformed("GLB must begin with a JSON chunk"));
                }
                BIN_CHUNK if binary.is_none() => binary = Some(chunk.to_vec()),
                BIN_CHUNK => return Err(Malformed("GLB contains more than one BIN chunk")),
                unknown => other_chunks.push((unknown, chunk.to_vec())),
            }
        }
        Ok(Self {
            document: document.ok_or(Malformed("GLB JSON chunk is missing"))?,
            binary,
            other_chunks,
        })
    }

    pub fn write(&self) -> Result<Vec<u8>, GlbError> {
        write_glb(&self.document, self.binary.as_deref(), &self.other_chunks)
    }
}

pub fn write_glb(
    document: &Value,
    binary: Option<&[u8]>,
    other_chunks: &[(u32, Vec<u8>)],
) -> Result<Vec<u8>, GlbError> {
    let json = serde_json::to_vec(document).map_err(GlbError::Json)?;
    let chunks: Vec<(u32, &[u8], u8)> = std::iter::once((JSON_CHUNK, json.as_slice(), b' '))
        .chain(binary.map(|binary| (BIN_CHUNK, binary, 0)))
        .chain(
            other_chunks
                .iter()
                .map(|(kind, data)| (*kind, &data[..], 0)),
        )
        .collect();
    let total = chunks.iter().try_fold(12usize, |total, (_, data, _)| {
        total
            .checked_add(8)?
            .checked_add(data.len())?
            .checked_next_multiple_of(4)
    });
    // A chunk is shorter than the file, so this bounds every chunk length too.
    let total = total
        .and_then(|total| u32::try_from(total).ok())
        .ok_or(GlbError::TooLarge)?;
    let mut output = Vec::with_capacity(total as usize);
    output.extend_from_slice(MAGIC);
    output.extend_from_slice(&2u32.to_le_bytes());
    output.extend_from_slice(&total.to_le_bytes());
    for (kind, data, padding) in chunks {
        let length = data.len().next_multiple_of(4);
        output.extend_from_slice(&(length as u32).to_le_bytes());
        output.extend_from_slice(&kind.to_le_bytes());
        output.extend_from_slice(data);
        output.resize(output.len() + length - data.len(), padding);
    }
    Ok(output)
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let bytes = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// A glTF array property. An absent or malformed one has no entries.
pub fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

pub fn component_size(component_type: u64) -> Option<usize> {
    match component_type {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

/// The size of an index component, or `None` for types that indices cannot use.
pub fn index_size(component_type: u64) -> Option<usize> {
    match component_type {
        5121 => Some(1),
        5123 => Some(2),
        5125 => Some(4),
        _ => None,
    }
}

/// The number of components in a scalar or vector accessor type.
pub fn component_count(accessor_type: &str) -> Option<usize> {
    match accessor_type {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" => Some(4),
        _ => None,
    }
}

/// Equally spaced elements that are known to lie inside their buffer view.
#[derive(Debug, Clone, Copy)]
pub struct Elements<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    count: usize,
}

impl<'a> Elements<'a> {
    /// Returns `None` unless every element fits in `view`.
    pub fn new(
        view: &'a [u8],
        offset: usize,
        count: usize,
        stride: usize,
        width: usize,
    ) -> Option<Self> {
        if width == 0 || stride < width {
            return None;
        }
        let length = match count.checked_sub(1) {
            Some(last) => last.checked_mul(stride)?.checked_add(width)?,
            None => {
                return Some(Self {
                    data: &[],
                    stride,
                    width,
                    count,
                });
            }
        };
        let data = view.get(offset..offset.checked_add(length)?)?;
        Some(Self {
            data,
            stride,
            width,
            count,
        })
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a [u8]> + use<'a> {
        let width = self.width;
        self.data.chunks(self.stride).map(move |row| &row[..width])
    }

    pub fn get(&self, index: usize) -> Option<&'a [u8]> {
        let start = index.checked_mul(self.stride)?;
        self.data.get(start..start.checked_add(self.width)?)
    }
}

/// Why an accessor cannot be read. Callers add the name of the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessorError {
    Sparse,
    Type,
    ComponentType,
    UnsupportedComponent(u64),
    NoBufferView,
    MissingBufferView,
    ForeignBuffer,
    Count,
    Offset,
    Stride,
    ByteLength,
    ViewRange,
    Range,
}

/// A dense scalar or vector accessor in the embedded buffer.
#[derive(Debug, Clone, Copy)]
pub struct Accessor<'a> {
    pub component_type: u32,
    pub components: usize,
    pub normalized: bool,
    pub elements: Elements<'a>,
}

impl<'a> Accessor<'a> {
    pub fn read(
        document: &Value,
        binary: &'a [u8],
        accessor: &Value,
    ) -> Result<Self, AccessorError> {
        if accessor.get("sparse").is_some() {
            return Err(AccessorError::Sparse);
        }
        let components = accessor
            .get("type")
            .and_then(Value::as_str)
            .and_then(component_count)
            .ok_or(AccessorError::Type)?;
        let component_type = accessor
            .get("componentType")
            .and_then(Value::as_u64)
            .ok_or(AccessorError::ComponentType)?;
        let component_size = component_size(component_type)
            .ok_or(AccessorError::UnsupportedComponent(component_type))?;
        let view_index = accessor
            .get("bufferView")
            .and_then(Value::as_u64)
            .ok_or(AccessorError::NoBufferView)? as usize;
        let range = view_range(document, view_index, binary.len())?;
        let count = accessor
            .get("count")
            .and_then(Value::as_u64)
            .ok_or(AccessorError::Count)? as usize;
        let width = component_size * components;
        let stride = match array(document, "bufferViews")[view_index].get("byteStride") {
            None => width,
            Some(stride) => stride
                .as_u64()
                .map(|stride| stride as usize)
                .filter(|stride| *stride >= width && stride.is_multiple_of(component_size))
                .ok_or(AccessorError::Stride)?,
        };
        let elements = Elements::new(&binary[range], offset(accessor)?, count, stride, width)
            .ok_or(AccessorError::Range)?;
        Ok(Self {
            component_type: component_type as u32,
            components,
            normalized: accessor.get("normalized").and_then(Value::as_bool) == Some(true),
            elements,
        })
    }

    /// Unsigned scalar values, or `None` for any other kind of accessor.
    pub fn indices(&self) -> Option<Vec<u32>> {
        (self.components == 1 && index_size(self.component_type.into()).is_some())
            .then(|| self.elements.iter().map(unsigned).collect())
    }

    /// Every component in order, with normalized integers scaled to their unit
    /// range. Returns `None` for 32-bit integers, which floats cannot hold.
    pub fn floats(&self) -> Option<Vec<f32>> {
        let limit = match self.component_type {
            UNSIGNED_INT => return None,
            _ if !self.normalized => None,
            BYTE => Some(127.0),
            UNSIGNED_BYTE => Some(255.0),
            SHORT => Some(32767.0),
            UNSIGNED_SHORT => Some(65535.0),
            _ => None,
        };
        let size = self.elements.width / self.components;
        let decode = |bytes| {
            let value = component(bytes, self.component_type);
            limit.map_or(value, |limit| (value / limit).max(-1.0))
        };
        let components = self.elements.iter().flat_map(|row| row.chunks_exact(size));
        Some(components.map(decode).collect())
    }
}

/// One stored component as a float, before any normalization.
pub fn component(bytes: &[u8], component_type: u32) -> f32 {
    match component_type {
        BYTE => f32::from(bytes[0] as i8),
        SHORT => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        FLOAT => f32::from_bits(unsigned(bytes)),
        _ => unsigned(bytes) as f32,
    }
}

/// A little-endian unsigned integer of up to four bytes.
pub fn unsigned(bytes: &[u8]) -> u32 {
    let mut value = [0; 4];
    value[..bytes.len()].copy_from_slice(bytes);
    u32::from_le_bytes(value)
}

fn offset(value: &Value) -> Result<usize, AccessorError> {
    match value.get("byteOffset") {
        None => Ok(0),
        Some(offset) => offset
            .as_u64()
            .map(|offset| offset as usize)
            .ok_or(AccessorError::Offset),
    }
}

/// The bytes that a buffer view covers in an embedded buffer of this length.
pub fn view_range(
    document: &Value,
    view_index: usize,
    buffer_length: usize,
) -> Result<Range<usize>, AccessorError> {
    let view = array(document, "bufferViews")
        .get(view_index)
        .ok_or(AccessorError::MissingBufferView)?;
    if view
        .get("buffer")
        .is_some_and(|buffer| buffer.as_u64() != Some(0))
    {
        return Err(AccessorError::ForeignBuffer);
    }
    let start = offset(view)?;
    let length = view
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or(AccessorError::ByteLength)? as usize;
    start
        .checked_add(length)
        .filter(|end| *end <= buffer_length)
        .map(|end| start..end)
        .ok_or(AccessorError::ViewRange)
}

/// The document has no array of this name to append to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingArray(pub &'static str);

/// Append an entry to a top-level glTF array and return its index.
pub fn push(document: &mut Value, list: &'static str, value: Value) -> Result<usize, MissingArray> {
    let entries = document
        .get_mut(list)
        .and_then(Value::as_array_mut)
        .ok_or(MissingArray(list))?;
    entries.push(value);
    Ok(entries.len() - 1)
}

/// Append 4-byte aligned data and a buffer view that covers it.
pub fn append_view(
    document: &mut Value,
    binary: &mut Vec<u8>,
    bytes: &[u8],
    target: Option<u32>,
) -> Result<usize, MissingArray> {
    binary.resize(binary.len().next_multiple_of(4), 0);
    let mut view = json!({
        "buffer": 0, "byteOffset": binary.len(), "byteLength": bytes.len()
    });
    if let Some(target) = target {
        view["target"] = json!(target);
    }
    binary.extend_from_slice(bytes);
    push(document, "bufferViews", view)
}

/// Append a tightly packed float vertex stream and return its accessor.
pub fn append_vectors<const N: usize>(
    document: &mut Value,
    binary: &mut Vec<u8>,
    values: &[[f32; N]],
) -> Result<usize, MissingArray> {
    let bytes: Vec<u8> = values
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let view = append_view(document, binary, &bytes, Some(ARRAY_BUFFER))?;
    let accessor = json!({
        "bufferView": view, "byteOffset": 0, "componentType": FLOAT,
        "count": values.len(), "type": format!("VEC{N}")
    });
    push(document, "accessors", accessor)
}

/// Append a `POSITION` stream with the bounds that glTF requires.
pub fn append_positions(
    document: &mut Value,
    binary: &mut Vec<u8>,
    positions: &[[f32; 3]],
) -> Result<usize, MissingArray> {
    let accessor = append_vectors(document, binary, positions)?;
    let (minimum, maximum) = bounds(positions.iter().copied());
    document["accessors"][accessor]["min"] = json!(minimum);
    document["accessors"][accessor]["max"] = json!(maximum);
    Ok(accessor)
}

/// Append an index stream of the given unsigned component type, which must be
/// wide enough for every index, and return its accessor.
pub fn append_indices(
    document: &mut Value,
    binary: &mut Vec<u8>,
    indices: &[u32],
    component_type: u32,
) -> Result<usize, MissingArray> {
    let size = component_size(component_type.into()).unwrap_or(4);
    let bytes: Vec<u8> = indices
        .iter()
        .flat_map(|index| index.to_le_bytes().into_iter().take(size))
        .collect();
    let view = append_view(document, binary, &bytes, Some(ELEMENT_ARRAY_BUFFER))?;
    let accessor = json!({
        "bufferView": view, "byteOffset": 0, "componentType": component_type,
        "count": indices.len(), "type": "SCALAR"
    });
    push(document, "accessors", accessor)
}

pub fn bounds(positions: impl Iterator<Item = [f32; 3]>) -> ([f32; 3], [f32; 3]) {
    positions.fold(
        ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
        |(minimum, maximum), position| {
            (
                std::array::from_fn(|axis| minimum[axis].min(position[axis])),
                std::array::from_fn(|axis| maximum[axis].max(position[axis])),
            )
        },
    )
}

/// Whether the only scene is a chain of up to 32 untransformed nodes that ends
/// in mesh 0. Such a mesh can be edited without looking at its placement.
pub fn is_untransformed_mesh_chain(document: &Value) -> bool {
    let nodes = array(document, "nodes");
    let ([scene], 1..=32) = (array(document, "scenes"), nodes.len()) else {
        return false;
    };
    let [root] = array(scene, "nodes") else {
        return false;
    };
    let empty = |list: &str| {
        document
            .get(list)
            .is_none_or(|value| value.as_array().is_some_and(Vec::is_empty))
    };
    if document
        .get("scene")
        .is_some_and(|scene| scene.as_u64() != Some(0))
        || !empty("cameras")
    {
        return false;
    }
    let mut next = root;
    // A cycle never reaches the mesh, so the walk is as long as the node list.
    for depth in 1..=nodes.len() {
        let Some(node) = next
            .as_u64()
            .and_then(|index| nodes.get(index as usize)?.as_object())
        else {
            return false;
        };
        if node
            .keys()
            .any(|key| !matches!(key.as_str(), "name" | "extras" | "mesh" | "children"))
        {
            return false;
        }
        let children = match node.get("children") {
            None => &[][..],
            Some(Value::Array(children)) => children,
            Some(_) => return false,
        };
        match (node.get("mesh"), children) {
            (Some(mesh), []) => return mesh.as_u64() == Some(0) && depth == nodes.len(),
            (None, [child]) => next = child,
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_reject_ranges_that_leave_the_view() {
        let view = [0u8; 32];
        // Two 12-byte elements, 16 bytes apart, end at byte 28.
        let elements = Elements::new(&view, 4, 2, 16, 12).unwrap();
        assert_eq!(elements.iter().len(), 2);
        assert!(elements.iter().all(|element| element.len() == 12));
        assert!(elements.get(1).is_some() && elements.get(2).is_none());
        assert_eq!(Elements::new(&view, 40, 0, 12, 12).unwrap().iter().len(), 0);
        for (offset, count, stride, width) in [
            (5, 2, 16, 12),
            (0, 3, 16, 12),
            (0, 1 << 52, 12, 12),
            (0, usize::MAX, 4, 4),
            (usize::MAX, 1, 4, 4),
            (0, 1, 2, 4),
            (0, 1, 0, 0),
        ] {
            assert!(Elements::new(&view, offset, count, stride, width).is_none());
        }
    }

    #[test]
    fn accessors_decode_strides_and_normalized_components() {
        let binary = [9u8, 9, 255, 0, 51, 9, 9, 9, 0, 255, 102, 9];
        let document = json!({
            "bufferViews": [{ "byteOffset": 2, "byteLength": 9, "byteStride": 6 }]
        });
        let accessor = |component_type: u32, kind: &str, normalized: bool| {
            json!({
                "bufferView": 0, "componentType": component_type, "count": 2,
                "type": kind, "normalized": normalized
            })
        };
        let read = |accessor: &Value| Accessor::read(&document, &binary, accessor);
        let colors = read(&accessor(UNSIGNED_BYTE, "VEC3", true)).unwrap();
        assert_eq!(colors.floats().unwrap(), [1.0, 0.0, 0.2, 0.0, 1.0, 0.4]);
        assert!(colors.indices().is_none());
        let indices = read(&accessor(UNSIGNED_BYTE, "SCALAR", false)).unwrap();
        assert_eq!(indices.indices().unwrap(), [255, 0]);
        assert_eq!(
            read(&accessor(FLOAT, "SCALAR", false)).unwrap_err(),
            AccessorError::Stride
        );
        let mut late = accessor(UNSIGNED_BYTE, "VEC3", true);
        late["byteOffset"] = json!(1);
        assert_eq!(read(&late).unwrap_err(), AccessorError::Range);
        late["byteOffset"] = json!(-1);
        assert_eq!(read(&late).unwrap_err(), AccessorError::Offset);
    }

    #[test]
    fn container_round_trips_and_rejects_bad_chunks() {
        let glb = GlbFile {
            document: json!({ "asset": { "version": "2.0" } }),
            binary: Some(vec![1, 2, 3, 4, 5]),
            other_chunks: vec![(7, vec![6; 4])],
        };
        let bytes = glb.write().unwrap();
        let parsed = GlbFile::parse(&bytes).unwrap();
        assert_eq!(parsed.document, glb.document);
        assert_eq!(
            parsed.binary.as_deref(),
            Some(&[1, 2, 3, 4, 5, 0, 0, 0][..])
        );
        assert_eq!(parsed.other_chunks, glb.other_chunks);
        assert_eq!(parsed.write().unwrap(), bytes);

        assert!(matches!(
            GlbFile::parse(&bytes[..bytes.len() - 4]),
            Err(GlbError::Version)
        ));
        let mut long_chunk = bytes.clone();
        long_chunk[12..16].copy_from_slice(&u32::MAX.wrapping_sub(3).to_le_bytes());
        assert!(matches!(
            GlbFile::parse(&long_chunk),
            Err(GlbError::Malformed(_))
        ));
        let mut binary_first = bytes;
        binary_first[16..20].copy_from_slice(&BIN_CHUNK.to_le_bytes());
        assert!(matches!(
            GlbFile::parse(&binary_first),
            Err(GlbError::Malformed(_))
        ));
    }
}

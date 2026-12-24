//! Remove what reduced geometry leaves behind in a static GLB.

use super::{
    GlbFile,
    access::*,
    array,
    indices::{IndexEncoding, read_primitive_indices},
    repack::repack,
};
use crate::CoreError;
use meshharbor_atlas_baker::glb::{
    ARRAY_BUFFER, Accessor, ELEMENT_ARRAY_BUFFER, FLOAT, append_view, component, component_size,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct CompactionReport {
    vertices_before: u64,
    vertices_after: u64,
    bytes_before: u64,
    bytes_after: u64,
}

/// Edits that only rewrite indices keep every vertex. Drop the vertices that no
/// triangle uses any more, store the rest in the order the triangles need them,
/// and drop unused accessors and buffer data. The visible model is unchanged.
/// Returns `None` if there is nothing to drop.
pub(crate) fn compact_glb(bytes: &[u8]) -> Result<Option<(Vec<u8>, CompactionReport)>, CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let binary = glb
        .binary
        .as_mut()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;

    let mut vertices_before = 0;
    let mut vertices_after = 0;
    for group in vertex_groups(&glb.document) {
        let Some(compacted) = CompactGroup::read(&glb.document, binary, &group)? else {
            continue;
        };
        vertices_before += compacted.vertices_before;
        vertices_after += compacted.order.len() as u64;
        compacted.write(&mut glb.document, binary, &group)?;
    }
    drop_unused_accessors(&mut glb.document);
    repack(&mut glb, HashMap::new())?;
    let output = glb.write()?;
    if output.len() >= bytes.len() {
        return Ok(None);
    }
    let report = CompactionReport {
        vertices_before,
        vertices_after,
        bytes_before: bytes.len() as u64,
        bytes_after: output.len() as u64,
    };
    Ok(Some((output, report)))
}

/// Primitives that draw from the same vertex streams.
struct VertexGroup {
    attributes: BTreeSet<usize>,
    primitives: Vec<(usize, usize)>,
}

/// Only groups whose streams and indices nobody else uses.
fn vertex_groups(document: &Value) -> Vec<VertexGroup> {
    let mut groups = BTreeMap::<BTreeSet<usize>, Vec<(usize, usize)>>::new();
    let mut index_groups = HashMap::<u64, BTreeSet<BTreeSet<usize>>>::new();
    for (mesh_index, mesh) in array(document, "meshes").iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let attributes: BTreeSet<usize> = primitive["attributes"]
                .as_object()
                .into_iter()
                .flat_map(|attributes| attributes.values())
                .filter_map(|accessor| accessor.as_u64().map(|accessor| accessor as usize))
                .collect();
            if let Some(indices) = primitive["indices"].as_u64() {
                index_groups
                    .entry(indices)
                    .or_default()
                    .insert(attributes.clone());
            }
            groups
                .entry(attributes)
                .or_default()
                .push((mesh_index, primitive_index));
        }
    }
    let mut uses = HashMap::<usize, usize>::new();
    for accessor in groups.keys().flatten() {
        *uses.entry(*accessor).or_default() += 1;
    }
    groups
        .into_iter()
        .filter(|(attributes, primitives)| {
            attributes.iter().all(|accessor| {
                uses[accessor] == 1 && !index_groups.contains_key(&(*accessor as u64))
            }) && primitives.iter().all(|(mesh, primitive)| {
                let primitive = &document["meshes"][mesh]["primitives"][primitive];
                primitive["mode"].as_u64().unwrap_or(4) == 4
                    && primitive["indices"]
                        .as_u64()
                        .is_some_and(|indices| index_groups[&indices].len() == 1)
            })
        })
        .map(|(attributes, primitives)| VertexGroup {
            attributes,
            primitives,
        })
        .collect()
}

struct CompactGroup {
    vertices_before: u64,
    /// Old vertex numbers in their new order.
    order: Vec<u32>,
    /// New contents by index accessor.
    indices: BTreeMap<usize, Vec<u32>>,
}

impl CompactGroup {
    /// Returns `None` if a stream cannot be rewritten or nothing would change.
    fn read(
        document: &Value,
        binary: &[u8],
        group: &VertexGroup,
    ) -> Result<Option<Self>, CoreError> {
        let mut vertex_count = None;
        for accessor in &group.attributes {
            let Ok(stream) = Accessor::read(
                document,
                binary,
                &array(document, "accessors")
                    .get(*accessor)
                    .cloned()
                    .unwrap_or_default(),
            ) else {
                return Ok(None);
            };
            if *vertex_count.get_or_insert(stream.elements.count()) != stream.elements.count() {
                return Ok(None);
            }
        }
        let Some(vertex_count) = vertex_count else {
            return Ok(None);
        };
        let mut renamed = vec![u32::MAX; vertex_count];
        let mut order = Vec::new();
        let mut indices = BTreeMap::new();
        for (mesh, primitive) in &group.primitives {
            let primitive = &document["meshes"][mesh]["primitives"][primitive];
            let accessor = primitive["indices"].as_u64().expect("indexed group") as usize;
            if indices.contains_key(&accessor) {
                continue;
            }
            let mut renumbered = read_primitive_indices(document, binary, primitive)?;
            for index in &mut renumbered {
                let new = renamed.get_mut(*index as usize).ok_or_else(|| {
                    CoreError::InvalidInput(
                        "Primitive index refers to a vertex outside POSITION.".into(),
                    )
                })?;
                if *new == u32::MAX {
                    *new = order.len() as u32;
                    order.push(*index);
                }
                *index = *new;
            }
            indices.insert(accessor, renumbered);
        }
        let unchanged = order.len() == vertex_count
            && order
                .iter()
                .enumerate()
                .all(|(new, old)| new == *old as usize);
        Ok((!unchanged).then_some(Self {
            vertices_before: vertex_count as u64,
            order,
            indices,
        }))
    }

    fn write(
        self,
        document: &mut Value,
        binary: &mut Vec<u8>,
        group: &VertexGroup,
    ) -> Result<(), CoreError> {
        for accessor in &group.attributes {
            let stream = Accessor::read(document, binary, &document["accessors"][accessor])
                .expect("read before");
            let width = stream.elements.width();
            let stride = width.next_multiple_of(4);
            let component_type = stream.component_type;
            let component_size = component_size(component_type.into()).expect("read before");
            let mut data = Vec::with_capacity(self.order.len() * stride);
            let mut bounds = vec![(f32::INFINITY, f32::NEG_INFINITY); stream.components];
            for old in &self.order {
                let element = stream.elements.get(*old as usize).expect("checked index");
                for (bound, bytes) in bounds.iter_mut().zip(element.chunks_exact(component_size)) {
                    let value = component(bytes, component_type);
                    *bound = (bound.0.min(value), bound.1.max(value));
                }
                data.extend_from_slice(element);
                data.resize(data.len().next_multiple_of(4), 0);
            }
            let view = append_view(document, binary, &data, Some(ARRAY_BUFFER))?;
            if stride != width {
                document["bufferViews"][view]["byteStride"] = json!(stride);
            }
            let accessor = &mut document["accessors"][accessor];
            accessor["bufferView"] = json!(view);
            accessor["byteOffset"] = json!(0);
            accessor["count"] = json!(self.order.len());
            let number = |value: f32| {
                if component_type == FLOAT {
                    json!(value)
                } else {
                    json!(value as i64)
                }
            };
            if accessor.get("min").is_some() {
                accessor["min"] = bounds.iter().map(|bound| number(bound.0)).collect();
            }
            if accessor.get("max").is_some() {
                accessor["max"] = bounds.iter().map(|bound| number(bound.1)).collect();
            }
        }
        for (accessor, indices) in self.indices {
            let encoding = IndexEncoding::new(&indices)?;
            let mut data = vec![0; encoding.byte_length];
            encoding.write(&mut data, &indices);
            let view = append_view(document, binary, &data, Some(ELEMENT_ARRAY_BUFFER))?;
            let accessor = &mut document["accessors"][accessor];
            accessor["bufferView"] = json!(view);
            accessor["byteOffset"] = json!(0);
            accessor["componentType"] = json!(encoding.component_type);
            accessor["count"] = json!(indices.len());
            accessor["min"] = json!([encoding.minimum]);
            accessor["max"] = json!([encoding.maximum]);
        }
        Ok(())
    }
}

/// Extensions known not to refer to accessors.
fn may_hide_accessors(document: &Value) -> bool {
    array(document, "extensionsUsed").iter().any(|name| {
        !name.as_str().is_some_and(|name| {
            ["KHR_materials_", "KHR_texture_", "EXT_texture_"]
                .iter()
                .any(|prefix| name.starts_with(prefix))
                || matches!(
                    name,
                    "KHR_lights_punctual" | "KHR_mesh_quantization" | "MSFT_texture_dds"
                )
        })
    })
}

/// Only primitives refer to accessors in a static GLB.
fn drop_unused_accessors(document: &mut Value) {
    if may_hide_accessors(document) {
        return;
    }
    fn references(document: &mut Value) -> impl Iterator<Item = &mut Value> {
        document["meshes"]
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter_map(|mesh| mesh["primitives"].as_array_mut())
            .flatten()
            .filter_map(Value::as_object_mut)
            .flat_map(|primitive| {
                primitive
                    .iter_mut()
                    .filter(|(key, _)| matches!(key.as_str(), "attributes" | "indices"))
                    .flat_map(|(_, value)| match value {
                        Value::Object(attributes) => attributes.values_mut().collect(),
                        index => vec![index],
                    })
            })
    }
    let used: BTreeSet<u64> = references(document)
        .filter_map(|reference| reference.as_u64())
        .collect();
    let position: HashMap<u64, usize> = used
        .iter()
        .enumerate()
        .map(|(new, old)| (*old, new))
        .collect();
    for reference in references(document) {
        if let Some(new) = reference.as_u64().and_then(|old| position.get(&old)) {
            *reference = json!(new);
        }
    }
    let accessors = array(document, "accessors");
    document["accessors"] = used
        .iter()
        .filter_map(|accessor| accessors.get(*accessor as usize).cloned())
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two triangles that skip vertices 1 and 4 of a stream shared with nobody,
    /// and leave an old index accessor behind.
    fn sparse_glb(extension: Option<&str>) -> Vec<u8> {
        let positions: Vec<u8> = (0..6)
            .flat_map(|vertex| [vertex as f32, (vertex * vertex) as f32, 0.5])
            .flat_map(f32::to_le_bytes)
            .collect();
        let colors: Vec<u8> = (0..6).flat_map(|vertex| [vertex, 0, 9]).collect();
        let mut document = json!({
            "asset": {"version": "2.0"},
            "bufferViews": [],
            "accessors": [
                {"bufferView": 0, "componentType": 5123, "count": 6, "type": "SCALAR"},
                {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3",
                 "min": [0.0, 0.0, 0.5], "max": [5.0, 25.0, 0.5]},
                {"bufferView": 2, "componentType": 5121, "count": 6, "type": "VEC3", "normalized": true},
                {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 1, "COLOR_0": 2}, "indices": 3}
            ]}],
            "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0
        });
        if let Some(extension) = extension {
            document["extensionsUsed"] = json!([extension]);
        }
        let mut binary = Vec::new();
        for data in [
            [0u16; 6].map(u16::to_le_bytes).concat(),
            positions,
            colors,
            [5u16, 0, 2, 3, 2, 0].map(u16::to_le_bytes).concat(),
        ] {
            append_view(&mut document, &mut binary, &data, None).unwrap();
        }
        document["buffers"] = json!([{"byteLength": binary.len()}]);
        meshharbor_atlas_baker::glb::write_glb(&document, Some(&binary), &[]).unwrap()
    }

    fn corners(glb: &GlbFile) -> Vec<(Vec<f32>, Vec<u8>)> {
        let binary = glb.binary.as_ref().unwrap();
        let primitive = &glb.document["meshes"][0]["primitives"][0];
        let read = |accessor: &Value| {
            let accessor = accessor.as_u64().unwrap() as usize;
            Accessor::read(&glb.document, binary, &glb.document["accessors"][accessor]).unwrap()
        };
        let positions = read(&primitive["attributes"]["POSITION"]);
        let colors = read(&primitive["attributes"]["COLOR_0"]);
        read_primitive_indices(&glb.document, binary, primitive)
            .unwrap()
            .into_iter()
            .map(|index| {
                let position = positions.elements.get(index as usize).unwrap();
                (
                    position
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| component(bytes, FLOAT))
                        .collect(),
                    colors.elements.get(index as usize).unwrap().to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn unused_vertices_and_accessors_go_and_every_corner_stays() {
        let source = sparse_glb(Some("KHR_materials_ior"));
        let (output, report) = compact_glb(&source).unwrap().unwrap();
        assert_eq!((report.vertices_before, report.vertices_after), (6, 4));
        let (before, after) = (
            GlbFile::parse(&source).unwrap(),
            GlbFile::parse(&output).unwrap(),
        );
        assert_eq!(corners(&before), corners(&after));
        assert_eq!(array(&after.document, "accessors").len(), 3);
        assert_eq!(array(&after.document, "bufferViews").len(), 3);
        let primitive = &after.document["meshes"][0]["primitives"][0];
        let position = primitive["attributes"]["POSITION"].as_u64().unwrap() as usize;
        // The used vertices are 5, 0, 2 and 3.
        assert_eq!(
            after.document["accessors"][position]["max"],
            json!([5.0, 25.0, 0.5])
        );
        assert!(compact_glb(&output).unwrap().is_none());
        // The result must stay compressible and readable by the other edits.
        super::super::cleanup_glb(&output).unwrap();
    }

    #[test]
    fn accessors_stay_if_an_unknown_extension_may_use_them() {
        let source = sparse_glb(Some("EXT_mesh_gpu_instancing"));
        // The vertex data still shrinks, but no accessor is renumbered.
        if let Some((output, _)) = compact_glb(&source).unwrap() {
            let glb = GlbFile::parse(&output).unwrap();
            assert_eq!(array(&glb.document, "accessors").len(), 4);
        }
    }
}

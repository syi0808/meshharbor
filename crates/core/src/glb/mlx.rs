//! The pinned MLX normal correction appends replacement streams to a copy
//! of the original BIN. Repack only that known static layout, never imports.
use super::{
    GlbFile,
    access::*,
    array,
    indices::{self, append_index_accessor, read_primitive_indices},
};
use crate::CoreResult;
use serde_json::{Value, json};

/// Unknown layouts, extensions and shared views pass through unmodified.
/// Generation still validates the final bytes before committing them.
pub(crate) fn compact_mlx_output(bytes: Vec<u8>) -> CoreResult<Vec<u8>> {
    let mut glb = GlbFile::parse(&bytes)?;
    if !glb.other_chunks.is_empty() || !repack(&mut glb)? {
        return Ok(bytes);
    }
    let compact = glb.write()?;
    Ok(if compact.len() < bytes.len() {
        compact
    } else {
        bytes
    })
}

fn repack(glb: &mut GlbFile) -> CoreResult<bool> {
    let doc = &mut glb.document;
    let Some(binary) = &glb.binary else {
        return Ok(false);
    };
    if array(doc, "buffers").len() != 1
        || doc["buffers"][0].get("uri").is_some()
        || array(doc, "meshes").len() != 1
        || array(&doc["meshes"][0], "primitives").len() != 1
        || array(doc, "images").len() != 2
        || array(doc, "accessors").len() != 8
        || array(doc, "bufferViews").len() != 10
        || [
            "skins",
            "animations",
            "extensionsUsed",
            "extensionsRequired",
        ]
        .iter()
        .any(|k| doc.get(k).is_some())
        || indices::has_extensions(doc)
    {
        return Ok(false);
    }
    let primitive = &doc["meshes"][0]["primitives"][0];
    let Some(attributes) = primitive["attributes"].as_object() else {
        return Ok(false);
    };
    if primitive.get("targets").is_some()
        || primitive["indices"] != 7
        || attributes.len() != 3
        || attributes.get("POSITION") != Some(&json!(4))
        || attributes.get("TEXCOORD_0") != Some(&json!(5))
        || attributes.get("NORMAL") != Some(&json!(6))
        || doc["accessors"][7]["componentType"] != 5125
    {
        return Ok(false);
    }

    // Require the four new streams to be dedicated, tightly packed views
    // after the original buffer. Keep the two image views byte-for-byte.
    let views = array(doc, "bufferViews");
    let mut end = 0;
    for (i, view) in views.iter().enumerate() {
        let range = buffer_view_range(doc, i, binary.len())?;
        if range.start < end || view.get("byteStride").is_some() {
            return Ok(false);
        }
        end = range.end;
    }
    if doc["buffers"][0]["byteLength"] != end
        || doc["images"][0]["bufferView"] != 2
        || doc["images"][1]["bufferView"] != 3
        || array(doc, "accessors").iter().enumerate().any(|(i, a)| {
            a["bufferView"] != (if i < 2 { i } else { i + 2 })
                || a.get("sparse").is_some()
                || a.get("byteOffset").is_some_and(|n| n != 0)
        })
    {
        return Ok(false);
    }
    let indices = read_primitive_indices(doc, binary, primitive)?;
    let mut packed = Vec::new();
    let mut kept = Vec::new();
    for index in [2, 3, 6, 7, 8] {
        let mut view = views[index].clone();
        let range = buffer_view_range(doc, index, binary.len())?;
        packed.resize(packed.len().next_multiple_of(4), 0);
        view["byteOffset"] = json!(packed.len());
        packed.extend_from_slice(&binary[range]);
        kept.push(view);
    }
    doc["bufferViews"] = Value::Array(kept);
    doc["accessors"] = Value::Array(array(doc, "accessors")[4..7].to_vec());
    for (i, name) in ["POSITION", "TEXCOORD_0", "NORMAL"].iter().enumerate() {
        doc["accessors"][i]["bufferView"] = json!(i + 2);
        doc["meshes"][0]["primitives"][0]["attributes"][name] = json!(i);
    }
    for i in 0..2 {
        doc["images"][i]["bufferView"] = json!(i);
    }
    let id = append_index_accessor(doc, &mut packed, &indices)?;
    doc["meshes"][0]["primitives"][0]["indices"] = json!(id);
    doc["buffers"][0]["byteLength"] = json!(packed.len());
    glb.binary = Some(packed);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{generated::validate_generated_glb, images::test_png_with_dimensions};

    fn fixture() -> GlbFile {
        let mut doc = json!({
            "asset":{"version":"2.0"},"buffers":[{}],"bufferViews":[],"accessors":[],
            "meshes":[{"primitives":[{"attributes":{"POSITION":4,"TEXCOORD_0":5,"NORMAL":6},"indices":7}]}],
            "images":[{"bufferView":2,"mimeType":"image/png"},{"bufferView":3,"mimeType":"image/png"}]
        });
        let mut binary = Vec::new();
        let points = [0., 0., 0., 1., 0., 0., 0., 1., 0.]
            .map(f32::to_le_bytes)
            .concat();
        for (i, kind) in [
            "SCALAR", "VEC3", "PNG", "PNG", "VEC2", "VEC3", "VEC3", "VEC2", "VEC3", "SCALAR",
        ]
        .iter()
        .enumerate()
        {
            binary.resize(binary.len().next_multiple_of(4), 0);
            let payload = match *kind {
                "SCALAR" => [0, 1, 2].map(u32::to_le_bytes).concat(),
                "PNG" => test_png_with_dimensions(1, 1),
                "VEC2" => vec![0; 24],
                _ => points.clone(),
            };
            let start = binary.len();
            doc["bufferViews"]
                .as_array_mut()
                .unwrap()
                .push(json!({"buffer":0,"byteOffset":start,"byteLength":payload.len()}));
            binary.extend(payload);
            if *kind != "PNG" {
                let ty = if *kind == "SCALAR" { 5125 } else { 5126 };
                doc["accessors"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"bufferView":i,"componentType":ty,"count":3,"type":kind}));
            }
        }
        doc["buffers"][0]["byteLength"] = json!(binary.len());
        GlbFile {
            document: doc,
            binary: Some(binary),
            other_chunks: vec![],
        }
    }

    #[test]
    fn packs_only_the_reviewed_corrected_layout() {
        let source = fixture().write().unwrap();
        let compact = compact_mlx_output(source.clone()).unwrap();
        assert!(compact.len() < source.len());
        validate_generated_glb(&compact).unwrap();
        let glb = GlbFile::parse(&compact).unwrap();
        assert_eq!(array(&glb.document, "accessors").len(), 4);
        assert_eq!(array(&glb.document, "bufferViews").len(), 6);
        assert_eq!(
            read_primitive_indices(
                &glb.document,
                glb.binary.as_ref().unwrap(),
                &glb.document["meshes"][0]["primitives"][0]
            )
            .unwrap(),
            [0, 1, 2]
        );
        assert_eq!(compact_mlx_output(compact.clone()).unwrap(), compact);
        for mutation in ["extension", "shared", "animated"] {
            let mut glb = fixture();
            match mutation {
                "extension" => glb.document["nodes"] = json!([{"extensions":{"vendor_data":{}}}]),
                "shared" => glb.document["accessors"][5]["bufferView"] = json!(6),
                _ => glb.document["animations"] = json!([{}]),
            }
            let original = glb.write().unwrap();
            assert_eq!(compact_mlx_output(original.clone()).unwrap(), original);
        }
    }
}

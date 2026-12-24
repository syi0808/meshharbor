use super::*;
use super::{access::*, cleanup::*, geometry::*, images::*, indices::*, inspect::*};
use crate::AssetKind;
use meshharbor_atlas_baker::glb::write_glb;
use serde_json::json;

fn minimal_png(width: u32, height: u32) -> Vec<u8> {
    test_png_with_dimensions(width, height)
}

fn append_jpeg_segment(bytes: &mut Vec<u8>, marker: u8, data: &[u8]) {
    bytes.extend_from_slice(&[0xff, marker]);
    bytes.extend_from_slice(&u16::try_from(data.len() + 2).unwrap().to_be_bytes());
    bytes.extend_from_slice(data);
}

fn minimal_jpeg(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = vec![0xff, 0xd8];

    let mut quantization = vec![0u8; 65];
    quantization[1..].fill(1);
    append_jpeg_segment(&mut bytes, 0xdb, &quantization);

    let width_bytes = width.to_be_bytes();
    let height_bytes = height.to_be_bytes();
    append_jpeg_segment(
        &mut bytes,
        0xc0,
        &[
            8,
            height_bytes[0],
            height_bytes[1],
            width_bytes[0],
            width_bytes[1],
            1,
            1,
            0x11,
            0,
        ],
    );

    let bits = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut huffman = vec![0x00];
    huffman.extend_from_slice(&bits);
    huffman.push(0);
    huffman.push(0x10);
    huffman.extend_from_slice(&bits);
    huffman.push(0);
    append_jpeg_segment(&mut bytes, 0xc4, &huffman);

    append_jpeg_segment(&mut bytes, 0xda, &[1, 1, 0, 0, 63, 0]);
    bytes.extend_from_slice(&[0x3f, 0xff, 0xd9]);
    bytes
}

fn pack_glb(mut document: Value, mut binary: Vec<u8>) -> Vec<u8> {
    while !binary.len().is_multiple_of(4) {
        binary.push(0);
    }
    document["buffers"] = json!([{ "byteLength": binary.len() }]);
    write_glb(&document, Some(&binary), &[]).unwrap()
}

fn triangle_list_glb(positions: &[[f32; 3]], indices: &[u16], alpha_mode: Option<&str>) -> Vec<u8> {
    let mut binary = Vec::new();
    for position in positions {
        for component in position {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    let index_offset = binary.len();
    for index in indices {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    let mut document = json!({
        "asset": { "version": "2.0" },
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": positions.len() * 12, "byteStride": 12, "target": 34962 },
            { "buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": positions.len(), "type": "VEC3" },
            { "bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR" }
        ],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.5, 0.2, 1.0] } }],
        "nodes": [{ "mesh": 0 }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    });
    if let Some(mode) = alpha_mode {
        document["materials"][0]["alphaMode"] = json!(mode);
    }
    pack_glb(document, binary)
}

fn tetrahedron_glb() -> Vec<u8> {
    let positions = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let indices = [0u16, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let mut binary = Vec::new();
    for position in positions {
        for component in position {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    let index_offset = binary.len();
    for index in indices {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    pack_glb(
        json!({
            "asset": { "version": "2.0" },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 12, "target": 34962 },
                { "buffer": 0, "byteOffset": index_offset, "byteLength": 24, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0] },
                { "bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR", "min": [0], "max": [3] }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "mode": 4 }] }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        }),
        binary,
    )
}

fn grid_glb(side: usize) -> Vec<u8> {
    let mut binary = Vec::new();
    let mut indices = Vec::<u16>::new();
    for y in 0..side {
        for x in 0..side {
            for value in [x as f32, 0.0, y as f32] {
                binary.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    let index_offset = binary.len();
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let a = (y * side + x) as u16;
            let b = a + 1;
            let c = a + side as u16;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    for index in indices {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    let position_bytes = side * side * 12;
    let index_count = (side - 1) * (side - 1) * 6;
    pack_glb(
        json!({
            "asset": { "version": "2.0" },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": position_bytes, "byteStride": 12, "target": 34962 },
                { "buffer": 0, "byteOffset": index_offset, "byteLength": index_count * 2, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": side * side, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": index_count, "type": "SCALAR" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }],
            "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.5, 0.2, 1.0] } }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        }),
        binary,
    )
}

#[test]
fn retopology_gate_accepts_a_minimal_untextured_tetrahedron() {
    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    validate_retopology_glb_document(&glb.document).unwrap();
    validate_single_embedded_buffer(&glb.document, glb.binary.as_ref().unwrap().len()).unwrap();
}

#[test]
fn retopology_gate_rejects_uvs_textures_extensions_and_extra_primitives() {
    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    let mut document = glb.document.clone();
    document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(2);
    assert!(validate_retopology_glb_document(&document).is_err());

    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    let mut document = glb.document.clone();
    document["textures"] = json!([{}]);
    assert!(validate_retopology_glb_document(&document).is_err());

    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    let mut document = glb.document.clone();
    document["nodes"][0]["translation"] = json!([2.0, 0.0, 0.0]);
    assert!(validate_retopology_glb_document(&document).is_err());

    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    let mut document = glb.document.clone();
    document["nodes"][0]["extensions"] = json!({ "VENDOR_example": {} });
    assert!(validate_retopology_glb_document(&document).is_err());

    let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    let mut document = glb.document.clone();
    document["meshes"][0]["primitives"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "attributes": { "POSITION": 0 },
            "indices": 1,
            "mode": 4
        }));
    assert!(validate_retopology_glb_document(&document).is_err());
}

#[test]
fn recognizes_structurally_complete_png_and_jpeg_images() {
    let png = minimal_png(1, 1);
    let png_asset = inspect_asset("photo.png", &png).unwrap();
    assert_eq!(png_asset.kind, AssetKind::Image);
    assert_eq!(png_asset.mime_type, "image/png");

    let jpeg = minimal_jpeg(1, 1);
    let jpeg_asset = inspect_asset("photo.jpg", &jpeg).unwrap();
    assert_eq!(jpeg_asset.kind, AssetKind::Image);
    assert_eq!(jpeg_asset.mime_type, "image/jpeg");
}

#[test]
fn rejects_truncated_or_corrupt_image_containers() {
    let png = minimal_png(1, 1);
    assert!(inspect_asset("truncated.png", &png[..PNG_SIGNATURE.len()]).is_err());
    assert!(inspect_asset("missing-iend.png", &png[..png.len() - 12]).is_err());

    let mut corrupt_png = png;
    corrupt_png[29] ^= 1;
    assert!(inspect_asset("corrupt.png", &corrupt_png).is_err());

    let jpeg = minimal_jpeg(1, 1);
    assert!(inspect_asset("truncated.jpg", &jpeg[..jpeg.len() - 2]).is_err());

    let mut trailing_jpeg = jpeg;
    trailing_jpeg.push(0);
    assert!(inspect_asset("trailing.jpg", &trailing_jpeg).is_err());
}

#[test]
fn rejects_images_above_declared_size_and_pixel_limits() {
    assert!(validate_image_size(MAX_IMAGE_BYTES).is_ok());
    assert!(validate_image_size(MAX_IMAGE_BYTES + 1).is_err());
    assert!(validate_asset_size(MAX_ASSET_BYTES).is_ok());
    assert!(validate_asset_size(MAX_ASSET_BYTES + 1).is_err());

    assert!(inspect_asset("too-large.png", &minimal_png(16_000_001, 1)).is_err());
    assert!(inspect_asset("too-large.jpg", &minimal_jpeg(u16::MAX, u16::MAX)).is_err());
}
#[test]
fn serialized_indices_never_use_primitive_restart_values() {
    for (last, expected) in [
        (254, 5121),
        (255, 5123),
        (256, 5123),
        (65534, 5123),
        (65535, 5125),
        (65536, 5125),
    ] {
        let mut document = json!({"bufferViews":[],"accessors":[]});
        let mut binary = Vec::new();
        let indices = [0, last, 1];
        let id = append_index_accessor(&mut document, &mut binary, &indices).unwrap();
        assert_eq!(document["accessors"][id]["componentType"], expected);
        let primitive = json!({"indices":id});
        assert_eq!(
            read_primitive_indices(&document, &binary, &primitive).unwrap(),
            indices
        );
    }
}

#[test]
fn generation_requires_self_contained_meshes_even_when_import_can_inspect_them() {
    let original = tetrahedron_glb();
    validate_generated_glb(&original).unwrap();
    let mutations: &[fn(&mut GlbFile)] = &[
        |glb| glb.document["buffers"][0]["uri"] = json!("model.bin"),
        |glb| glb.document["images"] = json!([{"uri": "albedo.png"}]),
        |glb| glb.binary = None,
        |glb| glb.document["nodes"][0]["mesh"] = json!(1),
        |glb| glb.document["scenes"] = json!([{"nodes":[]}]),
        |glb| glb.document["scene"] = json!(4),
        |glb| glb.document["nodes"][0]["children"] = json!([88]),
        |glb| glb.binary.as_mut().unwrap()[48..].fill(0),
        |glb| glb.binary.as_mut().unwrap()[..48].fill(0),
        |glb| glb.document["images"] = json!([{"bufferView":0,"mimeType":"image/png"}]),
        |glb| glb.document["images"] = json!([{"uri":"data:image/jpeg;base64,AAAA"}]),
        |glb| glb.document["bufferViews"][0]["byteOffset"] = json!(u64::MAX),
        |glb| glb.document["accessors"][0]["count"] = json!(5),
        |glb| glb.binary.as_mut().unwrap()[48] = 4,
        |glb| glb.binary.as_mut().unwrap()[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
        |glb| glb.document["textures"] = json!([{"source": 0}]),
        |glb| glb.document["materials"] = json!([{"normalTexture":{"index":0}}]),
    ];
    for change in mutations {
        let mut glb = GlbFile::parse(&original).unwrap();
        change(&mut glb);
        let bytes = glb.write().unwrap();
        inspect_glb(&bytes).unwrap();
        assert!(validate_generated_glb(&bytes).is_err(), "{}", glb.document);
    }
}

#[test]
fn generated_mesh_can_have_partial_degeneracy_nested_nodes_and_4k_textures() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    glb.binary.as_mut().unwrap()[48..54].fill(0);
    glb.document["nodes"] = json!([{"children":[1]}, {"mesh":0}]);
    glb.document["scenes"] = json!([{"nodes":[0]}]);
    glb.document["images"] = json!([{"uri":format!("data:image/png;base64,{}",STANDARD.encode(minimal_png(4096,4096)))}]);
    validate_generated_glb(&glb.write().unwrap()).unwrap();
    glb.document["nodes"][0]["children"] = json!([0]);
    assert!(validate_generated_glb(&glb.write().unwrap()).is_err());
}

#[test]
fn generation_accepts_inline_nonindexed_and_meshopt_geometry() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    glb.document["meshes"][0]["primitives"][0]
        .as_object_mut()
        .unwrap()
        .remove("indices");
    glb.document["accessors"][0]["count"] = json!(3);
    glb.document["buffers"][0]["uri"] = json!(format!(
        "data:application/octet-stream;base64,{}",
        STANDARD.encode(glb.binary.take().unwrap())
    ));
    validate_generated_glb(&glb.write().unwrap()).unwrap();
    let (compressed, _) = compress_mesh_glb(&grid_glb(32)).unwrap();
    assert_eq!(
        validate_generated_glb(&compressed).unwrap().metadata["compressed"],
        true
    );
}

#[test]
fn inspection_marks_skin_and_morph_restrictions_for_submission() {
    let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    glb.document["nodes"][0]["skin"] = json!(0);
    glb.document["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION":0}]);
    let metadata = inspect_glb(&glb.write().unwrap()).unwrap().metadata;
    assert_eq!(metadata["has_skins"], true);
    assert_eq!(metadata["has_morph_targets"], true);
}

#[test]
fn parses_glb_and_counts_triangle_indices() {
    let bytes = grid_glb(2);
    let descriptor = inspect_asset("grid.glb", &bytes).unwrap();
    assert_eq!(descriptor.kind, AssetKind::Mesh);
    assert_eq!(descriptor.metadata["triangles"], 2);
}

#[test]
fn meshoptimizer_reduces_a_mesh_and_preserves_material_metadata() {
    let original = grid_glb(12);
    let (reduced, report) = simplify_glb(&original, 80, 1.0).unwrap();
    let descriptor = inspect_asset("reduced.glb", &reduced).unwrap();
    assert!(report.triangles_after <= 80);
    assert_eq!(descriptor.metadata["triangles"], report.triangles_after);
    assert_eq!(descriptor.metadata["material_count"], 1);
    let parsed = GlbFile::parse(&reduced).unwrap();
    assert_eq!(parsed.document["meshes"][0]["primitives"][0]["material"], 0);
    assert_eq!(
        parsed.document["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0],
        0.8
    );
}

#[test]
fn meshoptimizer_simplifies_normals_and_uvs_without_changing_the_streams() {
    let side = 12usize;
    let mut glb = GlbFile::parse(&grid_glb(side)).unwrap();
    let binary = glb.binary.as_mut().unwrap();
    for (semantic, shape, size) in [("NORMAL", "VEC3", 12), ("TEXCOORD_0", "VEC2", 8)] {
        let offset = binary.len();
        for y in 0..side {
            for x in 0..side {
                if semantic == "NORMAL" {
                    for value in [0.0f32, 1.0, 0.0] {
                        binary.extend_from_slice(&value.to_le_bytes());
                    }
                } else {
                    for value in [x as f32 / (side - 1) as f32, y as f32 / (side - 1) as f32] {
                        binary.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        let views = glb.document["bufferViews"].as_array_mut().unwrap();
        let view = views.len();
        views.push(json!({
            "buffer": 0, "byteOffset": offset, "byteLength": side * side * size,
            "byteStride": size, "target": 34962
        }));
        let accessors = glb.document["accessors"].as_array_mut().unwrap();
        let accessor = accessors.len();
        accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": side * side, "type": shape
        }));
        glb.document["meshes"][0]["primitives"][0]["attributes"][semantic] = json!(accessor);
    }
    let original = pack_glb(glb.document.clone(), binary.clone());
    let (reduced, report) = simplify_glb(&original, 80, 1.0).unwrap();
    let parsed = GlbFile::parse(&reduced).unwrap();
    assert!(report.triangles_after < report.triangles_before);
    assert_eq!(
        parsed.document["meshes"][0]["primitives"][0]["attributes"],
        glb.document["meshes"][0]["primitives"][0]["attributes"]
    );
    for id in [0, 2, 3] {
        let before = &glb.document["bufferViews"][id];
        let after = &parsed.document["bufferViews"][id];
        let len = before["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(before["byteLength"], after["byteLength"]);
        let old = before["byteOffset"].as_u64().unwrap() as usize;
        let new = after["byteOffset"].as_u64().unwrap() as usize;
        assert_eq!(
            &parsed.binary.as_ref().unwrap()[new..new + len],
            &binary[old..old + len]
        );
    }
}

/// A flat grid with an RGBA8 vertex color for each cell corner.
fn colored_grid_glb(side: usize, color: impl Fn(usize, usize) -> [u8; 4]) -> GlbFile {
    let mut glb = GlbFile::parse(&grid_glb(side)).unwrap();
    let colors: Vec<_> = (0..side * side)
        .flat_map(|vertex| color(vertex % side, vertex / side))
        .collect();
    let accessor = append_vertex_stream(&mut glb, &colors, 4);
    accessor["normalized"] = json!(true);
    accessor["componentType"] = json!(5121);
    accessor["type"] = json!("VEC4");
    glb.document["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(2);
    glb
}

fn append_vertex_stream<'a>(
    glb: &'a mut GlbFile,
    bytes: &[u8],
    element_size: usize,
) -> &'a mut Value {
    let binary = glb.binary.as_mut().unwrap();
    let offset = binary.len();
    binary.extend_from_slice(bytes);
    glb.document["buffers"][0]["byteLength"] = json!(binary.len());
    let views = glb.document["bufferViews"].as_array_mut().unwrap();
    views.push(json!({
        "buffer": 0, "byteOffset": offset, "byteLength": bytes.len(),
        "byteStride": element_size, "target": 34962
    }));
    let view = views.len() - 1;
    let accessors = glb.document["accessors"].as_array_mut().unwrap();
    accessors.push(json!({ "bufferView": view, "count": bytes.len() / element_size }));
    accessors.last_mut().unwrap()
}

#[test]
fn simplification_keeps_vertex_color_boundaries() {
    let side = 33;
    let is_red = |x: usize| x < 16;
    let original = colored_grid_glb(side, |x, _| {
        if is_red(x) {
            [255, 0, 0, 255]
        } else {
            [255; 4]
        }
    });
    let (output, report) = simplify_glb(&original.write().unwrap(), 200, 0.02).unwrap();
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    // Only the column of cells between the two colors may blend them.
    let output = GlbFile::parse(&output).unwrap();
    let primitive = &output.document["meshes"][0]["primitives"][0];
    let binary = output.binary.as_ref().unwrap();
    let blended_area: f32 = read_primitive_indices(&output.document, binary, primitive)
        .unwrap()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|face| [face[0], face[1], face[2]].map(|index| index as usize))
        .filter(|face| {
            let red = face.map(|index| is_red(index % side));
            red.contains(&true) && red.contains(&false)
        })
        .map(|face| {
            let [a, b, c] = face.map(|index| ((index % side) as f32, (index / side) as f32));
            ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0
        })
        .sum();
    assert_eq!(blended_area, (side - 1) as f32);
}

#[test]
fn simplification_reports_attributes_that_did_not_guide_it() {
    // Colors with no coherent regions cannot stay within the tolerance.
    // They must not make a reachable triangle limit fail.
    let noise = colored_grid_glb(33, |x, y| {
        [(x * 97 + y * 57) as u8, (x * 31 + y * 211) as u8, 0, 255]
    });
    let (_, report) = simplify_glb(&noise.write().unwrap(), 140, 0.001).unwrap();
    assert!(report.triangles_after <= 140);
    assert_eq!(report.warnings.len(), 1);
    assert!(report.warnings[0].contains(": COLOR_0."));

    let mut glb = colored_grid_glb(12, |_, _| [255; 4]);
    let accessor = append_vertex_stream(&mut glb, &[0; 12 * 12 * 8], 8);
    accessor["componentType"] = json!(5126);
    accessor["type"] = json!("VEC2");
    // Integer colors have no defined scale, so they cannot be weighed.
    glb.document["accessors"][2]["normalized"] = json!(false);
    glb.document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(3);
    let (_, report) = simplify_glb(&glb.write().unwrap(), 80, 1.0).unwrap();
    assert_eq!(report.warnings.len(), 1);
    assert!(report.warnings[0].contains(": COLOR_0, TEXCOORD_1."));
}

#[test]
fn oversized_accessor_count_is_rejected_before_allocation() {
    let mut glb = GlbFile::parse(&grid_glb(4)).unwrap();
    for count in [17u64, 1 << 52, u64::MAX] {
        glb.document["accessors"][0]["count"] = json!(count);
        let bytes = glb.write().unwrap();
        for result in [
            cleanup_glb(&bytes).map(|_| ()),
            optimize_render_glb(&bytes, 1.05).map(|_| ()),
            simplify_glb(&bytes, 4, 1.0).map(|_| ()),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("exceeds the GLB binary chunk"), "{error}");
        }
    }
}

#[test]
fn unsupported_untextured_retopology_input_explains_both_checks() {
    let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
    glb.document["nodes"][0]["scale"] = json!([2.0, 2.0, 2.0]);
    let error = crate::quadriflow_preflight_glb(&glb.write().unwrap(), Default::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("TEXCOORD_0"), "{error}");
    assert!(
        error.contains("bake transforms into vertex positions"),
        "{error}"
    );
}

#[test]
fn gltf_export_tolerates_missing_buffer_and_extension_lists() {
    let glb = GlbFile {
        document: json!([]),
        binary: Some(vec![0; 4]),
        other_chunks: Vec::new(),
    };
    let error = export_embedded_gltf(glb.write().unwrap()).unwrap_err();
    assert!(matches!(error, CoreError::InvalidInput(_)));

    // Meshopt data with an uncompressed fallback is used but not required.
    let (compressed, _) = compress_mesh_glb(&grid_glb(12)).unwrap();
    let mut glb = GlbFile::parse(&compressed).unwrap();
    glb.document
        .as_object_mut()
        .unwrap()
        .remove("extensionsRequired");
    let restored = prepare_blender_glb(glb.write().unwrap()).unwrap();
    let restored = GlbFile::parse(&restored).unwrap();
    assert!(restored.document.get("extensionsRequired").is_none());
}

#[test]
fn consecutive_mesh_edits_reuse_dedicated_index_views() {
    let original = grid_glb(16);
    let (first, _) = simplify_glb(&original, 250, 0.1).unwrap();
    let (optimized, _) = optimize_render_glb(&first, 1.05).unwrap();
    let (second, _) = simplify_glb(&optimized, 130, 0.1).unwrap();
    assert!(first.len() < original.len());
    assert_eq!(optimized.len(), first.len());
    assert!(second.len() < optimized.len());
    for bytes in [first, optimized, second] {
        let glb = GlbFile::parse(&bytes).unwrap();
        assert_eq!(array(&glb.document, "accessors").len(), 2);
        assert_eq!(array(&glb.document, "bufferViews").len(), 2);
        assert_eq!(glb.document["accessors"][1]["componentType"], 5123);
    }
}

#[test]
fn index_rewrite_preserves_shared_and_opaque_references() {
    for alias in ["primitive", "view", "overlap", "image", "extension"] {
        let mut glb = GlbFile::parse(&grid_glb(4)).unwrap();
        let original = glb.binary.clone().unwrap();
        let doc = &mut glb.document;
        match alias {
            "primitive" => {
                let other = doc["meshes"][0]["primitives"][0].clone();
                doc["meshes"][0]["primitives"]
                    .as_array_mut()
                    .unwrap()
                    .push(other);
            }
            "view" => {
                let other = doc["accessors"][1].clone();
                doc["accessors"].as_array_mut().unwrap().push(other);
            }
            "overlap" => {
                let other = doc["bufferViews"][1].clone();
                doc["bufferViews"].as_array_mut().unwrap().push(other);
            }
            "image" => doc["images"] = json!([{"bufferView":1}]),
            _ => doc["extensions"] = json!({"CUSTOM_index":{"accessor":1}}),
        }
        rewrite_indices(&mut glb, vec![(0, 0, vec![2, 1, 0])]).unwrap();
        assert_eq!(
            glb.document["meshes"][0]["primitives"][0]["indices"],
            if alias == "view" { 3 } else { 2 }
        );
        assert_eq!(&glb.binary.unwrap()[..original.len()], original);
    }
}

#[test]
fn simplify_rejects_zero_limit() {
    let original = grid_glb(4);
    let error = simplify_glb(&original, 0, 0.1).unwrap_err();
    assert!(error.to_string().contains("greater than zero"));
}

#[test]
fn simplify_returns_no_output_when_locked_borders_prevent_meeting_the_limit() {
    let error = simplify_glb(&grid_glb(2), 1, 1.0).unwrap_err();
    assert!(matches!(error, CoreError::OperationUnavailable(_)));
    assert!(error.to_string().contains("1-triangle limit"));
    assert!(error.to_string().contains("reached 2"));
}

#[test]
fn simplify_redistributes_the_budget_to_keep_a_constrained_primitive() {
    let mut glb = GlbFile::parse(&grid_glb(12)).unwrap();
    let mut rigid_indices = Vec::new();
    for row in (0..12).step_by(2) {
        for column in (0..12).step_by(2) {
            let first = row * 12 + column;
            rigid_indices.extend([first, first + 12, first + 1]);
        }
    }
    let binary = glb.binary.as_mut().unwrap();
    let accessor = append_index_accessor(&mut glb.document, binary, &rigid_indices).unwrap();
    glb.document["meshes"][0]["primitives"]
        .as_array_mut()
        .unwrap()
        .push(json!({"attributes": {"POSITION": 0}, "indices": accessor, "material": 0}));
    glb.document["buffers"][0]["byteLength"] = json!(binary.len());
    let original = glb.write().unwrap();

    let (output, report) = simplify_glb(&original, 90, 0.001).unwrap();
    assert_eq!(report.triangles_before, 278);
    assert!(report.triangles_after <= 90);
    assert_eq!(report.optimized_primitives, 1);
    let parsed = GlbFile::parse(&output).unwrap();
    assert_eq!(
        parsed.document["meshes"][0]["primitives"][1]["indices"],
        accessor
    );
    assert_eq!(
        inspect_asset("output.glb", &output).unwrap().metadata["triangles"],
        report.triangles_after
    );
    assert!(
        simplify_glb(&original, 1, 1.0)
            .unwrap_err()
            .to_string()
            .contains("minimum of 2")
    );
}

#[test]
fn rejects_bad_lengths_json_and_animation() {
    let mut bytes = grid_glb(2);
    bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert!(inspect_asset("bad.glb", &bytes).is_err());
    assert!(GlbFile::parse(b"glTF").is_err());
    let mut animated = GlbFile::parse(&grid_glb(2)).unwrap();
    animated.document["animations"] = json!([{}]);
    let animated_bytes = animated.write().unwrap();
    assert!(
        simplify_glb(&animated_bytes, 1, 0.1)
            .unwrap_err()
            .to_string()
            .contains("Animated")
    );
}
#[test]
fn cleanup_removes_degenerate_and_same_winding_duplicate_faces_only() {
    let original = triangle_list_glb(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
        ],
        &[
            0, 2, 1, // valid
            0, 2, 1, // duplicate same winding
            1, 2, 0, // opposite winding retained
            0, 1, 3, // exact zero-area
            0, 0, 2, // repeated index
        ],
        None,
    );
    let (cleaned, report) = cleanup_glb(&original).unwrap();
    assert_eq!(report.triangles_before, 5);
    assert_eq!(report.triangles_after, 2);
    assert_eq!(report.duplicate_triangles_removed, 1);
    assert_eq!(report.zero_area_triangles_removed, 1);
    assert_eq!(report.repeated_index_triangles_removed, 1);
    assert_eq!(report.simplified_triangles_removed, 0);
    let glb = GlbFile::parse(&cleaned).unwrap();
    let indices = read_primitive_indices(
        &glb.document,
        glb.binary.as_ref().unwrap(),
        &glb.document["meshes"][0]["primitives"][0],
    )
    .unwrap();
    assert_eq!(indices.len(), 6);
}

#[test]
fn retopology_cleanup_keeps_the_face_that_matches_its_neighbors() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let closed = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    for indices in [
        [&[0, 1, 2][..], &closed].concat(),
        [&closed[..], &[0, 1, 2]].concat(),
    ] {
        let source = triangle_list_glb(&positions, &indices, None);
        let options = crate::QuadRetopologyOptions::default();
        assert!(crate::quadriflow_preflight_glb(&source, options).is_err());
        let (cleaned, report) = cleanup_glb_with_options(
            &source,
            MeshCleanupOptions {
                for_retopology: true,
            },
        )
        .unwrap();
        assert_eq!(report.duplicate_triangles_removed, 1);
        assert_eq!(report.simplified_triangles_removed, 0);
        let (_, cleaned_indices) = extract_retopology_geometry(&cleaned).unwrap();
        assert_eq!(cleaned_indices, closed.map(u32::from));
        assert!(crate::quadriflow_preflight_glb(&cleaned, options).is_ok());
    }
}

#[test]
fn retopology_cleanup_preserves_duplicates_without_winding_evidence() {
    let source = triangle_list_glb(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[0, 1, 2, 0, 2, 1],
        None,
    );
    let (cleaned, report) = cleanup_glb_with_options(
        &source,
        MeshCleanupOptions {
            for_retopology: true,
        },
    )
    .unwrap();
    assert_eq!(report.duplicate_triangles_removed, 0);
    assert_eq!(cleaned, source);
}

#[test]
fn cleanup_simplifies_redundant_faces_without_a_triangle_target() {
    let original = grid_glb(12);
    let (output, report) = cleanup_glb(&original).unwrap();
    assert!(report.simplified_triangles_removed > 0);
    assert_eq!(
        report.triangles_after + report.simplified_triangles_removed,
        242
    );
    assert_eq!(report.modified_primitives, 1);
    let parsed = GlbFile::parse(&output).unwrap();
    let source = GlbFile::parse(&original).unwrap();
    assert_eq!(parsed.document["materials"], source.document["materials"]);
    assert_eq!(
        parsed.document["accessors"][0],
        source.document["accessors"][0]
    );
    assert_eq!(
        inspect_asset("output.glb", &output).unwrap().metadata["triangles"],
        report.triangles_after
    );
}

#[test]
fn cleanup_preserves_detail_and_skips_order_dependent_or_unmeasured_appearance() {
    let curved = tetrahedron_glb();
    let mut blended = GlbFile::parse(&grid_glb(12)).unwrap();
    blended.document["materials"][0]["alphaMode"] = json!("BLEND");
    let mut custom = GlbFile::parse(&grid_glb(12)).unwrap();
    custom.document["meshes"][0]["primitives"][0]["attributes"]["_CUSTOM"] = json!(0);
    for original in [curved, blended.write().unwrap(), custom.write().unwrap()] {
        let (output, report) = cleanup_glb(&original).unwrap();
        assert_eq!(output, original);
        assert_eq!(report.simplified_triangles_removed, 0);
        assert_eq!(report.modified_primitives, 0);
    }
}

#[test]
fn render_optimization_preserves_triangle_count_and_translucent_order() {
    let opaque = grid_glb(12);
    let (optimized, report) = optimize_render_glb(&opaque, 1.05).unwrap();
    assert_eq!(report.triangles, 242);
    assert_eq!(report.processed_primitives, 1);
    assert_eq!(report.skipped_translucent_primitives, 0);
    assert_eq!(
        inspect_asset("optimized.glb", &optimized).unwrap().metadata["triangles"],
        242
    );

    let blended = triangle_list_glb(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        &[0, 1, 2],
        Some("BLEND"),
    );
    let (unchanged, blended_report) = optimize_render_glb(&blended, 1.05).unwrap();
    assert_eq!(unchanged, blended);
    assert_eq!(blended_report.processed_primitives, 0);
    assert_eq!(blended_report.skipped_translucent_primitives, 1);
}

#[test]
fn meshopt_compression_is_required_and_reduces_a_static_glb() {
    let original = grid_glb(12);
    let (compressed, report) = compress_mesh_glb(&original).unwrap();
    assert!(compressed.len() < original.len());
    assert_eq!(
        inspect_glb(&compressed).unwrap().metadata["compressed"],
        true
    );
    assert!(
        cleanup_glb(&compressed)
            .unwrap_err()
            .to_string()
            .contains(COMPRESSED_GUIDANCE)
    );
    assert_eq!(report.extension, "KHR_meshopt_compression");
    assert!(report.extension_required);
    assert!(report.compressed_buffer_views > 0);
    let glb = GlbFile::parse(&compressed).unwrap();
    assert_eq!(glb.document["buffers"].as_array().unwrap().len(), 2);
    let buffers = array(&glb.document, "buffers");
    let fallback_buffer = &buffers[1];
    assert!(fallback_buffer.get("uri").is_none());
    assert_eq!(
        fallback_buffer["extensions"]["KHR_meshopt_compression"]["fallback"].as_bool(),
        Some(true)
    );
    let compressed_views = array(&glb.document, "bufferViews");
    let mut fallback_view_end = 0u64;
    for view in compressed_views {
        if view.get("buffer").and_then(Value::as_u64) == Some(1) {
            assert!(
                view.get("extensions")
                    .and_then(|extensions| extensions.get("KHR_meshopt_compression"))
                    .is_some(),
                "every fallback bufferView must have a compressed representation"
            );
            let end =
                view["byteOffset"].as_u64().unwrap_or(0) + view["byteLength"].as_u64().unwrap();
            fallback_view_end = fallback_view_end.max(end);
        }
    }
    assert!(fallback_buffer["byteLength"].as_u64().unwrap() >= fallback_view_end);
    assert!(
        array(&glb.document, "extensionsRequired")
            .iter()
            .any(|extension| extension.as_str() == Some("KHR_meshopt_compression"))
    );
    let original_glb = GlbFile::parse(&original).unwrap();
    let original_binary = original_glb.binary.as_ref().unwrap();
    let original_indices = read_primitive_indices(
        &original_glb.document,
        original_binary,
        &original_glb.document["meshes"][0]["primitives"][0],
    )
    .unwrap();
    let compressed_views = array(&glb.document, "bufferViews")
        .iter()
        .enumerate()
        .filter_map(|(view_index, view)| {
            Some((
                view_index,
                view.get("extensions")?.get("KHR_meshopt_compression")?,
            ))
        })
        .collect::<Vec<_>>();
    assert!(!compressed_views.is_empty());
    for (view_index, extension) in compressed_views {
        let start = extension["byteOffset"].as_u64().unwrap() as usize;
        let length = extension["byteLength"].as_u64().unwrap() as usize;
        let compressed_data = &glb.binary.as_ref().unwrap()[start..start + length];
        let count = extension["count"].as_u64().unwrap() as usize;
        match extension["mode"].as_str().unwrap() {
            "ATTRIBUTES" => {
                assert_eq!(extension["byteStride"].as_u64(), Some(12));
                let decoded =
                    meshopt::decode_vertex_buffer::<[u8; 12]>(compressed_data, count).unwrap();
                let source =
                    buffer_view_range(&original_glb.document, view_index, original_binary.len())
                        .unwrap();
                let decoded_bytes = decoded
                    .iter()
                    .flat_map(|record| record.iter().copied())
                    .collect::<Vec<_>>();
                assert_eq!(decoded_bytes, original_binary[source]);
            }
            "TRIANGLES" => {
                let decoded = match extension["byteStride"].as_u64().unwrap() {
                    2 => meshopt::decode_index_buffer::<u16>(compressed_data, count)
                        .unwrap()
                        .into_iter()
                        .map(u32::from)
                        .collect::<Vec<_>>(),
                    4 => meshopt::decode_index_buffer::<u32>(compressed_data, count).unwrap(),
                    stride => panic!("unexpected meshopt index stride {stride}"),
                };
                assert_eq!(decoded, original_indices);
            }
            mode => panic!("unexpected meshopt compression mode {mode}"),
        }
    }
}

#[test]
fn compression_rejects_a_payload_too_small_to_save_space() {
    let original = grid_glb(2);
    assert!(compress_mesh_glb(&original).is_err());
}

#[test]
fn blender_export_reconstructs_meshopt_views_without_changing_accessors() {
    let original = grid_glb(12);
    assert_eq!(prepare_blender_glb(original.clone()).unwrap(), original);
    let (compressed, _) = compress_mesh_glb(&original).unwrap();
    let restored = prepare_blender_glb(compressed).unwrap();
    let original = GlbFile::parse(&original).unwrap();
    let restored = GlbFile::parse(&restored).unwrap();
    assert!(restored.document.get("extensionsRequired").is_none());
    assert_eq!(array(&restored.document, "buffers").len(), 1);
    assert_eq!(
        original.document["accessors"],
        restored.document["accessors"]
    );
    assert_eq!(original.document["meshes"], restored.document["meshes"]);
    let original_bytes = original.binary.unwrap();
    let restored_bytes = restored.binary.unwrap();
    for index in 0..array(&original.document, "bufferViews").len() {
        let original_range =
            buffer_view_range(&original.document, index, original_bytes.len()).unwrap();
        let restored_range =
            buffer_view_range(&restored.document, index, restored_bytes.len()).unwrap();
        assert_eq!(
            original_bytes[original_range],
            restored_bytes[restored_range]
        );
    }
}

#[test]
fn blender_export_rejects_external_references_and_invalid_meshopt_sizes() {
    let original = grid_glb(12);
    let mut glb = GlbFile::parse(&original).unwrap();
    glb.document["images"] = json!([{"uri": "../outside.png"}]);
    assert!(matches!(
        prepare_blender_glb(glb.write().unwrap()),
        Err(CoreError::OperationUnavailable(_)),
    ));
    let (compressed, _) = compress_mesh_glb(&original).unwrap();
    let mut glb = GlbFile::parse(&compressed).unwrap();
    let view = glb.document["bufferViews"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|view| view["extensions"].get("KHR_meshopt_compression").is_some())
        .unwrap();
    view["extensions"]["KHR_meshopt_compression"]["count"] = json!(u64::MAX);
    assert!(matches!(
        prepare_blender_glb(glb.write().unwrap()),
        Err(CoreError::InvalidInput(_)),
    ));
    let mut glb = GlbFile::parse(&compressed).unwrap();
    glb.document["bufferViews"][0]["byteLength"] = json!(MAX_ASSET_BYTES + 1);
    assert!(matches!(
        prepare_blender_glb(glb.write().unwrap()),
        Err(CoreError::OperationUnavailable(_)),
    ));
}

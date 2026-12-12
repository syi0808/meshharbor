use super::{
    AtlasBakeError, AtlasBakeOptions, bake_glb, bake_normal_ray_projected_mesh,
    bake_projected_mesh, encode_projected_mesh_glb, extract_projection_source_mesh,
    extract_texture_rebake_source, project_point_to_surface,
};
use serde_json::{Value, json};

const BASE_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0,
    0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 218, 99, 252, 47, 199, 245, 159, 129,
    129, 129, 129, 137, 1, 10, 0, 33, 141, 2, 42, 48, 155, 50, 207, 0, 0, 0, 0, 73, 69, 78, 68,
    174, 66, 96, 130,
];
const MR_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0,
    0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 218, 99, 100, 104, 248, 255, 159,
    129, 129, 129, 129, 137, 1, 10, 0, 37, 25, 2, 130, 79, 188, 53, 61, 0, 0, 0, 0, 73, 69, 78, 68,
    174, 66, 96, 130,
];

fn append_view(
    binary: &mut Vec<u8>,
    views: &mut Vec<Value>,
    bytes: &[u8],
    target: Option<u64>,
) -> usize {
    while !binary.len().is_multiple_of(4) {
        binary.push(0);
    }
    let offset = binary.len();
    binary.extend_from_slice(bytes);
    let mut view = json!({ "buffer": 0, "byteOffset": offset, "byteLength": bytes.len() });
    if let Some(target) = target {
        view["target"] = json!(target);
    }
    let index = views.len();
    views.push(view);
    index
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn opposing_shell_fixture() -> Vec<u8> {
    let mut glb = super::Glb::parse(&fixture(false, false, false)).unwrap();
    let positions = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.01, 1.0, 0.0,
        0.01, 1.0, 1.0, 0.01, 0.0, 1.0, 0.01,
    ];
    let normals = [
        0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0,
    ];
    let uv = [
        0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
    ];
    let indices = [0u16, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6];
    let pos_view = super::append_view(
        &mut glb.document,
        &mut glb.binary,
        &floats(&positions),
        Some(34962),
    )
    .unwrap();
    let normal_view = super::append_view(
        &mut glb.document,
        &mut glb.binary,
        &floats(&normals),
        Some(34962),
    )
    .unwrap();
    let uv_view = super::append_view(
        &mut glb.document,
        &mut glb.binary,
        &floats(&uv),
        Some(34962),
    )
    .unwrap();
    let index_bytes: Vec<u8> = indices
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let index_view = super::append_view(
        &mut glb.document,
        &mut glb.binary,
        &index_bytes,
        Some(34963),
    )
    .unwrap();
    for (accessor, view, count) in [
        (0, pos_view, 8),
        (1, normal_view, 8),
        (2, uv_view, 8),
        (3, index_view, 12),
    ] {
        glb.document["accessors"][accessor]["bufferView"] = json!(view);
        glb.document["accessors"][accessor]["count"] = json!(count);
    }
    glb.document["buffers"][0]["byteLength"] = json!(glb.binary.len());
    glb.write().unwrap()
}

#[test]
fn texture_rebake_accepts_base_only_without_relaxing_native_projection() {
    let bytes = fixture(false, false, false);
    let (_, has_mr) = extract_texture_rebake_source(&bytes).unwrap();
    assert!(has_mr);
    let mut glb = super::Glb::parse(&bytes).unwrap();
    glb.document["materials"][0]["pbrMetallicRoughness"]
        .as_object_mut()
        .unwrap()
        .remove("metallicRoughnessTexture");
    glb.document["images"].as_array_mut().unwrap().truncate(1);
    glb.document["textures"].as_array_mut().unwrap().truncate(1);
    glb.document["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] = json!(0.75);
    glb.document["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.625);
    let base_only = glb.write().unwrap();
    let (mesh, has_mr) = extract_texture_rebake_source(&base_only).unwrap();
    assert_eq!(mesh.indices.len(), 6);
    assert!(!has_mr);
    assert!(extract_projection_source_mesh(&base_only).is_err());
    assert!(bake_glb(&base_only, AtlasBakeOptions::default()).is_err());

    let normals = vec![[0.0, 0.0, 1.0]; mesh.positions.len()];
    let positioned = mesh
        .positions
        .iter()
        .map(|[x, y, _]| [*x, *y, 0.01])
        .collect::<Vec<_>>();
    let options = AtlasBakeOptions {
        resolution: 128,
        padding: 4,
    };
    let bake = bake_normal_ray_projected_mesh(
        &base_only,
        &positioned,
        &normals,
        &mesh.indices,
        options,
        0.03,
    )
    .unwrap();
    assert_eq!(
        (bake.report.atlas_width, bake.report.atlas_height),
        (128, 128)
    );
    assert_eq!(bake.report.projection_coverage, 1.0);
    assert!((bake.report.maximum_projection_distance - 0.01).abs() < 1e-5);
    assert_eq!(bake.report.projection_infilled_texels, Some(0));
    assert!(bake.metallic_roughness_png.is_empty());
    let output = encode_projected_mesh_glb(&bake).unwrap();
    assert!(!extract_texture_rebake_source(&output).unwrap().1);
    let material =
        &super::Glb::parse(&output).unwrap().document["materials"][0]["pbrMetallicRoughness"];
    assert_eq!(material["metallicFactor"], 0.75);
    assert_eq!(material["roughnessFactor"], 0.625);

    let with_mr =
        bake_normal_ray_projected_mesh(&bytes, &positioned, &normals, &mesh.indices, options, 0.03)
            .unwrap();
    assert!(
        extract_texture_rebake_source(&encode_projected_mesh_glb(&with_mr).unwrap())
            .unwrap()
            .1
    );

    glb.document["images"]
        .as_array_mut()
        .unwrap()
        .push(json!({"uri": "external.png"}));
    assert!(extract_texture_rebake_source(&glb.write().unwrap()).is_err());
}

#[test]
fn normal_ray_does_not_borrow_color_from_a_laterally_displaced_surface() {
    let source = fixture(false, false, false);
    let target = [
        [1.01, 0.25, 0.0],
        [1.03, 0.25, 0.0],
        [1.03, 0.27, 0.0],
        [1.01, 0.27, 0.0],
    ];
    let normals = [[0.0, 0.0, 1.0]; 4];
    let indices = [0, 1, 2, 0, 2, 3];
    let options = AtlasBakeOptions {
        resolution: 128,
        padding: 4,
    };
    let nearest = bake_projected_mesh(&source, &target, &normals, &indices, options, 0.03).unwrap();
    assert_eq!(nearest.report.projection_coverage, 1.0);
    let error = bake_normal_ray_projected_mesh(&source, &target, &normals, &indices, options, 0.03)
        .unwrap_err();
    let AtlasBakeError::Native(message) = error else {
        panic!("expected native projection failure, got {error}")
    };
    let (projected, attempted) = projection_failure_counts(&message);
    assert_eq!(projected, 0);
    assert_eq!(projection_failure_count(&message, "no-hit="), attempted);
}

#[test]
fn normal_ray_reports_unfilled_islands_even_when_direct_coverage_passes() {
    let source = fixture(false, false, false);
    // A small disconnected chart lies entirely beyond the ray distance limit.
    let target = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.1],
        [0.2, 0.0, 0.1],
        [0.0, 0.2, 0.1],
    ];
    let error = bake_normal_ray_projected_mesh(
        &source,
        &target,
        &[[0.0, 0.0, 1.0]; 7],
        &[0, 1, 2, 0, 2, 3, 4, 5, 6],
        AtlasBakeOptions {
            resolution: 256,
            padding: 4,
        },
        0.03,
    )
    .unwrap_err();
    let AtlasBakeError::Native(message) = error else {
        panic!("expected native projection failure, got {error}")
    };
    let (projected, attempted) = projection_failure_counts(&message);
    let unfilled = projection_failure_count(&message, "unfilled=");
    assert!(projected * 100 >= attempted * 95);
    assert!(unfilled * 200 > attempted);
    assert_eq!(projection_failure_count(&message, "infilled="), 0);
    assert_eq!(projected + unfilled, attempted);
}

#[test]
fn normal_ray_rejects_a_close_opposing_surface() {
    let source = opposing_shell_fixture();
    let target = [
        [0.1, 0.1, 0.005],
        [0.9, 0.1, 0.005],
        [0.9, 0.9, 0.005],
        [0.1, 0.9, 0.005],
    ];
    let error = bake_normal_ray_projected_mesh(
        &source,
        &target,
        &[[0.0, 0.0, 1.0]; 4],
        &[0, 1, 2, 0, 2, 3],
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
        0.03,
    )
    .unwrap_err();
    let AtlasBakeError::Native(message) = error else {
        panic!("expected native projection failure, got {error}")
    };
    let (projected, attempted) = projection_failure_counts(&message);
    assert_eq!(projected, 0);
    assert!(attempted > 0);
    assert_eq!(projection_failure_count(&message, "ambiguous="), attempted);
}

#[test]
fn surface_projection_reports_barycentrics_distance_and_ambiguity() {
    let verts = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let hit =
        project_point_to_surface([0.25, 0.25, 0.1], [0., 0., 1.], &verts, &[0, 1, 2], 0.2).unwrap();
    assert_eq!(hit.triangle, 0);
    assert!((hit.distance - 0.1).abs() < 1e-5);
    assert!((hit.barycentric[0] - 0.5).abs() < 1e-5);
    assert!(!hit.ambiguous);
    assert!(
        project_point_to_surface([0.25, 0.25, 0.3], [0., 0., 1.], &verts, &[0, 1, 2], 0.2).is_err()
    );
    assert!(
        project_point_to_surface([0.25, 0.25, 0.1], [0., 0., -1.], &verts, &[0, 1, 2], 0.2)
            .is_err()
    );
}

#[test]
fn surface_projection_marks_close_opposing_shells_ambiguous() {
    let verts = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 0.01],
        [0., 1., 0.01],
        [1., 0., 0.01],
    ];
    let hit = project_point_to_surface(
        [0.25, 0.25, 0.005],
        [0., 0., 1.],
        &verts,
        &[0, 1, 2, 3, 4, 5],
        0.1,
    )
    .unwrap();
    assert!(hit.ambiguous);
}

fn fixture(with_tangent: bool, with_normal_map: bool, with_color: bool) -> Vec<u8> {
    let mut binary = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let positions = [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let normals = [
        0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ];
    let uv = [0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let pos_view = append_view(&mut binary, &mut views, &floats(&positions), Some(34962));
    accessors.push(json!({"bufferView":pos_view,"componentType":5126,"count":4,"type":"VEC3"}));
    let normal_view = append_view(&mut binary, &mut views, &floats(&normals), Some(34962));
    accessors.push(json!({"bufferView":normal_view,"componentType":5126,"count":4,"type":"VEC3"}));
    let uv_view = append_view(&mut binary, &mut views, &floats(&uv), Some(34962));
    accessors.push(json!({"bufferView":uv_view,"componentType":5126,"count":4,"type":"VEC2"}));
    let index_bytes: Vec<u8> = [0u16, 1, 2, 0, 2, 3]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let index_view = append_view(&mut binary, &mut views, &index_bytes, Some(34963));
    accessors.push(json!({"bufferView":index_view,"componentType":5123,"count":6,"type":"SCALAR"}));
    let tangent_accessor = if with_tangent {
        let tangent = [
            1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let view = append_view(&mut binary, &mut views, &floats(&tangent), Some(34962));
        accessors.push(json!({"bufferView":view,"componentType":5126,"count":4,"type":"VEC4"}));
        Some(accessors.len() - 1)
    } else {
        None
    };
    let color_accessor = if with_color {
        let color = [
            1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let view = append_view(&mut binary, &mut views, &floats(&color), Some(34962));
        accessors.push(json!({"bufferView":view,"componentType":5126,"count":4,"type":"VEC4"}));
        Some(accessors.len() - 1)
    } else {
        None
    };
    let base_view = append_view(&mut binary, &mut views, BASE_PNG, None);
    let mr_view = append_view(&mut binary, &mut views, MR_PNG, None);
    let mut attributes = json!({"POSITION":0,"NORMAL":1,"TEXCOORD_0":2});
    if let Some(index) = tangent_accessor {
        attributes["TANGENT"] = json!(index);
    }
    if let Some(index) = color_accessor {
        attributes["COLOR_0"] = json!(index);
    }
    let mut material = json!({"pbrMetallicRoughness": {
        "baseColorTexture": {"index":0},
        "metallicRoughnessTexture": {"index":1}
    }});
    if with_normal_map {
        material["normalTexture"] = json!({"index": 99});
    }
    let document = json!({
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":views,
        "accessors":accessors,
        "images":[{"bufferView":base_view,"mimeType":"image/png"},{"bufferView":mr_view,"mimeType":"image/png"}],
        "textures":[{"source":0},{"source":1}],
        "materials":[material],
        "meshes":[{"primitives":[{"attributes":attributes,"indices":3,"material":0}]}],
        "nodes":[{"mesh":0}],
        "scenes":[{"nodes":[0]}],
        "scene":0
    });
    super::Glb {
        document,
        binary,
        other_chunks: Vec::new(),
    }
    .write()
    .unwrap()
}

#[test]
fn rebake_preserves_small_surfaces_and_reports_only_zero_area_triangles_removed() {
    let mut glb = super::Glb::parse(&fixture(false, false, false)).unwrap();
    let positions = [
        0.0,
        0.0,
        f32::MAX,
        0.00001,
        0.0,
        f32::MAX,
        0.00001,
        0.00001,
        f32::MAX,
        0.0,
        0.00001,
        f32::MAX,
    ];
    glb.binary[..48].copy_from_slice(&floats(&positions));
    let index_bytes: Vec<_> = [0u16, 1, 2, 0, 2, 3, 0, 0, 1]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let view = super::append_view(
        &mut glb.document,
        &mut glb.binary,
        &index_bytes,
        Some(34963),
    )
    .unwrap();
    glb.document["accessors"][3]["bufferView"] = json!(view);
    glb.document["accessors"][3]["count"] = json!(9);
    glb.document["buffers"][0]["byteLength"] = json!(glb.binary.len());
    let (output, report) = bake_glb(
        &glb.write().unwrap(),
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
    )
    .unwrap();
    assert_eq!(report.source_triangles, 3);
    assert_eq!(report.output_triangles, 2);
    assert_eq!(report.zero_area_triangles_removed, 1);
    assert!(report.covered_texels > 0);
    let result = super::Glb::parse(&output).unwrap();
    let position_accessor = result.document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .unwrap() as usize;
    let output_positions = super::decode_vec3(
        &super::read_accessor(&result.document, &result.binary, position_accessor)
            .unwrap()
            .bytes,
    )
    .unwrap();
    assert!(output_positions.iter().all(|position| {
        positions
            .chunks_exact(3)
            .any(|original| original == position)
    }));

    let mut only_degenerate = glb;
    only_degenerate.binary[..48].fill(0);
    assert!(
        bake_glb(
            &only_degenerate.write().unwrap(),
            AtlasBakeOptions::default()
        )
        .unwrap_err()
        .to_string()
        .contains("non-zero-area")
    );
}

#[test]
fn projected_bake_reunwraps_target_and_reports_full_coverage() {
    let source = fixture(false, false, false);
    let source_mesh = extract_projection_source_mesh(&source).unwrap();
    assert_eq!(source_mesh.positions.len(), 4);
    assert_eq!(source_mesh.indices.len(), 6);
    let normals = [[0.0, 0.0, 1.0]; 4];
    let baked = bake_projected_mesh(
        &source,
        &source_mesh.positions,
        &normals,
        &source_mesh.indices,
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
        0.02,
    )
    .unwrap();
    assert_eq!(baked.positions.len(), baked.uv.len());
    assert_eq!(baked.positions.len(), baked.normals.len());
    assert_eq!(baked.indices.len(), 6);
    assert!(baked.report.projection_coverage >= 0.995);
    assert_eq!(baked.report.ambiguous_texels, 0);
    assert!(baked.report.maximum_projection_distance <= baked.report.projection_distance_limit);
    assert!(baked.base_color_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(
        baked
            .metallic_roughness_png
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );
    let preview = encode_projected_mesh_glb(&baked).unwrap();
    let preview_glb = super::Glb::parse(&preview).unwrap();
    assert_eq!(preview_glb.document["images"].as_array().unwrap().len(), 2);
    assert_eq!(
        preview_glb.document["textures"].as_array().unwrap().len(),
        2
    );
    assert_eq!(
        preview_glb.document["meshes"][0]["primitives"][0]["mode"],
        4
    );
}

#[test]
fn projected_bake_fails_closed_when_target_exceeds_distance_gate() {
    let source = fixture(false, false, false);
    let target_positions = [
        [0.0, 0.0, 0.2],
        [1.0, 0.0, 0.2],
        [1.0, 1.0, 0.2],
        [0.0, 1.0, 0.2],
    ];
    let target_normals = [[0.0, 0.0, 1.0]; 4];
    let error = bake_projected_mesh(
        &source,
        &target_positions,
        &target_normals,
        &[0, 1, 2, 0, 2, 3],
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
        0.02,
    )
    .unwrap_err();
    let AtlasBakeError::Native(message) = error else {
        panic!("expected native coverage rejection, got {error}");
    };
    assert!(message.contains("coverage is below the configured safety threshold"));
    let (projected, attempted) = projection_failure_counts(&message);
    assert!(attempted > 0);
    assert_eq!(projected, 0);
    assert_eq!(projection_failure_count(&message, "ambiguous="), 0);
    assert_eq!(projection_failure_count(&message, "no-hit="), attempted);
    assert_eq!(projection_failure_count(&message, "backface="), 0);
}

#[test]
fn projected_bake_rejects_ambiguous_opposing_thin_shells() {
    let source = opposing_shell_fixture();
    let target_positions = [
        [0.0, 0.0, 0.005],
        [1.0, 0.0, 0.005],
        [1.0, 1.0, 0.005],
        [0.0, 1.0, 0.005],
    ];
    let target_normals = [[0.0, 0.0, 1.0]; 4];
    let error = bake_projected_mesh(
        &source,
        &target_positions,
        &target_normals,
        &[0, 1, 2, 0, 2, 3],
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
        0.02,
    )
    .unwrap_err();
    let AtlasBakeError::Native(message) = error else {
        panic!("expected native ambiguity rejection, got {error}");
    };
    assert!(message.contains("ambiguous opposing surfaces"));
    let (projected, attempted) = projection_failure_counts(&message);
    let ambiguous = projection_failure_count(&message, "ambiguous=");
    assert!(ambiguous > 0);
    assert_eq!(
        projected
            + ambiguous
            + projection_failure_count(&message, "no-normal=")
            + projection_failure_count(&message, "no-hit=")
            + projection_failure_count(&message, "backface="),
        attempted
    );
}

fn projection_failure_count(message: &str, key: &str) -> u64 {
    message
        .split_once(key)
        .unwrap_or_else(|| panic!("missing {key} in: {message}"))
        .1
        .split([',', ']'])
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn projection_failure_counts(message: &str) -> (u64, u64) {
    let (projected, attempted) = message
        .split_once("[projected=")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0
        .split_once('/')
        .unwrap();
    (projected.parse().unwrap(), attempted.parse().unwrap())
}

#[test]
fn projected_source_rejects_non_transferable_attributes() {
    let source_with_color = fixture(false, false, true);
    assert!(extract_projection_source_mesh(&source_with_color).is_err());
    let source_with_normal_map = fixture(false, true, false);
    assert!(extract_projection_source_mesh(&source_with_normal_map).is_err());
}

#[test]
fn atlas_rebakes_textures_and_preserves_non_uv_vertex_streams() {
    let input = fixture(false, false, true);
    let (output, report) = bake_glb(
        &input,
        AtlasBakeOptions {
            resolution: 128,
            padding: 4,
        },
    )
    .unwrap();
    assert_eq!(report.source_triangles, 2);
    assert_eq!(report.output_triangles, 2);
    assert_eq!(report.chart_count, 1);
    assert!(report.preserved_attributes.contains(&"COLOR_0".to_owned()));
    assert!(report.covered_texels > 0);

    let glb = super::Glb::parse(&output).unwrap();
    assert_eq!(glb.document["images"].as_array().unwrap().len(), 4);
    assert_eq!(glb.document["textures"].as_array().unwrap().len(), 4);
    let primitive = &glb.document["meshes"][0]["primitives"][0];
    let color_accessor = primitive["attributes"]["COLOR_0"].as_u64().unwrap() as usize;
    let colors = super::read_accessor(&glb.document, &glb.binary, color_accessor).unwrap();
    assert_eq!(colors.count, report.output_vertices as usize);
    let expected = floats(&[
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ]);
    let color_values: Vec<[u8; 16]> = colors
        .bytes
        .chunks_exact(16)
        .map(|bytes| bytes.try_into().unwrap())
        .collect();
    let expected_values: Vec<[u8; 16]> = expected
        .chunks_exact(16)
        .map(|bytes| bytes.try_into().unwrap())
        .collect();
    assert_eq!(color_values.len(), 4);
    for color in color_values {
        assert!(expected_values.contains(&color));
    }

    let base_texture = primitive["material"].as_u64().unwrap() as usize;
    assert_eq!(base_texture, 0);
    let material = &glb.document["materials"][0];
    let new_base_texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        .as_u64()
        .unwrap() as usize;
    let new_base_image = glb.document["textures"][new_base_texture]["source"]
        .as_u64()
        .unwrap() as usize;
    let new_base_view = glb.document["images"][new_base_image]["bufferView"]
        .as_u64()
        .unwrap() as usize;
    let (start, length, _) = super::view_range(&glb.document, &glb.binary, new_base_view).unwrap();
    assert!(glb.binary[start..start + length].starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn refuses_stale_tangents_and_unbaked_material_maps() {
    assert!(matches!(
        bake_glb(&fixture(true, false, false), AtlasBakeOptions::default()),
        Err(AtlasBakeError::Unsupported(_))
    ));
    assert!(matches!(
        bake_glb(&fixture(false, true, false), AtlasBakeOptions::default()),
        Err(AtlasBakeError::Unsupported(_))
    ));
}

#[test]
fn refuses_unsafe_resolution_and_malformed_glb() {
    assert!(matches!(
        bake_glb(
            &fixture(false, false, false),
            AtlasBakeOptions {
                resolution: 8192,
                padding: 4
            }
        ),
        Err(AtlasBakeError::InvalidInput(_))
    ));
    assert!(matches!(
        bake_glb(b"not a GLB", AtlasBakeOptions::default()),
        Err(AtlasBakeError::InvalidInput(_))
    ));
}

#[test]
fn atlas_options_deserialize_to_safe_defaults_and_reject_unknown_fields() {
    let options: AtlasBakeOptions = serde_json::from_value(json!({})).unwrap();
    assert_eq!(options, AtlasBakeOptions::default());
    assert!(serde_json::from_value::<AtlasBakeOptions>(json!({"quality": 2})).is_err());
}

#[test]
fn projection_reads_same_source_through_transform_free_parents() {
    let flat = fixture(false, false, false);
    let mut wrapped = super::Glb::parse(&flat).unwrap();
    wrapped.document["nodes"] = json!([
        {"mesh": 0},
        {"children": [0], "name": "geometry container"},
        {"children": [1], "name": "world"}
    ]);
    wrapped.document["scenes"][0]["nodes"] = json!([2]);
    let wrapped = wrapped.write().unwrap();
    let flat_source = extract_projection_source_mesh(&flat).unwrap();
    let wrapped_source = extract_projection_source_mesh(&wrapped).unwrap();
    assert_eq!(flat_source.positions, wrapped_source.positions);
    assert_eq!(flat_source.uv, wrapped_source.uv);
    assert_eq!(flat_source.indices, wrapped_source.indices);
}

#[test]
fn projection_rejects_unreachable_branched_transformed_and_cyclic_scenes() {
    let unsafe_scenes = [
        (
            json!([{"translation": [1, 0, 0], "children": [1]}, {"mesh": 0}]),
            json!([0]),
        ),
        (
            json!([{"extensions": {"KHR_lights_punctual": {"light": 0}}, "children": [1]}, {"mesh": 0}]),
            json!([0]),
        ),
        (json!([{"children": [1, 2]}, {"mesh": 0}, {}]), json!([0])),
        (json!([{"children": [1]}, {"mesh": 0}, {}]), json!([0])),
        (
            json!([{"children": [1]}, {"children": [0]}, {"mesh": 0}]),
            json!([0]),
        ),
        (json!([{"children": [9]}, {"mesh": 0}]), json!([0])),
        (
            json!([{"mesh": 0, "children": [1]}, {"children": [0]}]),
            json!([0]),
        ),
        (json!([{"mesh": 0, "children": null}]), json!([0])),
        (json!([{"mesh": 0}, {}]), json!([0, 1])),
    ];
    for (nodes, roots) in unsafe_scenes {
        let mut glb = super::Glb::parse(&fixture(false, false, false)).unwrap();
        glb.document["nodes"] = nodes.clone();
        glb.document["scenes"][0]["nodes"] = roots.clone();
        assert!(
            extract_projection_source_mesh(&glb.write().unwrap()).is_err(),
            "unsupported hierarchy was accepted: {nodes} and roots {roots}"
        );
    }
}

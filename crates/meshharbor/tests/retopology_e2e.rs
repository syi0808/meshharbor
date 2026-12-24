//! Runs the built-in QuadriFlow solver in its worker process, as the engine does.

use std::{
    f32::consts::TAU,
    fs::{self, File},
    path::Path,
    process::{Command, Output, Stdio},
};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

const CUBE: &str = include_str!("../../core/tests/fixtures/quadriflow_cube_triangles.obj");
// 2x2 images, one orange and one blue.
const BASE_COLOR_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFElEQVR42mP8L8f1n4GBgYGJAQoAIY0CKjCbMs8AAAAASUVORK5CYII=";
const METALLIC_ROUGHNESS_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFElEQVR42mNkaPj/n4GBgYGJAQoAJRkCgk+8NT0AAAAASUVORK5CYII=";

fn meshharbor() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_meshharbor"));
    command.stdin(Stdio::null());
    command
}

fn local(root: &Path, args: &[&str]) -> Value {
    let output = meshharbor()
        .arg("--data-dir")
        .arg(root.join("store"))
        .arg("local")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Gives the worker a request of our own, which the engine would have checked before.
fn worker(root: &Path, positions: &[[f32; 3]], indices: &[u32], target_quads: u32) -> Output {
    let request = root.join("request.json");
    let document = json!({
        "protocol_version": 1,
        "positions": positions,
        "indices": indices,
        "options": {"target_edge_ratio": 0.25},
    });
    fs::write(&request, document.to_string()).unwrap();
    meshharbor()
        .args(["--internal-quadriflow-worker", &target_quads.to_string()])
        .current_dir(root)
        .stdin(File::open(request).unwrap())
        .output()
        .unwrap()
}

fn cube() -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for line in CUBE.lines() {
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("v") => positions.push(std::array::from_fn(|_| {
                fields.next().unwrap().parse().unwrap()
            })),
            Some("f") => indices.extend(fields.map(|field| field.parse::<u32>().unwrap() - 1)),
            _ => {}
        }
    }
    (positions, indices)
}

/// The cube as a GLB. The textured one has a UV seam around its first side.
fn cube_glb(textured: bool) -> Vec<u8> {
    let (mut positions, mut indices) = cube();
    if textured {
        positions.extend_from_within(..4);
        indices[..6].iter_mut().for_each(|index| *index += 8);
    }
    let vertices = positions.len();
    let mut binary = Vec::new();
    let mut views = Vec::new();
    let mut add_view = |bytes: &[u8]| {
        binary.resize(binary.len().next_multiple_of(4), 0);
        views.push(json!({"buffer": 0, "byteOffset": binary.len(), "byteLength": bytes.len()}));
        binary.extend_from_slice(bytes);
        views.len() - 1
    };
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().copied().flat_map(f32::to_le_bytes).collect() };

    let faces: Vec<u8> = indices.iter().copied().flat_map(u32::to_le_bytes).collect();
    let mut accessors = vec![
        json!({
            "bufferView": add_view(&floats(positions.as_flattened())), "componentType": 5126,
            "count": vertices, "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1],
        }),
        json!({
            "bufferView": add_view(&faces), "componentType": 5125,
            "count": indices.len(), "type": "SCALAR",
        }),
    ];
    let mut primitive = json!({"attributes": {"POSITION": 0}, "indices": 1});
    let mut document = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
    });
    if textured {
        let normals: Vec<f32> = positions
            .iter()
            .flatten()
            .map(|axis| axis / 3_f32.sqrt())
            .collect();
        let uvs: Vec<f32> = positions
            .iter()
            .enumerate()
            .flat_map(|(index, [x, y, z])| {
                [
                    (x + 2.0 * y + 3.0 * z + 6.0) / 12.0,
                    (2.0 * x - 3.0 * y + z + 6.0) / 12.0,
                ]
                .map(|value| if index < 8 { value } else { 0.1 + 0.8 * value })
            })
            .collect();
        for (name, kind, values) in [("NORMAL", "VEC3", normals), ("TEXCOORD_0", "VEC2", uvs)] {
            primitive["attributes"][name] = accessors.len().into();
            accessors.push(json!({
                "bufferView": add_view(&floats(&values)), "componentType": 5126,
                "count": vertices, "type": kind,
            }));
        }
        primitive["material"] = 0.into();
        document["images"] = [BASE_COLOR_PNG, METALLIC_ROUGHNESS_PNG]
            .map(|png| {
                let view = add_view(&STANDARD.decode(png).unwrap());
                json!({"bufferView": view, "mimeType": "image/png"})
            })
            .into();
        document["textures"] = json!([{"source": 0}, {"source": 1}]);
        document["materials"] = json!([{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1},
        }}]);
    }
    binary.resize(binary.len().next_multiple_of(4), 0);
    document["meshes"] = json!([{"primitives": [primitive]}]);
    document["accessors"] = accessors.into();
    document["bufferViews"] = views.into();
    document["buffers"] = json!([{"byteLength": binary.len()}]);

    let mut text = document.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut glb = b"glTF".to_vec();
    for word in [2, 28 + text.len() + binary.len(), text.len()] {
        glb.extend((word as u32).to_le_bytes());
    }
    glb.extend(b"JSON");
    glb.extend(&text);
    glb.extend((binary.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(&binary);
    glb
}

#[test]
fn retopologizes_a_cube_and_a_textured_cube() {
    let root = tempfile::tempdir().unwrap();
    for textured in [false, true] {
        let [source, preview, quads] = ["source.glb", "preview.glb", "quads.obj"]
            .map(|name| root.path().join(format!("{textured}-{name}")));
        fs::write(&source, cube_glb(textured)).unwrap();
        let asset = local(root.path(), &["import", source.to_str().unwrap()]);
        let mut args = vec![
            "process-mesh",
            asset["id"].as_str().unwrap(),
            "--operation",
            "mesh.retopology",
            "--output",
            preview.to_str().unwrap(),
            "--quad-output",
            quads.to_str().unwrap(),
        ];
        // The other cube lets QuadriFlow choose the density.
        if textured {
            args.extend(["--target-quads", "384"]);
        }
        let result = local(root.path(), &args);

        let report = &result["report"];
        let quads = fs::read_to_string(quads).unwrap();
        let faces: Vec<_> = quads
            .lines()
            .filter(|line| line.starts_with("f "))
            .collect();
        assert!(!faces.is_empty());
        assert!(faces.iter().all(|face| face.split(' ').count() == 5));
        assert_eq!(report["output_quads"], faces.len());
        assert_eq!(&fs::read(preview).unwrap()[..4], b"glTF");
        if textured {
            assert!((300..=460).contains(&faces.len()), "{} quads", faces.len());
            let coverage = &report["appearance_projection"]["projection_coverage"];
            assert!(coverage.as_f64().unwrap() >= 0.995, "{coverage}");
        }
    }
}

#[test]
fn worker_checks_its_input_itself() {
    let root = tempfile::tempdir().unwrap();
    let open = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let output = worker(root.path(), &open, &[0, 1, 2], 12);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("closed, watertight"));
    assert!(!root.path().join("output.obj").exists());
}

/// The solver used to run until the time limit when no quad was left to solve for.
#[test]
fn a_target_that_leaves_no_quads_fails_at_once() {
    const RINGS: u32 = 48;
    const SIDES: u32 = 24;
    let root = tempfile::tempdir().unwrap();
    let mut torus = Vec::new();
    let mut indices = Vec::new();
    for ring in 0..RINGS {
        for side in 0..SIDES {
            let around = TAU * ring as f32 / RINGS as f32;
            let across = TAU * side as f32 / SIDES as f32;
            let radius = 1.0 + 0.4 * across.cos();
            torus.push([
                radius * around.cos(),
                radius * around.sin(),
                0.4 * across.sin(),
            ]);
            let next = (ring + 1) % RINGS * SIDES;
            let [a, b] = [ring * SIDES + side, next + side];
            let [d, c] = [ring * SIDES, next].map(|start| start + (side + 1) % SIDES);
            indices.extend([a, b, c, a, c, d]);
        }
    }
    let output = worker(root.path(), &torus, &indices, 12);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("native solver failed"));
}

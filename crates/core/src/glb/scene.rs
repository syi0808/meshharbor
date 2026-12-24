//! The triangles a viewer draws for the default scene, placed by their nodes.

use super::{
    GlbFile,
    access::{read_vertex_stream, validate_single_embedded_buffer},
    array, blender, has_skins,
    indices::read_primitive_indices,
};
use crate::CoreError;
use serde_json::Value;

#[derive(Default)]
pub(crate) struct SceneTriangles {
    pub(crate) positions: Vec<[f64; 3]>,
    /// Counterclockwise seen from outside, also under a mirroring node.
    pub(crate) indices: Vec<u32>,
}

/// The upper three rows of an affine matrix.
type Transform = [[f64; 4]; 3];

const IDENTITY: Transform = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// Read every triangle of the scene, with a mesh that several nodes show once
/// for each of them. Meshopt compression is decoded.
pub(crate) fn read_scene_triangles(
    bytes: &[u8],
    max_triangles: usize,
) -> Result<SceneTriangles, CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    if blender::has_meshopt(&glb) {
        blender::decode_meshopt(&mut glb)?;
    }
    let document = &glb.document;
    if super::compressed_geometry(document) {
        return Err(unsupported("Draco-compressed models"));
    }
    if has_skins(document) {
        return Err(unsupported("skinned models"));
    }
    let binary = glb.binary.as_deref().unwrap_or_default();
    validate_single_embedded_buffer(document, binary.len())?;

    let mut scene = SceneTriangles::default();
    let mut add = |mesh: &Value, transform: &Transform| {
        for primitive in array(mesh, "primitives") {
            add_primitive(
                &mut scene,
                document,
                binary,
                primitive,
                transform,
                max_triangles,
            )?;
        }
        Ok::<_, CoreError>(())
    };
    let nodes = array(document, "nodes");
    let meshes = array(document, "meshes");
    if nodes.is_empty() {
        for mesh in meshes {
            add(mesh, &IDENTITY)?;
        }
        return Ok(scene);
    }
    let mut waiting: Vec<(usize, Transform)> = roots(document)
        .into_iter()
        .map(|node| (node, IDENTITY))
        .collect();
    let mut visited = vec![false; nodes.len()];
    while let Some((index, parent)) = waiting.pop() {
        let invalid = |message: &str| CoreError::InvalidInput(message.into());
        let node = nodes
            .get(index)
            .ok_or_else(|| invalid("The GLB scene refers to a missing node."))?;
        if std::mem::replace(&mut visited[index], true) {
            return Err(invalid("A GLB node has more than one parent."));
        }
        if node["extensions"].get("EXT_mesh_gpu_instancing").is_some() {
            return Err(unsupported("models with GPU instancing"));
        }
        let transform = multiply(&parent, &local_transform(node)?);
        if let Some(mesh) = node.get("mesh") {
            let mesh = mesh
                .as_u64()
                .and_then(|mesh| meshes.get(mesh as usize))
                .ok_or_else(|| invalid("A GLB node refers to a missing mesh."))?;
            add(mesh, &transform)?;
        }
        for child in array(node, "children") {
            let child = child
                .as_u64()
                .ok_or_else(|| invalid("A GLB node has an invalid child."))?;
            waiting.push((child as usize, transform));
        }
    }
    Ok(scene)
}

fn unsupported(what: &str) -> CoreError {
    CoreError::OperationUnavailable(format!("Comparison does not support {what}."))
}

/// The root nodes of the scene that a viewer opens, or of all if none is defined.
fn roots(document: &Value) -> Vec<usize> {
    let index = |node: &Value| node.as_u64().map(|node| node as usize);
    let scene = document["scene"].as_u64().unwrap_or(0) as usize;
    if let Some(scene) = array(document, "scenes").get(scene) {
        return array(scene, "nodes").iter().filter_map(index).collect();
    }
    let nodes = array(document, "nodes");
    let mut root = vec![true; nodes.len()];
    for child in nodes.iter().flat_map(|node| array(node, "children")) {
        if let Some(root) = index(child).and_then(|child| root.get_mut(child)) {
            *root = false;
        }
    }
    (0..nodes.len()).filter(|node| root[*node]).collect()
}

fn add_primitive(
    scene: &mut SceneTriangles,
    document: &Value,
    binary: &[u8],
    primitive: &Value,
    transform: &Transform,
    max_triangles: usize,
) -> Result<(), CoreError> {
    match primitive.get("mode").map_or(Some(4), Value::as_u64) {
        Some(4) => {}
        // Points and lines have no surface.
        Some(0..=3) => return Ok(()),
        _ => return Err(unsupported("triangle strips and fans")),
    }
    if !array(primitive, "targets").is_empty() {
        return Err(unsupported("models with morph targets"));
    }
    let accessor = primitive["attributes"]["POSITION"]
        .as_u64()
        .ok_or_else(|| CoreError::InvalidInput("Triangle primitive is missing POSITION.".into()))?;
    let count = |accessor: &Value| {
        accessor
            .as_u64()
            .and_then(|index| array(document, "accessors").get(index as usize))
            .and_then(|accessor| accessor["count"].as_u64())
            .unwrap_or(0) as usize
    };
    // Check the size before reading. Many nodes can show the same large mesh.
    let vertices = count(&primitive["attributes"]["POSITION"]);
    let corners = primitive.get("indices").map_or(vertices, count);
    let limit = max_triangles * 3;
    if scene.indices.len().saturating_add(corners) > limit
        || scene.positions.len().saturating_add(vertices) > limit
    {
        return Err(CoreError::OperationUnavailable(format!(
            "Comparison accepts up to {max_triangles} triangles per model. Simplify it first."
        )));
    }
    let positions = read_vertex_stream(document, binary, accessor as usize, "VEC3", "POSITION")?;
    let positions = positions.as_chunks::<3>().0;
    let mut indices = if primitive.get("indices").is_some() {
        read_primitive_indices(document, binary, primitive)?
    } else {
        (0..positions.len() as u32).collect()
    };
    if !indices.len().is_multiple_of(3)
        || indices
            .iter()
            .any(|index| *index as usize >= positions.len())
    {
        return Err(CoreError::InvalidInput(
            "A triangle primitive has incomplete triangles or refers to missing vertices.".into(),
        ));
    }
    if determinant(transform) < 0.0 {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    let first = scene.positions.len() as u32;
    scene
        .indices
        .extend(indices.into_iter().map(|index| first + index));
    scene.positions.extend(positions.iter().map(|position| {
        let [x, y, z] = position.map(f64::from);
        transform.map(|row| row[0] * x + row[1] * y + row[2] * z + row[3])
    }));
    if scene.positions[first as usize..]
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(CoreError::InvalidInput(
            "A GLB node moves its mesh out of the number range.".into(),
        ));
    }
    Ok(())
}

fn local_transform(node: &Value) -> Result<Transform, CoreError> {
    if let Some(matrix) = numbers::<16>(node, "matrix")? {
        return Ok(std::array::from_fn(|row| {
            std::array::from_fn(|column| matrix[column * 4 + row])
        }));
    }
    let [x, y, z, w] = numbers(node, "rotation")?.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let scale = numbers::<3>(node, "scale")?.unwrap_or([1.0; 3]);
    let translation = numbers::<3>(node, "translation")?.unwrap_or([0.0; 3]);
    let length = x * x + y * y + z * z + w * w;
    if length == 0.0 {
        return Err(CoreError::InvalidInput(
            "A GLB node has an invalid rotation.".into(),
        ));
    }
    let s = 2.0 / length;
    let rotation = [
        [
            1.0 - s * (y * y + z * z),
            s * (x * y - z * w),
            s * (x * z + y * w),
        ],
        [
            s * (x * y + z * w),
            1.0 - s * (x * x + z * z),
            s * (y * z - x * w),
        ],
        [
            s * (x * z - y * w),
            s * (y * z + x * w),
            1.0 - s * (x * x + y * y),
        ],
    ];
    Ok(std::array::from_fn(|row| {
        let [a, b, c] = rotation[row];
        [a * scale[0], b * scale[1], c * scale[2], translation[row]]
    }))
}

fn numbers<const N: usize>(node: &Value, name: &str) -> Result<Option<[f64; N]>, CoreError> {
    node.get(name)
        .map(|value| {
            serde_json::from_value::<Vec<f64>>(value.clone())
                .ok()
                .and_then(|values| values.try_into().ok())
                .ok_or_else(|| {
                    CoreError::InvalidInput(format!("A GLB node has an invalid {name}."))
                })
        })
        .transpose()
}

fn multiply(parent: &Transform, child: &Transform) -> Transform {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let sum: f64 = (0..3)
                .map(|inner| parent[row][inner] * child[inner][column])
                .sum();
            if column == 3 {
                sum + parent[row][3]
            } else {
                sum
            }
        })
    })
}

fn determinant([a, b, c]: &Transform) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

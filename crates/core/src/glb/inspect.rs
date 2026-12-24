//! Identify an asset and summarize its contents.

use super::{
    GlbFile, array, compressed_geometry, has_skins,
    images::{MAX_IMAGE_PIXELS, PNG_SIGNATURE, validate_image_size, validate_jpeg, validate_png},
    validate_asset_size,
};
use crate::{AssetKind, CoreError};
use meshharbor_atlas_baker::glb::MAGIC;
use serde_json::{Map, Value, json};

#[derive(Debug, Clone)]
pub struct AssetDescriptor {
    pub kind: AssetKind,
    pub mime_type: &'static str,
    pub metadata: Value,
}

pub fn inspect_asset(filename: &str, bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    validate_asset_size(bytes.len())?;
    if bytes.starts_with(PNG_SIGNATURE) {
        validate_image_size(bytes.len())?;
        validate_png(bytes, MAX_IMAGE_PIXELS)?;
        return Ok(AssetDescriptor {
            kind: AssetKind::Image,
            mime_type: "image/png",
            metadata: json!({ "format": "png" }),
        });
    }
    if bytes.starts_with(&[0xff, 0xd8]) {
        validate_image_size(bytes.len())?;
        validate_jpeg(bytes, MAX_IMAGE_PIXELS)?;
        return Ok(AssetDescriptor {
            kind: AssetKind::Image,
            mime_type: "image/jpeg",
            metadata: json!({ "format": "jpeg" }),
        });
    }
    if bytes.starts_with(MAGIC) {
        return inspect_glb(bytes);
    }

    let extension = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    Err(CoreError::InvalidInput(format!(
        "Unsupported or malformed asset '{}'. Accepted inputs are PNG, JPEG, and GLB. FBX, OBJ, and STL files can be imported through Blender.",
        if extension.is_empty() {
            "file"
        } else {
            extension.as_str()
        }
    )))
}

pub(crate) fn inspect_generated_fbx(bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    validate_asset_size(bytes.len())?;
    let binary = bytes.len() > 27 && bytes.starts_with(b"Kaydara FBX Binary  \0\x1a\0");
    let header = &bytes[..bytes.len().min(4096)];
    let ascii = header.starts_with(b"; FBX")
        && header.windows(18).any(|part| part == b"FBXHeaderExtension");
    if !binary && !ascii {
        return Err(CoreError::InvalidInput(
            "The provider did not return a valid FBX file.".into(),
        ));
    }
    Ok(AssetDescriptor {
        kind: AssetKind::Mesh,
        mime_type: "application/vnd.autodesk.fbx",
        metadata: json!({ "format": "fbx" }),
    })
}

pub(super) fn inspect_glb(bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    describe_glb(&GlbFile::parse(bytes)?)
}

pub(super) fn describe_glb(glb: &GlbFile) -> Result<AssetDescriptor, CoreError> {
    let accessors = array(&glb.document, "accessors");
    let meshes = array(&glb.document, "meshes");
    let mut primitive_count = 0u64;
    let mut has_morph_targets = false;
    let mut triangles = 0u64;
    for mesh in meshes {
        for primitive in array(mesh, "primitives") {
            primitive_count += 1;
            has_morph_targets |= !array(primitive, "targets").is_empty();
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode == 4 {
                let count = primitive
                    .get("indices")
                    .and_then(Value::as_u64)
                    .and_then(|index| accessors.get(index as usize))
                    .and_then(|accessor| accessor.get("count"))
                    .and_then(Value::as_u64)
                    .or_else(|| {
                        primitive
                            .get("attributes")
                            .and_then(|attributes| attributes.get("POSITION"))
                            .and_then(Value::as_u64)
                            .and_then(|index| accessors.get(index as usize))
                            .and_then(|accessor| accessor.get("count"))
                            .and_then(Value::as_u64)
                    })
                    .unwrap_or(0);
                triangles = triangles
                    .checked_add(count / 3)
                    .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            }
        }
    }
    let mut metadata = Map::new();
    metadata.insert("format".into(), json!("glb"));
    metadata.insert("version".into(), json!(2));
    if compressed_geometry(&glb.document) {
        metadata.insert("compressed".into(), json!(true));
    }
    metadata.insert("mesh_count".into(), json!(meshes.len()));
    metadata.insert("primitive_count".into(), json!(primitive_count));
    if has_skins(&glb.document) {
        metadata.insert("has_skins".into(), json!(true));
    }
    if has_morph_targets {
        metadata.insert("has_morph_targets".into(), json!(true));
    }
    metadata.insert("triangles".into(), json!(triangles));
    metadata.insert(
        "material_count".into(),
        json!(array(&glb.document, "materials").len()),
    );
    metadata.insert(
        "has_animations".into(),
        json!(!array(&glb.document, "animations").is_empty()),
    );
    Ok(AssetDescriptor {
        kind: AssetKind::Mesh,
        mime_type: "model/gltf-binary",
        metadata: Value::Object(metadata),
    })
}

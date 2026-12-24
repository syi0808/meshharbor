//! Accepts FBX, OBJ and STL files by converting them to the GLB the library stores.

use std::path::Path;

use meshharbor_core::{Asset, CoreError, CoreResult, OperationCore};
use serde_json::json;
use tokio::task;

use crate::{
    asset_export::{convert_with_blender, reserve_conversion},
    model_format::ModelFormat,
};

/// Import a file under its own name. Model formats other than GLB need Blender.
pub(crate) async fn import_file(
    core: &OperationCore,
    name: String,
    bytes: Vec<u8>,
) -> CoreResult<Asset> {
    let core = core.clone();
    let Some(format) = foreign_format(&name).filter(|_| !bytes.starts_with(b"glTF")) else {
        return blocking(move || core.import_asset(&name, &bytes)).await;
    };
    if bytes.is_empty() {
        return Err(CoreError::InvalidInput("Asset file is empty.".into()));
    }
    let byte_size = bytes.len();
    let permit = reserve_conversion()?;
    let glb = convert_with_blender(format, ModelFormat::Glb, bytes, unreadable).await?;
    drop(permit);
    blocking(move || {
        let stored_name = Path::new(&name).with_extension("glb");
        core.store().import_converted_asset(
            stored_name.to_str().unwrap_or("model.glb"),
            &glb,
            json!({"imported_from": {"format": format, "filename": name, "byte_size": byte_size}}),
        )
    })
    .await
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> CoreResult<T> + Send + 'static,
) -> CoreResult<T> {
    task::spawn_blocking(work)
        .await
        .map_err(|_| CoreError::OperationUnavailable("The import stopped unexpectedly.".into()))?
}

/// The extension Blender should see, or `None` for a file the library can check itself.
fn foreign_format(name: &str) -> Option<&'static str> {
    let extension = Path::new(name).extension()?.to_str()?;
    // A ZIP holds an OBJ with its materials and textures, as an OBJ export does.
    ["fbx", "obj", "stl", "zip"]
        .into_iter()
        .find(|known| extension.eq_ignore_ascii_case(known))
}

fn unreadable() -> CoreError {
    CoreError::InvalidInput(
        "Blender could not read a 3D mesh from this file. Use a binary FBX, an OBJ, an STL, or a ZIP with one OBJ and its materials and textures.".into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{minimal_png, minimal_triangle_glb};

    #[test]
    fn only_other_model_formats_need_a_conversion() {
        assert_eq!(foreign_format("Chair.FBX"), Some("fbx"));
        assert_eq!(foreign_format("a.b/chair.obj"), Some("obj"));
        assert_eq!(foreign_format("chair.zip"), Some("zip"));
        for name in ["chair.glb", "chair.png", "obj", "chair.", ""] {
            assert_eq!(foreign_format(name), None, "{name}");
        }
    }

    #[tokio::test]
    async fn stored_formats_are_kept_exactly_without_blender() {
        let root = tempfile::tempdir().unwrap();
        let core = OperationCore::open(root.path()).unwrap();
        // The content decides, so a mislabelled GLB still opens.
        for (name, bytes) in [
            ("tiny.png", minimal_png()),
            ("tiny.glb", minimal_triangle_glb()),
            ("tiny.obj", minimal_triangle_glb()),
        ] {
            let asset = import_file(&core, name.into(), bytes.clone())
                .await
                .unwrap();
            assert_eq!(asset.name, name);
            let artifact = core.store().read_artifact(&asset.artifacts[0].id).unwrap();
            assert_eq!(artifact.bytes, bytes);
        }
        let empty = import_file(&core, "empty.stl".into(), Vec::new()).await;
        assert!(matches!(empty, Err(CoreError::InvalidInput(_))));
    }

    /// Run with `cargo test -p meshharbor blender_reads -- --ignored`.
    #[tokio::test]
    #[ignore = "requires Blender 4.2 or later"]
    async fn blender_reads_the_other_formats_without_following_outside_references() {
        let root = tempfile::tempdir().unwrap();
        let core = OperationCore::open(root.path()).unwrap();
        let outside = root.path().join("private.png");
        std::fs::write(&outside, minimal_png()).unwrap();
        let obj = |materials: &str| {
            format!(
                "mtllib {materials}\nv 0 0 0\nv 1 0 0\nv 0 2 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl paint\nf 1/1 2/2 3/3\n"
            )
        };
        let zip = |mtl: &str| {
            let file = tempfile::NamedTempFile::new_in(root.path()).unwrap();
            let script = "import sys,zipfile\nwith zipfile.ZipFile(sys.argv[1],'w') as z:\n for n,p in zip(sys.argv[2::2],sys.argv[3::2]): z.write(p,n)";
            let parts = root.path().join("parts");
            std::fs::create_dir_all(&parts).unwrap();
            std::fs::write(parts.join("m.obj"), obj("m.mtl")).unwrap();
            std::fs::write(parts.join("m.mtl"), mtl).unwrap();
            std::fs::write(parts.join("t.png"), minimal_png()).unwrap();
            let status = std::process::Command::new("python3")
                .args(["-c", script])
                .arg(file.path())
                .arg("model/m.obj")
                .arg(parts.join("m.obj"))
                .arg("model/m.mtl")
                .arg(parts.join("m.mtl"))
                .arg("model/textures/t.png")
                .arg(parts.join("t.png"))
                .status()
                .unwrap();
            assert!(status.success());
            std::fs::read(file.path()).unwrap()
        };
        let document = |asset: &Asset| {
            let bytes = core
                .store()
                .read_artifact(&asset.artifacts[0].id)
                .unwrap()
                .bytes;
            let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + length]).unwrap()
        };
        let images = |asset: &Asset| {
            document(asset)["images"]
                .as_array()
                .map_or(0, std::vec::Vec::len)
        };

        let largest_extent = |asset: &Asset| {
            let document = document(asset);
            let index = document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
                .as_u64()
                .unwrap() as usize;
            let bound = |name: &str, axis: usize| {
                document["accessors"][index][name][axis].as_f64().unwrap()
            };
            (0..3)
                .map(|axis| bound("max", axis) - bound("min", axis))
                .fold(0.0, f64::max)
        };

        let textured = import_file(
            &core,
            "chair.zip".into(),
            zip("newmtl paint\nmap_Kd textures/t.png\n"),
        )
        .await
        .unwrap();
        assert_eq!(textured.name, "chair.glb");
        assert_eq!(textured.mime_type, "model/gltf-binary");
        assert_eq!(textured.metadata["imported_from"]["format"], "zip");
        assert_eq!(textured.metadata["imported_from"]["filename"], "chair.zip");
        assert_eq!(images(&textured), 1);
        assert_eq!(largest_extent(&textured), 2.0);

        let leaking = format!("newmtl paint\nmap_Kd {}\n", outside.display());
        let asset = import_file(&core, "leak.zip".into(), zip(&leaking))
            .await
            .unwrap();
        assert_eq!(images(&asset), 0, "a file outside the import was read");

        let stray = root.path().join("stray.mtl");
        std::fs::write(&stray, &leaking).unwrap();
        let bare = obj(stray.to_str().unwrap()).into_bytes();
        let asset = import_file(&core, "bare.obj".into(), bare).await.unwrap();
        assert_eq!(images(&asset), 0);

        // STL has no units. Ours are millimetres, in both directions.
        let stl = b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1000 0 0\nvertex 0 1000 0\nendloop\nendfacet\nendsolid t\n";
        let asset = import_file(&core, "part.STL".into(), stl.to_vec())
            .await
            .unwrap();
        let widest = largest_extent(&asset);
        assert!((widest - 1.0).abs() < 1e-5, "{widest}");

        let glb = core
            .store()
            .read_artifact(&textured.artifacts[0].id)
            .unwrap()
            .bytes;
        let fbx = convert_with_blender("glb", ModelFormat::Fbx, glb, unreadable)
            .await
            .unwrap();
        let asset = import_file(&core, "rig.fbx".into(), fbx).await.unwrap();
        assert_eq!(asset.name, "rig.glb");
        assert_eq!(images(&asset), 1, "embedded textures are kept");

        for name in ["broken.fbx", "broken.obj", "broken.zip", "broken.stl"] {
            let result = import_file(&core, name.into(), b"not a model".to_vec()).await;
            assert!(matches!(result, Err(CoreError::InvalidInput(_))), "{name}");
        }
    }
}

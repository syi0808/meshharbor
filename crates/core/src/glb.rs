//! Inspect, validate and rewrite binary glTF assets.

mod access;
mod blender;
mod cleanup;
mod compress;
mod generated;
mod geometry;
mod images;
mod indices;
mod inspect;
mod mlx;
mod optimize;
mod simplify;

pub use blender::{export_embedded_gltf, prepare_blender_glb};
pub(crate) use cleanup::{MeshCleanupOptions, cleanup_glb_with_options};
pub use cleanup::{MeshCleanupReport, cleanup_glb};
pub use compress::{CompressionReport, compress_mesh_glb};
pub(crate) use generated::validate_generated_glb;
pub(crate) use geometry::{
    encode_position_only_glb, encode_triangle_geometry_glb, extract_retopology_geometry,
    extract_voxel_remesh_geometry,
};
#[cfg(test)]
pub(crate) use images::test_png_with_dimensions;
pub use images::{MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS};
pub(crate) use inspect::inspect_generated_fbx;
pub use inspect::{AssetDescriptor, inspect_asset};
pub(crate) use mlx::compact_mlx_output;
pub(crate) use optimize::validate_overdraw_threshold;
pub use optimize::{RenderOptimizationReport, optimize_render_glb};
pub use simplify::{SimplificationReport, simplify_glb};
pub(crate) use simplify::{validate_simplify_options, validate_triangle_budget};

use crate::CoreError;
use meshharbor_atlas_baker::glb::{GlbFile, array};
use serde_json::Value;

/// Maximum total byte size accepted for any imported asset.
pub const MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;

fn validate_asset_size(size: usize) -> Result<(), CoreError> {
    if size > MAX_ASSET_BYTES {
        return Err(CoreError::InvalidInput(format!(
            "Asset exceeds the {} MiB input limit.",
            MAX_ASSET_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

pub(crate) fn triangle_has_zero_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross.iter().all(|component| *component == 0.0)
}

pub(crate) const COMPRESSED_GUIDANCE: &str =
    "Select an earlier uncompressed version in Version history or import an uncompressed GLB.";

fn compressed_geometry(document: &Value) -> bool {
    ["extensionsUsed", "extensionsRequired"]
        .iter()
        .flat_map(|key| array(document, key))
        .any(|extension| {
            matches!(
                extension.as_str(),
                Some(
                    "KHR_meshopt_compression"
                        | "EXT_meshopt_compression"
                        | "KHR_draco_mesh_compression"
                )
            )
        })
}

fn has_skins(document: &Value) -> bool {
    !array(document, "skins").is_empty()
        || array(document, "nodes")
            .iter()
            .any(|node| node.get("skin").is_some())
}

#[cfg(test)]
mod tests;

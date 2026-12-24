//! The edits this engine can make to a saved mesh. Whatever callers need to know
//! about an edit without running it is defined here, once.

use super::{OperationCore, OperationDescriptor};
use crate::{
    CoreError, CoreResult,
    backend::{Family, ManagedRuntime},
    lato2::{self, LATO2_OPERATION},
    voxel_remesh::validate_voxel_source_size,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshOperation {
    Simplify,
    Cleanup,
    VoxelRemesh,
    Retopology,
    RetopologyLato2,
    UnwrapUv,
    OptimizeRendering,
    Compress,
    OptimizeTextures,
    Prepare,
    Repart,
}

struct Definition {
    id: &'static str,
    title: &'static str,
    category: &'static str,
    summary: &'static str,
    /// Added to the model name when the result is saved.
    version_suffix: &'static str,
}

impl MeshOperation {
    pub const ALL: [Self; 11] = [
        Self::Simplify,
        Self::Cleanup,
        Self::VoxelRemesh,
        Self::Retopology,
        Self::RetopologyLato2,
        Self::UnwrapUv,
        Self::OptimizeRendering,
        Self::Compress,
        Self::OptimizeTextures,
        Self::Prepare,
        Self::Repart,
    ];

    const fn definition(self) -> &'static Definition {
        match self {
            Self::Simplify => &Definition {
                id: "mesh.simplify",
                title: "Simplify mesh",
                category: "mesh",
                summary: "Reduce indexed static GLB triangles to a hard upper limit with meshoptimizer while retaining original vertex streams, materials, and textures. No result is saved if the limit cannot be met.",
                version_suffix: "simplified",
            },
            Self::Cleanup => &Definition {
                id: "mesh.cleanup",
                title: "Mesh cleanup",
                category: "mesh",
                summary: "Remove repeated-index, exactly zero-area, and same-winding duplicate faces, then simplify eligible primitives within a conservative error tolerance without a triangle target.",
                version_suffix: "cleaned",
            },
            Self::VoxelRemesh => &Definition {
                id: "mesh.voxel_remesh",
                title: "Voxel Remesh",
                category: "mesh",
                summary: "Rebuild one static indexed triangle GLB with meshoptimizer and validate the closed result before saving a geometry-only version. Does not copy UVs, materials, or textures.",
                version_suffix: "voxel-remeshed",
            },
            Self::Retopology => &Definition {
                id: "mesh.retopology",
                title: "Quad retopology",
                category: "mesh",
                summary: "Experimental QuadriFlow quad remeshing in an isolated worker. Accepts one closed static triangle GLB; textured inputs also require TEXCOORD_0, optional NORMAL, and the narrow supported embedded base-color/metallic-roughness PNG maps. Those maps are projected only into a triangulated GLB preview with distance, normal, coverage, and ambiguity gates; the editable quad OBJ remains geometry-only. Other attributes/maps, self-intersection freedom, and a measured surface-error tolerance are not supported or certified.",
                version_suffix: "quad-retopologized",
            },
            Self::RetopologyLato2 => &Definition {
                id: LATO2_OPERATION,
                title: "LATO.2 retopology + texture rebake (experimental)",
                category: "mesh",
                summary: "Use the requested face count to guide LATO.2 retopology, then rebake embedded PNG PBR maps with xatlas and CPU normal rays. Never falls back to standard simplification.",
                version_suffix: "lato2-retopologized",
            },
            Self::UnwrapUv => &Definition {
                id: "uv.unwrap",
                title: "Atlas UV unwrap",
                category: "uv",
                summary: "Use xatlas to unwrap one supported static textured mesh and rebake its embedded base-color and metallic/roughness PNG maps from its existing UVs. Zero-area faces are omitted from the result. This is not high-to-low projection.",
                version_suffix: "atlas-unwrapped",
            },
            Self::OptimizeRendering => &Definition {
                id: "render.optimize",
                title: "Render optimization",
                category: "mesh",
                summary: "Use meshoptimizer vertex-cache and overdraw reordering on opaque/masked indexed triangles; translucent order is preserved.",
                version_suffix: "render-optimized",
            },
            Self::Compress => &Definition {
                id: "mesh.compress",
                title: "Mesh compression",
                category: "export",
                summary: "Encode supported geometry bufferViews with required KHR_meshopt_compression while retaining the original editable source asset.",
                version_suffix: "compressed",
            },
            Self::OptimizeTextures => &Definition {
                id: "texture.optimize",
                title: "Texture optimization",
                category: "texture",
                summary: "Shrink embedded textures to a size limit and store them as WebP, as KTX2 for GPU compression, or in their original format. Geometry, materials, and animations are unchanged.",
                version_suffix: "textures-optimized",
            },
            Self::Prepare => &Definition {
                id: "mesh.prepare",
                title: "Prepare for web or game",
                category: "export",
                summary: "Run cleanup, simplification, texture and render optimization, and compression as one job that saves only the final version. The game preset skips compression and adds levels of detail as separate GLB files.",
                version_suffix: "prepared",
            },
            Self::Repart => &Definition {
                id: "mesh.repart",
                title: "Separate a part (experimental)",
                category: "mesh",
                summary: "Pick a part by clicking on one of 12 rendered views, and use GeoSAM2 to save it and the rest as two movable meshes of one model. Needs Blender to render the views. Does not close the cut or fill hidden surfaces.",
                version_suffix: "part-separated",
            },
        }
    }

    pub const fn id(self) -> &'static str {
        self.definition().id
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|operation| operation.id() == id)
    }

    pub(super) const fn version_suffix(self) -> &'static str {
        self.definition().version_suffix
    }

    /// Whether the edit is a short CPU pass, whose cost follows the size of the
    /// mesh. A small one may run beside a local inference.
    pub const fn is_light(self) -> bool {
        matches!(
            self,
            Self::Simplify | Self::Cleanup | Self::OptimizeRendering | Self::Compress
        )
    }

    /// Whether vertices or triangles change, which only static meshes support.
    pub(super) const fn edits_geometry(self) -> bool {
        !matches!(self, Self::OptimizeTextures)
    }

    /// Whether the edit runs a generation model, so it needs its runtime.
    pub const fn uses_generation_runtime(self) -> bool {
        matches!(self, Self::RetopologyLato2 | Self::Repart)
    }

    pub(super) fn validate_source_size(self, bytes: u64) -> CoreResult<()> {
        match self {
            Self::Retopology
                if bytes > crate::quadriflow::MAX_QUADRIFLOW_INPUT_GLB_BYTES as u64 =>
            {
                Err(CoreError::OperationUnavailable(
                    "Retopology accepts GLB files up to 64 MiB.".into(),
                ))
            }
            Self::VoxelRemesh => validate_voxel_source_size(bytes),
            Self::RetopologyLato2 => lato2::validate_source_size(bytes),
            Self::Repart => crate::repart::validate_source_size(bytes),
            _ => Ok(()),
        }
    }
}

impl std::fmt::Display for MeshOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.id())
    }
}

impl OperationCore {
    pub(super) fn mesh_operation_descriptors(&self) -> impl Iterator<Item = OperationDescriptor> {
        MeshOperation::ALL.into_iter().map(|operation| {
            let definition = operation.definition();
            OperationDescriptor {
                id: definition.id.into(),
                title: definition.title.into(),
                category: definition.category.into(),
                summary: definition.summary.into(),
                implemented: match operation {
                    MeshOperation::RetopologyLato2 => {
                        ManagedRuntime::any_ready(self.store.root(), Family::Lato2)
                    }
                    MeshOperation::Repart => {
                        ManagedRuntime::any_ready(self.store.root(), Family::GeoSam2)
                    }
                    _ => true,
                },
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::MeshOperation;

    #[test]
    fn every_mesh_operation_is_listed_once_and_found_by_its_id() {
        for operation in MeshOperation::ALL {
            assert_eq!(MeshOperation::from_id(operation.id()), Some(operation));
        }
        let mut suffixes = MeshOperation::ALL.map(MeshOperation::version_suffix);
        suffixes.sort_unstable();
        assert!(suffixes.windows(2).all(|pair| pair[0] != pair[1]));
        assert_eq!(MeshOperation::from_id("mesh.separate_parts"), None);
    }
}

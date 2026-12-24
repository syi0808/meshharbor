//! Every local model backend, described in one place.
//!
//! A backend is a model on an accelerator. This table says what it is and where
//! it lives; `environment` installs and starts it, `weights` names and downloads
//! its model files, and `status` reports on it. Nothing else should need to know
//! a backend by its id.

pub(crate) mod account;
mod environment;
pub(crate) mod status;
#[cfg(test)]
pub(crate) mod testing;
pub(crate) mod weights;
pub(crate) mod worker;

use std::{env, process::Command, time::Duration};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub(crate) use environment::ManagedRuntime;
pub use status::{
    AccessState, AccountState, BackendState, BackendStatus, HuggingFaceStatus, LocalFiles,
    ModelCache, ModelCatalogEntry, ModelCategory, ModelOutput,
};

use crate::{CoreError, CoreResult, GenerationInputMode, job_execution::JobExecution};

/// Source of one runtime below `runtimes/`, embedded in this binary.
pub(crate) struct Bundle {
    pub name: &'static str,
    /// Changes with the name or contents of any file.
    pub version: &'static str,
    pub files: &'static [(&'static str, &'static str)],
}

static BUNDLES: &[Bundle] = include!(concat!(env!("OUT_DIR"), "/runtime_bundles.rs"));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Accelerator {
    Mlx,
    Cuda,
}

impl Accelerator {
    pub const ALL: [Self; 2] = [Self::Mlx, Self::Cuda];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Mlx => "Apple MLX",
            Self::Cuda => "NVIDIA CUDA",
        }
    }

    /// Whether this build can run the accelerator, without looking for a device.
    pub(crate) fn target_supported(self) -> bool {
        match self {
            Self::Mlx => cfg!(all(target_os = "macos", target_arch = "aarch64")),
            Self::Cuda => cfg!(all(target_os = "linux", target_arch = "x86_64")),
        }
    }

    pub(crate) fn host_supported(self) -> bool {
        self.target_supported() && (self == Self::Mlx || nvidia_gpu().is_ok())
    }

    pub(crate) fn require_host(self) -> CoreResult<()> {
        if !self.target_supported() {
            return Err(CoreError::OperationUnavailable(format!(
                "{} is not supported on this host. It needs {}.",
                self.label(),
                match self {
                    Self::Mlx => "macOS on Apple Silicon",
                    Self::Cuda => "Linux x86_64 with an NVIDIA GPU",
                }
            )));
        }
        if self == Self::Cuda {
            nvidia_gpu()?;
        }
        Ok(())
    }

    /// The accelerator that generation uses when none is chosen.
    pub(crate) fn default_for_host() -> Self {
        if Self::Cuda.target_supported() {
            Self::Cuda
        } else {
            Self::Mlx
        }
    }
}

fn nvidia_gpu() -> CoreResult<String> {
    let names = JobExecution::default()
        .with_timeout(Duration::from_secs(5))
        .capture(
            Command::new("nvidia-smi").args(["--query-gpu=name", "--format=csv,noheader"]),
            "nvidia-smi could not query an NVIDIA GPU",
        )?;
    names
        .lines()
        .map(str::trim)
        .find(|name| !name.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| CoreError::OperationUnavailable("nvidia-smi found no NVIDIA GPU.".into()))
}

/// A model, which can have a backend for each accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Pixal3d,
    Trellis2,
    TripoSg,
    Lato2,
    TrellisText,
    GeoSam2,
}

impl Family {
    pub(crate) const ALL: [Self; 6] = [
        Self::Pixal3d,
        Self::Trellis2,
        Self::TripoSg,
        Self::Lato2,
        Self::TrellisText,
        Self::GeoSam2,
    ];

    fn id(self) -> &'static str {
        match self {
            Self::Pixal3d => "pixal3d",
            Self::Trellis2 => "trellis2",
            Self::TripoSg => "triposg",
            Self::Lato2 => "lato2",
            Self::TrellisText => "trellis-text",
            Self::GeoSam2 => "geosam2",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Pixal3d => "Pixal3D",
            Self::Trellis2 => "TRELLIS.2",
            Self::TripoSg => "TripoSG",
            Self::Lato2 => "LATO.2",
            Self::TrellisText => "TRELLIS Text Large",
            Self::GeoSam2 => "GeoSAM2",
        }
    }

    /// What the model takes, or `None` for one that does not generate models.
    pub(crate) fn input_mode(self) -> Option<GenerationInputMode> {
        match self {
            Self::GeoSam2 => None,
            Self::TrellisText => Some(GenerationInputMode::Text),
            _ => Some(GenerationInputMode::Image),
        }
    }

    pub(crate) fn textured(self) -> bool {
        matches!(self, Self::Pixal3d | Self::Trellis2)
    }

    /// Whether its files include DINOv3, which each account must request.
    pub(crate) fn needs_dinov3(self) -> bool {
        matches!(self, Self::Pixal3d | Self::Trellis2)
    }
}

/// Work on the installed backends that runs as a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeJobKind {
    EnvironmentSetup,
    InstallModel(&'static str),
    InstallPackage(&'static str, OptionalPackage),
}

impl RuntimeJobKind {
    pub fn operation(self) -> &'static str {
        match self {
            Self::EnvironmentSetup => "runtime.environment.setup",
            Self::InstallModel(_) => "runtime.models.install",
            Self::InstallPackage(_, package) => package.operation(),
        }
    }

    pub fn backend_id(self) -> &'static str {
        match self {
            Self::EnvironmentSetup => "environment",
            Self::InstallModel(backend) | Self::InstallPackage(backend, _) => backend,
        }
    }

    pub fn downloads_weights(self) -> bool {
        self != Self::EnvironmentSetup
    }
}

/// Model files that only some uses of a backend need.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptionalPackage {
    /// Weights for several posed views.
    Multiview,
    /// MoGe-2, which estimates the field of view of an image.
    Camera,
}

impl OptionalPackage {
    pub const ALL: [Self; 2] = [Self::Multiview, Self::Camera];

    pub fn operation(self) -> &'static str {
        match self {
            // The name in the history of earlier versions.
            Self::Multiview => "runtime.pixal3d.cuda_install_multiview",
            Self::Camera => "runtime.pixal3d.install_camera",
        }
    }
}

#[derive(Debug)]
pub(crate) struct Backend {
    pub id: &'static str,
    pub family: Family,
    pub accelerator: Accelerator,
    /// The directory below `runtimes/` with its source.
    bundle: &'static str,
    /// What to review before installing or using it.
    notice: &'static str,
}

const fn backend(
    id: &'static str,
    family: Family,
    accelerator: Accelerator,
    bundle: &'static str,
    notice: &'static str,
) -> Backend {
    Backend {
        id,
        family,
        accelerator,
        bundle,
        notice,
    }
}

const PIXAL3D_NOTICE: &str = "MeshHarbor's Elastic License 2.0 covers its own code. The terms of the Pixal3D, DINOv3 and NAF checkpoints are separate; review them before use.";

/// Backends of one family are listed in the order in which `auto` tries them.
pub(crate) static BACKENDS: &[Backend] = {
    use Accelerator::{Cuda, Mlx};
    &[
        backend(
            "pixal3d-mlx",
            Family::Pixal3d,
            Mlx,
            "pixal3d/mlx",
            PIXAL3D_NOTICE,
        ),
        backend(
            "pixal3d-cuda",
            Family::Pixal3d,
            Cuda,
            "pixal3d/cuda",
            PIXAL3D_NOTICE,
        ),
        backend(
            "trellis2-mlx",
            Family::Trellis2,
            Mlx,
            "trellis2",
            "TRELLIS.2 needs separately authorized DINOv3 weights. Review the DINOv3 license before use.",
        ),
        backend(
            "trellis2-cuda",
            Family::Trellis2,
            Cuda,
            "trellis2",
            "TRELLIS.2 needs separately authorized DINOv3 weights. Review the DINOv3 license before use.",
        ),
        backend(
            "triposg-mlx",
            Family::TripoSg,
            Mlx,
            "triposg",
            "TripoSG exports geometry only.",
        ),
        backend(
            "triposg-cuda",
            Family::TripoSg,
            Cuda,
            "triposg",
            "TripoSG exports geometry only.",
        ),
        backend(
            "trellis-text-cuda",
            Family::TrellisText,
            Cuda,
            "trellis_text",
            "TRELLIS Text Large exports geometry only. It reads the prompt with OpenAI's CLIP ViT-L/14; review the model card of openai/clip-vit-large-patch14 before use.",
        ),
        backend(
            "trellis-text-mlx",
            Family::TrellisText,
            Mlx,
            "trellis_text",
            "TRELLIS Text Large exports geometry only. It reads the prompt with OpenAI's CLIP ViT-L/14; review the model card of openai/clip-vit-large-patch14 before use.",
        ),
        backend(
            "lato2-mlx",
            Family::Lato2,
            Mlx,
            "lato2",
            "Image to 3D exports geometry only; Mesh to Mesh can rebake existing textures. The MLX backend runs parts of the model with PyTorch on the CPU.",
        ),
        backend(
            "lato2-cuda",
            Family::Lato2,
            Cuda,
            "lato2",
            "Image to 3D exports geometry only; Mesh to Mesh can rebake existing textures.",
        ),
        backend(
            "geosam2-mlx",
            Family::GeoSam2,
            Mlx,
            "geosam2",
            "Repart also needs Blender 4.2 or later to render the views in which a part is selected.",
        ),
        backend(
            "geosam2-cuda",
            Family::GeoSam2,
            Cuda,
            "geosam2",
            "Repart also needs Blender 4.2 or later to render the views in which a part is selected.",
        ),
    ]
};

impl Backend {
    pub(crate) fn find(id: &str) -> Option<&'static Self> {
        BACKENDS.iter().find(|backend| backend.id == id)
    }

    pub(crate) fn require(id: &str) -> CoreResult<&'static Self> {
        Self::find(id)
            .ok_or_else(|| CoreError::InvalidInput(format!("Unknown model backend '{id}'.")))
    }

    pub(crate) fn of(family: Family, accelerator: Accelerator) -> &'static Self {
        BACKENDS
            .iter()
            .find(|backend| backend.family == family && backend.accelerator == accelerator)
            .expect("every family has a backend for each accelerator")
    }

    pub(crate) fn in_family(family: Family) -> impl Iterator<Item = &'static Self> {
        BACKENDS
            .iter()
            .filter(move |backend| backend.family == family)
    }

    pub(crate) fn bundle(&self) -> &'static Bundle {
        BUNDLES
            .iter()
            .find(|bundle| bundle.name == self.bundle)
            .expect("every backend has embedded source")
    }

    pub(crate) fn supports(&self, package: OptionalPackage) -> bool {
        self.family == Family::Pixal3d
            && (package == OptionalPackage::Camera || self.accelerator == Accelerator::Cuda)
    }

    /// Where it is installed, below the data directory. The paths are those of
    /// earlier versions, so that downloaded model files are found again.
    fn directory(&self) -> String {
        match self.family {
            Family::Pixal3d => format!("runtimes/{}", self.id),
            Family::GeoSam2 => format!("runtimes/geosam2-managed/{}", self.id),
            _ => format!("runtimes/{}-managed", self.id),
        }
    }

    /// The directory that MeshHarbor marks as its own, and the mark.
    fn owner(&self) -> Option<(String, String)> {
        match self.family {
            Family::Pixal3d => None,
            Family::GeoSam2 => Some(("runtimes/geosam2-managed".into(), "geosam2\n".into())),
            _ => Some((self.directory(), self.id.into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_family_has_one_backend_for_each_accelerator() {
        let ids = BACKENDS
            .iter()
            .map(|backend| backend.id)
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), BACKENDS.len());
        assert_eq!(BACKENDS.len(), Family::ALL.len() * Accelerator::ALL.len());
        for family in Family::ALL {
            for accelerator in Accelerator::ALL {
                let backend = Backend::of(family, accelerator);
                assert_eq!(Backend::find(backend.id).unwrap().id, backend.id);
                let suffix = match accelerator {
                    Accelerator::Mlx => "-mlx",
                    Accelerator::Cuda => "-cuda",
                };
                assert_eq!(backend.id, format!("{}{suffix}", family.id()));
            }
        }
    }

    #[test]
    fn every_backend_has_a_worker_a_check_and_pinned_packages() {
        for backend in BACKENDS {
            let file = |name: &str| {
                backend
                    .bundle()
                    .files
                    .iter()
                    .find(|(path, _)| *path == name)
                    .map(|(_, contents)| *contents)
            };
            assert!(file("worker.py").is_some(), "{}", backend.id);
            assert!(file("check.py").is_some(), "{}", backend.id);
            assert!(file("README.md").is_some(), "{}", backend.id);
            let packages = file(&format!("requirements/{}.txt", backend.id))
                .unwrap_or_else(|| panic!("{} has no resolved packages", backend.id));
            let direct = file(&format!("requirements/{}.in", backend.id))
                .unwrap_or_else(|| panic!("{} has no direct requirements", backend.id));
            let requirements = |text: &'static str| {
                text.lines()
                    .map(|line| line.split(" #").next().unwrap().trim())
                    .filter(|line| {
                        !line.is_empty() && !line.starts_with('#') && !line.starts_with("--")
                    })
            };
            let mut names = BTreeSet::new();
            for line in requirements(packages) {
                let (name, _) = line
                    .split_once("==")
                    .unwrap_or_else(|| panic!("{}: {line} is not pinned", backend.id));
                names.insert(name.split('[').next().unwrap().to_lowercase());
            }
            for line in requirements(direct) {
                let name = line.split(['=', '<', '>', '[', ' ', ';']).next().unwrap();
                assert!(
                    names.contains(&name.to_lowercase()),
                    "{}: {name}",
                    backend.id
                );
            }
            // Python and MLX or PyTorch are the same for every backend.
            assert!(
                packages.contains(&format!(
                    "--python-version {}",
                    crate::model_environment::PYTHON
                )),
                "{} was not resolved for the shared Python",
                backend.id
            );
            let framework = match backend.accelerator {
                Accelerator::Mlx => "mlx==0.33.0",
                Accelerator::Cuda => "torch==2.11.0",
            };
            assert!(
                packages.contains(framework),
                "{} needs {framework}",
                backend.id
            );
        }
    }

    #[test]
    fn embedded_source_has_no_tests_or_caches() {
        for bundle in BUNDLES {
            assert_eq!(bundle.version.len(), 12);
            for (path, _) in bundle.files {
                assert!(
                    !path.starts_with("tests/") && !path.starts_with("docs/"),
                    "{path}"
                );
                assert!(
                    !path.contains("__pycache__") && !path.contains("/."),
                    "{path}"
                );
            }
        }
    }
}

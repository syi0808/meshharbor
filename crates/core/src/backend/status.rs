//! What the engine reports about each backend.

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Accelerator, BACKENDS, Backend, Family, ManagedRuntime, OptionalPackage};
use crate::generation_catalog::generation_profile;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BackendState {
    Ready,
    /// This computer does not have the accelerator.
    UnsupportedHost,
    /// The environment is missing, incomplete, or from another version.
    EnvironmentRequired,
    ModelFilesRequired,
}

/// A backend as reported to clients. Readiness means that everything it needs is
/// in place. It does not say how good its results are, or that they fit in memory.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct BackendStatus {
    pub id: String,
    pub accelerator: Accelerator,
    pub status: BackendState,
    pub ready: bool,
    /// Whether it can be installed on this computer.
    pub installable: bool,
    pub environment_ready: bool,
    pub models_downloaded: bool,
    /// What is missing or wrong, in words.
    pub missing: Vec<String>,
    /// How to generate with it, for a backend that generates models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<Value>,
    /// Whether it can also rebuild the topology of an existing model.
    #[serde(default)]
    pub mesh_to_mesh_ready: bool,
    /// Extra model files that can be added.
    #[serde(default)]
    pub optional_packages: Vec<OptionalPackage>,
    #[serde(default)]
    pub installed_packages: Vec<OptionalPackage>,
    pub runtime_root: PathBuf,
    pub python: PathBuf,
    pub model_paths: Vec<PathBuf>,
    pub model_cache: ModelCache,
    pub local_files: LocalFiles,
    /// Whether its account must have been granted access to DINOv3.
    pub gated_model_access_required: bool,
    pub license_notice: String,
    /// The account of its accelerator. Only the server checks this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub huggingface: Option<HuggingFaceStatus>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
pub struct ModelCache {
    pub local_checkpoints: usize,
    /// In the shared Hugging Face cache, from where they can be linked.
    pub reusable_checkpoints: usize,
    pub total_checkpoints: usize,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
pub struct LocalFiles {
    pub token_saved: bool,
    pub disconnect_available: bool,
    pub remove_models_available: bool,
    pub credentials_managed: bool,
    pub model_files_managed: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema)]
pub struct HuggingFaceStatus {
    pub account: AccountState,
    pub model_access: AccessState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AccountState {
    Checking,
    NotConnected,
    InvalidToken,
    Connected,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AccessState {
    Checking,
    NotConnected,
    AccessDenied,
    Verified,
    Unavailable,
}

/// A model as offered in Studio, with a backend for each accelerator.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct ModelCatalogEntry {
    pub id: String,
    pub title: String,
    pub category: ModelCategory,
    pub backend_ids: Vec<String>,
    /// What it generates, for a model that generates models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<ModelOutput>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelCategory {
    Generation,
    Repart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelOutput {
    TexturedGlb,
    GeometryGlb,
}

impl Family {
    /// The entry of this model in the list that Studio shows.
    pub(crate) fn catalog_entry(self) -> ModelCatalogEntry {
        let generates = self.input_mode().is_some();
        ModelCatalogEntry {
            id: self.id().into(),
            title: self.title().into(),
            category: if generates {
                ModelCategory::Generation
            } else {
                ModelCategory::Repart
            },
            backend_ids: Backend::in_family(self)
                .map(|backend| backend.id.into())
                .collect(),
            output: generates.then_some(if self.textured() {
                ModelOutput::TexturedGlb
            } else {
                ModelOutput::GeometryGlb
            }),
        }
    }
}

/// The status of every backend. Looking for the GPU takes a moment, so it is
/// done once.
pub(crate) fn all(data_root: &Path) -> Vec<BackendStatus> {
    let supported = Accelerator::ALL.map(|accelerator| (accelerator, accelerator.host_supported()));
    BACKENDS
        .iter()
        .map(|backend| {
            let supported = supported
                .iter()
                .any(|(accelerator, supported)| *accelerator == backend.accelerator && *supported);
            ManagedRuntime::new(data_root, backend).status(supported)
        })
        .collect()
}

impl ManagedRuntime {
    fn status(&self, host_supported: bool) -> BackendStatus {
        let environment_ready = host_supported && self.environment_problem().is_none();
        let models_downloaded = self.missing_model_files().is_empty();
        let ready = environment_ready && models_downloaded;
        let packages = OptionalPackage::ALL
            .into_iter()
            .filter(|package| self.backend.supports(*package));
        BackendStatus {
            id: self.backend.id.into(),
            accelerator: self.backend.accelerator,
            status: if !host_supported {
                BackendState::UnsupportedHost
            } else if ready {
                BackendState::Ready
            } else if environment_ready {
                BackendState::ModelFilesRequired
            } else {
                BackendState::EnvironmentRequired
            },
            ready,
            installable: host_supported,
            environment_ready,
            models_downloaded,
            missing: if host_supported {
                self.missing()
            } else {
                Vec::new()
            },
            generation: generation_profile(self.backend.id)
                .map(|profile| serde_json::to_value(profile).expect("bundled profile")),
            mesh_to_mesh_ready: ready && self.backend.family == Family::Lato2,
            optional_packages: packages.clone().collect(),
            installed_packages: packages
                .filter(|package| self.package_ready(*package))
                .collect(),
            runtime_root: self.root().to_path_buf(),
            python: self.python(),
            model_paths: self.model_paths(),
            model_cache: self.model_cache(),
            local_files: self.local_files(),
            gated_model_access_required: self.backend.family.needs_dinov3(),
            license_notice: self.backend.notice.into(),
            huggingface: None,
        }
    }

    fn local_files(&self) -> LocalFiles {
        let credentials = self.backend.accelerator.credential_entries(&self.data_root);
        let models = self.has_removable_model_files();
        LocalFiles {
            token_saved: credentials.as_ref().is_ok_and(|entries| {
                entries.iter().any(|entry| {
                    entry.path.file_name().is_some_and(|name| name == "token") && entry.size > 0
                })
            }),
            disconnect_available: credentials
                .as_ref()
                .is_ok_and(|entries| !entries.is_empty()),
            remove_models_available: models.as_ref().is_ok_and(|present| *present),
            credentials_managed: credentials.is_ok(),
            model_files_managed: models.is_ok(),
        }
    }
}

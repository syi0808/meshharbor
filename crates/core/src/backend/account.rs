//! The Hugging Face account of an accelerator's backends. It is kept in the home
//! directory of the Pixal3D runtime, where earlier versions stored it too.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use super::{Accelerator, Backend, Family, ManagedRuntime};
use crate::{
    CoreError, CoreResult, HuggingFaceAccess, HuggingFaceConnection,
    huggingface_access::{check_connection, check_model_access},
    huggingface_browser::clear_staged_credentials,
    model_environment::ModelEnvironment,
    model_storage::{File, LocalEntry, inspect, non_managed_path, remove_entries},
};

const CACHE: &str = ".cache/huggingface";

impl Accelerator {
    fn account_runtime(self, data_root: &Path) -> ManagedRuntime {
        ManagedRuntime::new(data_root, Backend::of(Family::Pixal3d, self))
    }

    pub(crate) fn account_home(self, data_root: &Path) -> PathBuf {
        self.account_runtime(data_root).home()
    }

    pub(crate) fn token_path(self, data_root: &Path) -> PathBuf {
        self.account_home(data_root).join(CACHE).join("token")
    }

    /// Whether a token is saved. It may have been revoked since.
    pub fn has_token(self, data_root: &Path) -> bool {
        self.token_path(data_root)
            .metadata()
            .is_ok_and(|file| file.is_file() && file.len() > 0)
    }

    pub fn huggingface_connection(
        self,
        data_root: &Path,
        token: Option<&str>,
    ) -> CoreResult<HuggingFaceConnection> {
        check_connection(self.account_command(data_root)?, token)
    }

    pub fn huggingface_model_access(self, data_root: &Path) -> CoreResult<HuggingFaceAccess> {
        check_model_access(self.account_command(data_root)?)
    }

    fn account_command(self, data_root: &Path) -> CoreResult<Command> {
        self.require_host()?;
        let python = ModelEnvironment::require(data_root)?.hf_python();
        let home = self.account_home(data_root);
        fs::create_dir_all(&home)?;
        Ok(self.account_runtime(data_root).command(python))
    }

    pub(crate) fn require_connection(self, data_root: &Path) -> CoreResult<()> {
        if self.has_token(data_root)
            && self.huggingface_connection(data_root, None)? == HuggingFaceConnection::Connected
        {
            return Ok(());
        }
        Err(sign_in_required())
    }

    pub(super) fn require_dinov3(self, data_root: &Path) -> CoreResult<()> {
        match self.huggingface_model_access(data_root)? {
            HuggingFaceAccess::Verified => Ok(()),
            HuggingFaceAccess::NotConnected => Err(sign_in_required()),
            HuggingFaceAccess::AccessDenied => Err(CoreError::OperationUnavailable(
                "Request access to DINOv3 on Hugging Face with the connected account, then install again.".into(),
            )),
        }
    }

    pub(super) fn credential_entries(self, data_root: &Path) -> CoreResult<Vec<LocalEntry>> {
        let runtime = self.account_runtime(data_root);
        if !runtime.is_managed() {
            return Err(non_managed_path());
        }
        let home = format!("{}/home/{CACHE}", runtime.backend.directory());
        inspect(
            data_root,
            &["stored_tokens", "token"].map(|name| (format!("{home}/{name}"), File)),
        )
    }

    pub(crate) fn ensure_managed_credentials(self, data_root: &Path) -> CoreResult<()> {
        self.credential_entries(data_root).map(drop)
    }

    pub fn disconnect_huggingface(self, data_root: &Path) -> CoreResult<()> {
        let entries = self.credential_entries(data_root)?;
        clear_staged_credentials(&self.account_home(data_root).join(CACHE))?;
        remove_entries(entries)
    }
}

pub(crate) fn sign_in_required() -> CoreError {
    CoreError::OperationUnavailable("Sign in to Hugging Face in Studio → Settings → Connections before installing model weights.".into())
}

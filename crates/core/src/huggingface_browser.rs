use std::{
    fs,
    path::{Path, PathBuf},
    process::Stdio,
};

use tokio::process::Command as AsyncCommand;
use uuid::Uuid;

use crate::{
    Accelerator, CoreError, CoreResult,
    command_env::{isolated_command, network_variables},
    model_environment::ModelEnvironment,
};

pub(crate) const PACKAGE: &str = "huggingface-hub==1.20.1";

pub struct HuggingFaceBrowserTool {
    account: Accelerator,
    data_root: PathBuf,
    cli: PathBuf,
    home: PathBuf,
}

impl HuggingFaceBrowserTool {
    pub fn new(account: Accelerator, data_root: &Path) -> CoreResult<Self> {
        let data_root = fs::canonicalize(data_root)?;
        account.ensure_managed_credentials(&data_root).map_err(|_| {
            CoreError::OperationUnavailable(
                "Browser sign-in requires the default managed Hugging Face storage without linked paths. Use an access token instead.".into(),
            )
        })?;
        let cli = ModelEnvironment::require(&data_root)?.hf_cli();
        account.require_host()?;
        let home = account.account_home(&data_root);
        fs::create_dir_all(&home)?;
        Ok(Self {
            account,
            data_root,
            cli,
            home,
        })
    }

    pub fn stage(&self) -> CoreResult<BrowserCredentials> {
        self.account.ensure_managed_credentials(&self.data_root)?;
        let live = self.home.join(".cache/huggingface");
        let staged = live.join(format!(".browser-login-{}", Uuid::new_v4()));
        fs::create_dir_all(&live)?;
        clear_staged_credentials(&live)?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&staged)?;
        let credentials = BrowserCredentials { staged, live };
        let named_tokens = credentials.live.join("stored_tokens");
        if named_tokens.is_file() {
            fs::copy(named_tokens, credentials.staged.join("stored_tokens"))?;
        }
        Ok(credentials)
    }

    pub fn login_command(&self, credentials: &BrowserCredentials) -> AsyncCommand {
        let mut command = AsyncCommand::from(isolated_command(&self.cli));
        command
            .env("HOME", &credentials.staged)
            .env("HF_HOME", &credentials.staged)
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("HF_HUB_DISABLE_UPDATE_CHECK", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("NO_COLOR", "1")
            .envs(network_variables())
            .args(["auth", "login", "--format", "agent", "--force"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        command
    }

    pub fn commit(&self, credentials: BrowserCredentials) -> CoreResult<()> {
        self.account.ensure_managed_credentials(&self.data_root)?;
        credentials.commit()
    }
}

pub struct BrowserCredentials {
    staged: PathBuf,
    live: PathBuf,
}

impl BrowserCredentials {
    fn commit(&self) -> CoreResult<()> {
        for name in ["token", "stored_tokens"] {
            let metadata = fs::symlink_metadata(self.staged.join(name))?;
            if !metadata.file_type().is_file() || metadata.len() == 0 {
                return Err(CoreError::OperationUnavailable(
                    "The login did not produce usable credentials.".into(),
                ));
            }
        }
        fs::rename(
            self.staged.join("stored_tokens"),
            self.live.join("stored_tokens"),
        )?;
        fs::rename(self.staged.join("token"), self.live.join("token"))?;
        Ok(())
    }
}

impl Drop for BrowserCredentials {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.staged);
    }
}

pub(crate) fn clear_staged_credentials(hf_home: &Path) -> CoreResult<()> {
    let entries = match fs::read_dir(hf_home) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let is_stage = name
            .to_str()
            .and_then(|name| name.strip_prefix(".browser-login-"))
            .is_some_and(|id| Uuid::parse_str(id).is_ok());
        if is_stage && entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_credentials_do_not_replace_the_active_token_until_commit() {
        let live =
            std::env::temp_dir().join(format!("meshharbor-browser-stage-{}", Uuid::new_v4()));
        fs::create_dir(&live).unwrap();
        fs::write(live.join("token"), b"prior").unwrap();
        for commit in [false, true] {
            let staged = live.join("staged");
            fs::create_dir(&staged).unwrap();
            let credentials = BrowserCredentials {
                staged: staged.clone(),
                live: live.clone(),
            };
            fs::write(staged.join("token"), b"browser").unwrap();
            fs::write(staged.join("stored_tokens"), b"refresh metadata").unwrap();
            assert_eq!(fs::read(live.join("token")).unwrap(), b"prior");
            if commit {
                credentials.commit().unwrap();
            }
            drop(credentials);
            assert!(!staged.exists());
        }
        assert_eq!(fs::read(live.join("token")).unwrap(), b"browser");
        assert_eq!(
            fs::read(live.join("stored_tokens")).unwrap(),
            b"refresh metadata"
        );
        fs::remove_dir_all(live).unwrap();
    }
}

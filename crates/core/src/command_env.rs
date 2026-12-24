//! The environment every managed command starts from.
//!
//! Managed tools never inherit the caller's environment: account tokens and
//! personal Python settings must not reach them. Each call site adds only what
//! its command needs on top of [`isolated_command`].

use std::{
    env,
    ffi::{OsStr, OsString},
    path::PathBuf,
    process::Command,
};

/// Needed by programs on some platforms wherever they run: temporary file
/// locations, and the directory Windows loads its network and cryptography
/// libraries from. None of these can hold a credential.
const BASE_VARIABLES: [&str; 4] = ["SYSTEMROOT", "TMPDIR", "TEMP", "TMP"];

/// How to reach the network from here: proxies, and the certificates to trust.
const NETWORK_VARIABLES: [&str; 15] = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "GIT_SSL_CAINFO",
    "UV_SYSTEM_CERTS",
    "UV_NATIVE_TLS",
];

/// A command that inherits only the base variables.
pub(crate) fn isolated_command(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    command.env_clear().envs(inherited(&BASE_VARIABLES));
    command
}

/// Proxy and certificate settings for a command that uses the network. A proxy
/// URL can contain a password, so offline commands must not receive these.
pub(crate) fn network_variables() -> impl Iterator<Item = (&'static str, OsString)> {
    inherited(&NETWORK_VARIABLES)
}

/// The named variables that are set in MeshHarbor's own environment.
pub(crate) fn inherited(
    names: &'static [&'static str],
) -> impl Iterator<Item = (&'static str, OsString)> {
    names
        .iter()
        .filter_map(|name| env::var_os(name).map(|value| (*name, value)))
}

/// The system `PATH` with a runtime's own directories first.
pub(crate) fn path_with(directories: impl IntoIterator<Item = PathBuf>) -> OsString {
    let system = env::var_os("PATH").unwrap_or_else(|| {
        if cfg!(unix) {
            "/usr/bin:/bin".into()
        } else {
            OsString::new()
        }
    });
    env::join_paths(directories.into_iter().chain(env::split_paths(&system))).unwrap_or(system)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const PROXY: &str = "http://user:secret@proxy.invalid:3128";

    /// Run the calling test again in a process that has proxy and certificate
    /// settings and an account token. Returns `true` in that process, where the
    /// test should make its assertions.
    pub(crate) fn behind_a_proxy(test: &str) -> bool {
        const MARKER: &str = "MESHHARBOR_TEST_BEHIND_A_PROXY";
        if env::var_os(MARKER).is_some() {
            return true;
        }
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(MARKER, "1")
            .env("HTTPS_PROXY", PROXY)
            .env("https_proxy", PROXY)
            .env("SSL_CERT_FILE", "/certificates.pem")
            .env("SYSTEMROOT", "C:\\Windows")
            .env("HF_TOKEN", "hf_never_forwarded")
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stdout);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{log}{errors}");
        assert!(log.contains("1 passed"), "{test} did not run: {log}");
        false
    }

    pub(crate) fn variable(command: &Command, name: &str) -> Option<OsString> {
        command
            .get_envs()
            .find(|(key, _)| *key == name)
            .and_then(|(_, value)| value.map(OsStr::to_owned))
    }

    pub(crate) fn assert_online(command: &Command) {
        for name in ["HTTPS_PROXY", "https_proxy"] {
            assert_eq!(variable(command, name).unwrap(), PROXY, "{command:?}");
        }
        assert_eq!(
            variable(command, "SSL_CERT_FILE").unwrap(),
            "/certificates.pem"
        );
        assert_isolated(command);
    }

    pub(crate) fn assert_offline(command: &Command) {
        for name in NETWORK_VARIABLES {
            assert_eq!(variable(command, name), None, "{name} in {command:?}");
        }
        assert_isolated(command);
    }

    fn assert_isolated(command: &Command) {
        assert_eq!(variable(command, "SYSTEMROOT").unwrap(), "C:\\Windows");
        assert_eq!(variable(command, "HF_TOKEN"), None);
    }

    #[test]
    fn only_network_commands_receive_proxy_settings() {
        if !behind_a_proxy("command_env::tests::only_network_commands_receive_proxy_settings") {
            return;
        }
        assert_offline(&isolated_command("tool"));
        assert_online(isolated_command("tool").envs(network_variables()));
    }
}

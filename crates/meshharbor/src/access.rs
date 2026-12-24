//! Who may call the loopback API. Loopback alone does not identify a user:
//! every account on the machine can connect to it.
use std::{
    fs, io,
    io::{Read, Write},
    net::SocketAddr,
    path::Path,
};

use axum::{
    Json,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde_json::json;

/// Secrets in here belong to this data directory and never leave the machine.
pub(crate) const SECRETS_DIR: &str = "access";
const API_TOKEN_FILE: &str = "api-token";
const BLENDER_KEY_FILE: &str = "blender-key";
pub(crate) const SECRET_FILES: [&str; 2] = [API_TOKEN_FILE, BLENDER_KEY_FILE];
const DASHBOARD_MARKER: &str = "local-ui-v1";
/// Any local process can guess at the API as fast as it answers.
const MIN_REQUIRED_TOKEN_BYTES: usize = 16;

/// What the server accepts. By default Studio and the Blender add-on only prove
/// that they are a same-origin page or a native client, which other local
/// processes can imitate. With `required` both must present a secret too.
#[derive(Clone)]
pub(crate) struct ApiAccess {
    token: String,
    required: Option<BlenderKey>,
}

#[derive(Clone)]
struct BlenderKey(String);

impl ApiAccess {
    pub(crate) fn open(token: String) -> Self {
        Self {
            token,
            required: None,
        }
    }

    pub(crate) fn required(token: String, blender_key: String) -> Self {
        Self {
            token,
            required: Some(BlenderKey(blender_key)),
        }
    }

    pub(crate) fn is_required(&self) -> bool {
        self.required.is_some()
    }

    fn blender_authorized(&self, headers: &HeaderMap) -> bool {
        self.required.as_ref().is_none_or(|BlenderKey(key)| {
            headers
                .get("x-meshharbor-blender-key")
                .is_some_and(|value| constant_time_equal(value.as_bytes(), key.as_bytes()))
        })
    }

    fn authorized(&self, bearer: bool, dashboard: bool, dashboard_only: bool) -> bool {
        if self.is_required() {
            bearer && (dashboard || !dashboard_only)
        } else {
            dashboard || (bearer && !dashboard_only)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokenSource {
    Generated,
    Configured,
    Saved,
}

pub(crate) struct ApiToken {
    value: String,
    source: TokenSource,
}

impl ApiToken {
    /// Without authentication a new token is made for each run. A required
    /// token is saved instead, so a background service that restarts does not
    /// sign everyone out.
    pub(crate) fn resolve(
        configured: Result<String, std::env::VarError>,
        required_in: Option<&Path>,
    ) -> io::Result<Self> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        match configured {
            Ok(value) if value.trim().is_empty() => Err(invalid(
                "MESHHARBOR_API_TOKEN must not be empty or whitespace-only; unset it to generate a temporary token.",
            )),
            Ok(value) => {
                // HTTP drops spaces around a header value, so they could never match.
                let value = value.trim();
                let usable = value.len() >= MIN_REQUIRED_TOKEN_BYTES
                    && value.bytes().all(|byte| matches!(byte, b' '..=b'~'));
                if required_in.is_some() && !usable {
                    return Err(invalid(
                        "MESHHARBOR_API_TOKEN must have at least 16 characters, all printable ASCII, with --require-auth; unset it to generate one.",
                    ));
                }
                Ok(Self {
                    value: value.to_owned(),
                    source: TokenSource::Configured,
                })
            }
            Err(std::env::VarError::NotPresent) => match required_in {
                Some(root) => Ok(Self {
                    value: saved_secret(root, API_TOKEN_FILE)?,
                    source: TokenSource::Saved,
                }),
                None => Ok(Self {
                    value: uuid::Uuid::new_v4().to_string(),
                    source: TokenSource::Generated,
                }),
            },
            Err(std::env::VarError::NotUnicode(_)) => Err(invalid(
                "MESHHARBOR_API_TOKEN must contain valid Unicode text.",
            )),
        }
    }

    pub(crate) fn value(&self) -> &str {
        &self.value
    }

    pub(crate) fn startup_log(&self, root: &Path) -> String {
        match self.source {
            TokenSource::Generated => format!("temporary bearer token: {}", self.value),
            TokenSource::Configured => {
                "bearer token supplied via MESHHARBOR_API_TOKEN (value not logged)".to_string()
            }
            TokenSource::Saved => format!(
                "authentication required; the token is in {} (value not logged)",
                root.join(SECRETS_DIR).join(API_TOKEN_FILE).display()
            ),
        }
    }
}

/// The key built into the Blender add-on made for this data directory.
pub(crate) fn blender_key(root: &Path) -> io::Result<String> {
    saved_secret(root, BLENDER_KEY_FILE)
}

fn saved_secret(root: &Path, name: &str) -> io::Result<String> {
    let directory = root.join(SECRETS_DIR);
    let path = directory.join(name);
    let read = || -> io::Result<String> {
        let mut value = String::new();
        fs::File::open(&path)?
            .take(256)
            .read_to_string(&mut value)?;
        let value = value.trim();
        if value.len() < MIN_REQUIRED_TOKEN_BYTES || !value.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} is damaged. Delete it and start MeshHarbor again to replace it.",
                    path.display()
                ),
            ));
        }
        Ok(value.to_owned())
    };
    match read() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        result => return result,
    }
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.recursive(true).create(&directory)?;
    // Private from the start, and complete before it has its final name.
    let mut file = tempfile::NamedTempFile::new_in(&directory)?;
    let value = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    file.write_all(value.as_bytes())?;
    file.as_file().sync_all()?;
    match file.persist_noclobber(&path) {
        Ok(_) => Ok(value),
        // Another MeshHarbor process saved one first. Both must use that one.
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => read(),
        Err(error) => Err(error.error),
    }
}

fn denied(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": message}))).into_response()
}

pub(crate) async fn authenticate(
    State(access): State<ApiAccess>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    let headers = request.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok());
    let host_ok = host.is_some_and(is_loopback_authority);
    if path.starts_with("/api/v1/blender/client/") {
        let native = host_ok
            && request.method() == Method::POST
            && ![
                header::ORIGIN,
                header::REFERER,
                HeaderName::from_static("sec-fetch-site"),
            ]
            .iter()
            .any(|name| headers.contains_key(name))
            && headers
                .get("x-meshharbor-blender")
                .is_some_and(|value| value == "local-addon-v1");
        if !native {
            return denied(
                StatusCode::FORBIDDEN,
                "A native loopback Blender client is required.",
            );
        }
        if !access.blender_authorized(headers) {
            return denied(
                StatusCode::UNAUTHORIZED,
                "This server requires authentication. Install the Blender add-on from it again.",
            );
        }
        return next.run(request).await;
    }
    let origin = headers.get(header::ORIGIN);
    let origin_matches_host = origin
        .and_then(|value| value.to_str().ok())
        .zip(host)
        .is_some_and(|(origin, authority)| is_same_http_origin(origin, authority));
    let origin_ok = origin.is_none() || origin_matches_host;
    let authorization = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    let bearer = authorization
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|provided| constant_time_equal(provided.as_bytes(), access.token.as_bytes()));
    let safe_read = request.method() == Method::GET || request.method() == Method::HEAD;
    let origin_required = is_api_path(path) && !safe_read && authorization.is_none();
    if !host_ok || !origin_ok || (origin_required && origin.is_none()) {
        return denied(
            StatusCode::FORBIDDEN,
            "API requests require a loopback Host; tokenless state-changing requests require an exact same-origin Origin.",
        );
    }
    if !is_api_path(path) || path == "/api/v1/health" {
        return next.run(request).await;
    }
    // The built-in Studio is same-origin with this loopback server. Its
    // non-simple marker header prevents HTML forms and cross-origin simple
    // requests from using the tokenless dashboard path. Exact Origin matching
    // above also rejects local services on another port and DNS-rebinding hosts.
    //
    // Browsers omit Origin on some same-origin GETs. Fetch Metadata supplies
    // the browser-enforced provenance in that case; never use this exception
    // for state-changing requests.
    let same_origin_fetch = headers
        .get("sec-fetch-site")
        .and_then(|value| value.to_str().ok())
        == Some("same-origin");
    let dashboard = headers
        .get("x-meshharbor-dashboard")
        .and_then(|value| value.to_str().ok())
        == Some(DASHBOARD_MARKER)
        && (origin_matches_host || (safe_read && origin.is_none() && same_origin_fetch));
    let dashboard_only = path == "/api/v1/blender/install"
        || path.starts_with("/api/v1/connections/cloud/")
        || (request.method() == Method::POST
            && path.starts_with("/api/v1/connections/huggingface/")
            && path.split('/').count() == 6);
    if access.authorized(bearer, dashboard, dashboard_only) {
        return next.run(request).await;
    }
    denied(
        StatusCode::UNAUTHORIZED,
        if access.is_required() && !bearer {
            "This server requires its API token."
        } else if dashboard_only {
            "A same-origin Studio request is required."
        } else {
            "A valid bearer token or same-origin Studio request is required."
        },
    )
}

fn constant_time_equal(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter()
        .zip(right)
        .fold(0u8, |acc, (a, b)| acc | (a ^ b))
        == 0
}

fn is_loopback_authority(authority: &str) -> bool {
    // Do not trim or loosely normalize Host: accepting whitespace or a suffix
    // here makes DNS-rebinding and proxy ambiguity harder to reason about.
    if matches!(
        authority,
        "localhost" | "localhost." | "127.0.0.1" | "[::1]" | "::1"
    ) {
        return true;
    }
    if authority
        .parse::<SocketAddr>()
        .is_ok_and(|address| address.ip().is_loopback())
    {
        return true;
    }
    authority.rsplit_once(':').is_some_and(|(host, port)| {
        port.parse::<u16>().is_ok() && matches!(host, "localhost" | "localhost." | "127.0.0.1")
    })
}

fn is_same_http_origin(origin: &str, authority: &str) -> bool {
    origin.strip_prefix("http://") == Some(authority)
}

pub(crate) fn is_api_path(path: &str) -> bool {
    path == "/api/v1" || path.starts_with("/api/v1/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{AppState, api_router, api_router_with_access};
    use axum::body::Body;
    use meshharbor_core::OperationCore;
    use tower::ServiceExt;

    const TOKEN: &str = "a-token-for-this-test";
    const KEY: &str = "a-blender-key-for-this-test";

    #[test]
    fn api_token_environment_override_rejects_empty_or_whitespace_values() {
        for value in ["", " ", "\t\n"] {
            let error = match ApiToken::resolve(Ok(value.to_string()), None) {
                Ok(_) => panic!("empty token override was accepted"),
                Err(error) => error,
            };
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains("must not be empty"));
        }
    }

    #[test]
    fn api_token_fallback_and_configured_value_have_distinct_log_behavior() {
        let generated = ApiToken::resolve(Err(std::env::VarError::NotPresent), None)
            .unwrap_or_else(|_| panic!("missing override should generate a temporary token"));
        assert_eq!(generated.source, TokenSource::Generated);
        assert!(!generated.value.is_empty());
        assert!(
            generated
                .startup_log(Path::new("/data"))
                .contains(&generated.value),
            "the generated temporary token must be available to a local API client"
        );

        let configured = ApiToken::resolve(Ok("custom-secret-token".to_string()), None)
            .unwrap_or_else(|_| panic!("non-empty override should be accepted"));
        assert_eq!(configured.value, "custom-secret-token");
        assert_eq!(configured.source, TokenSource::Configured);
        assert_eq!(
            configured.startup_log(Path::new("/data")),
            "bearer token supplied via MESHHARBOR_API_TOKEN (value not logged)"
        );
        assert!(
            !configured
                .startup_log(Path::new("/data"))
                .contains(&configured.value)
        );
    }

    #[test]
    fn non_unicode_api_token_override_fails_without_echoing_the_value() {
        let error = ApiToken::resolve(
            Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "secret",
            ))),
            None,
        )
        .err()
        .expect("non-Unicode overrides must fail closed");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(!error.to_string().contains("secret"));
    }

    #[test]
    fn api_token_comparison_checks_full_value() {
        assert!(constant_time_equal(b"a token", b"a token"));
        assert!(!constant_time_equal(b"a token", b"a tokeN"));
        assert!(!constant_time_equal(b"a", b"aa"));
    }

    #[test]
    fn studio_origin_must_match_the_exact_loopback_authority() {
        assert!(is_same_http_origin(
            "http://127.0.0.1:7432",
            "127.0.0.1:7432"
        ));
        assert!(is_same_http_origin(
            "http://localhost:7432",
            "localhost:7432"
        ));
        assert!(!is_same_http_origin(
            "http://localhost:5173",
            "localhost:7432"
        ));
        assert!(!is_same_http_origin(
            "https://localhost:7432",
            "localhost:7432"
        ));
        assert!(!is_same_http_origin(
            "http://localhost:7432.evil.test",
            "localhost:7432"
        ));
    }

    #[test]
    fn host_authority_accepts_only_loopback_names_and_numeric_ports() {
        for authority in [
            "localhost",
            "localhost:7432",
            "localhost.:7432",
            "127.0.0.1",
            "127.0.0.1:7432",
            "[::1]:7432",
        ] {
            assert!(is_loopback_authority(authority), "expected {authority:?}");
        }
        for authority in [
            "localhost.evil.test:7432",
            "notlocalhost:7432",
            "127.0.0.1.evil.test:7432",
            "localhost:7432.evil.test",
            "localhost:7432@evil.test",
            " localhost:7432",
            "localhost:7432 ",
            "localhost:bad",
        ] {
            assert!(
                !is_loopback_authority(authority),
                "unexpectedly accepted {authority:?}"
            );
        }
    }

    #[test]
    fn a_required_token_is_private_and_survives_a_restart() {
        let root = tempfile::tempdir().unwrap();
        let resolve =
            || ApiToken::resolve(Err(std::env::VarError::NotPresent), Some(root.path())).unwrap();
        let first = resolve();
        assert_eq!(first.source, TokenSource::Saved);
        assert_eq!(first.value(), resolve().value());
        assert_ne!(first.value(), blender_key(root.path()).unwrap());
        let log = first.startup_log(root.path());
        assert!(log.contains(API_TOKEN_FILE) && !log.contains(first.value()));
        let path = root.path().join(SECRETS_DIR).join(API_TOKEN_FILE);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&path), 0o600);
            assert_eq!(mode(path.parent().unwrap()), 0o700);
        }
        fs::write(&path, "short").unwrap();
        let damaged = ApiToken::resolve(Err(std::env::VarError::NotPresent), Some(root.path()));
        assert_eq!(
            damaged.err().unwrap().kind(),
            io::ErrorKind::InvalidData,
            "a damaged token must not silently weaken or replace access"
        );
        for unusable in ["hunter2", "     hunter2     ", "비밀번호비밀번호비밀번호"] {
            let error = ApiToken::resolve(Ok(unusable.into()), Some(root.path()));
            assert!(error.err().unwrap().to_string().contains("16 characters"));
        }
        let padded = ApiToken::resolve(Ok(format!(" {TOKEN}\n")), Some(root.path())).unwrap();
        assert_eq!(padded.value(), TOKEN);
    }

    #[tokio::test]
    async fn required_authentication_applies_to_studio_and_blender_too() {
        let root = tempfile::tempdir().unwrap();
        let state = || AppState {
            core: OperationCore::open(root.path()).unwrap(),
            scheduler: std::sync::Arc::default(),
        };
        let open = api_router(state(), TOKEN.into());
        let required =
            api_router_with_access(state(), ApiAccess::required(TOKEN.into(), KEY.into()));
        const STUDIO: &[(&str, &str)] = &[
            ("x-meshharbor-dashboard", DASHBOARD_MARKER),
            ("origin", "http://127.0.0.1:7432"),
        ];
        const BLENDER: &[(&str, &str)] = &[("x-meshharbor-blender", "local-addon-v1")];
        let good = format!("Bearer {TOKEN}");
        let bearer = |value| ("authorization", value);
        let (ok, denied) = (StatusCode::OK, StatusCode::UNAUTHORIZED);
        let poll = "/api/v1/blender/client/poll";
        let meshy = "/api/v1/connections/cloud/meshy";
        // method, path, headers, extra header, without option, with option
        for (method, path, headers, extra, open_status, required_status) in [
            ("GET", "/api/v1/assets", STUDIO, None, ok, denied),
            (
                "GET",
                "/api/v1/assets",
                STUDIO,
                Some(bearer("Bearer wrong")),
                ok,
                denied,
            ),
            ("GET", "/api/v1/assets", STUDIO, Some(bearer(&good)), ok, ok),
            ("GET", "/api/v1/assets", &[], Some(bearer(&good)), ok, ok),
            ("GET", "/api/v1/assets", &[], None, denied, denied),
            // Studio-only calls need both once authentication is required.
            ("DELETE", meshy, STUDIO, None, ok, denied),
            ("DELETE", meshy, STUDIO, Some(bearer(&good)), ok, ok),
            ("DELETE", meshy, &[], Some(bearer(&good)), denied, denied),
            ("POST", poll, BLENDER, None, StatusCode::NO_CONTENT, denied),
            (
                "POST",
                poll,
                BLENDER,
                Some(("x-meshharbor-blender-key", "wrong")),
                StatusCode::NO_CONTENT,
                denied,
            ),
            (
                "POST",
                poll,
                BLENDER,
                Some(("x-meshharbor-blender-key", KEY)),
                StatusCode::NO_CONTENT,
                StatusCode::NO_CONTENT,
            ),
        ] {
            for (app, expected) in [(&open, open_status), (&required, required_status)] {
                let mut request = Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::HOST, "127.0.0.1:7432")
                    .header(header::CONTENT_TYPE, "application/json");
                for (name, value) in headers.iter().copied().chain(extra) {
                    request = request.header(name, value);
                }
                let body = Body::from(json!({"client_id": uuid::Uuid::nil()}).to_string());
                let response = app
                    .clone()
                    .oneshot(request.body(body).unwrap())
                    .await
                    .unwrap();
                assert_eq!(response.status(), expected, "{method} {path} {extra:?}");
            }
        }
        for (app, expected) in [(open, false), (required, true)] {
            let request = Request::get("/api/v1/health").header(header::HOST, "127.0.0.1:7432");
            let response = app
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["auth_required"], expected);
        }
    }
}

//! Serves the Studio files embedded in the binary.
use axum::{
    Json,
    extract::Request,
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::access::is_api_path;

include!(concat!(env!("OUT_DIR"), "/studio_assets.rs"));

pub(crate) async fn api_studio_fallback(request: Request) -> Response {
    if request.method() != Method::GET && request.method() != Method::HEAD {
        return StatusCode::NOT_FOUND.into_response();
    }
    let request_path = request.uri().path();
    if is_api_path(request_path) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error":"API route was not found."})),
        )
            .into_response();
    }

    let accepts_html = request
        .headers()
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("text/html"));
    let asset_path = if request_path == "/" || request_path == "/index.html" {
        "/index.html"
    } else {
        request_path
    };
    let asset = STUDIO_ASSETS
        .iter()
        .find(|asset| asset.path == asset_path)
        .or_else(|| {
            accepts_html
                .then(|| {
                    STUDIO_ASSETS
                        .iter()
                        .find(|asset| asset.path == "/index.html")
                })
                .flatten()
        });

    let Some(asset) = asset else {
        if STUDIO_ASSETS.is_empty() && (request_path == "/" || accepts_html) {
            let response = (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>MeshHarbor Studio</title><body><main><h1>Studio assets are not built</h1><p>Build the client in <code>apps/studio</code>, then rebuild MeshHarbor to embed it.</p></main></body></html>",
            );
            return with_studio_frame_guards(response.into_response());
        }
        return StatusCode::NOT_FOUND.into_response();
    };

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        asset
            .content_type
            .parse()
            .unwrap_or(header::HeaderValue::from_static("application/octet-stream")),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        asset
            .body
            .len()
            .to_string()
            .parse()
            .unwrap_or(header::HeaderValue::from_static("0")),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    let body = if request.method() == Method::HEAD {
        axum::body::Body::empty()
    } else {
        axum::body::Body::from(asset.body)
    };
    with_studio_frame_guards((headers, body).into_response())
}

/// Studio loads only its own files and talks only to this server. Previews use
/// blob URLs, and the mesh decoder is WebAssembly. Inline styles position the UI.
pub(crate) const STUDIO_CSP: &str = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; font-src 'self' data:; connect-src 'self' blob: data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

fn with_studio_frame_guards(mut response: Response) -> Response {
    response.headers_mut().insert(
        header::CONTENT_SECURITY_POLICY,
        header::HeaderValue::from_static(STUDIO_CSP),
    );
    response.headers_mut().insert(
        header::HeaderName::from_static("x-frame-options"),
        header::HeaderValue::from_static("DENY"),
    );
    response
}

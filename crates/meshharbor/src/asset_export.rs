use std::{fmt::Write as _, fs, path::Path, process::Stdio, time::Duration};

use axum::{
    Json,
    extract::{Path as RoutePath, State},
    http::{HeaderMap, HeaderValue, header},
    response::{IntoResponse, Response},
};
use meshharbor_core::{
    Asset, AssetKind, CoreError, CoreResult, MAX_ASSET_BYTES, Store, export_embedded_gltf,
    prepare_blender_glb,
};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::{
    sync::{Semaphore, SemaphorePermit},
    task,
    time::timeout,
};

use crate::{
    blender_bridge::{blender_command, find_blender},
    cli::read_bounded_asset,
    model_format::ModelFormat,
    server::{ApiError, AppState},
};

const SCRIPT: &str = include_str!("../blender/export_asset.py");
static LOCAL_CONVERSION: Semaphore = Semaphore::const_new(1);

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExportRequest {
    format: ModelFormat,
}

enum ExportSource {
    Stored { mime: &'static str, bytes: Vec<u8> },
    Convert { input: ModelFormat, bytes: Vec<u8> },
}

pub(crate) async fn export(
    State(state): State<AppState>,
    RoutePath(asset_id): RoutePath<String>,
    Json(request): Json<ExportRequest>,
) -> Result<Response, ApiError> {
    let format = request.format;
    let (name, source) = task::spawn_blocking(move || {
        let store = state.core.store();
        let asset = store
            .get_asset(&asset_id)?
            .ok_or_else(|| CoreError::NotFound("This asset version no longer exists.".into()))?;
        let source = export_source(store, &asset, format)?;
        Ok::<_, CoreError>((asset.name, source))
    })
    .await
    .map_err(|_| export_failed())??;

    let (mime, bytes) = match source {
        ExportSource::Stored { mime, bytes } => (mime, bytes),
        ExportSource::Convert { input, bytes } => {
            let permit = reserve_conversion()?;
            let convert =
                |to, bytes| convert_with_blender(input.extension(), to, bytes, export_failed);
            let bytes = if format == ModelFormat::Gltf {
                let glb = if input == ModelFormat::Glb {
                    bytes
                } else {
                    convert(ModelFormat::Glb, bytes).await?
                };
                task::spawn_blocking(move || {
                    let _permit = permit;
                    export_embedded_gltf(glb)
                })
                .await
                .map_err(|_| export_failed())??
            } else {
                let _permit = permit;
                convert(format, bytes).await?
            };
            (format.delivered_mime(&bytes), bytes)
        }
    };
    Ok(attachment(&name, format, mime, bytes))
}

fn export_source(store: &Store, asset: &Asset, format: ModelFormat) -> CoreResult<ExportSource> {
    if asset.kind != AssetKind::Mesh {
        return Err(CoreError::InvalidInput(
            "Select a 3D asset to convert.".into(),
        ));
    }
    let input = if asset.mime_type == ModelFormat::Fbx.mime() {
        ModelFormat::Fbx
    } else {
        ModelFormat::Glb
    };
    let primary = asset
        .artifacts
        .iter()
        .find(|file| {
            file.kind != "cloud_export"
                && file.sha256 == asset.sha256
                && file.mime_type == input.mime()
        })
        .ok_or_else(|| CoreError::NotFound("The original 3D file is missing.".into()))?;
    if input == format {
        return Ok(ExportSource::Stored {
            mime: input.mime(),
            bytes: store.read_artifact(&primary.id)?.bytes,
        });
    }
    if let Some(artifact) = asset
        .artifacts
        .iter()
        .find(|file| file.kind == "cloud_export")
    {
        let mime = if artifact.mime_type == format.mime() {
            Some(format.mime())
        } else if artifact.mime_type == "application/zip"
            && asset.metadata["output_format"] == format.extension()
        {
            Some("application/zip")
        } else {
            None
        };
        if let Some(mime) = mime {
            return Ok(ExportSource::Stored {
                mime,
                bytes: store.read_artifact(&artifact.id)?.bytes,
            });
        }
    }
    Ok(ExportSource::Convert {
        input,
        bytes: store.read_artifact(&primary.id)?.bytes,
    })
}

/// Conversions hold whole models in memory, so only one runs at a time.
pub(crate) fn reserve_conversion() -> CoreResult<SemaphorePermit<'static>> {
    LOCAL_CONVERSION.try_acquire().map_err(|_| {
        CoreError::Conflict(
            "Another model conversion is in progress. Try again when it finishes.".into(),
        )
    })
}

/// Converts in a background Blender process, with a conversion reserved. `input` is
/// the file's extension, and `unreadable` the error if Blender cannot load or save it.
pub(crate) async fn convert_with_blender(
    input: &'static str,
    output: ModelFormat,
    bytes: Vec<u8>,
    unreadable: fn() -> CoreError,
) -> CoreResult<Vec<u8>> {
    let blender = find_blender().await.ok_or_else(|| CoreError::OperationUnavailable(
        "This conversion needs Blender 4.2 or later on the computer running MeshHarbor. No Blender add-on is required.".into(),
    ))?;
    let (directory, source, target, script) = task::spawn_blocking(move || {
        let directory = tempfile::Builder::new()
            .prefix("meshharbor-convert-")
            .tempdir()?;
        let source = directory.path().join(format!("source.{input}"));
        let results = directory.path().join("export");
        fs::create_dir(&results)?;
        let target = results.join(format!("model.{}", output.extension()));
        let script = directory.path().join("export_asset.py");
        let bytes = if input == ModelFormat::Glb.extension() {
            prepare_blender_glb(bytes)?
        } else {
            bytes
        };
        fs::write(&source, bytes)?;
        fs::write(&script, SCRIPT)?;
        Ok::<_, CoreError>((directory, source, target, script))
    })
    .await
    .map_err(|_| export_failed())??;
    let mut command = blender_command(&blender.executable);
    command
        .current_dir(directory.path())
        .arg("--factory-startup")
        .arg("--python")
        .arg(script)
        .arg("--")
        .arg(source)
        .arg(&target)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let status = timeout(Duration::from_secs(120), command.status())
        .await
        .map_err(|_| {
            CoreError::OperationUnavailable(
                "The local conversion timed out. Try a smaller model.".into(),
            )
        })?
        .map_err(|_| export_failed())?;
    if !status.success() {
        return Err(unreadable());
    }
    let target = if output == ModelFormat::Obj {
        target.with_extension("zip")
    } else {
        target
    };
    let bytes =
        read_bounded_asset(&target, MAX_ASSET_BYTES)
            .await
            .map_err(|error| match error {
                CoreError::Io(_) => unreadable(),
                other => other,
            })?;
    if bytes.is_empty() {
        return Err(unreadable());
    }
    Ok(bytes)
}

fn export_failed() -> CoreError {
    CoreError::OperationUnavailable(
        "The model could not be converted to this format. The stored asset was not changed.".into(),
    )
}

fn attachment(name: &str, format: ModelFormat, mime: &'static str, bytes: Vec<u8>) -> Response {
    let extension = if mime == "application/zip" {
        "zip"
    } else {
        format.extension()
    };
    let stem = Path::new(name)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("model");
    let mut disposition = format!("attachment; filename=\"model.{extension}\"; filename*=UTF-8''");
    for byte in stem.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_') {
            disposition.push(char::from(byte));
        } else {
            write!(disposition, "%{byte:02X}").expect("write to String");
        }
    }
    write!(disposition, ".{extension}").expect("write to String");
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&disposition).expect("ASCII attachment name"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    (headers, bytes).into_response()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use base64::{Engine, engine::general_purpose::STANDARD};
    use meshharbor_core::OperationCore;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use crate::{job_scheduler::JobScheduler, server::api_router, tests::minimal_triangle_glb};

    #[tokio::test]
    async fn exports_a_stored_version_without_a_new_job_or_asset() {
        let directory = tempfile::tempdir().unwrap();
        let core = OperationCore::open(directory.path()).unwrap();
        let original = minimal_triangle_glb();
        let asset = core.import_asset("테스트 3D.glb", &original).unwrap();
        let provider_fbx = b"provider FBX bytes";
        core.store()
            .add_artifact(
                &asset.id,
                "cloud_export",
                ModelFormat::Fbx.mime(),
                provider_fbx,
            )
            .unwrap();
        let app = api_router(
            AppState {
                core: core.clone(),
                scheduler: Arc::new(JobScheduler::default()),
            },
            "test-token".into(),
        );

        for format in ["glb", "gltf", "fbx"] {
            let response = app
                .clone()
                .oneshot(
                    Request::post(format!("/api/v1/assets/{}/exports", asset.id))
                        .header(header::HOST, "127.0.0.1:7432")
                        .header(header::AUTHORIZATION, "Bearer test-token")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"format":format}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()[header::CONTENT_DISPOSITION],
                format!(
                    "attachment; filename=\"model.{format}\"; filename*=UTF-8''%ED%85%8C%EC%8A%A4%ED%8A%B8%203D.{format}"
                )
            );
            let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
            match format {
                "glb" => assert_eq!(bytes.as_ref(), original),
                "fbx" => assert_eq!(bytes.as_ref(), provider_fbx),
                _ => {
                    let gltf: Value = serde_json::from_slice(&bytes).unwrap();
                    let uri = gltf["buffers"][0]["uri"].as_str().unwrap();
                    let data = STANDARD
                        .decode(
                            uri.strip_prefix("data:application/octet-stream;base64,")
                                .unwrap(),
                        )
                        .unwrap();
                    let json_length =
                        u32::from_le_bytes(original[12..16].try_into().unwrap()) as usize;
                    assert_eq!(data, original[json_length + 28..][..data.len()]);
                    assert_eq!(gltf["meshes"].as_array().unwrap().len(), 1);
                }
            }
        }
        assert!(core.store().list_jobs(10).unwrap().is_empty());
        let version = core.store().get_asset(&asset.id).unwrap().unwrap();
        assert_eq!(version.sha256, asset.sha256);
        assert_eq!(version.artifacts.len(), 2);
    }
}

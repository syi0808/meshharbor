//! The stdio MCP server. Its tools call the running engine, not the data directory.
use std::path::PathBuf;

use base64::{Engine, engine::general_purpose::STANDARD};
use meshharbor_core::MAX_ASSET_BYTES;
use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ContentBlock},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{BoxError, actions, blender_bridge, engine_client};

#[derive(Clone)]
pub(crate) struct McpServer {
    data_dir: PathBuf,
    #[allow(dead_code)]
    tool_router: ToolRouter<Self>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ImportArgs {
    filename: String,
    /// Base64-encoded PNG, JPEG, GLB, FBX, OBJ, or STL bytes, or a ZIP with an OBJ and its materials. The filename's extension tells which.
    bytes_base64: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct BlenderInstallArgs {
    /// Set true only after the owner approves updating the local Blender preferences.
    confirmed: bool,
}

#[tool_router]
impl McpServer {
    pub(crate) fn new(data_dir: PathBuf) -> Self {
        Self {
            data_dir,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        description = "Upload base64-encoded PNG, JPEG, or GLB bytes into the running Studio engine. FBX, OBJ, and STL files are converted to GLB with Blender 4.2 or later. Large local files can be uploaded with the CLI without base64."
    )]
    async fn import_engine_asset(&self, params: Parameters<ImportArgs>) -> CallToolResult {
        engine_tool_result(
            async {
                let bytes = decode_base64(&params.0.bytes_base64)?;
                engine_client::Client::configured()?
                    .import_asset(&params.0.filename, bytes)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Generate a new 3D model from a stored image or text in the running Studio engine. Returns its job ID."
    )]
    async fn generate_model(&self, params: Parameters<actions::GenerateModel>) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .generate(params.0)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Generate 2 to 8 models from one stored image or text with different seeds, to compare them and keep the best. Returns one job ID each. Only for local backends; the jobs run one after another."
    )]
    async fn generate_model_variants(
        &self,
        params: Parameters<actions::GenerateVariants>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .generate_variants(params.0)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Install and enable the Blender add-on on this machine after explicit owner approval. Blender must be closed."
    )]
    async fn install_blender_addon(
        &self,
        params: Parameters<BlenderInstallArgs>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                if !params.0.confirmed {
                    return Err(
                        "Installing the Blender add-on requires explicit owner approval.".into(),
                    );
                }
                let server = engine_client::configured_address()?;
                Ok(serde_json::to_value(
                    blender_bridge::install_local(&self.data_dir, server).await?,
                )?)
            }
            .await,
        )
    }

    #[tool(
        description = "List or show stored versions, or export one exact artifact to a new absolute path inside MESHHARBOR_EXPORT_DIR. matte queues a job that saves a copy of an image with a transparent background, for a cleaner model generation."
    )]
    async fn engine_assets(
        &self,
        params: Parameters<engine_client::Request<engine_client::Assets>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .assets(params.0.request, Some(&self.data_dir))
                    .await
            }
            .await,
        )
    }

    #[tool(description = "List 3D models or their versions, or make a saved version current.")]
    async fn engine_models(
        &self,
        params: Parameters<engine_client::Request<engine_client::Models>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .models(params.0.request)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Edit a saved mesh version: prepare it for the web or a game engine in one job, or simplify, clean up, remesh, unwrap UVs, optimize textures or rendering, compress, run retopology, or preflight QuadriFlow. compare measures how far a version is from another one, such as its source. To separate a part, queue repart_views, save a view that shows the part inside MESHHARBOR_EXPORT_DIR with repart_view, look at it, and call repart with pixels on the part."
    )]
    async fn engine_mesh(
        &self,
        params: Parameters<engine_client::Request<engine_client::Mesh>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .mesh(params.0.request, Some(&self.data_dir))
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "List waiting generation jobs or swap two adjacent jobs before they start."
    )]
    async fn engine_generation_queue(
        &self,
        params: Parameters<engine_client::Request<engine_client::GenerationQueue>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .generation_queue(params.0.request)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "List, inspect, wait for, cancel, or retry a recorded job. A wait returns the job once it finishes, or after at most 50 seconds while it is still running; call it again to keep waiting. Confirm downloads with the owner before retrying runtime installations."
    )]
    async fn engine_jobs(
        &self,
        params: Parameters<engine_client::Request<engine_client::Jobs>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                let mut request = params.0.request;
                if let engine_client::Jobs::Wait {
                    timeout_seconds, ..
                } = &mut request
                {
                    // Many clients give up on a tool call after a minute.
                    *timeout_seconds = Some(timeout_seconds.unwrap_or(50).min(50));
                }
                engine_client::Client::configured()?.jobs(request).await
            }
            .await,
        )
    }

    #[tool(
        description = "Check readiness and manage runtime environments, verified backends, and model files. Ask the owner before installations and removals."
    )]
    async fn engine_runtime(
        &self,
        params: Parameters<engine_client::Request<engine_client::Runtime>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .runtime(params.0.request)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Check a Hugging Face connection or manage browser device authorization for the mlx or cuda account scope. Never accept an access token as a tool argument."
    )]
    async fn engine_connections(
        &self,
        params: Parameters<engine_client::Request<engine_client::Connections>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .connections(params.0.request)
                    .await
            }
            .await,
        )
    }

    #[tool(
        description = "Check Blender, transfer an exact model version, track a transfer, or download the bundled add-on."
    )]
    async fn engine_blender(
        &self,
        params: Parameters<engine_client::Request<engine_client::Blender>>,
    ) -> CallToolResult {
        engine_tool_result(
            async {
                engine_client::Client::configured()?
                    .blender(params.0.request, Some(&self.data_dir))
                    .await
            }
            .await,
        )
    }
}

#[tool_handler]
impl ServerHandler for McpServer {}

fn engine_tool_result(result: Result<Value, BoxError>) -> CallToolResult {
    match result {
        Ok(value) if value.is_object() => CallToolResult::structured(value),
        Ok(value) => CallToolResult::success(vec![ContentBlock::text(value.to_string())]),
        Err(error) => CallToolResult::structured_error(json!({"error": error.to_string()})),
    }
}

pub(crate) fn decode_base64(encoded: &str) -> Result<Vec<u8>, String> {
    decode_base64_with_limit(encoded, MAX_ASSET_BYTES)
}

pub(crate) fn decode_base64_with_limit(
    encoded: &str,
    max_decoded_bytes: usize,
) -> Result<Vec<u8>, String> {
    let raw = encoded.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return Err("Base64 input length must be divisible by four.".into());
    }
    let max_encoded_bytes = max_decoded_bytes
        .div_ceil(3)
        .checked_mul(4)
        .ok_or_else(|| "Base64 size limit is too large.".to_string())?;
    if raw.len() > max_encoded_bytes {
        return Err(format!(
            "Base64 asset exceeds the {max_decoded_bytes}-byte limit."
        ));
    }

    let output = STANDARD
        .decode(raw)
        .map_err(|error| format!("Base64 input is invalid: {error}"))?;
    // Four characters can hold up to two bytes more than the limit allows.
    if output.len() > max_decoded_bytes {
        return Err(format!(
            "Base64 asset exceeds the {max_decoded_bytes}-byte limit."
        ));
    }
    Ok(output)
}

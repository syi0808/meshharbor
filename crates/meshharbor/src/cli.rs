//! Command-line arguments and the offline commands that open the data directory directly.
use std::{net::SocketAddr, path::PathBuf};

use clap::{
    Parser, Subcommand,
    builder::{PossibleValuesParser, TypedValueParser},
};
use meshharbor_core::{
    CoreError, DEFAULT_SIMPLIFY_MAX_ERROR, GenerationInput, GenerationOptions, MAX_ASSET_BYTES,
    MatteOptions, MeshOperation, OperationCore,
};
use serde_json::{Value, json};
use tokio::{fs, io::AsyncReadExt};

use crate::{
    DEFAULT_LISTEN, engine_client, library,
    model_import::import_file,
    output_files::{preflight_cli_output_paths, write_cli_output},
    runtime_api::acquire_generation_runtime_lock,
    service,
};

#[derive(Debug, Parser)]
#[command(
    name = "meshharbor",
    version,
    about = "Local-first 3D asset processing core"
)]
pub(crate) struct Cli {
    #[arg(long, default_value_os_t = default_data_dir())]
    pub(crate) data_dir: PathBuf,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Start the localhost REST API.
    Serve {
        #[arg(long, default_value = DEFAULT_LISTEN)]
        listen: SocketAddr,
        /// Require the API token from Studio and the Blender add-on as well.
        /// Use this if other people have accounts on this machine.
        #[arg(long, env = "MESHHARBOR_REQUIRE_AUTH", value_parser = clap::builder::BoolishValueParser::new())]
        require_auth: bool,
        #[cfg(windows)]
        #[arg(long, hide = true)]
        background_id: Option<uuid::Uuid>,
    },
    /// Manage the background REST API service for the current user.
    Service {
        #[command(subcommand)]
        command: service::ServiceCommand,
    },
    /// Preview or permanently remove this MeshHarbor installation and its local data.
    Uninstall {
        /// Permanently delete the listed files and remove the matching background service.
        #[arg(long)]
        confirm: bool,
        /// Leave the running executable in place (for example, for Cargo to uninstall).
        #[arg(long)]
        keep_binary: bool,
    },
    /// Start the stdio MCP server.
    Mcp,
    /// Control the same running engine, job queue, and models as Studio.
    Engine {
        /// Loopback address of the running MeshHarbor server.
        #[arg(long, global = true, env = engine_client::SERVER_ENV, default_value = DEFAULT_LISTEN, value_parser = engine_client::parse_server)]
        server: SocketAddr,
        #[command(subcommand)]
        command: engine_client::Command,
    },
    /// Install and enable the add-on on this machine with Blender closed.
    InstallBlenderAddon {
        #[arg(long, env = engine_client::SERVER_ENV, default_value = DEFAULT_LISTEN, value_parser = engine_client::parse_server)]
        server: SocketAddr,
    },
    /// Back up or restore a portable inventory, inspect usage and manage Trash.
    Library {
        #[command(subcommand)]
        command: library::Command,
    },
    /// Run offline against the explicitly selected local data directory.
    Local {
        #[command(subcommand)]
        command: LocalCommand,
    },
    /// Mark unfinished jobs as failed after stopping all engine processes for this data directory.
    RecoverJobs {
        #[arg(long, required = true, action = clap::ArgAction::SetTrue)]
        confirm_no_running_meshharbor: bool,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum LocalCommand {
    /// Import a PNG, JPEG, or GLB asset (up to 512 MiB; images up to 16 MiB/16 MP).
    Import { file: PathBuf },
    /// Inspect a supported asset file (up to 512 MiB; images up to 16 MiB/16 MP).
    Inspect { file: PathBuf },
    /// List assets currently in the local store.
    Assets {
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Simplify a previously imported static indexed GLB mesh.
    Simplify {
        asset_id: String,
        #[arg(long)]
        target_triangles: u64,
        #[arg(long, default_value_t = default_max_error())]
        max_error: f32,
        /// Write a new output file; existing files are never overwritten.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Check an imported GLB for retopology without installing or running a backend.
    RetopologyPreflight {
        asset_id: String,
        /// Approximate requested quad count (4 to 50,000); omit for automatic density.
        #[arg(long)]
        target_quads: Option<u32>,
    },
    /// Measure how far the surface of one model is from another. Changes nothing.
    Compare {
        asset_id: String,
        #[command(flatten)]
        options: crate::actions::CompareMeshes,
    },
    /// Save a copy of an imported image with a transparent background.
    Matte {
        asset_id: String,
        /// Trim the picture to the subject, with a small margin.
        #[arg(long)]
        crop: bool,
        /// Also write the PNG to a new file; existing files are never overwritten.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Run a supported local mesh operation. For retopology, --output writes the triangle GLB preview and --quad-output preserves the editable OBJ quads.
    ProcessMesh {
        asset_id: String,
        #[arg(long, value_parser = local_mesh_operation())]
        operation: MeshOperation,
        /// Approximate quad count for mesh.retopology (4 to 50,000); omit for automatic density.
        #[arg(long)]
        target_quads: Option<u32>,
        /// xatlas packing resolution hint for uv.unwrap (64 to 4,096).
        #[arg(long, value_parser = clap::value_parser!(u32).range(64..=4096))]
        resolution: Option<u32>,
        /// Grid resolution for mesh.voxel_remesh (16 to 160, default 96).
        #[arg(long, value_parser = clap::value_parser!(u32).range(
            i64::from(meshharbor_core::MIN_VOXEL_RESOLUTION)..=i64::from(meshharbor_core::MAX_VOXEL_RESOLUTION)
        ))]
        voxel_resolution: Option<u32>,
        /// Chart gutter in atlas texels for uv.unwrap (0 to 64).
        #[arg(long, value_parser = clap::value_parser!(u32).range(0..=64))]
        padding: Option<u32>,
        /// Overdraw optimization threshold for render.optimize (1.0 to 1.5).
        #[arg(long, value_parser = parse_overdraw_threshold)]
        overdraw_threshold: Option<f32>,
        /// Remove duplicate faces for retopology without simplifying the mesh. Requires mesh.cleanup.
        #[arg(long)]
        for_retopology: bool,
        /// Operation parameters as a JSON object, with the names of the REST API. Use it for operations without their own options, such as mesh.prepare.
        #[arg(long, value_parser = parse_cli_json::<serde_json::Map<String, Value>>, conflicts_with_all = ["target_quads", "resolution", "voxel_resolution", "padding", "overdraw_threshold", "for_retopology"])]
        parameters: Option<serde_json::Map<String, Value>>,
        /// Optional new path for a derived GLB or the triangulated retopology preview; existing files are never overwritten.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Optional new path for the original editable quad OBJ from mesh.retopology; existing files are never overwritten.
        #[arg(long)]
        quad_output: Option<PathBuf>,
    },
    /// Generate a GLB using a ready local backend that supports the input.
    Generate {
        #[arg(required_unless_present = "prompt")]
        asset_id: Option<String>,
        #[arg(
            long,
            conflicts_with = "asset_id",
            help = "Text prompt for a backend that supports text-to-3D"
        )]
        prompt: Option<String>,
        #[arg(long, default_value = "auto", value_parser = ["auto", "pixal3d-mlx", "pixal3d-cuda", "trellis2-mlx", "trellis2-cuda", "triposg-mlx", "triposg-cuda", "trellis-text-cuda", "trellis-text-mlx", "lato2-cuda", "lato2-mlx"])]
        backend_id: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 512)]
        resolution: u16,
        #[arg(long, default_value_t = 1024)]
        texture_size: u16,
        #[arg(long, default_value_t = 100_000)]
        target_faces: u32,
        /// Approximate vertex target for LATO.2.
        #[arg(long, value_parser = clap::value_parser!(u32).range(200..=5000))]
        target_vertices: Option<u32>,
        /// Additional backend catalog settings as a JSON object.
        #[arg(long, value_parser = parse_cli_json::<std::collections::BTreeMap<String, Value>>)]
        tuning: Option<std::collections::BTreeMap<String, Value>>,
        /// Posed multiview input as a JSON object; positional asset ID must match the first view.
        #[arg(long, conflicts_with = "prompt", value_parser = parse_cli_json::<meshharbor_core::PosedGenerationInput>)]
        view_input: Option<meshharbor_core::PosedGenerationInput>,
        /// Write a new output file; existing files are never overwritten.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Show implemented operations and detected runtime capabilities.
    Doctor,
}

impl LocalCommand {
    pub(crate) async fn run(
        self,
        root: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            LocalCommand::Import { file } => {
                let bytes = read_bounded_asset(&file, MAX_ASSET_BYTES).await?;
                let name = file
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("asset");
                let core = OperationCore::open(root)?;
                let asset = import_file(&core, name.into(), bytes).await?;
                println!("{}", serde_json::to_string_pretty(&asset)?);
            }
            LocalCommand::Inspect { file } => {
                let bytes = read_bounded_asset(&file, MAX_ASSET_BYTES).await?;
                let name = file
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("asset");
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &OperationCore::open(root)?.inspect_bytes(name, &bytes)?
                    )?
                );
            }
            LocalCommand::Assets { limit } => {
                let assets = OperationCore::open(root)?.store().list_assets(limit)?;
                println!("{}", serde_json::to_string_pretty(&assets)?);
            }
            LocalCommand::Simplify {
                asset_id,
                target_triangles,
                max_error,
                output,
            } => {
                preflight_cli_output_paths(output.as_deref(), None)?;
                let core = OperationCore::open(root)?;
                let result = core.process_mesh_asset(
                    &asset_id,
                    MeshOperation::Simplify,
                    json!({"target_triangles": target_triangles, "max_error": max_error}),
                )?;
                if let Some(path) = output {
                    let artifact = result
                        .asset
                        .artifacts
                        .iter()
                        .find(|artifact| artifact.kind == "derived")
                        .ok_or("Simplification output artifact was not found.")?;
                    let bytes = core.store().read_artifact(&artifact.id)?.bytes;
                    write_cli_output(&path, &bytes)?;
                }
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::RetopologyPreflight {
                asset_id,
                target_quads,
            } => {
                let core = OperationCore::open(root)?;
                let result =
                    core.preflight_retopology_asset(&asset_id, retopology_options(target_quads))?;
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::Compare { asset_id, options } => {
                let result = OperationCore::open(root)?.compare_meshes(
                    &asset_id,
                    &options.reference_asset_id,
                    options.samples,
                )?;
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::Matte {
                asset_id,
                crop,
                output,
            } => {
                preflight_cli_output_paths(output.as_deref(), None)?;
                let core = OperationCore::open(root)?;
                let result = core.matte_image(&asset_id, &MatteOptions { crop })?;
                if let Some(path) = output {
                    let artifact = result
                        .asset
                        .artifacts
                        .first()
                        .ok_or("The image without background was not found.")?;
                    let bytes = core.store().read_artifact(&artifact.id)?.bytes;
                    write_cli_output(&path, &bytes)?;
                }
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::ProcessMesh {
                asset_id,
                operation,
                target_quads,
                resolution,
                voxel_resolution,
                padding,
                overdraw_threshold,
                for_retopology,
                parameters,
                output,
                quad_output,
            } => {
                validate_process_mesh_cli_options(
                    operation,
                    target_quads,
                    quad_output.is_some(),
                    resolution,
                    voxel_resolution,
                    padding,
                    overdraw_threshold,
                )?;
                if for_retopology && operation != MeshOperation::Cleanup {
                    return Err("--for-retopology requires mesh.cleanup.".into());
                }
                preflight_cli_output_paths(output.as_deref(), quad_output.as_deref())?;
                let core = OperationCore::open(root)?;
                let mut parameters = parameters.map(Value::Object).unwrap_or_else(|| {
                    process_mesh_cli_parameters(
                        operation,
                        target_quads,
                        resolution,
                        voxel_resolution,
                        padding,
                        overdraw_threshold,
                    )
                });
                if for_retopology {
                    parameters["for_retopology"] = json!(true);
                }
                let result = core.process_mesh_asset(&asset_id, operation, parameters)?;
                if let Some(path) = output {
                    let artifact = result
                        .asset
                        .artifacts
                        .iter()
                        .find(|artifact| artifact.kind == "derived")
                        .ok_or("Mesh processing output artifact was not found.")?;
                    let bytes = core.store().read_artifact(&artifact.id)?.bytes;
                    write_cli_output(&path, &bytes)?;
                }
                if let Some(path) = quad_output {
                    let artifact = result
                        .asset
                        .artifacts
                        .iter()
                        .find(|artifact| artifact.kind == "quad_topology")
                        .ok_or("Quad retopology OBJ artifact was not found.")?;
                    let bytes = core.store().read_artifact(&artifact.id)?.bytes;
                    write_cli_output(&path, &bytes)?;
                }
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::Generate {
                asset_id,
                prompt,
                backend_id,
                seed,
                resolution,
                texture_size,
                target_faces,
                target_vertices,
                tuning,
                view_input,
                output,
            } => {
                preflight_cli_output_paths(output.as_deref(), None)?;
                let _runtime_lock = acquire_generation_runtime_lock(root)?;
                let core = OperationCore::open(root)?;
                let options = GenerationOptions {
                    backend_id,
                    seed,
                    resolution,
                    texture_size,
                    target_faces,
                    target_vertices,
                    tuning: tuning.unwrap_or_default(),
                    view_input,
                };
                let result = match (asset_id, prompt) {
                    (Some(asset_id), None) => core.generate_image(&asset_id, options)?,
                    (None, Some(prompt)) => {
                        core.generate_model(&GenerationInput::Text { prompt }, options)?
                    }
                    _ => unreachable!("Clap requires one generation input"),
                };
                if let Some(path) = output {
                    let artifact = result
                        .asset
                        .artifacts
                        .iter()
                        .find(|artifact| artifact.kind == "derived")
                        .ok_or("Generation output artifact was not found.")?;
                    let bytes = core.store().read_artifact(&artifact.id)?.bytes;
                    write_cli_output(&path, &bytes)?;
                }
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
            LocalCommand::Doctor => println!(
                "{}",
                serde_json::to_string_pretty(&OperationCore::open(root)?.runtime_doctor())?
            ),
        }
        Ok(())
    }
}

pub(crate) async fn read_bounded_asset(
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<Vec<u8>, CoreError> {
    let read_limit = u64::try_from(max_bytes)
        .ok()
        .and_then(|limit| limit.checked_add(1))
        .ok_or_else(|| CoreError::InvalidInput("Asset size limit is too large.".into()))?;
    let file = fs::File::open(path).await?;
    let mut file = file.take(read_limit);
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).await?;
    if bytes.len() > max_bytes {
        return Err(CoreError::InvalidInput(format!(
            "Asset exceeds the {} MiB input limit.",
            max_bytes / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

pub(crate) fn retopology_options(
    target_quads: Option<u32>,
) -> meshharbor_core::QuadRetopologyOptions {
    meshharbor_core::QuadRetopologyOptions { target_quads }
}

fn default_data_dir() -> PathBuf {
    default_data_dir_for(
        std::env::consts::OS,
        |name| std::env::var_os(name),
        std::env::temp_dir(),
    )
}

pub(crate) fn default_data_dir_for(
    os: &str,
    mut read_var: impl FnMut(&str) -> Option<std::ffi::OsString>,
    fallback: PathBuf,
) -> PathBuf {
    fn non_empty_path(value: Option<std::ffi::OsString>) -> Option<PathBuf> {
        value.filter(|path| !path.is_empty()).map(PathBuf::from)
    }

    if let Some(path) = non_empty_path(read_var("MESHHARBOR_HOME")) {
        return path;
    }

    match os {
        "windows" => {
            if let Some(path) = non_empty_path(read_var("LOCALAPPDATA")) {
                return path.join("MeshHarbor");
            }
            if let Some(path) = non_empty_path(read_var("USERPROFILE")) {
                return path.join("AppData").join("Local").join("MeshHarbor");
            }
            if let Some(path) = non_empty_path(read_var("HOME")) {
                return path.join("AppData").join("Local").join("MeshHarbor");
            }
            fallback.join("MeshHarbor")
        }
        "macos" => non_empty_path(read_var("HOME"))
            .map(|path| {
                path.join("Library")
                    .join("Application Support")
                    .join("MeshHarbor")
            })
            .unwrap_or_else(|| {
                fallback
                    .join("Library")
                    .join("Application Support")
                    .join("MeshHarbor")
            }),
        _ => {
            if let Some(path) = non_empty_path(read_var("XDG_DATA_HOME")) {
                return path.join("meshharbor");
            }
            if let Some(path) = non_empty_path(read_var("HOME")) {
                return path.join(".local").join("share").join("meshharbor");
            }
            fallback.join(".local").join("share").join("meshharbor")
        }
    }
}

/// Simplify has its own command, and LATO.2 and Repart need the running engine.
fn local_mesh_operation() -> impl clap::builder::TypedValueParser<Value = MeshOperation> {
    let ids = MeshOperation::ALL
        .into_iter()
        .filter(|operation| {
            !matches!(
                operation,
                MeshOperation::Simplify | MeshOperation::RetopologyLato2 | MeshOperation::Repart
            )
        })
        .map(MeshOperation::id);
    PossibleValuesParser::new(ids)
        .map(|id| MeshOperation::from_id(&id).expect("listed mesh operation"))
}

fn parse_overdraw_threshold(value: &str) -> Result<f32, String> {
    let threshold = value
        .parse::<f32>()
        .map_err(|error| format!("invalid overdraw threshold: {error}"))?;
    if !threshold.is_finite() || !(1.0..=1.5).contains(&threshold) {
        return Err("must be finite and between 1.0 and 1.5.".into());
    }
    Ok(threshold)
}

fn parse_cli_json<T: serde::de::DeserializeOwned>(value: &str) -> Result<T, String> {
    serde_json::from_str(value).map_err(|error| error.to_string())
}

pub(crate) fn validate_process_mesh_cli_options(
    operation: MeshOperation,
    target_quads: Option<u32>,
    has_quad_output: bool,
    resolution: Option<u32>,
    voxel_resolution: Option<u32>,
    padding: Option<u32>,
    overdraw_threshold: Option<f32>,
) -> Result<(), &'static str> {
    if operation != MeshOperation::Retopology && (target_quads.is_some() || has_quad_output) {
        return Err("--target-quads and --quad-output require mesh.retopology.");
    }
    if operation != MeshOperation::UnwrapUv && (resolution.is_some() || padding.is_some()) {
        return Err("--resolution and --padding require uv.unwrap.");
    }
    if operation != MeshOperation::VoxelRemesh && voxel_resolution.is_some() {
        return Err("--voxel-resolution requires mesh.voxel_remesh.");
    }
    if operation != MeshOperation::OptimizeRendering && overdraw_threshold.is_some() {
        return Err("--overdraw-threshold requires render.optimize.");
    }
    Ok(())
}

pub(crate) fn process_mesh_cli_parameters(
    operation: MeshOperation,
    target_quads: Option<u32>,
    resolution: Option<u32>,
    voxel_resolution: Option<u32>,
    padding: Option<u32>,
    overdraw_threshold: Option<f32>,
) -> Value {
    let mut parameters = json!({});
    match operation {
        MeshOperation::Retopology => {
            if let Some(target_quads) = target_quads {
                parameters["target_quads"] = json!(target_quads);
            }
        }
        MeshOperation::UnwrapUv => {
            let defaults = meshharbor_core::AtlasBakeOptions::default();
            parameters["resolution"] = json!(resolution.unwrap_or(defaults.resolution));
            parameters["padding"] = json!(padding.unwrap_or(defaults.padding));
        }
        MeshOperation::VoxelRemesh => {
            if let Some(voxel_resolution) = voxel_resolution {
                parameters["resolution"] = json!(voxel_resolution);
            }
        }
        MeshOperation::OptimizeRendering => {
            if let Some(threshold) = overdraw_threshold {
                parameters["overdraw_threshold"] = json!(threshold);
            }
        }
        _ => {}
    }
    parameters
}

pub(crate) fn default_max_error() -> f32 {
    DEFAULT_SIMPLIFY_MAX_ERROR
}

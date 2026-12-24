use clap::Parser;
use meshharbor_core::OperationCore;
use rmcp::ServiceExt;
use tracing_subscriber::EnvFilter;

mod access;
mod actions;
mod asset_export;
mod blender_bridge;
mod browser_login;
mod cli;
mod cloud_catalog;
mod cloud_generation;
mod data_dir_lock;
mod engine_client;
mod huggingface_status;
mod job_api;
mod job_scheduler;
mod library;
mod mcp;
mod mesh_api;
mod model_format;
mod model_import;
mod openapi;
mod output_files;
#[cfg(feature = "bundled-quadriflow")]
mod quadriflow_worker;
mod repart_api;
mod runtime_api;
mod server;
mod service;
mod studio;
mod uninstall;

use cli::{Cli, Command};
use mcp::McpServer;
use server::{serve, shutdown_signal};

const DEFAULT_LISTEN: &str = "127.0.0.1:7432";

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Prevents fork/exec lock tests from inheriting another test's live advisory-lock descriptor.
#[cfg(test)]
pub(crate) static DATA_DIR_LOCK_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "bundled-quadriflow")]
    {
        let mut args = std::env::args_os().skip(1);
        if args.next().as_deref()
            == Some(std::ffi::OsStr::new(
                meshharbor_core::LINKED_QUADRIFLOW_WORKER_ARG,
            ))
        {
            return quadriflow_worker::run(args);
        }
    }
    run()
}

#[tokio::main]
async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    #[cfg(windows)]
    if let Command::Serve {
        listen,
        require_auth,
        background_id: Some(id),
    } = &cli.command
    {
        return service::windows::serve(&cli.data_dir, *listen, *require_auth, *id).await;
    }

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("meshharbor=info".parse()?))
        .with_writer(std::io::stderr)
        .init();
    let root = cli.data_dir;
    let _store_lock = if matches!(cli.command, Command::Local { .. }) {
        Some(data_dir_lock::DataDirLock::try_acquire_for_service(&root)?)
    } else {
        None
    };
    match cli.command {
        Command::Serve {
            listen,
            require_auth,
            ..
        } => {
            serve(&root, listen, require_auth, shutdown_signal(), |message| {
                eprintln!("{message}")
            })
            .await?;
        }
        Command::Service { command } => service::run(command, &root)?,
        Command::Uninstall {
            confirm,
            keep_binary,
        } => uninstall::run(&root, confirm, keep_binary)?,
        Command::Mcp => {
            let server = McpServer::new(root);
            let service = server.serve(rmcp::transport::stdio()).await?;
            let cancellation = service.cancellation_token();
            let waiting = service.waiting();
            tokio::pin!(waiting);
            let closed = tokio::select! {
                result = &mut waiting => result,
                _ = shutdown_signal() => {
                    cancellation.cancel();
                    waiting.await
                }
            };
            closed?;
        }
        Command::Engine { server, command } => {
            let waits_for_success = command.waits_for_success();
            let result = command
                .run(server)
                .await
                .map_err(|error| -> Box<dyn std::error::Error> { error })?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            if waits_for_success && result["state"] != "succeeded" {
                return Err(format!(
                    "The job did not succeed. Its state is {}.",
                    result["state"].as_str().unwrap_or("unknown")
                )
                .into());
            }
        }
        Command::InstallBlenderAddon { server } => {
            let result = blender_bridge::install_local(&root, server).await?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::Library { command } => {
            library::run(command, &root).map_err(|e| -> Box<dyn std::error::Error> { e })?
        }
        Command::Local { command } => command.run(&root).await?,
        Command::RecoverJobs { .. } => {
            let _data_dir_lock = data_dir_lock::DataDirLock::try_acquire_for_recovery(&root)?;
            let core = OperationCore::open(&root)?;
            let recovered = core.store().recover_interrupted_jobs()?;
            eprintln!(
                "Marked {} interrupted job(s) as failed. Existing assets and download caches were left untouched; inspect them before retrying.",
                recovered.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

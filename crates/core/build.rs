use std::{env, fs, path::PathBuf};

#[path = "build_support/runtime_bundle.rs"]
mod runtime_bundle;

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    // A relative path keeps the generated file and Cargo's records independent
    // of where the checkout is.
    let runtimes = PathBuf::from("../../runtimes");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support/runtime_bundle.rs");
    println!("cargo:rerun-if-changed={}", runtimes.display());

    let bundles = runtime_bundle::collect(&runtimes)
        .unwrap_or_else(|error| panic!("could not bundle the model runtimes: {error}"));
    fs::write(
        out_dir.join("runtime_bundles.rs"),
        runtime_bundle::source(&bundles, &manifest_dir),
    )
    .expect("write the runtime bundle table");
}

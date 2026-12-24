fn main() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=vendor");

    // Release builds leave NDEBUG undefined, as upstream does. The solver checks its
    // own state with assertions, and it runs in a process that may abort.
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++14")
        // Without optimization, Eigen makes the solver too slow for debug builds.
        .opt_level(2)
        // Makes Eigen refuse to compile any part that is not under a permissive license.
        .define("EIGEN_MPL2_ONLY", None)
        .include("src")
        .include("vendor/quadriflow/src")
        .include("vendor/lemon")
        .include("vendor/pcg32")
        .include("vendor/eigen")
        .warnings(false)
        .file("src/quad_wrapper.cpp");
    if build.get_compiler().is_like_msvc() {
        build
            .define("_USE_MATH_DEFINES", None)
            .define("_CRT_SECURE_NO_WARNINGS", None)
            .flag("/EHsc")
            .flag("/bigobj");
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if !matches!(arch.as_str(), "x86_64" | "aarch64") {
        // The vendored Eigen has vector code for these processors only.
        build.define("EIGEN_DONT_VECTORIZE", None);
    }
    for file in [
        "adjacent-matrix.cpp",
        "dedge.cpp",
        "hierarchy.cpp",
        "loader.cpp",
        "localsat.cpp",
        "merge-vertex.cpp",
        "optimizer.cpp",
        "parametrizer.cpp",
        "parametrizer-flip.cpp",
        "parametrizer-int.cpp",
        "parametrizer-mesh.cpp",
        "parametrizer-scale.cpp",
        "parametrizer-sing.cpp",
        "subdivide.cpp",
    ] {
        build.file(format!("vendor/quadriflow/src/{file}"));
    }
    build.compile("meshharbor_quadriflow");
}

#![cfg(feature = "experimental-retopology-worker")]

use std::{fs, process::Command};

use meshharbor_core::{RetopologyOptions, remesh_triangles_in_worker};

#[test]
fn worker_adapter_runs_the_real_worker_and_validates_its_mesh() {
    // Discovery is relative to the executable. Give each test run its own
    // installation, including when native and portable tests share target/.
    const CHILD: &str = "MESHHARBOR_TEST_WORKER_INSTALL";
    if std::env::var_os(CHILD).is_none() {
        let executable = std::env::current_exe().unwrap();
        let install = tempfile::tempdir_in(executable.parent().unwrap()).unwrap();
        let harness = install.path().join(executable.file_name().unwrap());
        fs::copy(&executable, &harness).unwrap();
        let worker = install.path().join(format!(
            "meshharbor-retopo-worker{}",
            std::env::consts::EXE_SUFFIX
        ));
        fs::copy(env!("CARGO_BIN_EXE_meshharbor-retopo-worker"), worker).unwrap();
        let child = Command::new(harness)
            .env(CHILD, "1")
            .output()
            .expect("run isolated adapter test");
        assert!(
            child.status.success(),
            "isolated adapter test failed: {}\n{}\n{}",
            child.status,
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr),
        );
        return;
    }

    // The adapter checks that the result is closed, manifold and oriented.
    let (response, report) = remesh_triangles_in_worker(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        &[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
        RetopologyOptions {
            target_edge_ratio: 0.2,
            iterations: 1,
        },
    )
    .expect("closed tetrahedron should remesh");
    assert_eq!(report.input_triangles, 4);
    assert!(report.output_triangles > 4);
    assert_eq!(response.indices.len() as u64, report.output_triangles * 3);
    assert_eq!(response.positions.len() as u64, report.output_vertices);
}

//! Finds the Python source of every model runtime, so that it can be embedded in
//! the binary. A runtime is a directory below `runtimes/` with a `worker.py`.

use std::{
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

/// Runtime source is text. A larger file is probably a model or a sample.
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Kept in the repository for people, not needed to run or install a backend.
const NOT_BUNDLED: [&str; 2] = ["tests", "docs"];

#[derive(Debug, PartialEq, Eq)]
pub struct Bundle {
    /// The path below `runtimes/`, for example `pixal3d/mlx`.
    pub name: String,
    /// Changes with the name or contents of any file.
    pub version: String,
    /// Paths below the runtime directory, in order.
    pub files: Vec<String>,
}

pub fn collect(runtimes: &Path) -> Result<Vec<Bundle>, String> {
    let mut bundles = Vec::new();
    find_bundles(runtimes, "", &mut bundles)?;
    Ok(bundles)
}

fn find_bundles(directory: &Path, name: &str, bundles: &mut Vec<Bundle>) -> Result<(), String> {
    if !name.is_empty() && directory.join("worker.py").is_file() {
        let mut files = Vec::new();
        list_files(directory, "", &mut files)?;
        let mut hash = Sha256::new();
        for file in &files {
            let contents =
                fs::read(directory.join(file)).map_err(|error| describe(file, &error))?;
            if std::str::from_utf8(&contents).is_err() {
                return Err(format!("{name}/{file} is not text"));
            }
            for part in [file.as_bytes(), &contents] {
                hash.update((part.len() as u64).to_le_bytes());
                hash.update(part);
            }
        }
        let version = hash.finalize()[..6]
            .iter()
            .fold(String::new(), |text, byte| format!("{text}{byte:02x}"));
        bundles.push(Bundle {
            name: name.into(),
            version,
            files,
        });
        return Ok(());
    }
    for (entry, path, is_directory) in entries(directory)? {
        if is_directory {
            find_bundles(&path, &join(name, &entry), bundles)?;
        }
    }
    Ok(())
}

fn list_files(directory: &Path, relative: &str, files: &mut Vec<String>) -> Result<(), String> {
    for (entry, path, is_directory) in entries(directory)? {
        let relative_path = join(relative, &entry);
        if is_directory {
            if !(relative.is_empty() && NOT_BUNDLED.contains(&entry.as_str())) {
                list_files(&path, &relative_path, files)?;
            }
            continue;
        }
        let size = path
            .metadata()
            .map_err(|error| describe(&relative_path, &error))?
            .len();
        if size > MAX_FILE_BYTES {
            return Err(format!("{} is too large to embed", path.display()));
        }
        files.push(relative_path);
    }
    Ok(())
}

/// The files and directories that belong to the source, sorted by name.
fn entries(directory: &Path) -> Result<Vec<(String, PathBuf, bool)>, String> {
    let mut found = Vec::new();
    let failed = |error| describe(&directory.display().to_string(), &error);
    for entry in fs::read_dir(directory).map_err(failed)? {
        let entry = entry.map_err(failed)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|name| format!("{name:?} is not a portable file name"))?;
        // Left behind by editors, Python and package builds.
        if name.starts_with('.')
            || name == "__pycache__"
            || name.ends_with(".pyc")
            || name.ends_with(".egg-info")
        {
            continue;
        }
        let kind = entry.file_type().map_err(failed)?;
        if !kind.is_dir() && !kind.is_file() {
            return Err(format!("{} is a link", entry.path().display()));
        }
        found.push((name, entry.path(), kind.is_dir()));
    }
    found.sort();
    Ok(found)
}

fn join(directory: &str, name: &str) -> String {
    if directory.is_empty() {
        name.into()
    } else {
        format!("{directory}/{name}")
    }
}

fn describe(name: &str, error: &std::io::Error) -> String {
    format!("{name}: {error}")
}

/// Rust source of the table of bundles, for `include!`.
pub fn source(bundles: &[Bundle], manifest_dir: &Path) -> String {
    let runtimes = manifest_dir.join("../../runtimes");
    let mut code = String::from("&[\n");
    for bundle in bundles {
        let _ = writeln!(
            code,
            "Bundle {{ name: {:?}, version: {:?}, files: &[",
            bundle.name, bundle.version
        );
        for file in &bundle.files {
            let path = runtimes.join(&bundle.name).join(file);
            let _ = writeln!(
                code,
                "({file:?}, include_str!({:?})),",
                path.display().to_string()
            );
        }
        code.push_str("] },\n");
    }
    code.push_str("]\n");
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Runtimes(PathBuf);

    impl Runtimes {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir()
                .join(format!("meshharbor-bundle-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let runtimes = Self(root);
            runtimes.write("one/worker.py", "print(1)");
            runtimes
        }

        fn write(&self, path: &str, contents: impl AsRef<[u8]>) {
            let path = self.0.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }

        fn version(&self) -> String {
            collect(&self.0).unwrap()[0].version.clone()
        }
    }

    impl Drop for Runtimes {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn bundles_are_the_directories_with_a_worker() {
        let runtimes = Runtimes::new("names");
        runtimes.write("nested/two/worker.py", "print(2)");
        runtimes.write("nested/two/models/net.py", "");
        runtimes.write("nested/two/models/tests/data.txt", "");
        for ignored in [
            "README.md",
            "nested/two/tests/test_net.py",
            "nested/two/docs/image.png",
            "nested/two/__pycache__/net.pyc",
            "nested/two/.DS_Store",
            "nested/two/two.egg-info/PKG-INFO",
        ] {
            runtimes.write(ignored, [0xff, 0xfe]);
        }
        let bundles = collect(&runtimes.0).unwrap();
        let names = bundles.iter().map(|bundle| bundle.name.as_str());
        assert!(names.eq(["nested/two", "one"]));
        assert_eq!(
            bundles[0].files,
            ["models/net.py", "models/tests/data.txt", "worker.py"]
        );
        let code = source(&bundles, Path::new("/repository/crates/core"));
        assert!(code.contains("runtimes/nested/two/models/net.py"));
        assert_eq!(code.matches("include_str!").count(), 4);
    }

    #[test]
    fn the_version_follows_names_and_contents() {
        let runtimes = Runtimes::new("version");
        let first = runtimes.version();
        assert_eq!(first.len(), 12);
        assert_eq!(runtimes.version(), first);
        runtimes.write("one/tests/test_worker.py", "ignored");
        assert_eq!(runtimes.version(), first);
        runtimes.write("one/a.py", "b");
        let second = runtimes.version();
        fs::rename(runtimes.0.join("one/a.py"), runtimes.0.join("one/ab.py")).unwrap();
        runtimes.write("one/ab.py", "");
        assert!(first != second && second != runtimes.version());
    }

    #[test]
    fn files_that_do_not_belong_in_the_binary_are_errors() {
        let runtimes = Runtimes::new("rejected");
        runtimes.write("one/model.bin", [0xff, 0xfe]);
        assert!(collect(&runtimes.0).unwrap_err().contains("is not text"));
        runtimes.write("one/model.bin", vec![b'a'; MAX_FILE_BYTES as usize + 1]);
        assert!(collect(&runtimes.0).unwrap_err().contains("too large"));
        #[cfg(unix)]
        {
            fs::remove_file(runtimes.0.join("one/model.bin")).unwrap();
            std::os::unix::fs::symlink("worker.py", runtimes.0.join("one/link.py")).unwrap();
            assert!(collect(&runtimes.0).unwrap_err().contains("is a link"));
        }
    }
}

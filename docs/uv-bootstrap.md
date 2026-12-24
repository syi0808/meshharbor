# Pinned uv bootstrap

On service startup, MeshHarbor checks `MESHHARBOR_UV` if configured, then looks for existing uv and CPython 3.13. It links reusable tools into `<app-data>/model-environment/downloads`; status reads use those selections instead of searching the host again. Restart the service to discover tools installed since startup. Startup does not download or install packages.

When **Set up environment** is confirmed, MeshHarbor downloads only missing or unlinkable tools. It installs pinned uv under `<app-data>/model-environment/downloads/tools/uv-0.13.8` and Python 3.13, if it is missing, under the same downloads directory's `python` subdirectory. On platforms that restrict symlinks, such as Windows without symlink privileges, setup uses private downloads when linking is not possible. Use `meshharbor engine runtime setup-environment --confirmed` to request the same setup from the CLI.

The release is pinned to the immutable official GitHub release [0.13.8](https://github.com/astral-sh/uv/releases/tag/0.13.8). The selected asset is chosen from the running OS, CPU architecture, and Linux GNU/musl ABI. Supported targets are macOS arm64/x86-64, Windows arm64/x86-64, and Linux arm64/x86-64 with GNU or musl. Other targets fail with an actionable error and can use an explicitly configured uv executable.

Before extraction or execution, MeshHarbor downloads the asset over HTTPS from `github.com/astral-sh/uv`, limits it to 32 MiB, and verifies its SHA-256 against a compile-time digest pinned from the official release metadata. No release script, shell command string, moving `latest` URL, or unauthenticated checksum fetched at runtime is used. The binary is staged in the MeshHarbor app data directory, checked with `uv --version`, then atomically moved into its versioned tools directory. A failed or interrupted transfer does not replace an existing executable. Concurrent setup attempts use unique staging directories.

The download requires `curl` to be available on `PATH`. Archive extraction uses system `tar` on Unix-like platforms and PowerShell's `Expand-Archive` on Windows. If any prerequisite is absent, setup returns an error; it does not silently run a second installer path. Users behind a restricted network may need to allow the official GitHub release host. The app never changes the host network policy.

Shared tool downloads require explicit environment setup. Model runtime dependencies and weights are not installed during that setup. This bootstrap does not enable CUDA or make the Pixal3D MLX backend available on non-Apple-Silicon systems.

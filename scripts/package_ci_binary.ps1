param(
    [Parameter(Mandatory)]
    [string] $Target
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$packageName = "meshharbor-$Target"
$binaryName = $IsWindows ? 'meshharbor.exe' : 'meshharbor'
$extension = $IsWindows ? 'zip' : 'tar.gz'
$archiveName = "$packageName.$extension"
$output = New-Item -ItemType Directory -Path 'target/ci-packages' -Force
$archive = Join-Path $output.FullName $archiveName
$scratch = [System.IO.Directory]::CreateTempSubdirectory('meshharbor-ci-').FullName

try {
    $packageRoot = Join-Path $scratch $packageName
    New-Item -ItemType Directory -Path $packageRoot | Out-Null
    Copy-Item -LiteralPath "target/$Target/release/$binaryName" -Destination $packageRoot

    $notices = @(
        'LICENSE'
        'THIRD-PARTY-NOTICES.md'
        'apps/studio/THIRD-PARTY-LICENSES.txt'
        'apps/studio/THIRD-PARTY-NOTICES.md'
        'crates/core/models/u2netp/LICENSE'
        'crates/core/models/u2netp/LICENSE-rembg'
        'crates/core/models/u2netp/README.md'
        'crates/quadriflow-sys/THIRD_PARTY_NOTICES.md'
        'crates/quadriflow-sys/src/BOOST-LICENSE_1_0.txt'
        'crates/quadriflow-sys/vendor/eigen/COPYING.APACHE'
        'crates/quadriflow-sys/vendor/eigen/COPYING.BSD'
        'crates/quadriflow-sys/vendor/eigen/COPYING.MPL2'
        'crates/quadriflow-sys/vendor/lemon/LICENSE'
        'crates/quadriflow-sys/vendor/pcg32/LICENSE'
        'crates/quadriflow-sys/vendor/quadriflow/LICENSE.txt'
        'crates/xatlas-sys/THIRD_PARTY_NOTICES.md'
        'crates/xatlas-sys/vendor/xatlas/LICENSE'
    )
    # The binary contains the source of every model runtime.
    $notices += Get-ChildItem -Path 'runtimes' -Recurse -File |
        Where-Object { $_.Name -eq 'README.md' -or $_.Directory.Name -eq 'licenses' } |
        ForEach-Object { [System.IO.Path]::GetRelativePath($PWD.Path, $_.FullName) }
    foreach ($notice in $notices) {
        $destination = Join-Path $packageRoot $notice
        New-Item -ItemType Directory -Path (Split-Path $destination) -Force | Out-Null
        Copy-Item -LiteralPath $notice -Destination $destination -Recurse
    }

    $extracted = Join-Path $scratch 'extracted'
    New-Item -ItemType Directory -Path $extracted | Out-Null
    if ($IsWindows) {
        Compress-Archive -LiteralPath $packageRoot -DestinationPath $archive -Force
        Expand-Archive -LiteralPath $archive -DestinationPath $extracted
    } else {
        tar -czf $archive -C $scratch $packageName
        tar -xzf $archive -C $extracted
    }
    node scripts/smoke_embedded_studio.mjs (Join-Path $extracted "$packageName/$binaryName")

    $checksum = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    "$checksum  $archiveName" | Set-Content -LiteralPath "$archive.sha256" -Encoding ascii
} finally {
    Remove-Item -LiteralPath $scratch -Recurse -Force
}

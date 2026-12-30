# SPDX-License-Identifier: Apache-2.0
#
# Install the latest prebuilt `breakbone` binary on Windows (x64).
#
#   irm https://raw.githubusercontent.com/human-being-audio/breakbone-cli/main/scripts/install.ps1 | iex
#
# Environment:
#   BREAKBONE_VERSION      Release tag to install, e.g. v0.2.0 (default: latest)
#   BREAKBONE_INSTALL_DIR  Where to put the binary (default: %LOCALAPPDATA%\Programs\breakbone)
#   BREAKBONE_BASE_URL     Download location override (used by CI)

& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'

    $repo = 'https://github.com/human-being-audio/breakbone-cli'
    $archive = 'breakbone-windows-x64.zip'
    $version = if ($env:BREAKBONE_VERSION) { $env:BREAKBONE_VERSION } else { 'latest' }
    $installDir = if ($env:BREAKBONE_INSTALL_DIR) { $env:BREAKBONE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\breakbone' }
    $base = if ($env:BREAKBONE_BASE_URL) { $env:BREAKBONE_BASE_URL }
            elseif ($version -eq 'latest') { "$repo/releases/latest/download" }
            else { "$repo/releases/download/$version" }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) "breakbone-$([Guid]::NewGuid())"
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "Downloading $archive ($version)..."
        Invoke-WebRequest -UseBasicParsing "$base/$archive" -OutFile "$tmp\$archive"
        Invoke-WebRequest -UseBasicParsing "$base/SHA256SUMS" -OutFile "$tmp\SHA256SUMS"

        $line = Get-Content "$tmp\SHA256SUMS" | Where-Object { $_ -match "\s$([regex]::Escape($archive))$" }
        $actual = (Get-FileHash "$tmp\$archive" -Algorithm SHA256).Hash
        if (-not $line -or ($line -split '\s+')[0] -ne $actual) { throw "Checksum mismatch for $archive" }

        Expand-Archive "$tmp\$archive" -DestinationPath $tmp
        New-Item -ItemType Directory -Force -Path $installDir | Out-Null
        Copy-Item "$tmp\breakbone-windows-x64\breakbone.exe" $installDir -Force
        Write-Host "Installed $(& "$installDir\breakbone.exe" --version) to $installDir"

        if (($env:Path -split ';') -notcontains $installDir) {
            Write-Host "Add it to your PATH for this session:  `$env:Path = `"$installDir;`$env:Path`""
            Write-Host "To keep it, add $installDir under Settings > Environment Variables."
        }
    }
    finally {
        Remove-Item -Recurse -Force $tmp
    }
}

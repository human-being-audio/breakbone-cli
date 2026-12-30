#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Install the latest prebuilt `breakbone` binary on macOS or Linux.
#
#   curl -fsSL https://raw.githubusercontent.com/human-being-audio/breakbone-cli/main/scripts/install.sh | sh
#
# Environment:
#   BREAKBONE_VERSION      Release tag to install, e.g. v0.2.0 (default: latest)
#   BREAKBONE_INSTALL_DIR  Where to put the binary (default: ~/.local/bin)
#   BREAKBONE_BASE_URL     Download location override (used by CI)

set -eu

main() {
  repo="https://github.com/human-being-audio/breakbone-cli"
  version="${BREAKBONE_VERSION:-latest}"
  install_dir="${BREAKBONE_INSTALL_DIR:-$HOME/.local/bin}"

  case "$(uname -s)-$(uname -m)" in
    Darwin-*) target="macos-universal" ;;
    Linux-x86_64 | Linux-amd64) target="linux-x64" ;;
    Linux-aarch64 | Linux-arm64) target="linux-arm64" ;;
    *) fail "no prebuilt binary for $(uname -s) $(uname -m); build from source: $repo#build-from-source" ;;
  esac

  if [ "$version" = "latest" ]; then
    base="$repo/releases/latest/download"
  else
    base="$repo/releases/download/$version"
  fi
  base="${BREAKBONE_BASE_URL:-$base}"
  archive="breakbone-$target.tar.gz"

  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT

  echo "Downloading $archive ($version)..."
  curl -fsSL -o "$tmp/$archive" "$base/$archive" || fail "could not download $base/$archive"
  curl -fsSL -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" || fail "could not download $base/SHA256SUMS"

  expected="$(awk -v f="$archive" '$2 == f { print $1 }' "$tmp/SHA256SUMS")"
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$tmp/$archive" | awk '{ print $1 }')"
  else
    actual="$(shasum -a 256 "$tmp/$archive" | awk '{ print $1 }')"
  fi
  if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
    fail "checksum mismatch for $archive"
  fi

  tar -xzf "$tmp/$archive" -C "$tmp"
  mkdir -p "$install_dir"
  install -m 755 "$tmp/breakbone-$target/breakbone" "$install_dir/breakbone"
  echo "Installed $("$install_dir/breakbone" --version) to $install_dir/breakbone"

  found="$(command -v breakbone || true)"
  if [ -z "$found" ]; then
    echo "Add it to your PATH:  export PATH=\"$install_dir:\$PATH\""
  elif [ "$found" != "$install_dir/breakbone" ]; then
    echo "Note: another breakbone comes first on your PATH: $found"
  fi
}

fail() {
  echo "Error: $1" >&2
  exit 1
}

main

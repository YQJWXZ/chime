#!/usr/bin/env bash
# Downloads the platform-independent full Chinese lexicon (`core.imedict`) from the official
# macOS app zip release, verifying it against the release SHA256SUMS.txt when available.
#
# Usage:
#   packaging/linux/fetch-core-dict.sh [output-path] [--force]
#
# Default output: dist/core.imedict. Set CHIME_VERSION to override the Cargo.toml version.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../.." && pwd)"
out="${1:-$repo/dist/core.imedict}"
force="${2:-}"

if [ -f "$out" ] && [ "$force" != "--force" ]; then
    echo "core.imedict already exists: $out (pass --force to replace)"
    exit 0
fi

version="${CHIME_VERSION:-}"
if [ -z "$version" ]; then
    version="$(awk -F'"' '
        /^\[workspace\.package\]/ { in_pkg = 1; next }
        /^\[/ { in_pkg = 0 }
        in_pkg && /^version[[:space:]]*=/ { print $2; exit }
    ' "$repo/Cargo.toml")"
fi
if [ -z "$version" ]; then
    echo "ERROR: could not determine Chime version from Cargo.toml" >&2
    exit 1
fi

asset="Chime-app-v${version}-macos-arm64.zip"
base_url="https://github.com/tyrchen/chime/releases/download/v${version}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/chime-dict.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $asset (v$version)..."
curl -fL --retry 5 --retry-delay 2 -o "$tmp/$asset" "$base_url/$asset"

for tool in unzip; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: required tool '$tool' is not installed" >&2
        exit 1
    fi
done

if curl -fsSL --retry 3 -o "$tmp/SHA256SUMS.txt" "$base_url/SHA256SUMS.txt"; then
    expected="$(awk -v f="$asset" '$2 == f || $2 == "*" f { print $1; exit }' "$tmp/SHA256SUMS.txt")"
    if [ -n "$expected" ]; then
        if command -v sha256sum >/dev/null 2>&1; then
            actual="$(sha256sum "$tmp/$asset" | awk '{print $1}')"
        else
            actual="$(shasum -a 256 "$tmp/$asset" | awk '{print $1}')"
        fi
        if [ "$actual" != "$expected" ]; then
            echo "ERROR: SHA-256 mismatch for $asset" >&2
            echo "  expected: $expected" >&2
            echo "  actual:   $actual" >&2
            exit 1
        fi
        echo "Verified SHA-256 of $asset"
    fi
fi

mkdir -p "$(dirname "$out")"
unzip -p "$tmp/$asset" "Chime.app/Contents/Resources/core.imedict" > "$tmp/core.imedict"
if [ ! -s "$tmp/core.imedict" ]; then
    echo "ERROR: extracted core.imedict is empty or missing from $asset" >&2
    exit 1
fi
mv "$tmp/core.imedict" "$out"
echo "Installed dictionary: $out ($(wc -c < "$out" | tr -d ' ') bytes)"

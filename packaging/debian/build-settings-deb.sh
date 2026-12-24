#!/usr/bin/env bash
# Builds an installable Debian/Ubuntu .deb for the Chime Linux settings app (GTK4 + libadwaita).
#
# Usage:
#   packaging/debian/build-settings-deb.sh [output-dir]
#
# Default output: dist/packages/chime-settings_<version>_<arch>.deb
# Requirements: cmake, g++, pkg-config, libgtk-4-dev, libadwaita-1-dev, libsoup-3.0-dev,
# cargo, dpkg-deb.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../.." && pwd)"
pkg=chime-settings
out_dir="${1:-$repo/dist/packages}"
version="$(awk -F'"' '
    /^\[workspace\.package\]/ { in_pkg = 1; next }
    /^\[/ { in_pkg = 0 }
    in_pkg && /^version[[:space:]]*=/ { print $2; exit }
' "$repo/Cargo.toml")"
if [ -z "$version" ]; then
    echo "ERROR: could not determine Chime version from Cargo.toml" >&2
    exit 1
fi
arch="${DEB_ARCH:-$(dpkg --print-architecture)}"

command -v dpkg-deb >/dev/null 2>&1 || {
    echo "ERROR: dpkg-deb is required (install dpkg-dev)" >&2
    exit 1
}

make -C "$repo" SETTINGS_PREFIX=/usr settings-build

stage="$(mktemp -d "${TMPDIR:-/tmp}/chime-settings-deb.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
chmod 755 "$stage"
mkdir -p "$stage/DEBIAN" "$stage/usr/share/doc/$pkg"

DESTDIR="$stage" cmake --install "$repo/linux/settings/build" --prefix /usr --strip
install -Dm644 "$repo/LICENSE" "$stage/usr/share/doc/$pkg/LICENSE"
install -Dm644 "$repo/NOTICE" "$stage/usr/share/doc/$pkg/NOTICE"
install -Dm644 "$repo/docs/linux-settings.md" "$stage/usr/share/doc/$pkg/linux-settings.md"

cat > "$stage/usr/share/doc/$pkg/copyright" <<EOF
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: Chime
Source: https://github.com/tyrchen/chime
License: MITNC-1.0
 See LICENSE and NOTICE in this directory.
EOF

installed_size="$(du -sk "$stage/usr" | awk '{print $1}')"
cat > "$stage/DEBIAN/control" <<EOF
Package: $pkg
Version: $version-1
Architecture: $arch
Maintainer: Chime Linux port maintainers
Installed-Size: $installed_size
Depends: libgtk-4-1, libadwaita-1-0, libsoup-3.0-0, unzip, libc6, libstdc++6
Recommends: chime-fcitx5 | chime-ibus
Section: utils
Priority: optional
Homepage: https://github.com/tyrchen/chime
Description: Offline Chinese Pinyin input method settings app for Chime (Linux)
 Chime Settings is the GTK4 + libadwaita configuration window for the Chime
 offline Pinyin IME on Linux. It edits ~/.config/chime/config.toml (input
 scheme, fuzzy Pinyin, paging, voice dictation) and downloads/verifies the
 optional offline model packs (neural reranker, voice ASR, rewrite LoRA).
EOF

mkdir -p "$out_dir"
deb_path="$out_dir/${pkg}_${version}-1_${arch}.deb"
dpkg-deb --root-owner-group --build "$stage" "$deb_path"
echo "Built $deb_path"

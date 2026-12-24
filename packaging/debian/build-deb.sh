#!/usr/bin/env bash
# Builds an installable Debian/Ubuntu .deb for the Chime Fcitx5 addon and full dictionary.
#
# Usage:
#   packaging/debian/build-deb.sh [output-dir]
#
# Default output: dist/packages/chime-fcitx5_<version>_<arch>.deb
# Requirements: cmake, fcitx5 dev packages, cargo, dpkg-deb, plus network access if
# dist/core.imedict has not been fetched/built yet.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../.." && pwd)"
pkg=chime-fcitx5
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

if [ ! -f "$repo/dist/core.imedict" ]; then
    echo "dist/core.imedict is missing; fetching the official release dictionary..."
    bash "$repo/packaging/linux/fetch-core-dict.sh" "$repo/dist/core.imedict"
fi

# Ensure the addon is built with the /usr prefix so CMake writes Fcitx5's addon and data files
# under /usr/share/fcitx5 and /usr/lib/.../fcitx5.
make -C "$repo" FCITX5_PREFIX=/usr fcitx5-build

stage="$(mktemp -d "${TMPDIR:-/tmp}/chime-deb.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
chmod 755 "$stage"
mkdir -p "$stage/DEBIAN" "$stage/usr/share/doc/$pkg"

# CMake handles libchime-fcitx5.so -> FCITX_INSTALL_ADDONDIR and the Fcitx5 metadata files.
DESTDIR="$stage" cmake --install "$repo/linux/fcitx5/build" --prefix /usr --strip
install -Dm644 "$repo/dist/core.imedict" "$stage/usr/share/chime/core.imedict"
install -Dm644 "$repo/LICENSE" "$stage/usr/share/doc/$pkg/LICENSE"
install -Dm644 "$repo/NOTICE" "$stage/usr/share/doc/$pkg/NOTICE"
install -Dm644 "$repo/docs/linux-fcitx5.md" "$stage/usr/share/doc/$pkg/linux-fcitx5.md"
install -Dm644 "$repo/packaging/linux/90-fcitx5-chime.conf" \
    "$stage/usr/share/doc/$pkg/90-fcitx5-chime.conf.example"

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
Depends: fcitx5 (>= 5.1.7), fcitx5-chinese-addons, libc6, libstdc++6
Recommends: fcitx5-frontend-gtk3 | fcitx5-frontend-gtk4 | fcitx5-frontend-qt5, pipewire-pulse | pulseaudio-utils | alsa-utils, wl-clipboard | xclip | xsel
Section: utils
Priority: optional
Homepage: https://github.com/tyrchen/chime
Description: Offline Chinese Pinyin input method for Fcitx5 (Chime)
 Chime is a fully offline Chinese Pinyin input method with a Rust engine and a
 Fcitx5 Linux frontend. This package installs the Fcitx5 addon, input method
 metadata, and the full platform-independent Chinese lexicon (core.imedict).
 .
 Restart Fcitx5 after installation: systemctl --user restart fcitx5.service
 (or log out and back in). See /usr/share/doc/$pkg/linux-fcitx5.md for setup.
EOF

mkdir -p "$out_dir"
deb="$out_dir/${pkg}_${version}-1_${arch}.deb"
dpkg-deb --build --root-owner-group "$stage" "$deb" >/dev/null
echo "Built $deb"
dpkg-deb -I "$deb" | sed -n '1,20p'

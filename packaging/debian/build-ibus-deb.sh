#!/usr/bin/env bash
# Builds an installable Debian/Ubuntu .deb for the Chime IBus engine and full dictionary.
#
# Usage:
#   packaging/debian/build-ibus-deb.sh [output-dir]
#
# Default output: dist/packages/chime-ibus_<version>_<arch>.deb
# Requirements: cmake, libibus-1.0-dev, cargo, dpkg-deb, plus network access if
# dist/core.imedict has not been fetched/built yet.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../.." && pwd)"
pkg=chime-ibus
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

# Ensure the engine and component XML are built with the /usr prefix so the XML's <exec>
# points at /usr/lib/<triplet>/ibus/chime-ibus-engine.
make -C "$repo" IBUS_PREFIX=/usr ibus-build

stage="$(mktemp -d "${TMPDIR:-/tmp}/chime-ibus-deb.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
chmod 755 "$stage"
mkdir -p "$stage/DEBIAN" "$stage/usr/share/doc/$pkg"

# CMake installs the engine, component XML, and dist/core.imedict (when present).
DESTDIR="$stage" cmake --install "$repo/linux/ibus/build" --prefix /usr --strip
install -Dm644 "$repo/LICENSE" "$stage/usr/share/doc/$pkg/LICENSE"
install -Dm644 "$repo/NOTICE" "$stage/usr/share/doc/$pkg/NOTICE"
install -Dm644 "$repo/docs/linux-ibus.md" "$stage/usr/share/doc/$pkg/linux-ibus.md"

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
Depends: ibus, libibus-1.0-5, libc6, libstdc++6
Recommends: ibus-gtk3 | ibus-gtk4, pipewire-pulse | pulseaudio-utils | alsa-utils, wl-clipboard | xclip | xsel
Section: utils
Priority: optional
Homepage: https://github.com/tyrchen/chime
Description: Offline Chinese Pinyin input method for IBus (Chime)
 Chime is a fully offline Chinese Pinyin input method with a Rust engine and a
 native IBus Linux frontend. This package installs the IBus engine, component
 registration, and the full platform-independent Chinese lexicon (core.imedict).
 .
 Restart IBus after installation: ibus restart (or log out and back in).
 Select "Chime Pinyin" in ibus-setup or run: ibus engine chime.
 See /usr/share/doc/$pkg/linux-ibus.md for setup.
EOF

mkdir -p "$out_dir"
deb="$out_dir/${pkg}_${version}-1_${arch}.deb"
dpkg-deb --build --root-owner-group "$stage" "$deb" >/dev/null
echo "Built $deb"
dpkg-deb -I "$deb" | sed -n '1,20p'

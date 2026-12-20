#!/usr/bin/env bash
# Build gpumonitor with its desktop GUI for glibc 2.35 and later (Ubuntu 22.04, Debian 12 and
# newer) and package it as a .deb: the binary in /usr/bin, a menu entry with a Set up action, the
# icon, and the service unit as an example. Needs cargo-zigbuild, Zig, binutils and dpkg.
# Usage: packaging/deb.sh [OUTPUT_DIRECTORY]. DEB_REVISION sets the package revision (default 1).
set -euo pipefail
umask 022
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:-target/deb}")
version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
deb_version="$version-${DEB_REVISION:-1}"
target=x86_64-unknown-linux-gnu
# Neutral paths in place of the home and checkout directories, so the binary names neither.
RUSTFLAGS="--remap-path-prefix=$HOME=/build --remap-path-prefix=$PWD=/src/gpumonitor" \
    CARGO_PROFILE_RELEASE_STRIP=symbols \
    nice -n 19 cargo zigbuild --locked --release --features gui --target "$target.2.35" -j 2
binary="target/$target/release/gpumonitor"
[[ $("$binary" --version) == "gpumonitor $version" ]]
glibc=$(readelf --version-info "$binary" | awk '/Name: GLIBC_/ {print $3}' | sort -V | tail -1)
[[ $glibc == GLIBC_* && $(printf '%s\n' "$glibc" GLIBC_2.35 | sort -V | tail -1) == GLIBC_2.35 ]] ||
    { echo "The binary needs $glibc; build it for glibc 2.35 as above." >&2; exit 1; }
if LC_ALL=C grep -aE '/(home|Users)/[^/*[:cntrl:]]+/|/root/\.(cargo|rustup|cache)/' "$binary" >/dev/null; then
    echo "The binary names a home directory; build it with the path remapping above." >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
root="$work/package"
doc="$root/usr/share/doc/gpumonitor"
install -d -m755 "$root/DEBIAN" "$doc" "$out"
install -Dm755 "$binary" "$root/usr/bin/gpumonitor"
install -Dm644 packaging/gpumonitor.desktop "$root/usr/share/applications/gpumonitor.desktop"
install -Dm644 packaging/gpumonitor.svg "$root/usr/share/icons/hicolor/scalable/apps/gpumonitor.svg"
install -m644 LICENSE "$doc/copyright"
install -m644 patches/sctk-adwaita/LICENSE "$doc/sctk-adwaita-LICENSE"
install -m644 patches/sctk-adwaita/Cantarell-OFL.txt "$doc/Cantarell-OFL.txt"
sed 's|/usr/local/bin/gpumonitor|/usr/bin/gpumonitor|' deploy/gpumonitor.service > "$doc/gpumonitor.service.example"
# The GUI opens these with dlopen, so they are recommended rather than linked; the CLI and serve
# need only libc and the NVIDIA driver's NVML.
cat > "$root/DEBIAN/control" <<CONTROL
Package: gpumonitor
Version: $deb_version
Architecture: amd64
Maintainer: heidrickla <heidrickla@users.noreply.github.com>
Section: utils
Priority: optional
Depends: libc6 (>= 2.35)
Recommends: libegl1, libgl1, libxkbcommon0, libxkbcommon-x11-0, libwayland-client0, libwayland-cursor0, libwayland-egl1, libx11-6, libx11-xcb1, libxcursor1, libxi6, libxrandr2
Description: See what is using each NVIDIA GPU
 Per-process GPU memory and activity, the model files each process has
 loaded, and an LLM's weights, KV cache and compute buffers, from a CLI, a
 desktop window (gpumonitor gui) and a read-only HTTP service with a web page.
 After installing, run gpumonitor setup to choose what to watch.
CONTROL
package="gpumonitor_${deb_version}_amd64.deb"
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}
dpkg-deb --root-owner-group -Zxz --build "$root" "$out/$package" >/dev/null
(cd "$out" && sha256sum "$package" > "$package.sha256")
echo "$out/$package"

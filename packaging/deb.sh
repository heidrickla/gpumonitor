#!/usr/bin/env bash
# Build gpumonitor with its desktop GUI and package it as a .deb: the binary in /usr/bin, a menu
# entry and icon, and the service unit as an example. Usage: packaging/deb.sh [OUTPUT_DIRECTORY]
set -euo pipefail
umask 022
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:-target/deb}")
version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
# Builds of one version from different commits sort by commit date, so an upgrade replaces the older.
stamp=$(git log -1 --format=%cd.%h --date=format:%Y%m%d%H%M)
deb_version="$version+git$stamp-1"
nice -n 19 cargo build --release --locked --features gui -j 2
binary=target/release/gpumonitor
[[ $("$binary" --version) == "gpumonitor $version" ]]
glibc=$(readelf --version-info "$binary" | awk '/Name: GLIBC_/ {print $3}' | sort -V | tail -1)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
root="$work/package"
doc="$root/usr/share/doc/gpumonitor"
install -d -m755 "$root/DEBIAN" "$doc" "$out"
install -Dm755 "$binary" "$root/usr/bin/gpumonitor"
install -Dm644 packaging/gpumonitor.desktop "$root/usr/share/applications/gpumonitor.desktop"
install -Dm644 packaging/gpumonitor.svg "$root/usr/share/icons/hicolor/scalable/apps/gpumonitor.svg"
install -m644 LICENSE "$doc/copyright"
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
Depends: libc6 (>= ${glibc#GLIBC_})
Recommends: libegl1, libgl1, libxkbcommon0, libwayland-client0, libwayland-cursor0, libwayland-egl1, libx11-6, libx11-xcb1, libxcursor1, libxi6, libxrandr2
Description: See what is using each NVIDIA GPU
 Per-process GPU memory and activity, the model files each process has
 loaded, and an LLM's weights, KV cache and compute buffers, from a CLI, a
 desktop window (gpumonitor gui) and a read-only HTTP service with a web page.
CONTROL
package="gpumonitor_${deb_version}_amd64.deb"
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}
dpkg-deb --root-owner-group -Zxz --build "$root" "$out/$package" >/dev/null
(cd "$out" && sha256sum "$package" > "$package.sha256")
echo "$out/$package"

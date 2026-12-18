# Development and contributing

Bug reports, measurements from other GPUs and drivers, and pull requests are welcome. Open an issue first for a change of behavior, so the design in [DESIGN.md](DESIGN.md) can be updated with it.

## Setup

| Step | Command |
|---|---|
| Build | `cargo build --release` |
| Build with the desktop window (Linux) | `cargo build --release --features gui`, then `target/release/gpumonitor gui` |
| Package the .deb | `cargo install --locked cargo-zigbuild` and Zig, then `packaging/deb.sh` writes `target/deb/gpumonitor_<version>-1_amd64.deb` and its `.sha256`. It builds for glibc 2.35 with the home and checkout paths remapped, and refuses a binary that needs a newer glibc or names a home directory. `DEB_REVISION=2` sets the revision. |
| Run setup against a scratch config | `XDG_CONFIG_HOME=/tmp/gm target/release/gpumonitor setup` (the wizard), or with `--yes --remote NAME=URL --no-open` |
| Run the service and the page | `target/release/gpumonitor serve --listen 127.0.0.1:8790`, then open `http://127.0.0.1:8790/` |
| Windows type check from Linux | `rustup target add x86_64-pc-windows-gnu`, then `cargo clippy --target x86_64-pc-windows-gnu --all-targets -- -D warnings` |

## Checks a change passes

| Check | Command |
|---|---|
| Format | `cargo fmt --check` |
| Lint, Linux and Windows code | `cargo clippy --all-targets -- -D warnings`, the same with `--features gui`, and the Windows type check above |
| Tests | `cargo test --features gui` |
| Web page markup | `node --test web/render.test.cjs` (Node 20 or newer) |
| Dependencies | `cargo deny check` |

## Screenshots

The web page screenshots come from a browser. For the desktop window, point a config at the hosts to show and let the window save itself:

```sh
GPUMONITOR_SCREENSHOT_TO=/tmp/gui.ppm target/release/gpumonitor gui --host gpu-rack --host gpu-desk
python3 -c "from PIL import Image; Image.open('/tmp/gui.ppm').save('docs/screenshots/gui.png', optimize=True)"
```

It saves once every host has loaded and closes. `XDG_CONFIG_HOME` selects another config file, for example one naming a server that replays captured JSON with the names replaced, as `docs/screenshots/gui.png` was made. Setup's pages save the same way: `GPUMONITOR_SETUP_PAGE=remotes GPUMONITOR_SCREENSHOT_TO=/tmp/setup.ppm target/release/gpumonitor setup` made `docs/screenshots/setup.png`.

## Install test

Before a release, on a fresh Ubuntu 24.04 guest: `sha256sum -c` refuses a damaged copy, the package installs cleanly with `apt`, `gpumonitor setup --yes` and the wizard save the config and open the window with data, the previous package upgrades to the new one with the config kept, and `apt remove` then `apt purge` leave no files of the package while the user's config and inert login entry stay.

## Conventions

| Topic | Rule |
|---|---|
| Unknown values | `null` in JSON, `n/a` on the page; never 0 |
| Measured and estimated | Kept in separate fields; an estimate is never added into a measured total |
| Web page | Markup only through the `html` tag in `web/render.js`; requests only to the existing `/v1/` routes |
| Theme | `web/airgap-theme` is a vendored copy; change it upstream and copy it in with `theme-sync` |
| Commits | [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): description` |

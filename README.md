# gpumonitor

See what is using each NVIDIA GPU: per-process GPU memory and activity, the model files each process has loaded, and an LLM's weights, KV cache and compute buffers, from a CLI, a web page or a desktop window on Linux and Windows.

![The web page: the device panel with VRAM by process kind, an hour of utilization, memory, temperature and power, and the process table](docs/screenshots/web-overview.png)

![A selected llama-server: GPU memory, the LLM memory split into weights, KV cache and compute buffers, its model and its runtime server](docs/screenshots/web-process.png)

## Quick start

```sh
cargo install --locked --git https://github.com/heidrickla/gpumonitor
gpumonitor serve --listen 127.0.0.1:8790
```

Open `http://127.0.0.1:8790/` for the page above, or ask from another terminal:

```sh
gpumonitor status
```

For the desktop window on Linux, build the .deb in a clone of this repository and install it, then open gpumonitor from the applications menu or run `gpumonitor gui`:

```sh
packaging/deb.sh
sudo apt install ./target/deb/gpumonitor_*_amd64.deb
```

![The desktop window on Linux: hosts on the left with live utilization and memory, the chosen host's GPU with its VRAM by process kind, counters, an hour of history and its processes](docs/screenshots/gui.png)

```text
gpu-host (serve): driver 580.95.05, CUDA 13.0
GPU 0 NVIDIA GeForce RTX 4070 Ti SUPER: 0.42/15.99 GiB, util 3%, 41 C, 22/285 W
  3802 gnome-shell (desktop) compositor 0.33 GiB, 0% GPU, idle
  verdict: free
```

| Requirement | Detail |
|---|---|
| GPU | NVIDIA only, with the NVIDIA driver installed (NVML: `libnvidia-ml.so.1` on Linux, `nvml.dll` on Windows) |
| OS | Linux (tested on Ubuntu 24.04, the desktop window on Ubuntu 26.10) or Windows 11 |
| Build | Rust 1.85 or newer on Linux. Rust 1.95 or newer with the MSVC toolchain on Windows. |
| Desktop window | Linux with Wayland or X11 and OpenGL (EGL or GLX), which the NVIDIA driver provides; Windows 11 |
| Rights | None for the main readings; reading other users' processes on Linux needs `CAP_SYS_PTRACE` and `CAP_DAC_READ_SEARCH` (see [Deployment](docs/usage.md#deployment)) |

| Symptom | Cause and fix |
|---|---|
| `NVML not available: ...` in the output or on the page, and no GPUs | The NVIDIA driver is missing or its library is not on the loader path. Install the driver (`nvidia-smi` must work), then run again. |
| `listen 127.0.0.1:8790: Address already in use` | Another `serve` owns the port. Use it, or pass another port with `--listen`. |
| Processes of other users show no model | Linux hides other users' `/proc/<pid>/maps`. Run `serve` using the [systemd service](docs/usage.md#deployment). |

## Views

| View | What it shows |
|---|---|
| Web | Per-GPU VRAM by process kind, device utilization and temperatures, sortable processes, an hour of history and 24 hours of model events. Select a process to inspect model files and the split between weights, KV cache and compute buffers. The page starts in dark mode with a light toggle. |
| Desktop | `gpumonitor gui` on Linux (from the .deb, or a build with `--features gui`) and Windows. This machine and each remote in the config, with what the web page shows for the chosen one, plus the driver packages. Add or remove a remote from the window. |
| CLI | Inspect the local or configured remote hosts. Use `--json` to read snapshots, fit estimates, history and events from another program. |

The web page is included in the binary. It requests its data from its own server and uses no external assets. Each GPU reports its memory, utilization, power, temperature, clock, fan and throttle readings when the driver exposes them. Model and runtime details include llama.cpp and vLLM throughput when their metrics endpoints are available.

## Commands

| Task | Command |
|---|---|
| Get the current readings and activity verdict | `gpumonitor status` or `gpumonitor snapshot --json` |
| Estimate whether a GGUF fits | `gpumonitor fit model.gguf --ctx 32768` |
| Estimate the largest context for a model | `gpumonitor fit model.gguf --max-ctx` |
| Inspect a recent window | `gpumonitor history --minutes 15` |
| See model starts, stops and changes | `gpumonitor events --hours 24` |
| Wait until one GPU has been idle for 10 seconds | `gpumonitor wait --gpu 0 --until idle --hold 10s` |
| Record samples for 60 seconds | `gpumonitor record --duration 60 gpu.jsonl` |

Point commands at a configured machine with `--host <name>`. The GGUF used for a fit estimate must be readable on the machine running the command. For a model swap, `--max-ctx --replace` treats the GPU memory occupied by model servers as available. The calculation includes model weights, KV cache and an allowance for compute buffers. Each report identifies the host it sampled.

A running service keeps recent readings for the page and the history and event commands. Its Prometheus endpoint is `/metrics`. On Debian-based Linux hosts, the service's `/v1/driver` endpoint reports the loaded NVIDIA module and held NVIDIA packages with their installed and candidate versions. For a persistent service, remote configuration and the JSON fields, see the usage reference.

## Documentation

- [Usage and reference](docs/usage.md) covers CLI options, HTTP routes, JSON, measurements and deployment.
- [Design](docs/DESIGN.md) describes GPU collection and runtime probing.
- [Development](docs/development.md) covers the build, tests and contributing.
- [MIT license](LICENSE).

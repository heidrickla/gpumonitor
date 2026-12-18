# Usage and reference

## Views

| View | Where | What |
|---|---|---|
| Web page | `gpumonitor serve`, then `http://<host>:8790/` in a browser; any OS, the graphical view on Linux | Per GPU a device panel (VRAM stacked by process kind, utilization, memory controller, temperature, power, clocks, PCIe, fan, throttle reasons, the verdict), graphs of the last hour (utilization, memory, temperature, power, busy time), a process table sortable by any column (PID, name, owner, kind, runtime, GPU memory, spill and paged system memory, GPU use, activity, model, tokens per second), a detail panel for the selected process (the LLM memory split as a stacked bar, context and KV cost, the runtime server's slots, queue and throughput, each model file), a help panel explaining every counter, and the model events of the last 24 hours. Dark by default, light on a toggle. |
| Desktop window | `gpumonitor gui` on Linux (the .deb, or `cargo build --release --features gui`) and Windows (also `gpumonitor` with no arguments) | A native window with the hosts on the left (this machine and each remote in the config, each GPU's utilization and memory) and, for the chosen host, what the web page shows: the device panel, the hour of graphs, the sortable process table, the detail of the selected process, the model events of 24 hours, and the driver packages from `/v1/driver`. A form under the hosts adds a remote to the config file; a remote's page has a button that removes it. Dark by default, light on a toggle. |
| CLI | every OS | The commands below; `status` for agents, `--json` for scripts. |

The web page reads only `/v1/snapshot`, `/v1/history` and `/v1/events` of the service that served it, every 2, 10 and 30 seconds. Its files are built into the binary, it fetches nothing from elsewhere (a `Content-Security-Policy` header holds it to its origin), and it escapes every process, user and model name.

## Commands

| Command | Does |
|---|---|
| `gpumonitor gui [--host local\|<name>\|all]...` | The desktop window, watching the hosts named (repeat `--host` to list several). Without `--host` it watches the config's hosts: this machine unless `[gui] local = false`, then every remote. On Linux, a first start with no config file opens setup instead. `gpumonitor` with no arguments opens it on Windows and prints help on Linux. A Linux build without the `gui` feature says so and exits. |
| `gpumonitor setup` | Linux: a window that checks the package and its menu entry, asks what to watch (this machine, remotes, or both), tests this machine and each remote before going on, offers to open the window at login, then saves the config, writes or removes `~/.config/autostart/gpumonitor.desktop` and opens the window. Cancel writes nothing. |
| `gpumonitor setup --yes [--watch local\|remote\|both] [--remote NAME=URL]... [--autostart\|--no-autostart] [--no-open]` | The same without the window. `--remote` replaces the config's remotes; with none, the config's remotes are kept. `--watch` defaults to `both` when there are remotes, else `local`. Every host is tested first: one that does not answer (or this machine with no NVIDIA GPU) exits 1 with nothing saved. Without `--no-open` it opens the window at the end. |
| `gpumonitor snapshot [--json] [--host local\|<name>\|all] [--no-probe]` | One sample, as text or JSON. Direct collection warms up for 1 s for rate counters (2 s with runtime probes). |
| `gpumonitor status [--json] [--host ...] [--no-probe]` | Terse text for agents: per GPU used/total, utilization, each process with its owner, GPU use, activity (`active`, `idle` or `unknown`), model, memory split and a runtime server's throughput, and a verdict line (`free`, `idle: ...` or `busy: ...`). `--json` prints the snapshot JSON. |
| `gpumonitor fit <model.gguf> --ctx N [--ngl N] [--ctk TYPE] [--ctv TYPE] [--np N] [--host local\|<name>\|all] [--json]` | Would the model fit in each GPU's free memory: fits or does not fit per GPU, with the numbers and the headroom. An estimate. |
| `gpumonitor fit <model.gguf> --max-ctx [--replace] [--np N] [--ngl N] [--ctk TYPE] [--ctv TYPE] [--host ...] [--json]` | The largest context that fits each GPU instead of a yes or no for one `--ctx`; `--replace` counts the model servers on the GPU as free. An estimate. |
| `gpumonitor history [--host local\|<name>\|all] [--minutes N] [--json]` | Per GPU over the last N minutes (1 to 60, default 60) of a running `serve`: busy in the window, peak memory, peak utilization, peak temperature and power, throttle reasons seen, when last busy, and the model events in the window. |
| `gpumonitor events [--host local\|<name>\|all] [--hours N] [--json]` | The model events (a process holding a model or runtime server starts, stops or changes model) of the last N hours (1 to 24, default 24) of a running `serve`. |
| `gpumonitor wait [--host local\|<name>] [--gpu N\|all] --until free\|idle [--hold 10s] [--timeout 30m] [--interval 2s]` | Blocks until the GPU has been `free` (or `idle` or `free`) for the hold. Exit 0 met, 1 timeout, 2 host unreadable. |
| `gpumonitor serve [--listen 0.0.0.0:8790] [--no-probe]` | Read-only HTTP, sampled on a 1 s loop and served from the latest sample, with an hour of history, 24 hours of model events and Prometheus metrics. |
| `gpumonitor record [--interval 1] [--duration N] [--no-probe] <file.jsonl>` | Appends one local snapshot JSON per line. |

`--host local` (the default) reads `/v1/snapshot` from `serve` at `http://127.0.0.1:8790`. If the endpoint gives no HTTP response within 1 s, the command collects directly. A remote's name fetches its snapshot, and `all` includes the local host and every configured remote. Snapshot, status and fit show the source on each host line and in the JSON `source` field (`serve` or `direct`). Wait shows the source with its result. Snapshot and status print one JSON object for a single host and an array for `all`.

`--no-probe` disables runtime-server HTTP probes (llama-server `/props`, `/slots` and `/metrics`, vLLM `/metrics`) for the collector the command runs. When a command reads `serve`, the server's own `--no-probe` setting determines whether runtime readings are in its snapshots.

### Fit check

```sh
gpumonitor fit /models/model.gguf --ctx 32768 --np 2 --ctk q8_0 --ctv q8_0 --host gpu-host
```

The GGUF is read on the machine that runs the command, also when `--host` names a remote: only that host's free GPU memory is fetched, so the file must be readable locally. `--ctx` is the context in tokens (llama.cpp `-c`) and is shared by the `--np` slots; `--ngl` (default all layers), `--ctk` and `--ctv` (default f16) are llama.cpp's `-ngl`, `-ctk` and `-ctv`.

The estimate is weights on the GPU (the tensor table, from `-ngl`) plus KV for the context (the same formula as the live breakdown below) plus a fixed allowance of 1024 MiB for compute buffers and the CUDA context (`COMPUTE_ALLOWANCE_MIB` in `src/fit.rs`). It is an estimate and is labelled one. Each GPU is compared with its free memory, `mem_total - mem_used` from a snapshot of the chosen host. A model that is already loaded on a GPU counts as used there, and a split across GPUs is not evaluated. LoRA adapters and vision projectors are not included, and with `-ngl` below the layer count KV is still counted for all layers. With `--json` the output is one object, `{"estimate": {...}, "hosts": [{"host", "error", "gpus": [{"index", "name", "mem_total", "mem_used", "mem_free", "fits", "headroom_bytes"}]}]}`; `headroom_bytes` is negative when it does not fit.

#### Largest context

```sh
gpumonitor fit /models/model.gguf --max-ctx --np 2 --host gpu-host
gpumonitor fit /models/model.gguf --max-ctx --replace --host gpu-host
```

`--max-ctx` replaces `--ctx` and reports per GPU `(available - weights on GPU - allowance) / KV bytes per token`, rounded down to a multiple of 256 and capped at the model's training context (the report then says `capped at the model's training context` and what memory alone would allow). Available memory is the GPU's free memory, as for the yes or no. A GPU that cannot hold the weights and the allowance reports `no context fits` (`max_ctx` 0); unknown memory is `null`. `--np N` also prints the per-slot context, the total divided by N. A sliding-window model's KV is an upper bound, so its maximum is a lower bound, and the report says so.

`--replace` (only with `--max-ctx`) adds the VRAM of the model servers on each GPU to the free memory, to answer what fits if what is loaded is swapped out. A model server is a process with a runtime server (llama-server or vLLM answering on its port) or one holding an LLM, embedding or speech model; a job that only maps a weights file, such as a training run, is not one and its memory stays used. The counted processes are listed per GPU in the JSON (`replaced`). With `--json` the output is `{"model": {...}, "np", "replace", "hosts": [{"host", "error", "gpus": [{"index", "name", "mem_total", "mem_used", "mem_free", "replaced", "available_bytes", "max_ctx", "max_ctx_per_slot", "limited_by", "memory_max_ctx"}]}]}`; `limited_by` is `memory` or `training context`.

### Wait

```sh
gpumonitor wait --host gpu-host --gpu 0 --until idle --hold 10s --timeout 30m
```

Polls the GPU's verdict every `--interval` (default 2 s, at least 1 s) until it has been `free` (`--until free`) or `idle` or `free` (`--until idle`) for `--hold` (default 10 s). The hold is what keeps a gap between two requests from counting: a break in the condition restarts it. `--gpu` is an index or `all` (every GPU of the host together, the default); `--host` is `local` or one remote. Durations take `s`, `m` or `h` and the unit is required (`10s`, `1.5s`, `30m`, `2h`).

| Exit | Meaning | Printed |
|---|---|---|
| 0 | Met | One line: each GPU's verdict and how long it waited, such as `GPU 1: free, waited 14 s` |
| 1 | `--timeout` passed (default 30 m) | The last verdict |
| 2 | The host cannot be read, the GPU does not exist, or an argument is wrong | The reason, on stderr |

An unreadable reading (the host does not answer, the sample carries errors, no GPUs or no verdict) is never taken as met and restarts the hold. A host that stays unreadable for 30 s, or at the deadline, ends the wait with 2. A served sample whose time has not changed for more than 10 s counts as unreadable. Direct collection runs continuously after a 2 s warm-up. Switching between `serve` and direct collection restarts the hold. A server's activity ends about 5 s after its work (see Probes), so a wait returns about that tail plus the hold after the last request.

### History

`serve` keeps the last 60 minutes in memory, per GPU, one bucket per 10 s: max and mean GPU utilization, max memory used, max temperature (`temp_max`), max power (`power_max_w`), the throttle reasons seen (`throttle`, each with the time of the last sample that carried it), the biggest process by VRAM (pid, name, model name, bytes), the most non-resident compute processes at once (processes with no runtime server behind them, `llm.server`, that are not the compositor, the desktop or a system process, so jobs and not resident model servers, whatever model files a job maps), and whether the bucket was busy. Throttle reasons that only describe an idle GPU or a setting are left out (`gpu-idle`, `app-clocks`, `display-clocks`, `sync-boost`); `sw-power-cap`, `hw-slowdown`, `sw-thermal`, `hw-thermal` and `power-brake` stay. Busy means a sample's verdict below started with `busy`; a bucket is busy when any of its samples was, so a loaded model server that is idle does not make it busy. History is in memory only: a restart starts it empty, and `gpumonitor history` says so when the window is longer than what was recorded.

`gpumonitor history --host gpu-host --minutes 30` prints per GPU: busy in the window (yes or no), peak memory, peak utilization, and when it was last busy; under it a line with the peak temperature, the peak power and the throttle reasons seen with when (`throttle: sw-power-cap (last 54 s ago, 12:00:01 UTC)`, or `throttle: none`); and after the GPUs the model events in the window. `--host local` asks a `serve` on `127.0.0.1:8790`, because a one-shot command has no history of its own. A GPU whose only holder is a loaded model server that is waiting for requests reads `busy in window: no`, with its memory still in the peak memory.

### Model events

`serve` also records when a process that holds a model or a runtime server appears, disappears or changes its model, for the last 24 hours and at most 1000 events, in memory only. An event is `{t, gpu, pid, name, user, model, vram_bytes, kind}` with `kind` `start`, `stop` or `model-change` (a model change also has `previous_model`). The first sample after the service starts records no start events for what is already running; `since` in the answer says where the record begins, and a restart starts it empty. A holder missing from two samples in a row has stopped (a single missing sample is a failed NVML read and records nothing); a stop carries the most VRAM the process held, a start the VRAM at first sight, while the model is still loading.

```sh
gpumonitor events --host gpu-host --hours 6
curl -s 'http://192.0.2.10:8790/v1/events?hours=1'
```

### Metrics

`GET /metrics` on the serve port is the latest sample in the Prometheus text format (0.0.4), read-only, every metric a gauge with HELP and TYPE lines. It answers 503 until the first sample and when the sample is older than 10 s.

| Metric | Labels |
|---|---|
| `gpumonitor_gpu_utilization_percent`, `gpumonitor_gpu_memory_used_bytes`, `gpumonitor_gpu_memory_total_bytes`, `gpumonitor_gpu_temperature_celsius`, `gpumonitor_gpu_power_watts`, `gpumonitor_gpu_power_limit_watts` | `host`, `gpu`, `name` |
| `gpumonitor_gpu_state` | `host`, `gpu`, `name`, `state` (`free`, `idle`, `busy`): 1 for the current state, 0 for the others |
| `gpumonitor_process_memory_bytes`, `gpumonitor_process_gpu_percent` | `host`, `gpu`, `pid`, `name`, `user`, `kind`, `model`, `activity` |
| `gpumonitor_server_generated_tokens_per_second`, `gpumonitor_server_prompt_tokens_per_second`, `gpumonitor_server_requests_running`, `gpumonitor_server_requests_waiting`, `gpumonitor_server_kv_cache_usage_ratio` | `host`, `gpu`, `pid`, `model`, `server` |

A value that is not known has no sample line (never 0), and a label whose value is not known is left off. Labels never carry command lines or paths, which can hold secrets. Label values are escaped as the format requires.

```yaml
scrape_configs:
  - job_name: gpumonitor
    static_configs:
      - targets: ["192.0.2.10:8790"]
```

### HTTP routes (serve)

| Route | Answer |
|---|---|
| `GET /` | The web page (HTML); its files are under `GET /assets/`. |
| `GET /v1/snapshot` | The latest snapshot JSON; 503 until the first sample. |
| `GET /v1/history?minutes=N` | The history of the last N minutes (default 60, more is clamped to 60; 400 for a value that is not a whole number of at least 1); 503 until the first sample. It carries the model events inside that window. See the JSON table below. |
| `GET /v1/events?hours=N` | The model events of the last N hours (default 24, more is clamped to 24; 400 for a value that is not a whole number of at least 1); 503 until the first sample. |
| `GET /v1/driver` | The loaded NVIDIA kernel module and the held NVIDIA packages: `{"host", "read_at", "loaded", "held": [{"package", "installed", "candidate"}]}`. `loaded` is line 1 of `/proc/driver/nvidia/version` (`null` if unreadable); `held` is every `apt-mark showhold` name containing `nvidia` with its `apt-cache policy` Installed and Candidate (`(none)` when apt has no candidate). Needs no sample. 503 with `{"error": ...}` when a command fails or times out (15 s), never an empty `held`; the result is cached for 10 minutes. Linux with apt only; no sudo and no `apt update`. |
| `GET /metrics` | The latest sample in the Prometheus text format; 503 until the first sample or when it is older than 10 s. |
| `GET /health` | `{"ok": true, "sample_age_s": 0.4}`; 503 when there is no sample or it is older than 10 s. |
| anything else | 404 with `{"error": "not found"}`, or 405 for a method other than GET. |

There are no writes and no credentials.

### Verdict

Each GPU gets a verdict line for agents. Holding memory and doing work are separate questions, so there are three states, and `fit` answers the memory question for a model you want to place.

Every process has an `activity`. A process with runtime-server readings (llama-server or vLLM, no probe error) is `active` when a request is running or queued, a slot is busy, a token rate is above zero, or its GPU use is above 5 %, and `idle` otherwise. Any other process is `active` above 5 % GPU, `idle` at or under it, and `unknown` when its GPU use was not measured.

- `free`: no process other than the compositor and the desktop (`explorer.exe` and its shell hosts, `plasmashell`) holds more than 512 MiB or is active, no memory is unaccounted for, and the device is at or under 5 %.
- `idle: ` the holders are all idle, for example a loaded model server waiting for requests: `idle: llama-server pid 1483435 (LLM, Ternary-Bonsai-2-27B) 8.10 GiB loaded`. Its memory is held, so check `fit` before placing a model.
- `busy: ` a holder is active, or its activity is unknown while it holds more than 512 MiB (or its memory and activity are both unknown); named as `name pid N (kind, model) size` for up to three. Used memory more than 1 GiB above what the listed processes account for, or device utilization above 5 % with no active process, is also `busy`.

## Config file

| OS | Path |
|---|---|
| Windows | `%APPDATA%\gpumonitor\config.toml` |
| Linux | `$XDG_CONFIG_HOME/gpumonitor/config.toml`, else `~/.config/gpumonitor/config.toml` |

```toml
[[remote]]
name = "gpu-host"
url = "http://192.0.2.10:8790"

[gui]
local = true
```

`[gui] local = false` leaves this machine out of the desktop window when it is opened without `--host`, for a desktop that only watches others; it is `true` when missing. `gpumonitor setup` writes both. 
A remote that does not answer within 2 s is shown as unreachable with the error (`gpus: null` and the error in `errors`), never as a host with no GPUs. A missing file means no remotes.

## JSON

Unknown is `null`; a measured zero is `0`. Times are Unix seconds. Sizes are bytes.

| Path | Type | Meaning |
|---|---|---|
| `host` | string | Host name |
| `source` | string | `serve` or `direct` |
| `taken` | number | When the sample was taken |
| `driver`, `cuda` | string or null | Driver and CUDA driver versions |
| `gpus` | array or null | null when a served snapshot could not be read |
| `errors` | array of string | NVML or counter errors, or why a remote is unreachable |
| `gpus[].index`, `name`, `pci_bus`, `driver_model` | | NVML index, name, PCI bus id, WDDM or TCC (Windows) |
| `gpus[].mem_total`, `mem_used`, `mem_reserved` | number | NVML memory info |
| `gpus[].shared_used` | number or null | Windows: shared GPU memory in system RAM on this adapter |
| `gpus[].util_gpu`, `util_mem`, `util_enc`, `util_dec` | number | Percent |
| `gpus[].temp`, `power_w`, `power_limit_w`, `fan_pct`, `pstate`, `compute_cap` | | Device readings |
| `gpus[].clocks` | object | `graphics_mhz`, `sm_mhz`, `sm_max_mhz`, `mem_mhz`, `video_mhz` |
| `gpus[].pcie` | object | `gen`, `width`, `rx_kbs`, `tx_kbs` |
| `gpus[].throttle` | array or null | Active throttle reasons (`sw-power-cap`, `hw-thermal`, ...) |
| `gpus[].verdict` | string | `free`, `idle: ...` or `busy: ...` |
| `gpus[].processes[]` | array | Largest VRAM first |
| `...pid`, `name`, `kind`, `runtimes`, `started_at` | | Identity; kind is one of LLM, embedding, speech, AI, compute, video, 3D, compositor, browser, system, app |
| `...user` | string or null | The owning account: a Linux user name from `/etc/passwd` (the uid as a number when it has no entry), or `DOMAIN\user` on Windows from the process token; null when unreadable |
| `...vram_bytes` | number or null | Measured dedicated VRAM on this GPU |
| `...shared_bytes`, `committed_bytes`, `paged_bytes` | number or null | Windows only (PDH); paged is `max(committed - dedicated - shared, 0)` |
| `...gpu_pct`, `engines` | | Busiest engine percent; per engine type (3d, compute, copy, decode, encode, other) |
| `...activity` | string | `active`, `idle` or `unknown`: whether the process is working now, from its server readings and GPU use (see Verdict); an older remote without the field reads back as `unknown` |
| `...cmdline_redacted` | array of string | Command line with `--api-key` and `--api-key-file` values shown as `***` |
| `...ports` | array of number | Listening TCP ports |
| `...access_denied` | bool | The process or its mapped files could not be read; nothing was guessed |
| `...models[]` | array | `path`, `name`, `kind`, `arch`, `quant`, `params`, `layers`, `ctx_train`, `size_bytes`, `sources` (mapped, cmdline, parent cmdline) |
| `...llm` | object or null | Estimates for an LLM or embedding process (llama.cpp or vLLM) |
| `...llm.n_ctx`, `kv_bytes_per_token` | number or null | Context and KV cost per token |
| `...llm.segments[]` | array | `label`, `bytes`, `kind` (weights, kv, compute, runtime, unknown), `exact` |
| `...llm.notes` | array of string | Where numbers came from and their limits |
| `...llm.server` | object or null | What the runtime's own endpoint said: `kind`, `port`, `n_ctx`, `slots_total`, `slots_busy`, `kv_cache_usage`, `requests_running`, `requests_waiting`, `gen_tokens_per_s`, `prompt_tokens_per_s`, `note`, `error` |
| `...llm.server.requests_running`, `requests_waiting` | number or null | llama-server `requests_processing` and `requests_deferred`; vLLM `num_requests_running` and `num_requests_waiting` |
| `...llm.server.gen_tokens_per_s`, `prompt_tokens_per_s` | number or null | Counter deltas between the last two `/metrics` readings over the time between them; null until there are two readings, or when the server has no metrics |
| `...llm.server.note` | string or null | Reported without failing: `/metrics` is off (llama-server without `--metrics` answers 404 or 501) |

History (`GET /v1/history`, and `gpumonitor history --json`):

| Path | Type | Meaning |
|---|---|---|
| `host`, `taken` | | Host name and when the answer was made |
| `since` | number | When the service began recording; a restart starts it empty |
| `minutes`, `covered_s`, `bucket_s` | number | The window asked for (1 to 60), how many seconds of it the history covers, and the bucket length (10) |
| `gpus` | array or null | null only for an unreachable remote |
| `gpus[].index`, `name`, `mem_total` | | The GPU |
| `gpus[].summary` | object | `busy_in_window`, `peak_mem_used`, `peak_util`, `last_busy_at` (Unix time of the last busy sample in the window), `peak_temp` (C), `peak_power_w`, `throttle` (a list of `{reason, last_at}`, one per reason seen in the window) |
| `gpus[].buckets[]` | array | Oldest first: `t` (bucket start), `samples`, `util_max`, `util_mean`, `mem_used_max`, `temp_max`, `power_max_w`, `throttle` (an object: reason to the time of the last sample that carried it), `top` (`pid`, `name`, `model`, `vram_bytes`), `non_resident`, `busy`, `last_busy_at` |
| `events[]` | array | The model events inside the window, oldest first (see Model events) |

Events (`GET /v1/events`, and `gpumonitor events --json`):

| Path | Type | Meaning |
|---|---|---|
| `host`, `taken` | | Host name and when the answer was made |
| `since` | number | When the record is complete from: the service's start (a restart starts it empty), or later when the 1000-event cap dropped an event |
| `hours`, `covered_s` | number | The window asked for (1 to 24) and how many seconds of it the record covers |
| `events` | array or null | null only for an unreachable remote |
| `events[].t` | number | Unix time of the sample that saw it; a stop carries the first sample the process was missing from |
| `events[].gpu`, `pid`, `name`, `user` | | The GPU, the process and its owner |
| `events[].model` | string or null | The model it holds after the event (for a stop, the one it held) |
| `events[].vram_bytes` | number or null | VRAM at the event; for a stop, the most it held |
| `events[].kind` | string | `start`, `stop` or `model-change` |
| `events[].previous_model` | string | Only on a model change: the model it held before |

## Measured and estimated

| Number | Source | Kind |
|---|---|---|
| Device memory, utilization, temperature, power, clocks, PCIe, throttle | NVML | measured |
| Per-process VRAM, Linux | NVML running compute and graphics process lists (a pid in both takes the max) | measured |
| Per-process GPU %, Linux | NVML process utilization samples, latest per pid | measured |
| Per-process VRAM, spill, committed, engines, Windows | PDH `\GPU Process Memory(*)\Local Usage`, `Non Local Usage`, `Total Committed`, `\GPU Engine(*)\Utilization Percentage` | measured |
| Paged | committed minus dedicated minus shared | derived from measured |
| Weights | GGUF tensor table and `-ngl`; vLLM safetensors file sizes | estimate |
| KV cache | GGUF KV layout times `-c` (or `/props`), cache types from `-ctk`/`-ctv`; vLLM `--kv-cache-memory-bytes` | estimate |
| Compute + runtime | measured process VRAM minus the estimates, only when not negative | estimate |
| Any segment | `buffer size = N MiB` lines in llama.cpp's `--log-file` | exact |
| Fit check total | weights plus KV plus a fixed 1024 MiB allowance | estimate |
| Token rates, queue depth | the runtime's own `/metrics` counters and gauges, as deltas between readings | measured |

An estimate is never added into a measured total. The desktop window and the web page draw a process's measured VRAM and show the estimated split separately, labelled estimate or exact.

KV per token is the sum over layers of `n_head_kv * (k_len * size(ctk) + v_len * size(ctv))`. `head_count_kv` may be a per-layer list; a hybrid model's `full_attention_interval` leaves KV only on every n-th layer, and its recurrent state stays in compute + runtime. A sliding-window model's KV is labelled an upper bound.

| Cache type | Bytes per element |
|---|---|
| f32 | 4 |
| f16, bf16 | 2 |
| q8_0 | 34/32 |
| q4_0, iq4_nl | 18/32 |
| q4_1 | 20/32 |
| q5_0 | 22/32 |
| q5_1 | 24/32 |

## Collection rules

| Rule | Detail |
|---|---|
| Model files | Mapped files plus `-m/--model/--mmproj/-md/--model-draft/--lora`. A file counts with the GGUF magic, or `.gguf .safetensors .onnx .engine .plan`; `.bin .pt .pth .ckpt` only at 64 MiB or more. Hugging Face cache paths name the model `org/repo`. |
| Rescans | At most every 5 s, at least every 120 s, and when the process's GPU memory moves by more than max(64 MiB, 10 %). Continuous modes spend at most 150 ms per sample on scans. |
| Runtimes | From loaded library names: llama.cpp, whisper.cpp, ggml, PyTorch, vLLM, TensorRT, ONNX Runtime, cuDNN, CUDA, Vulkan, D3D12, OpenGL, NVENC, NVDEC. |
| vLLM | A process named `VLLM::*` or running `vllm`; the model from `vllm serve <model>` or `--model` on it or its parent; `/metrics` on the serving process's `--port`. |
| llama-server | `/props` and `/slots` on its `--port` (default 8080); `/metrics` there too when it runs with `--metrics` (a 404 or 501 is a note that metrics are off). |
| Throughput | Rates are counter deltas over elapsed time between two `/metrics` readings, kept per process (pid and start time): `llamacpp:tokens_predicted_total` and `llamacpp:prompt_tokens_total`, `vllm:generation_tokens_total` and `vllm:prompt_tokens_total`. llama.cpp's own `*_tokens_seconds` gauges are not used, because llama.cpp resets them on each read. A counter that went down counts from zero, so a rate is never negative. llama.cpp adds a request's tokens when it finishes, so a long generation shows 0 and then one interval carries all of it. |
| Probes | GET only, loopback only, only to a port the process itself listens on, 0.5 s timeout, no redirects, no proxy. An `--api-key` is sent only to that process's port and never printed. `/props` and `/slots` answers are reused for 2 s in continuous modes, so a server's activity ends about 5 s after its work (measured: the token rate covers the 2 s reading that held the end, and the service samples every 1 s); a server's `/metrics` is read at most every 2 s (every 15 s when it failed or is switched off). |
| NVML errors | Uninitialized, driver not loaded and GPU lost (1, 9, 15) re-initialize NVML on the next sample. |
| Windows | PDH counters by English name with `PDH_FMT_DOUBLE \| PDH_FMT_NOCAP100`; adapter LUIDs are joined to NVML devices by PCI bus, device and function (DXGI and D3DKMT). NVML per-process lists are not used on Windows. |

## Deployment

Linux, as a service that starts at boot and can read every user's processes:

```sh
cargo install --locked --git https://github.com/heidrickla/gpumonitor
sudo install -m 0755 ~/.cargo/bin/gpumonitor /usr/local/bin/gpumonitor
sudo useradd --system --no-create-home gpumonitor
curl -fsSLO https://raw.githubusercontent.com/heidrickla/gpumonitor/main/deploy/gpumonitor.service
sudo install -m 0644 gpumonitor.service /etc/systemd/system/gpumonitor.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpumonitor
curl -s http://127.0.0.1:8790/health
```

| Setting in [deploy/gpumonitor.service](../deploy/gpumonitor.service) | Why |
|---|---|
| `gpumonitor serve --listen 0.0.0.0:8790` | The page, the JSON routes and `/metrics` for the LAN; use `127.0.0.1:8790` to keep it on the machine |
| `User=gpumonitor` | A dedicated account |
| `AmbientCapabilities=CAP_SYS_PTRACE CAP_DAC_READ_SEARCH` | To read other users' `/proc/<pid>/maps` and command lines |
| `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=read-only`, `Nice=10` | Nothing else. `/v1/driver` runs `apt-mark showhold` and `apt-cache policy` as the service user; both only read, so the sandbox needs no change |

Linux desktop: `packaging/deb.sh` builds with the `gui` feature for glibc 2.35 (cargo-zigbuild) and writes `target/deb/gpumonitor_<version>-1_amd64.deb` and its `.sha256`. The package installs `/usr/bin/gpumonitor`, a menu entry that runs `/usr/bin/gpumonitor gui` with a Set up action, its icon, and the service unit as `/usr/share/doc/gpumonitor/gpumonitor.service.example`; it starts no service and runs no script. It installs on Ubuntu 22.04, Debian 12 and newer. Removing it leaves each user's config and login entry; the login entry names the program in `TryExec`, so desktops skip it once the program is gone. A `/usr/local/bin/gpumonitor` from the steps above comes first on `PATH`; the menu entry names `/usr/bin` so it opens the packaged build either way.

The window reads this machine from its `gpumonitor serve` when one answers on `127.0.0.1:8790`, as the CLI does, and then has the service's history, events and driver packages. With no service it samples directly, as the user who opened it (so without other users' model files), and keeps its own history from when it opened. Remotes are read every 2 s, history and events every 10 s, the driver report every 10 minutes. A remote that stops answering keeps its last readings on screen, marked stale with the error.

Windows: build with the MSVC toolchain and run `gpumonitor.exe serve` at startup (for example a scheduled task), or open the GUI.

## Development checks

`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, the same clippy with `--features gui` and with `--target x86_64-pc-windows-gnu`, `cargo test --features gui`, `cargo deny check`, `node --test web/render.test.cjs`. GitHub Actions runs them on Linux and builds and tests on Windows ([.github/workflows/ci.yml](../.github/workflows/ci.yml)). After a theme update, `theme-sync copy web/airgap-theme` and `theme-sync check web/airgap-theme` (from the airgap-theme repository) keep the vendored copy identical.

## Dependencies

| Crate | Why |
|---|---|
| nvml-wrapper | NVML bindings that load the library at run time |
| clap | Command line |
| serde, serde_json, toml | JSON output and the config file |
| tiny_http | The small read-only HTTP server |
| ureq (no default features) | Local probes and remote fetches; plain HTTP only, so no TLS stack |
| libc (Linux) | `sysconf(_SC_CLK_TCK)` for process start times |
| windows (Windows) | PDH, DXGI, D3DKMT, process and TCP-table calls |
| eframe (Windows, and Linux with the `gui` feature) | The desktop window (egui with the glow renderer, Wayland and X11 on Linux). It is the heaviest dependency, so on Linux it is a feature: the server binary a GPU host runs does not carry it. |
| winit (Linux, `gui` feature) | Chosen features only: `wayland-dlopen` loads libwayland at run time and `wayland-csd-adwaita` draws the title bar GNOME does not draw for Wayland windows. |
| airgap-theme 1.4.0 (vendored in `web/airgap-theme`) | Local styles and scripts, with no web fonts or network access |

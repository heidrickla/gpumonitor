//! gpumonitor: what is using each NVIDIA GPU. CLI, GUI (Windows) and a read-only serve mode.

mod classify;
mod collector;
mod detect;
mod driver;
mod events;
mod fit;
mod gguf;
mod history;
mod llm;
mod metrics;
mod model;
mod nvml;
mod pdh_names;
mod probe;
mod procinfo;
mod remote;
mod report;
mod serve;
mod wait;
mod web;

#[cfg(windows)]
mod dxgi;
#[cfg(any(windows, feature = "gui"))]
mod gui;
#[cfg(windows)]
mod pdh;
#[cfg(target_os = "linux")]
mod proc_linux;
#[cfg(windows)]
mod proc_windows;

use std::io::Write;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};

use crate::collector::{Collector, Options};
use crate::model::Snapshot;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "What is using each NVIDIA GPU: per-process memory, models and the LLM memory split"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug, PartialEq)]
enum Command {
    /// The desktop window. Linux builds have it with the `gui` feature, as the .deb does.
    Gui {
        /// Hosts to watch: local, a remote's name from the config file, or all. Repeatable.
        /// Without it, what `gpumonitor setup` chose (this machine and every remote by default).
        #[arg(long)]
        host: Vec<String>,
    },
    /// Linux: the setup wizard. What to watch (this machine, other machines running `serve`, or
    /// both), each endpoint tested before it is saved, and whether to open at login. Then it
    /// opens the window. `--yes` applies the options given here without the wizard.
    Setup(SetupArgs),
    /// One sample from serve, or a direct sample after warming up rate counters.
    Snapshot {
        /// JSON instead of text.
        #[arg(long)]
        json: bool,
        /// local, a remote's name from the config file, or all.
        #[arg(long, default_value = "local")]
        host: String,
        /// Disable runtime-server probes when collecting directly.
        #[arg(long)]
        no_probe: bool,
    },
    /// Terse text for agents: per GPU used/total, utilization, processes and a verdict line.
    Status {
        /// The same JSON as `snapshot --json`.
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = "local")]
        host: String,
        /// Disable runtime-server probes when collecting directly.
        #[arg(long)]
        no_probe: bool,
    },
    /// Would a GGUF model fit in each GPU's free memory at a context size (an estimate).
    ///
    /// The model file is read on the machine running this command, also with --host naming a
    /// remote: only that host's free GPU memory is fetched, so the GGUF must be readable here.
    Fit {
        /// The GGUF file, read locally.
        model: std::path::PathBuf,
        /// Context size in tokens (llama.cpp -c); shared by the --np slots.
        #[arg(long, required_unless_present = "max_ctx", conflicts_with = "max_ctx")]
        ctx: Option<u64>,
        /// Instead of testing one --ctx, report per GPU the largest context that fits its free
        /// memory (a multiple of 256, at most the model's training context).
        #[arg(long)]
        max_ctx: bool,
        /// With --max-ctx: count the memory of model servers on each GPU (a process with a runtime
        /// server, or one holding an LLM, embedding or speech model) as free, to answer what fits
        /// if what is loaded is swapped out.
        #[arg(long, conflicts_with = "ctx")]
        replace: bool,
        /// Layers on the GPU (llama.cpp -ngl); omitted or negative means all.
        #[arg(long, allow_negative_numbers = true)]
        ngl: Option<i64>,
        /// K cache type (llama.cpp -ctk), default f16.
        #[arg(long, default_value = "f16")]
        ctk: String,
        /// V cache type (llama.cpp -ctv), default f16.
        #[arg(long, default_value = "f16")]
        ctv: String,
        /// Parallel slots (llama.cpp -np), default 1.
        #[arg(long, default_value_t = 1)]
        np: u32,
        /// local, a remote's name from the config file, or all.
        #[arg(long, default_value = "local")]
        host: String,
        /// JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// The last hour of activity per GPU, and the model events in the window, from a running `serve`
    /// (kept in its memory only).
    History {
        /// local (a serve on 127.0.0.1:8790), a remote's name from the config file, or all.
        #[arg(long, default_value = "local")]
        host: String,
        /// Window in minutes, 1 to 60.
        #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u32).range(1..=60))]
        minutes: u32,
        /// The served history JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Model events (a process that holds a model or runtime server starts, stops or changes its
    /// model) of the last 24 hours from a running `serve` (kept in its memory only).
    Events {
        /// local (a serve on 127.0.0.1:8790), a remote's name from the config file, or all.
        #[arg(long, default_value = "local")]
        host: String,
        /// Window in hours, 1 to 24.
        #[arg(long, default_value_t = 24, value_parser = clap::value_parser!(u32).range(1..=24))]
        hours: u32,
        /// The served events JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Block until a GPU is free (or idle) and has stayed so for --hold.
    ///
    /// Exit 0 when met, 1 on timeout, 2 when the host cannot be read. `idle` is met by a verdict of
    /// idle or free, `free` only by free. An unreadable sample is never taken as met and restarts
    /// the hold. Polls /v1/snapshot or runs a local collector when no local serve answers.
    Wait {
        /// local or a remote's name from the config file.
        #[arg(long, default_value = "local")]
        host: String,
        /// A GPU index, or `all` for every GPU of the host (all must meet it together).
        #[arg(long, default_value = "all")]
        gpu: wait::GpuSel,
        /// The state to wait for.
        #[arg(long, value_enum)]
        until: wait::Until,
        /// How long the state must hold without a break, such as 10s, 2m or 1h.
        #[arg(long, default_value = "10s", value_parser = wait::parse_duration)]
        hold: Duration,
        /// Give up after this long.
        #[arg(long, default_value = "30m", value_parser = wait::parse_duration)]
        timeout: Duration,
        /// Time between polls, at least 1s.
        #[arg(long, default_value = "2s", value_parser = wait::parse_duration)]
        interval: Duration,
    },
    /// Read-only HTTP: GET /v1/snapshot, /v1/history, /v1/events, /metrics and /health.
    Serve {
        #[arg(long, default_value = "0.0.0.0:8790")]
        listen: String,
        /// Do not query local runtime servers.
        #[arg(long)]
        no_probe: bool,
    },
    /// JSON Lines of local snapshots.
    Record {
        /// Seconds between samples.
        #[arg(long, default_value_t = 1.0)]
        interval: f64,
        /// Stop after this many seconds.
        #[arg(long)]
        duration: Option<f64>,
        /// Do not query local runtime servers.
        #[arg(long)]
        no_probe: bool,
        file: std::path::PathBuf,
    },
}

/// Fetch remote snapshots in parallel with the local reading.
fn snapshots(host: &str, sample: impl FnOnce() -> Snapshot) -> Result<Vec<Snapshot>, String> {
    let cfg = remote::load_config()?;
    let sel = remote::select(host, &cfg)?;
    let fetches: Vec<_> = sel
        .remotes
        .into_iter()
        .map(|r| thread::spawn(move || remote::fetch(&r)))
        .collect();
    let mut out = Vec::new();
    if sel.local {
        out.push(remote::fetch_local(&remote::Remote::local(), sample));
    }
    for f in fetches {
        out.push(
            f.join()
                .map_err(|_| "remote fetch thread panicked".to_string())?,
        );
    }
    Ok(out)
}

fn collect(host: &str, probe: bool) -> Result<Vec<Snapshot>, String> {
    snapshots(host, || {
        let mut c = Collector::new(Options::one_shot(probe));
        c.warm_up();
        // Rates of GPU counters need 1 s; a server's token rates need two /metrics readings that
        // far apart.
        thread::sleep(if probe {
            collector::METRICS_MIN_GAP
        } else {
            Duration::from_secs(1)
        });
        c.sample()
    })
}

/// Direct fit reads need no warm-up or probes. Replacement also needs model processes.
fn memory_snapshots(host: &str, processes: bool) -> Result<Vec<Snapshot>, String> {
    snapshots(host, || {
        let mut c = Collector::new(Options::one_shot(false));
        if processes {
            c.sample()
        } else {
            c.devices_snapshot()
        }
    })
}

/// What `fit` was asked.
struct FitJob {
    ctx: Option<u64>,
    ngl: Option<i64>,
    ctk: String,
    ctv: String,
    np: u32,
    host: String,
    json: bool,
    max_ctx: bool,
    replace: bool,
}

fn print_json<T: serde::Serialize>(v: &T) -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(v).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn run_fit(model: &std::path::Path, job: &FitJob) -> Result<(), String> {
    let path = model.display().to_string();
    let info = gguf::read_gguf(model).map_err(|e| format!("{}: {e}", model.display()))?;
    if job.max_ctx {
        if job.np == 0 {
            return Err("--np must be at least 1".into());
        }
        let cost = fit::cost(&info, &path, job.ngl, &job.ctk, &job.ctv)?;
        if cost.kv_bytes_per_token == 0 {
            return Err("this model's KV cache does not grow with context, so it has no maximum context to find".into());
        }
        let hosts: Vec<fit::HostCapacity> = memory_snapshots(&job.host, job.replace)?
            .iter()
            .map(|s| fit::capacity(&cost, job.np, s, job.replace))
            .collect();
        if job.json {
            return print_json(&fit::CapacityOutput {
                model: &cost,
                np: job.np,
                replace: job.replace,
                hosts: &hosts,
            });
        }
        print!(
            "{}",
            fit::capacity_report(&cost, job.np, job.replace, &hosts)
        );
        return Ok(());
    }
    let req = fit::Request {
        ctx: job.ctx.ok_or("--ctx or --max-ctx is required")?,
        ngl: job.ngl,
        ctk: job.ctk.clone(),
        ctv: job.ctv.clone(),
        np: job.np,
    };
    let est = fit::estimate(&info, &path, &req)?;
    let hosts: Vec<fit::HostFit> = memory_snapshots(&job.host, false)?
        .iter()
        .map(|s| fit::assess(&est, s))
        .collect();
    if job.json {
        return print_json(&fit::Output {
            estimate: &est,
            hosts: &hosts,
        });
    }
    print!("{}", fit::report(&est, &hosts));
    Ok(())
}

/// What `fetch` returns for each `serve` the selection names: `local` is a serve on this machine's
/// default port, since a one-shot process has no history or events of its own.
fn fetch_served<T: Send>(
    host: &str,
    fetch: impl Fn(&remote::Remote) -> T + Sync,
) -> Result<Vec<T>, String> {
    let cfg = remote::load_config()?;
    let sel = remote::select(host, &cfg)?;
    let mut remotes = Vec::new();
    if sel.local {
        remotes.push(remote::Remote::local());
    }
    remotes.extend(sel.remotes);
    thread::scope(|s| {
        let fetches: Vec<_> = remotes.iter().map(|r| s.spawn(|| fetch(r))).collect();
        fetches
            .into_iter()
            .map(|f| f.join().map_err(|_| "fetch thread panicked".to_string()))
            .collect()
    })
}

/// JSON (one object for a single host, an array for `all`) or the text the caller builds.
fn print_views<T: serde::Serialize>(
    views: &[T],
    host: &str,
    as_json: bool,
    text: impl FnOnce(&[T]) -> String,
) -> Result<(), String> {
    if !as_json {
        print!("{}", text(views));
        return Ok(());
    }
    if host == "all" {
        print_json(&views)
    } else {
        print_json(&views[0])
    }
}

fn run_history(host: &str, minutes: u32, as_json: bool) -> Result<(), String> {
    let views = fetch_served(host, |r| remote::fetch_history(r, minutes))?;
    print_views(&views, host, as_json, history::report)
}

fn run_events(host: &str, hours: u32, as_json: bool) -> Result<(), String> {
    let views = fetch_served(host, |r| remote::fetch_events(r, hours))?;
    print_views(&views, host, as_json, events::report)
}

fn record(
    interval: f64,
    duration: Option<f64>,
    probe: bool,
    file: &std::path::Path,
) -> Result<(), String> {
    if !(interval.is_finite() && interval > 0.0) {
        return Err("--interval must be a positive number of seconds".into());
    }
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .map_err(|e| format!("{}: {e}", file.display()))?;
    let mut c = Collector::new(Options::continuous(probe));
    c.warm_up();
    let start = Instant::now();
    let step = Duration::from_secs_f64(interval);
    loop {
        let tick = Instant::now();
        thread::sleep(step.saturating_sub(tick.elapsed()));
        let line = serde_json::to_string(&c.sample()).map_err(|e| e.to_string())?;
        writeln!(out, "{line}").map_err(|e| e.to_string())?;
        if duration.is_some_and(|d| start.elapsed().as_secs_f64() >= d) {
            return Ok(());
        }
    }
}

/// Runs a command and gives its exit code: 0 on success, 1 on an error; `wait` has its own codes.
fn run(cmd: Option<Command>) -> Result<u8, String> {
    if let Some(Command::Wait {
        host,
        gpu,
        until,
        hold,
        timeout,
        interval,
    }) = cmd
    {
        return Ok(wait::run(&wait::Args {
            host,
            gpu,
            until,
            hold,
            timeout,
            interval,
        }));
    }
    run_plain(cmd).map(|()| 0)
}

fn run_plain(cmd: Option<Command>) -> Result<(), String> {
    match cmd {
        None => gui_or_help(None),
        Some(Command::Gui { host }) => gui_or_help(Some(&host)),
        Some(Command::Setup(args)) => setup(&args),
        // `run` handles `wait` before it gets here, since its exit code is not 0 or 1 alone.
        Some(Command::Wait { .. }) => Err("wait was not dispatched".into()),
        Some(Command::Snapshot {
            json: as_json,
            host,
            no_probe,
        }) => {
            let snaps = collect(&host, !no_probe)?;
            print_views(&snaps, &host, as_json, report::snapshot)
        }
        Some(Command::Status {
            json: as_json,
            host,
            no_probe,
        }) => {
            let snaps = collect(&host, !no_probe)?;
            print_views(&snaps, &host, as_json, report::status)
        }
        Some(Command::Fit {
            model,
            ctx,
            max_ctx,
            replace,
            ngl,
            ctk,
            ctv,
            np,
            host,
            json,
        }) => run_fit(
            &model,
            &FitJob {
                ctx,
                ngl,
                ctk,
                ctv,
                np,
                host,
                json,
                max_ctx,
                replace,
            },
        ),
        Some(Command::History {
            host,
            minutes,
            json: as_json,
        }) => run_history(&host, minutes, as_json),
        Some(Command::Events {
            host,
            hours,
            json: as_json,
        }) => run_events(&host, hours, as_json),
        Some(Command::Serve { listen, no_probe }) => serve::run(&listen, !no_probe),
        Some(Command::Record {
            interval,
            duration,
            no_probe,
            file,
        }) => record(interval, duration, !no_probe, &file),
    }
}

/// What to watch, as `setup --watch` names it.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watch {
    /// This machine's GPUs.
    Local,
    /// Other machines running `gpumonitor serve`.
    Remote,
    /// Both.
    Both,
}

#[derive(clap::Args, Debug, PartialEq)]
pub struct SetupArgs {
    /// Apply these options without the wizard: test every endpoint, and save only if all answer.
    #[arg(long)]
    pub yes: bool,
    /// What to watch. Default: both when remotes are named or configured, else local.
    #[arg(long, value_enum)]
    pub watch: Option<Watch>,
    /// A machine running `gpumonitor serve`, as NAME=URL. Repeatable; replaces the configured list.
    #[arg(long = "remote", value_name = "NAME=URL")]
    pub remotes: Vec<String>,
    /// Open the window at login.
    #[arg(long, conflicts_with = "no_autostart")]
    pub autostart: bool,
    /// Do not open the window at login.
    #[arg(long)]
    pub no_autostart: bool,
    /// Do not open the window when done.
    #[arg(long)]
    pub no_open: bool,
}

/// Windows opens the GUI with no arguments too; Linux prints help, since there it is a CLI first.
#[cfg(any(windows, feature = "gui"))]
fn gui_or_help(hosts: Option<&[String]>) -> Result<(), String> {
    match hosts {
        None if !cfg!(windows) => print_help(),
        hosts => gui::run(hosts.unwrap_or_default()),
    }
}

#[cfg(not(any(windows, feature = "gui")))]
fn gui_or_help(hosts: Option<&[String]>) -> Result<(), String> {
    match hosts {
        None => print_help(),
        Some(_) => Err(NO_GUI.into()),
    }
}

#[cfg(not(any(windows, feature = "gui")))]
const NO_GUI: &str =
    "this build has no GUI: install the gpumonitor .deb, or build with --features gui";

#[cfg(all(target_os = "linux", feature = "gui"))]
fn setup(args: &SetupArgs) -> Result<(), String> {
    gui::setup::run(args)
}

#[cfg(windows)]
fn setup(_args: &SetupArgs) -> Result<(), String> {
    Err("setup is for Linux; on Windows add remotes in the window".into())
}

#[cfg(not(any(windows, feature = "gui")))]
fn setup(_args: &SetupArgs) -> Result<(), String> {
    Err(NO_GUI.into())
}

fn print_help() -> Result<(), String> {
    use clap::CommandFactory;
    Cli::command().print_help().map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli.command) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("gpumonitor: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Option<Command> {
        Cli::try_parse_from(std::iter::once("gpumonitor").chain(args.iter().copied()))
            .unwrap()
            .command
    }

    #[test]
    fn subcommands() {
        assert_eq!(parse(&[]), None);
        assert_eq!(parse(&["gui"]), Some(Command::Gui { host: Vec::new() }));
        let Some(Command::Setup(s)) = parse(&[
            "setup",
            "--yes",
            "--watch",
            "both",
            "--remote",
            "rack=http://192.0.2.10:8790",
            "--autostart",
        ]) else {
            panic!("setup did not parse");
        };
        assert!(s.yes && s.autostart && !s.no_autostart && !s.no_open);
        assert_eq!(s.watch, Some(Watch::Both));
        assert_eq!(s.remotes, ["rack=http://192.0.2.10:8790"]);
        assert!(
            Cli::try_parse_from(["gpumonitor", "setup", "--autostart", "--no-autostart"]).is_err()
        );
        assert_eq!(
            parse(&["gui", "--host", "local", "--host", "gpu-rack"]),
            Some(Command::Gui {
                host: vec!["local".into(), "gpu-rack".into()]
            })
        );
        assert_eq!(
            parse(&["snapshot", "--json", "--host", "all"]),
            Some(Command::Snapshot {
                json: true,
                host: "all".into(),
                no_probe: false
            })
        );
        assert_eq!(
            parse(&["status"]),
            Some(Command::Status {
                json: false,
                host: "local".into(),
                no_probe: false
            })
        );
        assert_eq!(
            parse(&["serve", "--no-probe"]),
            Some(Command::Serve {
                listen: "0.0.0.0:8790".into(),
                no_probe: true
            })
        );
        assert_eq!(
            parse(&["record", "--duration", "5", "out.jsonl"]),
            Some(Command::Record {
                interval: 1.0,
                duration: Some(5.0),
                no_probe: false,
                file: "out.jsonl".into()
            })
        );
        assert_eq!(
            parse(&[
                "fit", "m.gguf", "--ctx", "32768", "--ngl", "-1", "--np", "2"
            ]),
            Some(Command::Fit {
                model: "m.gguf".into(),
                ctx: Some(32768),
                max_ctx: false,
                replace: false,
                ngl: Some(-1),
                ctk: "f16".into(),
                ctv: "f16".into(),
                np: 2,
                host: "local".into(),
                json: false
            })
        );
        assert_eq!(
            parse(&[
                "fit",
                "m.gguf",
                "--max-ctx",
                "--replace",
                "--np",
                "4",
                "--host",
                "gpu-host",
                "--json"
            ]),
            Some(Command::Fit {
                model: "m.gguf".into(),
                ctx: None,
                max_ctx: true,
                replace: true,
                ngl: None,
                ctk: "f16".into(),
                ctv: "f16".into(),
                np: 4,
                host: "gpu-host".into(),
                json: true
            })
        );
        // --max-ctx replaces --ctx, and --replace belongs to --max-ctx.
        for bad in [
            &["fit", "m.gguf", "--max-ctx", "--ctx", "8"][..],
            &["fit", "m.gguf", "--ctx", "8", "--replace"][..],
            &["fit", "m.gguf", "--replace"][..],
        ] {
            let args = std::iter::once("gpumonitor").chain(bad.iter().copied());
            assert!(Cli::try_parse_from(args).is_err(), "{bad:?}");
        }
        assert_eq!(
            parse(&["events"]),
            Some(Command::Events {
                host: "local".into(),
                hours: 24,
                json: false
            })
        );
        assert_eq!(
            parse(&["events", "--host", "gpu-host", "--hours", "3", "--json"]),
            Some(Command::Events {
                host: "gpu-host".into(),
                hours: 3,
                json: true
            })
        );
        assert!(Cli::try_parse_from(["gpumonitor", "events", "--hours", "25"]).is_err());
        assert!(Cli::try_parse_from(["gpumonitor", "events", "--hours", "0"]).is_err());
        assert_eq!(
            parse(&["wait", "--until", "idle"]),
            Some(Command::Wait {
                host: "local".into(),
                gpu: wait::GpuSel::All,
                until: wait::Until::Idle,
                hold: Duration::from_secs(10),
                timeout: Duration::from_secs(30 * 60),
                interval: Duration::from_secs(2),
            })
        );
        assert_eq!(
            parse(&[
                "wait",
                "--host",
                "gpu-host",
                "--gpu",
                "1",
                "--until",
                "free",
                "--hold",
                "4s",
                "--timeout",
                "2m",
                "--interval",
                "1.5s"
            ]),
            Some(Command::Wait {
                host: "gpu-host".into(),
                gpu: wait::GpuSel::One(1),
                until: wait::Until::Free,
                hold: Duration::from_secs(4),
                timeout: Duration::from_secs(120),
                interval: Duration::from_millis(1500),
            })
        );
        // --until is required; a bad duration or GPU is refused.
        for bad in [
            &["wait"][..],
            &["wait", "--until", "idle", "--hold", "10"][..],
            &["wait", "--until", "idle", "--gpu", "x"][..],
            &["wait", "--until", "busy"][..],
        ] {
            let args = std::iter::once("gpumonitor").chain(bad.iter().copied());
            assert!(Cli::try_parse_from(args).is_err(), "{bad:?}");
        }
        assert_eq!(
            parse(&["history", "--host", "gpu-host", "--minutes", "5", "--json"]),
            Some(Command::History {
                host: "gpu-host".into(),
                minutes: 5,
                json: true
            })
        );
        assert_eq!(
            parse(&["history"]),
            Some(Command::History {
                host: "local".into(),
                minutes: 60,
                json: false
            })
        );
        assert!(Cli::try_parse_from(["gpumonitor", "history", "--minutes", "61"]).is_err());
        assert!(Cli::try_parse_from(["gpumonitor", "history", "--minutes", "0"]).is_err());
        assert!(Cli::try_parse_from(["gpumonitor", "fit", "m.gguf"]).is_err());
        assert!(Cli::try_parse_from(["gpumonitor", "serve", "--write"]).is_err());
    }
}

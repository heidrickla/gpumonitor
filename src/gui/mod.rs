//! The desktop GUI, on Windows and Linux: a list of hosts (this machine and the configured
//! remotes), and for the chosen one what the web page shows. Per GPU: VRAM stacked by process kind,
//! the live counters, an hour of history, the process table and the selected process's memory
//! split. Then the model events of 24 hours and the driver packages. Starts dark, with a toggle.
//!
//! One thread per host keeps its feed current. This machine is read from its own `gpumonitor
//! serve` when one answers on 127.0.0.1:8790, as the CLI does, and sampled directly otherwise.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Sense, Shape, Stroke,
    pos2, vec2,
};

use crate::collector::{Collector, Options, now_unix};
use crate::driver::DriverReport;
use crate::events::{EventKind, EventsView};
use crate::history::{BUCKET_S, Bucket, History, HistoryView, clock_utc, datetime_utc};
use crate::model::{GIB, Gpu, Process, SampleSource, Snapshot, size};
use crate::remote::{self, Config, Remote};

const LOCAL_EVERY: Duration = Duration::from_secs(1);
const REMOTE_EVERY: Duration = Duration::from_secs(2);
/// History and events change per 10 s bucket.
const HISTORY_EVERY: Duration = Duration::from_secs(10);
/// The service caches its driver report for 10 minutes.
const DRIVER_EVERY: Duration = Duration::from_secs(600);
const HISTORY_MINUTES: u32 = 60;
const EVENT_HOURS: u32 = 24;
const EVENTS_SHOWN: usize = 100;
/// Set to a file path, the GUI saves a PPM screenshot once every host has loaded, then closes.
const SCREENSHOT_ENV: &str = "GPUMONITOR_SCREENSHOT_TO";
/// The window size for that screenshot, `WIDTHxHEIGHT` in points.
const SCREENSHOT_SIZE_ENV: &str = "GPUMONITOR_SCREENSHOT_SIZE";

mod feed;
#[cfg(target_os = "linux")]
pub mod setup;
mod theme;
mod view;

use feed::*;
use theme::*;
use view::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SortKey {
    Pid,
    Name,
    User,
    Kind,
    Vram,
    Spill,
    Paged,
    Gpu,
    Activity,
    Rate,
}

#[derive(Clone, Copy)]
struct Sort {
    key: SortKey,
    desc: bool,
}

fn sorted(processes: &[Process], sort: Sort) -> Vec<&Process> {
    use crate::model::Activity;
    let mut out: Vec<&Process> = processes.iter().collect();
    let activity = |p: &Process| match p.activity {
        Activity::Active => 2,
        Activity::Idle => 1,
        Activity::Unknown => 0,
    };
    out.sort_by(|a, b| {
        let by = match sort.key {
            SortKey::Pid => a.pid.cmp(&b.pid),
            SortKey::Name => a.name.to_lowercase().cmp(&b.name.to_lowercase()),
            SortKey::User => a.user.cmp(&b.user),
            SortKey::Kind => a.kind.cmp(&b.kind),
            SortKey::Vram => a.vram_bytes.unwrap_or(0).cmp(&b.vram_bytes.unwrap_or(0)),
            SortKey::Spill => a
                .shared_bytes
                .unwrap_or(0)
                .cmp(&b.shared_bytes.unwrap_or(0)),
            SortKey::Paged => a.paged_bytes.unwrap_or(0).cmp(&b.paged_bytes.unwrap_or(0)),
            SortKey::Gpu => a
                .gpu_pct
                .unwrap_or(0.0)
                .total_cmp(&b.gpu_pct.unwrap_or(0.0)),
            SortKey::Activity => activity(a).cmp(&activity(b)),
            SortKey::Rate => rate(a).unwrap_or(0.0).total_cmp(&rate(b).unwrap_or(0.0)),
        };
        let by = if sort.desc { by.reverse() } else { by };
        by.then(a.pid.cmp(&b.pid))
    });
    out
}

/// The process shown when none is picked: the largest with an LLM breakdown, else the largest.
fn default_pick(snap: &Snapshot) -> Option<(u32, u32)> {
    snap.gpus
        .iter()
        .flatten()
        .flat_map(|g| g.processes.iter().map(move |p| (g.index, p)))
        .max_by_key(|(_, p)| {
            let llm = p.llm.as_ref().is_some_and(|l| !l.segments.is_empty());
            (llm, p.vram_bytes.unwrap_or(0), std::cmp::Reverse(p.pid))
        })
        .map(|(g, p)| (g, p.pid))
}

struct Screenshot {
    path: PathBuf,
    started: Instant,
    ready_since: Option<Instant>,
    requested: bool,
}

struct App {
    hosts: Vec<Host>,
    selected: usize,
    sort: Sort,
    /// The process picked on each host: (GPU index, pid).
    picks: HashMap<String, (u32, u32)>,
    add_name: String,
    add_url: String,
    notice: Option<(bool, String)>,
    screenshot: Option<Screenshot>,
}

pub fn run(host_args: &[String]) -> Result<(), String> {
    #[cfg(windows)]
    release_own_console();
    // A first start on Linux, with nothing chosen yet, goes through setup, which opens the window.
    #[cfg(target_os = "linux")]
    if host_args.is_empty()
        && std::env::var_os(SCREENSHOT_ENV).is_none()
        && remote::config_path().is_some_and(|p| !p.exists())
    {
        return setup::wizard();
    }
    let cfg = remote::load_config()?;
    let (local, remotes) = if host_args.is_empty() {
        (cfg.gui.local, cfg.remote.clone())
    } else {
        select_hosts(host_args, &cfg)?
    };
    let screenshot = std::env::var_os(SCREENSHOT_ENV).map(|p| Screenshot {
        path: PathBuf::from(p),
        started: Instant::now(),
        ready_since: None,
        requested: false,
    });
    let shot_size = screenshot
        .as_ref()
        .and_then(|_| std::env::var(SCREENSHOT_SIZE_ENV).ok())
        .and_then(|v| parse_size(&v));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("gpumonitor")
            .with_app_id("gpumonitor")
            .with_inner_size(shot_size.unwrap_or([1440.0, 920.0]))
            .with_min_inner_size([760.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native(
        "gpumonitor",
        options,
        Box::new(move |cc| {
            let ctx = &cc.egui_ctx;
            style(ctx);
            let mut hosts = Vec::new();
            if local {
                hosts.push(Host::start(crate::procinfo::hostname(), None, ctx));
            }
            for r in remotes {
                hosts.push(Host::start(r.name.clone(), Some(r), ctx));
            }
            Ok(Box::new(App {
                hosts,
                selected: 0,
                sort: Sort {
                    key: SortKey::Vram,
                    desc: true,
                },
                picks: HashMap::new(),
                add_name: String::new(),
                add_url: "http://".into(),
                notice: None,
                screenshot,
            }))
        }),
    )
    .map_err(|e| e.to_string())
}

/// The airgap-theme visuals for both themes, dark first, and the text sizes.
fn style(ctx: &egui::Context) {
    use egui::{FontFamily, FontId, TextStyle};
    ctx.set_visuals_of(egui::Theme::Dark, visuals(Pal::DARK, true));
    ctx.set_visuals_of(egui::Theme::Light, visuals(Pal::LIGHT, false));
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        for (text, size, family) in [
            (TextStyle::Small, 11.0, FontFamily::Proportional),
            (TextStyle::Body, 13.5, FontFamily::Proportional),
            (TextStyle::Button, 13.5, FontFamily::Proportional),
            (TextStyle::Monospace, 13.0, FontFamily::Monospace),
        ] {
            style.text_styles.insert(text, FontId::new(size, family));
        }
    });
}

/// Started by double-click, the process owns a fresh console window; release it so only the GUI shows.
#[cfg(windows)]
fn release_own_console() {
    use windows::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    let mut pids = [0u32; 4];
    // SAFETY: the slice is writable; FreeConsole has no preconditions.
    unsafe {
        if GetConsoleProcessList(&mut pids) == 1 {
            let _ = FreeConsole();
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let p = Pal::of(ui);
        let feeds: Vec<Feed> = self.hosts.iter().map(Host::feed).collect();
        self.selected = self.selected.min(self.hosts.len().saturating_sub(1));
        egui::Panel::top("bar")
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| self.top_bar(ui, p, &feeds));
        egui::Panel::left("hosts")
            .resizable(false)
            .exact_size(270.0)
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(12, 8)),
            )
            .show(ui, |ui| self.host_list(ui, p, &feeds));
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(8, 8)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match feeds.get(self.selected) {
                        Some(feed) => self.host_page(ui, p, feed),
                        None => {
                            ui.label("No hosts: add one on the left, or run with --host all.");
                        }
                    });
            });
        self.maybe_screenshot(ui.ctx(), &feeds);
    }
}

impl App {
    fn maybe_screenshot(&mut self, ctx: &egui::Context, feeds: &[Feed]) {
        let Some(shot) = &mut self.screenshot else {
            return;
        };
        if shot.requested {
            return;
        }
        let loaded = feeds.iter().all(Feed::loaded);
        if loaded && shot.ready_since.is_none() {
            shot.ready_since = Some(Instant::now());
        }
        // A second after everything loaded lets the layout settle; 30 s is the limit regardless.
        let settled = shot
            .ready_since
            .is_some_and(|t| t.elapsed() > Duration::from_secs(1));
        if !settled && shot.started.elapsed() < Duration::from_secs(30) {
            ctx.request_repaint_after(Duration::from_millis(250));
            return;
        }
        shot.requested = true;
        let (path, closer) = (shot.path.clone(), ctx.clone());
        ctx.request_screenshot(move |image| {
            if let Err(e) = write_ppm(&path, &image) {
                eprintln!("gpumonitor: screenshot {}: {e}", path.display());
            }
            closer.send_viewport_cmd(egui::ViewportCommand::Close);
        });
        ctx.request_repaint();
    }

    fn top_bar(&mut self, ui: &mut egui::Ui, p: Pal, feeds: &[Feed]) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("GPUMONITOR")
                    .size(17.0)
                    .strong()
                    .color(p.cyan)
                    .extra_letter_spacing(3.0),
            );
            if let (Some(h), Some(f)) = (self.hosts.get(self.selected), feeds.get(self.selected)) {
                ui.add_space(12.0);
                ui.label(RichText::new(&h.name).size(15.0).strong());
                let (word, color) = summary(p, f.snap.as_ref());
                pill(ui, &word, color);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let dark = ui.visuals().dark_mode;
                if ui
                    .button(if dark { "Light theme" } else { "Dark theme" })
                    .clicked()
                {
                    ui.ctx().set_theme(if dark {
                        egui::Theme::Light
                    } else {
                        egui::Theme::Dark
                    });
                }
                ui.label(
                    RichText::new(format!("{} UTC", clock_utc(now_unix())))
                        .monospace()
                        .color(p.dim),
                );
            });
        });
    }

    fn host_list(&mut self, ui: &mut egui::Ui, p: Pal, feeds: &[Feed]) {
        caption(ui, p, "Hosts");
        egui::ScrollArea::vertical()
            .id_salt("host-list")
            .max_height(ui.available_height() - 190.0)
            .show(ui, |ui| {
                for (i, (h, f)) in self.hosts.iter().zip(feeds).enumerate() {
                    if host_tile(ui, p, h, f, i == self.selected).clicked() {
                        self.selected = i;
                    }
                    ui.add_space(6.0);
                }
            });
        ui.add_space(8.0);
        ui.separator();
        caption(ui, p, "Watch another host");
        ui.label(
            RichText::new("A machine running gpumonitor serve, saved to the config file.")
                .small()
                .color(p.faint),
        );
        egui::Grid::new("add-host")
            .num_columns(2)
            .spacing([6.0, 6.0])
            .show(ui, |ui| {
                ui.label(RichText::new("Name").color(p.dim));
                ui.add(
                    egui::TextEdit::singleline(&mut self.add_name)
                        .hint_text("gpu-rack")
                        .desired_width(180.0),
                );
                ui.end_row();
                ui.label(RichText::new("URL").color(p.dim));
                ui.add(
                    egui::TextEdit::singleline(&mut self.add_url)
                        .hint_text("http://gpu-host:8790")
                        .desired_width(180.0),
                );
                ui.end_row();
            });
        if ui.button("Add host").clicked() {
            self.add_host(ui.ctx());
        }
        if let Some((ok, text)) = &self.notice {
            ui.label(
                RichText::new(text)
                    .small()
                    .color(if *ok { p.green } else { p.red }),
            );
        }
    }

    fn add_host(&mut self, ctx: &egui::Context) {
        let result = remote::load_config().and_then(|mut cfg| {
            let r = new_remote(
                &self.add_name,
                &self.add_url,
                &cfg,
                &crate::procinfo::hostname(),
            )?;
            cfg.remote.push(r.clone());
            remote::save_config(&cfg)?;
            Ok(r)
        });
        match result {
            Ok(r) => {
                self.notice = Some((true, format!("Added {}.", r.name)));
                self.hosts.push(Host::start(r.name.clone(), Some(r), ctx));
                self.selected = self.hosts.len() - 1;
                self.add_name.clear();
                self.add_url = "http://".into();
            }
            Err(e) => self.notice = Some((false, e)),
        }
    }

    fn remove_host(&mut self, name: &str) {
        let result = remote::load_config().and_then(|mut cfg| {
            cfg.remote.retain(|r| r.name != name);
            remote::save_config(&cfg)
        });
        match result {
            Ok(()) => {
                self.hosts
                    .retain(|h| h.remote.is_none() || h.name.as_str() != name);
                self.notice = Some((true, format!("Removed {name}.")));
            }
            Err(e) => self.notice = Some((false, e)),
        }
    }

    fn host_page(&mut self, ui: &mut egui::Ui, p: Pal, feed: &Feed) {
        let Some(host) = self.hosts.get(self.selected) else {
            return;
        };
        let (name, remote) = (host.name.clone(), host.remote.clone());
        let mut remove = false;
        ui.horizontal(|ui| {
            let from = match (&remote, feed.snap.as_ref().map(|s| s.source)) {
                (Some(r), _) => format!("read from {}", r.url),
                (None, Some(SampleSource::Serve)) => {
                    format!(
                        "this machine, read from its service at {}",
                        remote::LOCAL_SERVE_URL
                    )
                }
                (None, _) => "this machine, sampled directly by this window".to_string(),
            };
            ui.label(RichText::new(from).color(p.dim));
            if let Some(s) = &feed.snap {
                ui.label(
                    RichText::new(format!(
                        "driver {}, CUDA {}, updated {} UTC",
                        s.driver.as_deref().unwrap_or("n/a"),
                        s.cuda.as_deref().unwrap_or("n/a"),
                        clock_utc(s.taken)
                    ))
                    .color(p.faint),
                );
            }
            if remote.is_some() {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    remove = ui
                        .small_button("Remove host")
                        .on_hover_text("Stop watching it and take it out of the config file.")
                        .clicked();
                });
            }
        });
        if remove {
            self.remove_host(&name);
            return;
        }
        ui.add_space(6.0);
        if let Some(why) = &feed.failure {
            let since = feed.last_ok.map_or_else(String::new, |t| {
                format!("Stale since {} UTC: ", clock_utc(t))
            });
            banner(ui, p, p.amber, &format!("{since}{why}"));
        }
        let Some(snap) = &feed.snap else {
            ui.label(RichText::new("Waiting for the first sample.").color(p.dim));
            return;
        };
        if snap.gpus.is_some() {
            for e in &snap.errors {
                banner(ui, p, p.red, &format!("Reading error: {e}"));
            }
        }
        let Some(gpus) = &snap.gpus else {
            return;
        };
        if gpus.is_empty() {
            ui.label(RichText::new("No NVIDIA GPU found.").color(p.dim));
        }
        let pick = self
            .picks
            .get(&name)
            .copied()
            .filter(|&(g, pid)| find(snap, g, pid).is_some())
            .or_else(|| default_pick(snap));
        for g in gpus {
            card(ui, p, |ui| {
                device(ui, p, g, snap);
                ui.add_space(10.0);
                graphs(ui, p, g, feed.hist.as_ref());
            });
            card(ui, p, |ui| {
                card_title(
                    ui,
                    p,
                    &format!("Processes on GPU {}", g.index),
                    &format!("{} using it, select one for its detail", g.processes.len()),
                );
                if let Some(pid) = self.process_table(ui, p, g, pick) {
                    self.picks.insert(name.clone(), (g.index, pid));
                }
            });
            if let Some((gi, pid)) = pick
                && gi == g.index
                && let Some(proc_) = find(snap, gi, pid)
            {
                card(ui, p, |ui| {
                    card_title(ui, p, "Process detail", &format!("GPU {gi}"));
                    inspector(ui, p, proc_);
                });
            }
        }
        card(ui, p, |ui| driver(ui, p, feed.driver.as_ref()));
        card(ui, p, |ui| events(ui, p, feed.events.as_ref()));
    }

    /// The table, sortable by its headers. Gives the pid of a row clicked.
    fn process_table(
        &mut self,
        ui: &mut egui::Ui,
        p: Pal,
        g: &Gpu,
        pick: Option<(u32, u32)>,
    ) -> Option<u32> {
        if g.processes.is_empty() {
            ui.label(RichText::new("No processes on this GPU.").color(p.dim));
            return None;
        }
        // Spill and paged memory are Windows readings; the columns show only where they exist.
        let spill = g.processes.iter().any(|x| x.shared_bytes.is_some());
        let paged = g.processes.iter().any(|x| x.paged_bytes.is_some());
        let mut cols: Vec<(Option<SortKey>, &str)> = vec![
            (Some(SortKey::Pid), "PID"),
            (Some(SortKey::Name), "Process"),
            (Some(SortKey::User), "Owner"),
            (Some(SortKey::Kind), "Kind"),
            (None, "Runtime"),
            (Some(SortKey::Vram), "GPU memory"),
        ];
        if spill {
            cols.push((Some(SortKey::Spill), "Spill (RAM)"));
        }
        if paged {
            cols.push((Some(SortKey::Paged), "Paged (RAM)"));
        }
        cols.extend([
            (Some(SortKey::Gpu), "GPU"),
            (Some(SortKey::Activity), "Activity"),
            (None, "Model"),
            (None, "Context"),
            (Some(SortKey::Rate), "Tokens/s"),
        ]);
        let mut clicked = None;
        egui::ScrollArea::horizontal()
            .id_salt(("procs-scroll", g.index))
            .show(ui, |ui| {
                egui::Grid::new(("procs", g.index))
                    .striped(true)
                    .num_columns(cols.len())
                    .spacing([18.0, 6.0])
                    .show(ui, |ui| {
                        for (key, label) in &cols {
                            self.header(ui, p, *key, label);
                        }
                        ui.end_row();
                        for x in sorted(&g.processes, self.sort) {
                            let sel = pick == Some((g.index, x.pid));
                            if process_row(ui, p, x, sel, spill, paged) {
                                clicked = Some(x.pid);
                            }
                            ui.end_row();
                        }
                    });
            });
        clicked
    }

    fn header(&mut self, ui: &mut egui::Ui, p: Pal, key: Option<SortKey>, label: &str) {
        let text = RichText::new(label.to_uppercase()).small().strong();
        let Some(key) = key else {
            ui.label(text.color(p.faint));
            return;
        };
        let on = self.sort.key == key;
        let arrow = match (on, self.sort.desc) {
            (true, true) => " v",
            (true, false) => " ^",
            _ => "",
        };
        let text = RichText::new(format!("{}{arrow}", label.to_uppercase()))
            .small()
            .strong()
            .color(if on { p.cyan } else { p.faint });
        if ui
            .add(egui::Label::new(text).sense(Sense::click()))
            .on_hover_text("Sort by this column")
            .clicked()
        {
            self.sort = if on {
                Sort {
                    key,
                    desc: !self.sort.desc,
                }
            } else {
                Sort { key, desc: true }
            };
        }
    }
}

fn find(snap: &Snapshot, gpu: u32, pid: u32) -> Option<&Process> {
    snap.gpus
        .iter()
        .flatten()
        .find(|g| g.index == gpu)?
        .processes
        .iter()
        .find(|p| p.pid == pid)
}

fn parse_size(v: &str) -> Option<[f32; 2]> {
    let (w, h) = v.split_once('x')?;
    Some([w.trim().parse().ok()?, h.trim().parse().ok()?])
}

/// PPM (P6): eight lines of code instead of an image crate; `docs/development.md` converts it.
fn write_ppm(path: &std::path::Path, image: &egui::ColorImage) -> std::io::Result<()> {
    let mut out = format!("P6\n{} {}\n255\n", image.width(), image.height()).into_bytes();
    out.reserve(image.pixels().len() * 3);
    for px in image.pixels() {
        let [r, g, b, _] = px.to_srgba_unmultiplied();
        out.extend_from_slice(&[r, g, b]);
    }
    std::fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Activity, Llm, Segment};

    fn proc_(pid: u32, vram: u64, llm: bool) -> Process {
        Process {
            pid,
            name: format!("p{pid}"),
            kind: if llm { "LLM" } else { "compute" }.into(),
            vram_bytes: Some(vram),
            activity: if pid % 2 == 0 {
                Activity::Active
            } else {
                Activity::Idle
            },
            llm: llm.then(|| Llm {
                segments: vec![Segment {
                    label: "weights".into(),
                    bytes: vram / 2,
                    kind: "weights".into(),
                    exact: false,
                }],
                ..Llm::default()
            }),
            ..Process::default()
        }
    }

    fn snap(procs: Vec<Process>) -> Snapshot {
        Snapshot {
            gpus: Some(vec![Gpu {
                index: 1,
                processes: procs,
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        }
    }

    #[test]
    fn default_pick_prefers_an_llm_then_size() {
        let s = snap(vec![proc_(10, 9 * GIB, false), proc_(11, 4 * GIB, true)]);
        assert_eq!(default_pick(&s), Some((1, 11)));
        let s = snap(vec![proc_(10, GIB, false), proc_(12, 3 * GIB, false)]);
        assert_eq!(default_pick(&s), Some((1, 12)));
        assert_eq!(default_pick(&snap(Vec::new())), None);
        assert!(find(&s, 1, 12).is_some());
        assert!(find(&s, 0, 12).is_none());
    }

    #[test]
    fn sort_orders_and_breaks_ties_by_pid() {
        let procs = vec![
            proc_(3, GIB, false),
            proc_(1, 2 * GIB, false),
            proc_(2, GIB, false),
        ];
        let pids = |key, desc| -> Vec<u32> {
            sorted(&procs, Sort { key, desc })
                .iter()
                .map(|p| p.pid)
                .collect()
        };
        assert_eq!(pids(SortKey::Vram, true), [1, 2, 3]);
        assert_eq!(pids(SortKey::Vram, false), [2, 3, 1]);
        assert_eq!(pids(SortKey::Pid, false), [1, 2, 3]);
        assert_eq!(pids(SortKey::Activity, true), [2, 1, 3]);
    }

    #[test]
    fn a_failed_refresh_keeps_the_last_readings() {
        let mut f = Feed::default();
        let ok = Snapshot {
            taken: 100.0,
            gpus: Some(Vec::new()),
            ..Snapshot::default()
        };
        let failed = Snapshot {
            taken: 102.0,
            errors: vec!["http://x: timeout".into()],
            ..Snapshot::default()
        };
        f.take_snapshot(failed.clone());
        assert!(f.snap.as_ref().is_some_and(|s| s.gpus.is_none()));
        f.take_snapshot(ok);
        assert_eq!(f.last_ok, Some(100.0));
        f.take_snapshot(failed);
        assert_eq!(f.snap.as_ref().map(|s| s.taken), Some(100.0));
        assert_eq!(f.failure.as_deref(), Some("http://x: timeout"));
        assert!(!f.loaded());
    }

    #[test]
    fn history_runs_split_at_gaps() {
        // Bucket keeps private running sums, so tests build one the way a remote's JSON does.
        let b = |t: f64, u: Option<u32>| -> Bucket {
            serde_json::from_value(serde_json::json!({
                "t": t, "samples": 1, "util_max": u, "non_resident": 0, "busy": false
            }))
            .unwrap()
        };
        let buckets = [
            b(0.0, Some(1)),
            b(10.0, Some(2)),
            b(20.0, None),
            b(30.0, Some(4)),
        ];
        let r = runs(&buckets, |b| b.util_max.map(f64::from));
        assert_eq!(r, vec![vec![(0.0, 1.0), (10.0, 2.0)], vec![(30.0, 4.0)]]);
        assert_eq!(frac(-5.0, 0.0, 100.0), 0.0);
        assert_eq!(frac(50.0, 0.0, 100.0), 0.5);
        assert_eq!(frac(500.0, 0.0, 100.0), 1.0);
    }

    #[test]
    fn hosts_from_several_values() {
        let cfg = remote::parse_config(
            "[[remote]]\nname = \"a\"\nurl = \"http://a:8790\"\n[[remote]]\nname = \"b\"\nurl = \"http://b:8790\"\n",
        )
        .unwrap();
        let (local, r) = select_hosts(&["all".into()], &cfg).unwrap();
        assert!(local);
        assert_eq!(r.len(), 2);
        let (local, r) = select_hosts(&["b".into(), "b".into(), "a".into()], &cfg).unwrap();
        assert!(!local);
        let names: Vec<_> = r.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["b", "a"]);
        assert!(select_hosts(&["nope".into()], &cfg).is_err());
    }

    #[test]
    fn add_form_checks() {
        let cfg =
            remote::parse_config("[[remote]]\nname = \"a\"\nurl = \"http://a:8790\"\n").unwrap();
        let r = new_remote(" rack ", " http://10.0.0.5:8790/ ", &cfg, "me").unwrap();
        assert_eq!(
            (r.name.as_str(), r.url.as_str()),
            ("rack", "http://10.0.0.5:8790")
        );
        assert!(new_remote("", "http://x", &cfg, "me").is_err());
        assert!(new_remote("a", "http://x", &cfg, "me").is_err());
        assert!(new_remote("me", "http://x", &cfg, "me").is_err());
        assert!(new_remote("all", "http://x", &cfg, "me").is_err());
        assert!(new_remote("x", "gpu-host:8790", &cfg, "me").is_err());
        assert!(new_remote("x", "http://", &cfg, "me").is_err());
        assert!(new_remote("x", "https://gpu-host", &cfg, "me").is_ok());
    }

    #[test]
    fn verdict_states_and_summary() {
        let p = Pal::DARK;
        assert_eq!(state(p, "busy: llama-server").0, "busy");
        assert_eq!(state(p, "idle: model loaded").0, "idle");
        assert_eq!(state(p, "free").0, "free");
        assert_eq!(state(p, "").0, "unknown");
        let g = |v: &str| Gpu {
            verdict: v.into(),
            ..Gpu::default()
        };
        let s = Snapshot {
            gpus: Some(vec![g("free"), g("busy: x"), g("idle: y")]),
            ..Snapshot::default()
        };
        assert_eq!(summary(p, Some(&s)).0, "1 of 3 busy");
        assert_eq!(summary(p, None).0, "waiting");
        assert_eq!(summary(p, Some(&Snapshot::default())).0, "unreachable");
    }

    #[test]
    fn driver_report_reads_back() {
        let d: DriverReport = serde_json::from_str(
            r#"{"host":"gpu-demo","read_at":"2026-12-05T21:00:00Z","loaded":"580.1","held":[{"package":"nvidia-driver-580-server","installed":"580.1-1","candidate":"580.2-1"}]}"#,
        )
        .unwrap();
        assert_eq!(d.loaded.as_deref(), Some("580.1"));
        assert_eq!(d.held[0].candidate, "580.2-1");
    }

    #[test]
    fn screenshot_is_a_ppm() {
        let img = egui::ColorImage::new([2, 1], vec![Color32::RED, Color32::BLUE]);
        let path = std::env::temp_dir().join(format!("gpumonitor-shot-{}.ppm", std::process::id()));
        write_ppm(&path, &img).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(&bytes[..11], b"P6\n2 1\n255\n");
        assert_eq!(&bytes[11..], &[255, 0, 0, 0, 0, 255]);
        assert_eq!(parse_size("1440x2400"), Some([1440.0, 2400.0]));
        assert_eq!(parse_size("1440"), None);
    }
}

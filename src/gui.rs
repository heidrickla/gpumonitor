//! The native GUI: a column per host, a card per GPU with a VRAM bar stacked by process (LLM
//! processes split into weights, KV and compute shades) and a process table. Starts dark.

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText, Sense, Vec2};

use crate::collector::{Collector, Options};
use crate::model::{GIB, Gpu, Process, Snapshot, size};
use crate::remote;

/// One column: a host's latest snapshot (its errors say when it is unreachable).
#[derive(Clone)]
struct HostView {
    name: String,
    snap: Option<Snapshot>,
}

struct App {
    hosts: Arc<Mutex<Vec<HostView>>>,
    dark: bool,
}

/// Started by double-click, the process owns a fresh console window; release it so only the GUI shows.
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

fn set(hosts: &Mutex<Vec<HostView>>, i: usize, snap: Snapshot) {
    if let Ok(mut h) = hosts.lock() {
        h[i].snap = Some(snap);
    }
}

pub fn run() -> Result<(), String> {
    release_own_console();
    let cfg = remote::load_config().unwrap_or_default();
    let mut views = vec![HostView {
        name: crate::procinfo::hostname(),
        snap: None,
    }];
    views.extend(cfg.remote.iter().map(|r| HostView {
        name: r.name.clone(),
        snap: None,
    }));
    let hosts = Arc::new(Mutex::new(views));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("gpumonitor")
            .with_inner_size([1200.0, 760.0]),
        ..Default::default()
    };
    let app_hosts = Arc::clone(&hosts);
    eframe::run_native(
        "gpumonitor",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            let ctx = cc.egui_ctx.clone();
            let local = Arc::clone(&app_hosts);
            let local_ctx = ctx.clone();
            thread::spawn(move || {
                let mut c = Collector::new(Options::continuous(true));
                c.warm_up();
                loop {
                    let t = Instant::now();
                    set(&local, 0, c.sample());
                    local_ctx.request_repaint();
                    thread::sleep(Duration::from_secs(1).saturating_sub(t.elapsed()));
                }
            });
            for (i, r) in cfg.remote.into_iter().enumerate() {
                let hosts = Arc::clone(&app_hosts);
                let ctx = ctx.clone();
                thread::spawn(move || {
                    loop {
                        let t = Instant::now();
                        set(&hosts, i + 1, remote::fetch(&r));
                        ctx.request_repaint();
                        thread::sleep(Duration::from_secs(2).saturating_sub(t.elapsed()));
                    }
                });
            }
            Ok(Box::new(App {
                hosts: app_hosts,
                dark: true,
            }))
        }),
    )
    .map_err(|e| e.to_string())
}

fn kind_color(kind: &str) -> Color32 {
    match kind {
        "LLM" => Color32::from_rgb(70, 130, 220),
        "embedding" => Color32::from_rgb(60, 170, 170),
        "speech" => Color32::from_rgb(170, 120, 210),
        "AI" => Color32::from_rgb(90, 160, 110),
        "compute" => Color32::from_rgb(200, 150, 60),
        "video" => Color32::from_rgb(200, 90, 90),
        "3D" => Color32::from_rgb(210, 110, 160),
        "compositor" | "system" => Color32::from_rgb(120, 120, 130),
        "browser" => Color32::from_rgb(150, 150, 90),
        _ => Color32::from_rgb(140, 140, 160),
    }
}

fn segment_color(kind: &str) -> Color32 {
    match kind {
        "weights" => Color32::from_rgb(60, 110, 200),
        "kv" => Color32::from_rgb(230, 150, 50),
        "compute" | "runtime" => Color32::from_rgb(150, 90, 190),
        _ => Color32::from_rgb(120, 100, 150),
    }
}

/// (bytes, colour) pieces of one process in the VRAM bar.
fn pieces(p: &Process) -> Vec<(u64, Color32)> {
    let Some(vram) = p.vram_bytes else {
        return Vec::new();
    };
    if let Some(l) = &p.llm {
        let est: u64 = l.segments.iter().map(|s| s.bytes).sum();
        if !l.segments.is_empty() && est <= vram {
            let mut out: Vec<(u64, Color32)> = l
                .segments
                .iter()
                .map(|s| (s.bytes, segment_color(&s.kind)))
                .collect();
            if vram > est {
                out.push((vram - est, kind_color(&p.kind)));
            }
            return out;
        }
    }
    vec![(vram, kind_color(&p.kind))]
}

fn vram_bar(ui: &mut egui::Ui, g: &Gpu) {
    let width = ui.available_width().max(200.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 18.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
    let Some(total) = g.mem_total.filter(|&t| t > 0) else {
        return;
    };
    let scale = rect.width() / total as f32;
    let mut x = rect.left();
    let mut attributed = 0u64;
    for p in &g.processes {
        for (bytes, color) in pieces(p) {
            let w = bytes as f32 * scale;
            let r =
                egui::Rect::from_min_size(egui::pos2(x, rect.top()), Vec2::new(w, rect.height()));
            painter.rect_filled(r, 0.0, color);
            x += w;
        }
        attributed += p.vram_bytes.unwrap_or(0);
    }
    if let Some(used) = g.mem_used.filter(|&u| u > attributed) {
        let w = (used - attributed) as f32 * scale;
        let r = egui::Rect::from_min_size(egui::pos2(x, rect.top()), Vec2::new(w, rect.height()));
        painter.rect_filled(r, 0.0, Color32::from_gray(90));
    }
    resp.on_hover_text(
        "Measured VRAM per process. LLM processes are split into estimated weights (blue), KV cache (orange) and compute (purple); grey is used memory no process accounts for.",
    );
}

fn opt<T: std::fmt::Display>(v: Option<T>, unit: &str) -> String {
    v.map_or_else(|| "n/a".to_string(), |x| format!("{x}{unit}"))
}

fn gpu_card(ui: &mut egui::Ui, g: &Gpu) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.label(
            RichText::new(format!(
                "GPU {}  {}",
                g.index,
                g.name.as_deref().unwrap_or("?")
            ))
            .strong(),
        );
        let mem = match (g.mem_used, g.mem_total) {
            (Some(u), Some(t)) => format!(
                "{:.2} / {:.2} GiB",
                u as f64 / GIB as f64,
                t as f64 / GIB as f64
            ),
            _ => "memory n/a".into(),
        };
        ui.label(mem);
        vram_bar(ui, g);
        ui.label(format!(
            "util {}  mem {}  {}  {} / {} W  sm {} MHz  mem {} MHz",
            opt(g.util_gpu, "%"),
            opt(g.util_mem, "%"),
            opt(g.temp, " C"),
            opt(g.power_w.map(|p| format!("{p:.0}")), ""),
            opt(g.power_limit_w.map(|p| format!("{p:.0}")), ""),
            opt(g.clocks.sm_mhz, ""),
            opt(g.clocks.mem_mhz, "")
        ));
        ui.label(RichText::new(format!("verdict: {}", g.verdict)).italics());
        egui::Grid::new(("procs", g.index, g.pci_bus.clone()))
            .striped(true)
            .num_columns(11)
            .show(ui, |ui| {
                for h in [
                    "process", "user", "kind", "VRAM", "spill", "GPU %", "activity", "model",
                    "context", "KV", "tok/s",
                ] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for p in &g.processes {
                    process_row(ui, p);
                    ui.end_row();
                }
            });
    });
}

fn process_row(ui: &mut egui::Ui, p: &Process) {
    let name = ui.label(format!("{} {}", p.pid, p.name));
    name.on_hover_ui(|ui| {
        ui.label(format!("cmdline: {}", p.cmdline_redacted.join(" ")));
        if p.access_denied {
            ui.label("access denied: mapped files not read");
        }
        if !p.runtimes.is_empty() {
            ui.label(format!("runtimes: {}", p.runtimes.join(", ")));
        }
        for m in &p.models {
            ui.label(format!(
                "model {} [{}] {}",
                m.name,
                m.sources.join("+"),
                m.path.as_deref().unwrap_or("")
            ));
        }
        if let Some(l) = &p.llm {
            for s in &l.segments {
                let how = if s.exact { "exact" } else { "estimate" };
                ui.label(format!("{}: {} ({how})", s.label, size(s.bytes)));
            }
            for n in &l.notes {
                ui.label(n);
            }
            if let Some(sv) = &l.server {
                let rate = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |x| format!("{x:.1}"));
                ui.label(format!(
                    "{}: gen {} tok/s, prompt {} tok/s, running {}, waiting {}",
                    sv.kind,
                    rate(sv.gen_tokens_per_s),
                    rate(sv.prompt_tokens_per_s),
                    sv.requests_running
                        .map_or_else(|| "n/a".into(), |x| format!("{x:.0}")),
                    sv.requests_waiting
                        .map_or_else(|| "n/a".into(), |x| format!("{x:.0}")),
                ));
                if let Some(n) = &sv.note {
                    ui.label(n);
                }
            }
        }
    });
    ui.label(p.user.as_deref().unwrap_or("n/a"));
    ui.colored_label(kind_color(&p.kind), &p.kind);
    ui.label(p.vram_bytes.map_or_else(|| "n/a".into(), size));
    ui.label(p.shared_bytes.map_or_else(|| "n/a".into(), size));
    ui.label(
        p.gpu_pct
            .map_or_else(|| "n/a".into(), |g| format!("{g:.0}")),
    );
    ui.label(p.activity.as_str());
    let model = p
        .models
        .iter()
        .find(|m| !matches!(m.kind.as_deref(), Some("LoRA adapter" | "vision projector")))
        .map(|m| {
            format!(
                "{}{}",
                m.name,
                m.quant
                    .as_deref()
                    .map(|q| format!(" {q}"))
                    .unwrap_or_default()
            )
        })
        .unwrap_or_default();
    ui.label(model);
    let llm = p.llm.as_ref();
    ui.label(
        llm.and_then(|l| l.n_ctx)
            .map_or_else(String::new, |c| c.to_string()),
    );
    let kv = llm
        .and_then(|l| l.segments.iter().find(|s| s.kind == "kv"))
        .map_or_else(String::new, |s| size(s.bytes));
    ui.label(kv);
    let rate = llm
        .and_then(|l| l.server.as_ref())
        .and_then(|s| s.gen_tokens_per_s);
    ui.label(rate.map_or_else(String::new, |r| format!("{r:.1}")));
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let hosts = self.hosts.lock().map(|h| h.clone()).unwrap_or_default();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("gpumonitor");
                let label = if self.dark { "Light" } else { "Dark" };
                if ui.button(label).clicked() {
                    self.dark = !self.dark;
                    ui.ctx().set_theme(if self.dark {
                        egui::Theme::Dark
                    } else {
                        egui::Theme::Light
                    });
                }
            });
            egui::ScrollArea::both().show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for h in &hosts {
                        ui.vertical(|ui| {
                            ui.set_width(560.0);
                            host_column(ui, h);
                        });
                    }
                });
            });
        });
    }
}

fn host_column(ui: &mut egui::Ui, h: &HostView) {
    ui.label(RichText::new(&h.name).heading());
    let Some(s) = &h.snap else {
        ui.label("waiting for the first sample");
        return;
    };
    let Some(gpus) = &s.gpus else {
        ui.colored_label(
            Color32::from_rgb(230, 90, 90),
            format!("unreachable: {}", s.errors.join("; ")),
        );
        return;
    };
    ui.label(format!(
        "driver {}  CUDA {}",
        s.driver.as_deref().unwrap_or("n/a"),
        s.cuda.as_deref().unwrap_or("n/a")
    ));
    for e in &s.errors {
        ui.colored_label(Color32::from_rgb(230, 160, 60), e);
    }
    for g in gpus {
        gpu_card(ui, g);
    }
}

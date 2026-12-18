//! The pieces a host page is drawn from: cards, bars, charts, the table rows and the detail.

use super::*;

pub(super) fn rate(p: &Process) -> Option<f64> {
    p.llm
        .as_ref()
        .and_then(|l| l.server.as_ref())
        .and_then(|s| s.gen_tokens_per_s)
}

fn opt<T: std::fmt::Display>(v: Option<T>, unit: &str) -> String {
    v.map_or_else(|| "n/a".into(), |x| format!("{x}{unit}"))
}

fn opt_size(v: Option<u64>) -> String {
    v.map_or_else(|| "n/a".into(), size)
}

pub(super) fn caption(ui: &mut egui::Ui, p: Pal, text: &str) {
    ui.label(
        RichText::new(text.to_uppercase())
            .small()
            .strong()
            .color(p.faint)
            .extra_letter_spacing(1.5),
    );
}

pub(super) fn card(ui: &mut egui::Ui, p: Pal, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
    ui.add_space(10.0);
}

pub(super) fn card_title(ui: &mut egui::Ui, p: Pal, title: &str, right: &str) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
        ui.painter().circle_filled(r.center(), 3.0, p.cyan);
        ui.label(
            RichText::new(title.to_uppercase())
                .strong()
                .color(p.dim)
                .extra_letter_spacing(1.5),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(right).small().color(p.faint));
        });
    });
    ui.add_space(6.0);
}

pub(super) fn pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    Frame::new()
        .fill(color.gamma_multiply(0.14))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.7)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text.to_uppercase())
                    .small()
                    .strong()
                    .color(color),
            );
        });
}

fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    Frame::new()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 0))
        .show(ui, |ui| {
            ui.label(RichText::new(text).small().color(color));
        });
}

pub(super) fn banner(ui: &mut egui::Ui, p: Pal, color: Color32, text: &str) {
    Frame::new()
        .fill(color.gamma_multiply(0.1))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).color(p.text));
        });
    ui.add_space(8.0);
}

/// A verdict's state word and its colour.
pub(super) fn state(p: Pal, verdict: &str) -> (&'static str, Color32) {
    match verdict.split(':').next().unwrap_or("") {
        "free" => ("free", p.green),
        "idle" => ("idle", p.violet),
        "busy" => ("busy", p.amber),
        _ => ("unknown", p.dim),
    }
}

/// The busiest state across a host's GPUs, as the page's header pill says it.
pub(super) fn summary(p: Pal, snap: Option<&Snapshot>) -> (String, Color32) {
    let Some(gpus) = snap.and_then(|s| s.gpus.as_ref()) else {
        return (
            if snap.is_some() {
                "unreachable"
            } else {
                "waiting"
            }
            .into(),
            if snap.is_some() { p.red } else { p.dim },
        );
    };
    if gpus.is_empty() {
        return ("no GPUs".into(), p.dim);
    }
    let states: Vec<_> = gpus.iter().map(|g| state(p, &g.verdict)).collect();
    for word in ["busy", "idle", "free"] {
        let hits: Vec<_> = states.iter().filter(|s| s.0 == word).collect();
        if let Some(first) = hits.first() {
            return (
                format!("{} of {} {word}", hits.len(), states.len()),
                first.1,
            );
        }
    }
    ("unknown".into(), p.dim)
}

pub(super) fn host_tile(
    ui: &mut egui::Ui,
    p: Pal,
    h: &Host,
    f: &Feed,
    selected: bool,
) -> egui::Response {
    let resp = Frame::new()
        .fill(if selected {
            p.cyan.gamma_multiply(0.08)
        } else {
            p.panel
        })
        .stroke(Stroke::new(
            1.0,
            if selected {
                p.cyan.gamma_multiply(0.7)
            } else {
                p.line
            },
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(&h.name).strong());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (word, color) = summary(p, f.snap.as_ref());
                    ui.label(RichText::new(word).small().color(color));
                });
            });
            if f.failure.is_some() && f.snap.as_ref().is_some_and(|s| s.gpus.is_some()) {
                ui.label(RichText::new("stale").small().color(p.amber));
            }
            for g in f.snap.iter().flat_map(|s| s.gpus.iter().flatten()) {
                ui.label(
                    RichText::new(format!(
                        "GPU {}  {}",
                        g.index,
                        g.name
                            .as_deref()
                            .unwrap_or("?")
                            .trim_start_matches("NVIDIA ")
                    ))
                    .small()
                    .color(p.dim),
                );
                let util = g.util_gpu.map(|u| f64::from(u) / 100.0);
                meter(ui, p, "util", util, p.cyan, &opt(g.util_gpu, " %"));
                let mem = match (g.mem_used, g.mem_total) {
                    (Some(u), Some(t)) if t > 0 => Some(u as f64 / t as f64),
                    _ => None,
                };
                let mem_text = match (g.mem_used, g.mem_total) {
                    (Some(u), Some(t)) => format!(
                        "{:.1} / {:.1} GiB",
                        u as f64 / GIB as f64,
                        t as f64 / GIB as f64
                    ),
                    _ => "n/a".into(),
                };
                meter(ui, p, "mem", mem, p.pink, &mem_text);
            }
        })
        .response;
    ui.interact(
        resp.rect,
        ui.scope_id().with(("host", &h.name)),
        Sense::click(),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A small labelled bar for the host list.
fn meter(ui: &mut egui::Ui, p: Pal, label: &str, frac: Option<f64>, color: Color32, text: &str) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [28.0, 12.0],
            egui::Label::new(RichText::new(label).small().color(p.faint)),
        );
        // The figure keeps about 100 points; the bar takes what is left.
        let width = (ui.available_width() - 100.0).max(30.0);
        let (rect, _) = ui.allocate_exact_size(vec2(width, 6.0), Sense::hover());
        ui.painter().rect_filled(rect, 3.0, p.track);
        if let Some(f) = frac {
            let mut r = rect;
            r.set_width(rect.width() * f.clamp(0.0, 1.0) as f32);
            ui.painter().rect_filled(r, 3.0, color);
        }
        ui.label(RichText::new(text).size(11.0).color(p.dim));
    });
}

/// A proportional bar of (bytes, colour, label) parts against `total`; hover names the part.
fn stack(ui: &mut egui::Ui, p: Pal, parts: &[(u64, Color32, String)], total: u64) {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 14.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, p.track);
    if total == 0 {
        return;
    }
    let scale = rect.width() / total as f32;
    let mut x = rect.left();
    let mut hovered = None;
    for (bytes, color, label) in parts.iter().filter(|x| x.0 > 0) {
        let r = egui::Rect::from_min_size(
            pos2(x, rect.top()),
            vec2(*bytes as f32 * scale, rect.height()),
        );
        painter.rect_filled(r, 0.0, *color);
        if resp.hover_pos().is_some_and(|at| r.contains(at)) {
            hovered = Some(label.clone());
        }
        x += r.width();
    }
    if let Some(l) = hovered {
        resp.on_hover_text(l);
    }
}

fn legend(ui: &mut egui::Ui, p: Pal, items: &[(Color32, String, String, String)]) {
    ui.horizontal_wrapped(|ui| {
        for (color, label, value, note) in items {
            let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
            ui.painter().circle_filled(r.center(), 4.0, *color);
            ui.label(RichText::new(label).small().color(p.dim));
            ui.label(RichText::new(value).small().strong());
            if !note.is_empty() {
                ui.label(RichText::new(note).small().color(p.faint));
            }
            ui.add_space(10.0);
        }
    });
}

/// The device panel: identity, verdict, VRAM by process kind and the live counters.
pub(super) fn device(ui: &mut egui::Ui, p: Pal, g: &Gpu, snap: &Snapshot) {
    let ids: Vec<String> = [
        snap.driver.as_ref().map(|d| format!("driver {d}")),
        snap.cuda.as_ref().map(|c| format!("CUDA {c}")),
        g.driver_model.clone(),
        g.pci_bus.clone(),
        g.compute_cap.as_ref().map(|c| format!("compute {c}")),
    ]
    .into_iter()
    .flatten()
    .collect();
    card_title(
        ui,
        p,
        &format!("GPU {} {}", g.index, g.name.as_deref().unwrap_or("unknown")),
        &ids.join(", "),
    );
    ui.horizontal(|ui| {
        let (word, color) = state(p, &g.verdict);
        pill(ui, word, color);
        ui.label(RichText::new(&g.verdict).monospace().color(p.dim));
    });
    ui.add_space(6.0);

    let mut by_kind: Vec<(String, u64)> = Vec::new();
    for x in &g.processes {
        if let Some(v) = x.vram_bytes.filter(|&v| v > 0) {
            match by_kind.iter_mut().find(|(k, _)| *k == x.kind) {
                Some(e) => e.1 += v,
                None => by_kind.push((x.kind.clone(), v)),
            }
        }
    }
    by_kind.sort_by_key(|k| std::cmp::Reverse(k.1));
    let accounted: u64 = by_kind.iter().map(|k| k.1).sum();
    let other = g.mem_used.unwrap_or(0).saturating_sub(accounted);
    let mut parts: Vec<(u64, Color32, String)> = by_kind
        .iter()
        .map(|(k, b)| (*b, p.kind(k), format!("{k} {}", size(*b))))
        .collect();
    let mut items: Vec<(Color32, String, String, String)> = by_kind
        .iter()
        .map(|(k, b)| (p.kind(k), k.clone(), size(*b), String::new()))
        .collect();
    if other > 0 {
        parts.push((other, p.unk, format!("not attributed {}", size(other))));
        items.push((p.unk, "not attributed".into(), size(other), String::new()));
    }
    if let Some(t) = g.mem_total {
        let free = t.saturating_sub(g.mem_used.unwrap_or(0));
        items.push((p.track, "free".into(), size(free), String::new()));
    }
    ui.horizontal(|ui| {
        ui.label(RichText::new("VRAM").color(p.dim));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!(
                    "{} of {}",
                    opt_size(g.mem_used),
                    opt_size(g.mem_total)
                ))
                .strong(),
            );
        });
    });
    stack(ui, p, &parts, g.mem_total.or(g.mem_used).unwrap_or(0));
    legend(ui, p, &items);
    ui.add_space(6.0);

    let c = &g.clocks;
    let mut tiles: Vec<(&str, String)> = vec![
        ("GPU", opt(g.util_gpu, " %")),
        ("Memory controller", opt(g.util_mem, " %")),
        ("Temperature", opt(g.temp, " C")),
        (
            "Power",
            format!(
                "{} of {} W",
                opt(g.power_w.map(|w| format!("{w:.0}")), ""),
                opt(g.power_limit_w.map(|w| format!("{w:.0}")), "")
            ),
        ),
        (
            "SM clock",
            format!("{} / {} MHz", opt(c.sm_mhz, ""), opt(c.sm_max_mhz, "")),
        ),
        ("Memory clock", opt(c.mem_mhz, " MHz")),
        (
            "PCIe",
            match (g.pcie.link_gen, g.pcie.width) {
                (Some(gen_), Some(w)) => format!("gen {gen_} x{w}"),
                _ => "n/a".into(),
            },
        ),
        ("Fan", opt(g.fan_pct, " %")),
    ];
    if g.util_enc.is_some() || g.util_dec.is_some() {
        tiles.push((
            "Encoder / decoder",
            format!("{} / {}", opt(g.util_enc, " %"), opt(g.util_dec, " %")),
        ));
    }
    if let Some(ps) = g.pstate {
        tiles.push(("Performance state", format!("P{ps}")));
    }
    if let Some(s) = g.shared_used {
        tiles.push(("Shared memory", size(s)));
    }
    // Rows of equal columns rather than a wrapped row: a frame cannot say its width before it is
    // laid out, so a wrapped row of frames runs past the edge.
    let per_row = ((ui.available_width() / 150.0) as usize).clamp(2, tiles.len().max(2));
    for row in tiles.chunks(per_row) {
        ui.columns(per_row, |cols| {
            for (col, (label, value)) in cols.iter_mut().zip(row) {
                Frame::new()
                    .fill(p.sunken)
                    .stroke(Stroke::new(1.0, p.line))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(9, 6))
                    .show(col, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(label.to_uppercase()).small().color(p.faint));
                        ui.label(RichText::new(value).size(15.0).strong());
                    });
            }
        });
        ui.add_space(4.0);
    }
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Throttle").color(p.dim));
        match &g.throttle {
            None => badge(ui, "not read", p.dim),
            Some(list) if list.is_empty() => badge(ui, "none", p.green),
            Some(list) => {
                for r in list {
                    badge(ui, r, p.amber);
                }
            }
        }
    });
}

type Field = fn(&Bucket) -> Option<f64>;

struct Chart<'a> {
    title: &'a str,
    field: Field,
    max: f64,
    show: fn(f64) -> String,
    color: Color32,
    tall: bool,
}

/// Utilization, memory, temperature and power over the last hour, and the busy strip.
pub(super) fn graphs(ui: &mut egui::Ui, p: Pal, g: &Gpu, hist: Option<&HistoryView>) {
    let gh = hist
        .and_then(|h| h.gpus.as_ref())
        .and_then(|gs| gs.iter().find(|x| x.index == g.index));
    let (Some(h), Some(gh)) = (hist, gh) else {
        let why = hist.filter(|h| h.gpus.is_none()).map_or(
            "The hour of history loads with the next refresh.".to_string(),
            |h| format!("No history: {}", h.errors.join("; ")),
        );
        ui.label(RichText::new(why).color(p.dim));
        return;
    };
    let span = f64::from(h.minutes) * 60.0;
    let from = h.taken - span;
    let mem_max = gh.mem_total.or(g.mem_total).unwrap_or(1) as f64;
    let pow_max = g
        .power_limit_w
        .or(gh.summary.peak_power_w)
        .unwrap_or(1.0)
        .max(1.0);
    let charts = [
        Chart {
            title: "GPU utilization",
            field: |b| b.util_max.map(f64::from),
            max: 100.0,
            show: |v| format!("{v:.0} %"),
            color: p.cyan,
            tall: true,
        },
        Chart {
            title: "Dedicated memory",
            field: |b| b.mem_used_max.map(|m| m as f64),
            max: mem_max,
            show: |v| size(v as u64),
            color: p.pink,
            tall: true,
        },
        Chart {
            title: "Temperature",
            field: |b| b.temp_max.map(f64::from),
            max: 100.0,
            show: |v| format!("{v:.0} C"),
            color: p.amber,
            tall: false,
        },
        Chart {
            title: "Power",
            field: |b| b.power_max_w,
            max: pow_max,
            show: |v| format!("{v:.0} W"),
            color: p.teal,
            tall: false,
        },
    ];
    for pair in charts.chunks(2) {
        ui.columns(2, |cols| {
            for (col, c) in cols.iter_mut().zip(pair) {
                chart(col, p, c, &gh.buckets, from, span);
            }
        });
        ui.add_space(4.0);
    }
    busy_strip(ui, p, &gh.buckets, from, span);
    if !gh.summary.throttle.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Throttled in the hour").color(p.dim));
            for t in &gh.summary.throttle {
                badge(
                    ui,
                    &format!("{}, last {} UTC", t.reason, clock_utc(t.last_at)),
                    p.amber,
                );
            }
        });
    }
}

/// x of a time in a window, 0 to 1.
pub(super) fn frac(t: f64, from: f64, span: f64) -> f32 {
    (((t - from) / span).clamp(0.0, 1.0)) as f32
}

/// Runs of consecutive known values, as (time, value), split where a value is missing.
pub(super) fn runs(buckets: &[Bucket], field: Field) -> Vec<Vec<(f64, f64)>> {
    let mut out: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut open = false;
    for b in buckets {
        match field(b) {
            Some(v) => {
                if !open {
                    out.push(Vec::new());
                    open = true;
                }
                if let Some(run) = out.last_mut() {
                    run.push((b.t, v));
                }
            }
            None => open = false,
        }
    }
    out
}

fn chart(ui: &mut egui::Ui, p: Pal, c: &Chart, buckets: &[Bucket], from: f64, span: f64) {
    let values: Vec<f64> = buckets.iter().filter_map(c.field).collect();
    let last = buckets.iter().rev().find_map(c.field);
    let peak = values.iter().copied().reduce(f64::max);
    ui.horizontal(|ui| {
        ui.label(RichText::new(c.title).small().color(p.dim));
        ui.label(
            RichText::new(last.map_or("no data".into(), c.show))
                .small()
                .strong()
                .color(c.color),
        );
        if let Some(pk) = peak {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("peak {}", (c.show)(pk)))
                        .small()
                        .color(p.faint),
                );
            });
        }
    });
    let h = if c.tall { 110.0 } else { 56.0 };
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, p.sunken);
    for f in [0.25, 0.5, 0.75] {
        painter.hline(rect.x_range(), rect.top() + h * f, Stroke::new(1.0, p.grid));
    }
    let at = |t: f64, v: f64| {
        pos2(
            rect.left() + frac(t, from, span) * rect.width(),
            rect.bottom() - ((v / c.max).clamp(0.0, 1.0) as f32) * (h - 2.0),
        )
    };
    let area = c.color.gamma_multiply(0.16);
    for run in runs(buckets, c.field) {
        let pts: Vec<_> = run.iter().map(|&(t, v)| at(t, v)).collect();
        for w in pts.windows(2) {
            painter.add(Shape::convex_polygon(
                vec![
                    w[0],
                    w[1],
                    pos2(w[1].x, rect.bottom()),
                    pos2(w[0].x, rect.bottom()),
                ],
                area,
                Stroke::NONE,
            ));
        }
        if pts.len() == 1 {
            painter.circle_filled(pts[0], 1.5, c.color);
        } else {
            painter.line(pts, Stroke::new(1.5, c.color));
        }
    }
    let hover = resp.hover_pos().and_then(|at_| {
        let t = from + f64::from((at_.x - rect.left()) / rect.width()) * span;
        buckets
            .iter()
            .filter_map(|b| (c.field)(b).map(|v| (b.t, v)))
            .min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))
    });
    if let Some((t, v)) = hover {
        let x = at(t, v).x;
        painter.vline(x, rect.y_range(), Stroke::new(1.0, p.dim));
        resp.on_hover_text(format!("{} UTC: {}", clock_utc(t), (c.show)(v)));
    }
    ui.horizontal(|ui| {
        ui.label(RichText::new("60 min ago").small().color(p.faint));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new("now").small().color(p.faint));
        });
    });
}

fn busy_strip(ui: &mut egui::Ui, p: Pal, buckets: &[Bucket], from: f64, span: f64) {
    let busy: Vec<&Bucket> = buckets.iter().filter(|b| b.busy).collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Busy").small().color(p.dim));
        let note = if busy.is_empty() {
            "not busy in the hour".to_string()
        } else {
            format!("{} s busy in the hour", busy.len() as f64 * BUCKET_S)
        };
        let note_w = 170.0;
        let (rect, _) = ui.allocate_exact_size(
            vec2((ui.available_width() - note_w).max(60.0), 6.0),
            Sense::hover(),
        );
        ui.painter().rect_filled(rect, 2.0, p.track);
        let w = (BUCKET_S / span) as f32 * rect.width();
        for b in busy {
            let x = rect.left() + frac(b.t, from, span) * rect.width();
            ui.painter().rect_filled(
                egui::Rect::from_min_size(pos2(x, rect.top()), vec2(w.max(1.0), rect.height())),
                0.0,
                p.amber,
            );
        }
        ui.label(RichText::new(note).small().strong().color(p.dim));
    });
}

fn activity_badge(ui: &mut egui::Ui, p: Pal, a: crate::model::Activity) {
    let color = match a.as_str() {
        "active" => p.amber,
        "idle" => p.violet,
        _ => p.dim,
    };
    badge(ui, a.as_str(), color);
}

/// One table row; true when it was clicked.
pub(super) fn process_row(
    ui: &mut egui::Ui,
    p: Pal,
    x: &Process,
    sel: bool,
    spill: bool,
    paged: bool,
) -> bool {
    let mut clicked = ui
        .selectable_label(sel, RichText::new(x.pid.to_string()).monospace())
        .clicked();
    let name = ui.selectable_label(sel, RichText::new(&x.name).monospace().strong());
    clicked |= name.clicked();
    name.on_hover_ui(|ui| {
        ui.label(format!("command line: {}", x.cmdline_redacted.join(" ")));
        if x.access_denied {
            ui.label("access denied: mapped files not read");
        }
        if !x.ports.is_empty() {
            let ports: Vec<String> = x.ports.iter().map(u16::to_string).collect();
            ui.label(format!("listening on {}", ports.join(", ")));
        }
        if let Some(t) = x.started_at {
            ui.label(format!("started {} UTC", datetime_utc(t)));
        }
    });
    ui.label(x.user.as_deref().unwrap_or("n/a"));
    ui.label(RichText::new(&x.kind).color(p.kind(&x.kind)));
    ui.label(RichText::new(x.runtimes.join(" ")).color(p.dim));
    ui.label(RichText::new(opt_size(x.vram_bytes)).strong());
    if spill {
        ui.label(opt_size(x.shared_bytes));
    }
    if paged {
        ui.label(RichText::new(opt_size(x.paged_bytes)).color(p.dim));
    }
    ui.label(opt(x.gpu_pct.map(|g| format!("{g:.0}")), " %"));
    activity_badge(ui, p, x.activity);
    ui.label(RichText::new(x.model_name().unwrap_or("")).monospace());
    ui.label(
        x.llm
            .as_ref()
            .and_then(|l| l.n_ctx)
            .map_or_else(String::new, |c| c.to_string()),
    );
    ui.label(rate(x).map_or_else(String::new, |r| format!("{r:.1}")));
    clicked
}

fn server_line(s: &crate::model::Server) -> String {
    let mut bits = vec![format!("{} on port {}", s.kind, s.port)];
    if let Some(c) = s.n_ctx {
        bits.push(format!("ctx {c}"));
    }
    if let Some(t) = s.slots_total.filter(|&t| t > 0) {
        bits.push(format!("{} of {t} slots busy", s.slots_busy.unwrap_or(0)));
    }
    if let Some(r) = s.requests_running {
        bits.push(format!("{r:.0} running"));
    }
    if let Some(w) = s.requests_waiting {
        bits.push(format!("{w:.0} queued"));
    }
    if let Some(g) = s.gen_tokens_per_s {
        bits.push(format!("{g:.1} tok/s out"));
    }
    if let Some(pr) = s.prompt_tokens_per_s {
        bits.push(format!("{pr:.1} tok/s in"));
    }
    if let Some(k) = s.kv_cache_usage {
        bits.push(format!("KV cache {:.0} % used", k * 100.0));
    }
    bits.join(", ")
}

/// The selected process: its memory, the LLM split as a stacked bar, its models and server.
pub(super) fn inspector(ui: &mut egui::Ui, p: Pal, x: &Process) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(&x.name).size(16.0).strong().monospace());
        ui.label(RichText::new(format!("pid {}", x.pid)).color(p.faint));
        ui.label(RichText::new(&x.kind).color(p.kind(&x.kind)));
        activity_badge(ui, p, x.activity);
    });
    ui.add_space(4.0);
    egui::Grid::new(("figs", x.pid))
        .num_columns(6)
        .spacing([28.0, 2.0])
        .show(ui, |ui| {
            for l in [
                "GPU memory",
                "Spill (RAM)",
                "Paged (RAM)",
                "GPU",
                "Owner",
                "Runtime",
            ] {
                ui.label(RichText::new(l.to_uppercase()).small().color(p.faint));
            }
            ui.end_row();
            ui.label(RichText::new(opt_size(x.vram_bytes)).strong());
            ui.label(opt_size(x.shared_bytes));
            ui.label(opt_size(x.paged_bytes));
            ui.label(opt(x.gpu_pct.map(|g| format!("{g:.0}")), " %"));
            ui.label(x.user.as_deref().unwrap_or("n/a"));
            ui.label(if x.runtimes.is_empty() {
                "n/a".into()
            } else {
                x.runtimes.join(" ")
            });
            ui.end_row();
        });
    ui.add_space(8.0);
    let segs = x.llm.as_ref().map_or(&[][..], |l| &l.segments[..]);
    if segs.is_empty() {
        ui.label(
            RichText::new(if x.models.is_empty() {
                "No LLM memory breakdown: no model file is loaded."
            } else {
                "No LLM memory breakdown: this model kind is not split."
            })
            .color(p.dim),
        );
    } else {
        let seg_total: u64 = segs.iter().map(|s| s.bytes).sum();
        let rest = x
            .vram_bytes
            .filter(|&v| v > seg_total)
            .map_or(0, |v| v - seg_total);
        let mut parts: Vec<(u64, Color32, String)> = segs
            .iter()
            .map(|s| {
                (
                    s.bytes,
                    p.fill(segment_fill(&s.kind)),
                    format!("{} {}", s.label, size(s.bytes)),
                )
            })
            .collect();
        let mut items: Vec<(Color32, String, String, String)> = segs
            .iter()
            .map(|s| {
                (
                    p.fill(segment_fill(&s.kind)),
                    s.label.clone(),
                    size(s.bytes),
                    if s.exact { "exact" } else { "estimate" }.into(),
                )
            })
            .collect();
        if rest > 0 {
            parts.push((rest, p.unk, format!("outside the estimate {}", size(rest))));
            items.push((
                p.unk,
                "outside the estimate".into(),
                size(rest),
                String::new(),
            ));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("LLM memory").color(p.dim));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(size(seg_total + rest)).strong());
            });
        });
        stack(ui, p, &parts, seg_total + rest);
        legend(ui, p, &items);
    }
    if let Some(l) = &x.llm {
        if let Some(c) = l.n_ctx {
            let per = l.kv_bytes_per_token.map_or_else(String::new, |b| {
                format!(", KV {} per 1k tokens", size(b * 1024))
            });
            fact(ui, p, "Context", &format!("{c} tokens{per}"));
        }
        if let Some(s) = &l.server {
            fact(ui, p, "Server", &server_line(s));
            if let Some(e) = &s.error {
                ui.label(RichText::new(e).color(p.red));
            }
            if let Some(n) = &s.note {
                ui.label(RichText::new(n).color(p.dim));
            }
        }
    }
    if !x.models.is_empty() {
        ui.add_space(6.0);
        egui::Grid::new(("models", x.pid))
            .striped(true)
            .num_columns(9)
            .spacing([16.0, 4.0])
            .show(ui, |ui| {
                for h in [
                    "Model",
                    "Kind",
                    "Arch",
                    "Quant",
                    "Params",
                    "Layers",
                    "Train ctx",
                    "Size",
                    "Evidence",
                ] {
                    ui.label(RichText::new(h.to_uppercase()).small().color(p.faint));
                }
                ui.end_row();
                for m in &x.models {
                    ui.label(RichText::new(&m.name).monospace())
                        .on_hover_text(m.path.as_deref().unwrap_or("path not read"));
                    ui.label(m.kind.as_deref().unwrap_or(""));
                    ui.label(m.arch.as_deref().unwrap_or(""));
                    ui.label(m.quant.as_deref().unwrap_or(""));
                    ui.label(
                        m.params
                            .map_or_else(String::new, |n| format!("{:.2} B", n as f64 / 1e9)),
                    );
                    ui.label(m.layers.map_or_else(String::new, |n| n.to_string()));
                    ui.label(m.ctx_train.map_or_else(String::new, |n| n.to_string()));
                    ui.label(opt_size(m.size_bytes));
                    ui.label(RichText::new(m.sources.join(", ")).color(p.dim));
                    ui.end_row();
                }
            });
    }
    if let Some(l) = &x.llm {
        for n in &l.notes {
            ui.label(RichText::new(format!("- {n}")).small().color(p.dim));
        }
    }
    if x.access_denied {
        ui.label(
            RichText::new(
                "The process or its mapped files could not be read; nothing was guessed.",
            )
            .color(p.amber),
        );
    }
}

fn fact(ui: &mut egui::Ui, p: Pal, label: &str, value: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.add_sized(
            [70.0, 14.0],
            egui::Label::new(RichText::new(label).color(p.dim)),
        );
        ui.label(RichText::new(value).strong());
    });
}

/// Model starts, stops and changes of the last 24 hours, newest first.
pub(super) fn events(ui: &mut egui::Ui, p: Pal, view: Option<&EventsView>) {
    let Some(view) = view else {
        card_title(ui, p, "Model events", "");
        ui.label(RichText::new("The events load with the next refresh.").color(p.dim));
        return;
    };
    let list: Vec<_> = view.events.iter().flatten().rev().collect();
    let note = if list.len() > EVENTS_SHOWN {
        format!("{EVENTS_SHOWN} of {} shown", list.len())
    } else {
        format!("recorded since {} UTC", datetime_utc(view.since))
    };
    card_title(
        ui,
        p,
        &format!("Model events, last {} h", view.hours),
        &note,
    );
    if view.events.is_none() {
        ui.label(RichText::new(format!("No events: {}", view.errors.join("; "))).color(p.dim));
        return;
    }
    if list.is_empty() {
        ui.label(RichText::new("No model started, stopped or changed in the window.").color(p.dim));
        return;
    }
    egui::Grid::new("events")
        .striped(true)
        .num_columns(7)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            for h in [
                "When (UTC)",
                "GPU",
                "Event",
                "Process",
                "Owner",
                "Model",
                "GPU memory",
            ] {
                ui.label(RichText::new(h.to_uppercase()).small().color(p.faint));
            }
            ui.end_row();
            for e in list.into_iter().take(EVENTS_SHOWN) {
                ui.label(RichText::new(datetime_utc(e.t)).monospace());
                ui.label(e.gpu.to_string());
                let (word, color) = match e.kind {
                    EventKind::Start => ("start", p.green),
                    EventKind::Stop => ("stop", p.dim),
                    EventKind::ModelChange => ("model-change", p.violet),
                };
                badge(ui, word, color);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&e.name).monospace());
                    ui.label(RichText::new(e.pid.to_string()).small().color(p.faint));
                });
                ui.label(e.user.as_deref().unwrap_or("n/a"));
                let model = match e.kind {
                    EventKind::ModelChange => format!(
                        "{} to {}",
                        e.previous_model.as_deref().unwrap_or("n/a"),
                        e.model.as_deref().unwrap_or("n/a")
                    ),
                    _ => e.model.clone().unwrap_or_default(),
                };
                ui.label(RichText::new(model).monospace());
                ui.label(opt_size(e.vram_bytes));
                ui.end_row();
            }
        });
}

/// The loaded NVIDIA module and the held driver packages, from the service's `/v1/driver`.
pub(super) fn driver(ui: &mut egui::Ui, p: Pal, report: Option<&Result<DriverReport, String>>) {
    let right = match report {
        Some(Ok(d)) => format!("read {}", d.read_at),
        _ => String::new(),
    };
    card_title(ui, p, "Driver packages", &right);
    match report {
        None => {
            ui.label(RichText::new("Loads with the next refresh.").color(p.dim));
        }
        Some(Err(e)) => {
            ui.label(RichText::new(format!("Not available: {e}")).color(p.dim));
        }
        Some(Ok(d)) => {
            fact(ui, p, "Loaded", d.loaded.as_deref().unwrap_or("n/a"));
            let newer = d.held.iter().filter(|h| h.candidate != h.installed).count();
            fact(
                ui,
                p,
                "Held",
                &match (d.held.len(), newer) {
                    (0, _) => "no NVIDIA package is held".to_string(),
                    (n, 0) => format!("{n} NVIDIA packages, none with a newer candidate"),
                    (n, k) => format!("{n} NVIDIA packages, {k} with another candidate"),
                },
            );
            if d.held.is_empty() {
                return;
            }
            egui::CollapsingHeader::new("Packages")
                .id_salt("driver-packages")
                .default_open(newer > 0)
                .show(ui, |ui| {
                    egui::Grid::new("held")
                        .striped(true)
                        .num_columns(3)
                        .spacing([18.0, 4.0])
                        .show(ui, |ui| {
                            for h in ["Package", "Installed", "Candidate"] {
                                ui.label(RichText::new(h.to_uppercase()).small().color(p.faint));
                            }
                            ui.end_row();
                            for h in &d.held {
                                ui.label(RichText::new(&h.package).monospace());
                                ui.label(RichText::new(&h.installed).monospace());
                                let c = if h.candidate == h.installed {
                                    p.dim
                                } else {
                                    p.amber
                                };
                                ui.label(RichText::new(&h.candidate).monospace().color(c));
                                ui.end_row();
                            }
                        });
                });
        }
    }
}

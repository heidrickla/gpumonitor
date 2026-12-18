//! `gpumonitor setup` on Linux: the first-run wizard. It confirms the package and its menu entry
//! are in place, asks what to watch (this machine, machines running `gpumonitor serve`, or both),
//! tests every endpoint before anything is saved, offers to open the window at login, and ends
//! by opening the window. Cancel writes nothing. `--yes` does the same from the command line.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Frame, Layout, Margin, RichText};

use super::feed::new_remote;
use super::theme::Pal;
use super::view::{card, card_title};
use super::{SCREENSHOT_ENV, SCREENSHOT_SIZE_ENV, parse_size, style, write_ppm};
use crate::collector::{Collector, Options};
use crate::model::Snapshot;
use crate::remote::{self, Config, Remote};
use crate::{SetupArgs, Watch};

const MENU_ENTRY: &str = "/usr/share/applications/gpumonitor.desktop";
/// With the screenshot variable set, the page the wizard shows for it: install, watch, remotes,
/// login or review.
const SCREENSHOT_PAGE_ENV: &str = "GPUMONITOR_SETUP_PAGE";

/// What setup writes: the config's remotes and `[gui] local`, and the login entry when chosen.
#[derive(Debug, Clone, PartialEq)]
struct Plan {
    local: bool,
    remotes: Vec<Remote>,
    /// `Some(true)` writes the login entry, `Some(false)` removes it, `None` leaves it.
    autostart: Option<bool>,
}

/// `$XDG_CONFIG_HOME/autostart/gpumonitor.desktop`, as desktops read it at login.
fn autostart_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("autostart").join("gpumonitor.desktop"))
}

/// The login entry. `TryExec` makes desktops skip it once the program is removed.
fn autostart_entry(exe: &Path) -> String {
    format!(
        "[Desktop Entry]\nType=Application\nName=gpumonitor\nComment=Open the GPU monitor at login (gpumonitor setup)\nExec={0} gui\nTryExec={0}\nIcon=gpumonitor\nTerminal=false\nX-GNOME-Autostart-enabled=true\n",
        exe.display()
    )
}

fn apply(plan: &Plan) -> Result<Vec<String>, String> {
    let mut cfg = remote::load_config()?;
    cfg.remote = plan.remotes.clone();
    cfg.gui.local = plan.local;
    remote::save_config(&cfg)?;
    let path = remote::config_path().map_or_else(String::new, |p| p.display().to_string());
    let mut watched: Vec<&str> = plan.remotes.iter().map(|r| r.name.as_str()).collect();
    if plan.local {
        watched.insert(0, "this machine");
    }
    let mut done = vec![format!("Saved {path}: watching {}.", watched.join(", "))];
    let entry = autostart_path().ok_or("no config directory (HOME is unset)")?;
    let at = |e: std::io::Error| format!("{}: {e}", entry.display());
    match plan.autostart {
        Some(true) => {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            if let Some(dir) = entry.parent() {
                std::fs::create_dir_all(dir).map_err(at)?;
            }
            std::fs::write(&entry, autostart_entry(&exe)).map_err(at)?;
            done.push(format!("Opens at login: {}.", entry.display()));
        }
        Some(false) if entry.exists() => {
            std::fs::remove_file(&entry).map_err(at)?;
            done.push(format!(
                "No longer opens at login: removed {}.",
                entry.display()
            ));
        }
        _ => {}
    }
    Ok(done)
}

/// One line about a reachable host's GPUs, or why it cannot be read.
fn describe(s: &Snapshot) -> Result<String, String> {
    match &s.gpus {
        Some(g) if !g.is_empty() => {
            let names: Vec<&str> = g
                .iter()
                .map(|x| x.name.as_deref().unwrap_or("unknown GPU"))
                .collect();
            let n = g.len();
            Ok(format!(
                "{}: {n} GPU{}, {}",
                s.host,
                if n == 1 { "" } else { "s" },
                names.join(", ")
            ))
        }
        Some(_) => Err(format!(
            "no NVIDIA GPU found{}",
            if s.errors.is_empty() {
                String::new()
            } else {
                format!(": {}", s.errors.join("; "))
            }
        )),
        None => Err(s.errors.join("; ")),
    }
}

fn probe(r: &Remote) -> Result<String, String> {
    describe(&remote::fetch(r))
}

/// This machine through its service when one answers, else one direct reading.
fn probe_local() -> Result<String, String> {
    describe(&remote::fetch_local(&Remote::local(), || {
        Collector::new(Options::one_shot(false)).devices_snapshot()
    }))
}

fn parse_remote_arg(arg: &str) -> Result<Remote, String> {
    let (name, url) = arg
        .split_once('=')
        .ok_or_else(|| format!("--remote {arg:?}: give NAME=URL"))?;
    new_remote(name, url, &Config::default(), &crate::procinfo::hostname())
        .map_err(|e| format!("--remote {arg:?}: {e}"))
}

/// A name may appear once.
fn unique(remotes: &[Remote]) -> Result<(), String> {
    for (i, r) in remotes.iter().enumerate() {
        if remotes[..i].iter().any(|x| x.name == r.name) {
            return Err(format!("{:?} is named twice.", r.name));
        }
    }
    Ok(())
}

/// Opens the window in its own session, so it outlives this process and its terminal.
fn open_window() -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(exe);
    cmd.arg("gui")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: setsid is async-signal-safe and touches no memory of this process.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    cmd.spawn()
        .map(drop)
        .map_err(|e| format!("open the window: {e}"))
}

pub fn run(args: &SetupArgs) -> Result<(), String> {
    if args.yes {
        return scripted(args);
    }
    if args.watch.is_some() || !args.remotes.is_empty() || args.autostart || args.no_autostart {
        return Err("give --yes to apply options without the wizard".into());
    }
    wizard()
}

/// `setup --yes`: the wizard's steps from the command line.
fn scripted(args: &SetupArgs) -> Result<(), String> {
    let cfg = remote::load_config()?;
    let named = args
        .remotes
        .iter()
        .map(|a| parse_remote_arg(a))
        .collect::<Result<Vec<_>, _>>()?;
    unique(&named)?;
    let known = if named.is_empty() { cfg.remote } else { named };
    let watch = args.watch.unwrap_or(if known.is_empty() {
        Watch::Local
    } else {
        Watch::Both
    });
    let (local, remotes) = match watch {
        Watch::Local => (true, Vec::new()),
        Watch::Remote => (false, known),
        Watch::Both => (true, known),
    };
    if !local && remotes.is_empty() {
        return Err("--watch remote needs a --remote NAME=URL or a remote in the config".into());
    }
    if local {
        let line = probe_local().map_err(|e| {
            format!(
                "this machine: {e}. Nothing was saved; use --watch remote to watch others only."
            )
        })?;
        println!("ok  this machine  {line}");
    }
    for r in &remotes {
        let line = probe(r).map_err(|e| {
            format!(
                "{} ({}): {e}. Nothing was saved; is gpumonitor serve running there?",
                r.name, r.url
            )
        })?;
        println!("ok  {}  {line}", r.name);
    }
    let autostart = match (args.autostart, args.no_autostart) {
        (true, _) => Some(true),
        (_, true) => Some(false),
        _ => None,
    };
    for line in apply(&Plan {
        local,
        remotes,
        autostart,
    })? {
        println!("{line}");
    }
    if !args.no_open {
        open_window()?;
        println!("Opened the window.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The wizard.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Page {
    Install,
    Watch,
    Remotes,
    Login,
    Review,
}

impl Page {
    fn parse(v: &str) -> Option<Page> {
        Some(match v {
            "install" => Page::Install,
            "watch" => Page::Watch,
            "remotes" => Page::Remotes,
            "login" => Page::Login,
            "review" => Page::Review,
            _ => return None,
        })
    }

    fn title(self) -> &'static str {
        match self {
            Page::Install => "Installation",
            Page::Watch => "What to watch",
            Page::Remotes => "Other machines",
            Page::Login => "Start at login",
            Page::Review => "Review and finish",
        }
    }
}

/// The pages a choice of what to watch goes through.
fn pages(watch: Watch) -> Vec<Page> {
    let mut out = vec![Page::Install, Page::Watch];
    if watch != Watch::Local {
        out.push(Page::Remotes);
    }
    out.extend([Page::Login, Page::Review]);
    out
}

/// A test running or done in the background; its answer says which values it tested.
type Slot<T> = Arc<Mutex<Option<T>>>;

fn spawn_test<T: Send + 'static>(
    ctx: &egui::Context,
    f: impl FnOnce() -> T + Send + 'static,
) -> Slot<T> {
    let slot: Slot<T> = Arc::new(Mutex::new(None));
    let (out, ctx) = (Arc::clone(&slot), ctx.clone());
    thread::spawn(move || {
        let v = f();
        if let Ok(mut g) = out.lock() {
            *g = Some(v);
        }
        ctx.request_repaint();
    });
    slot
}

fn read<T: Clone>(slot: &Slot<T>) -> Option<T> {
    slot.lock().ok().and_then(|g| g.clone())
}

/// What a remote's test found, and for the name and URL as they were typed.
#[derive(Clone)]
struct Tested {
    name: String,
    url: String,
    outcome: Result<String, String>,
}

struct Row {
    name: String,
    url: String,
    test: Option<Slot<Tested>>,
}

impl Row {
    fn new(name: &str, url: &str) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            test: None,
        }
    }

    /// The remote these fields describe, or why they do not.
    fn remote(&self) -> Result<Remote, String> {
        new_remote(
            &self.name,
            &self.url,
            &Config::default(),
            &crate::procinfo::hostname(),
        )
    }

    /// The result of a test of the values as they stand; `None` while running or not tested.
    fn result(&self) -> Option<Result<String, String>> {
        let t = read(self.test.as_ref()?)?;
        (t.name == self.name && t.url == self.url).then_some(t.outcome)
    }

    fn testing(&self) -> bool {
        self.test.as_ref().is_some_and(|s| read(s).is_none())
    }

    fn start_test(&mut self, ctx: &egui::Context) {
        let (name, url) = (self.name.clone(), self.url.clone());
        self.test = Some(match self.remote() {
            Err(e) => Arc::new(Mutex::new(Some(Tested {
                name,
                url,
                outcome: Err(e),
            }))),
            Ok(r) => spawn_test(ctx, move || Tested {
                name,
                url,
                outcome: probe(&r),
            }),
        });
    }
}

/// What the package step left in place.
struct Installed {
    exe: String,
    package: Option<String>,
    menu: bool,
}

fn installed() -> Installed {
    let package = Command::new("dpkg-query")
        .args(["-W", "-f=${Version}", "gpumonitor"])
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|v| !v.is_empty());
    Installed {
        exe: std::env::current_exe().map_or_else(|_| "unknown".into(), |p| p.display().to_string()),
        package,
        menu: Path::new(MENU_ENTRY).exists(),
    }
}

struct Wizard {
    page: Page,
    installed: Installed,
    watch: Watch,
    local: Slot<Result<String, String>>,
    rows: Vec<Row>,
    tested_on_entry: bool,
    /// Whether the reader picked what to watch; until then a machine without a GPU defaults to others.
    watch_chosen: bool,
    autostart: bool,
    autostart_was: bool,
    error: Option<String>,
    /// For the docs: a screenshot of one page once its tests are done, then close.
    shot: Option<(PathBuf, Instant, Option<Instant>)>,
}

/// The wizard alone in its window; Finish opens the monitor window as a new process.
pub fn wizard() -> Result<(), String> {
    let cfg = remote::load_config()?;
    let autostart_was = autostart_path().is_some_and(|p| p.exists());
    let shot = std::env::var_os(SCREENSHOT_ENV).map(|p| (PathBuf::from(p), Instant::now(), None));
    let first = std::env::var(SCREENSHOT_PAGE_ENV)
        .ok()
        .filter(|_| shot.is_some())
        .and_then(|v| Page::parse(&v))
        .unwrap_or(Page::Install);
    let size = shot
        .as_ref()
        .and_then(|_| std::env::var(SCREENSHOT_SIZE_ENV).ok())
        .and_then(|v| parse_size(&v));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Set up gpumonitor")
            .with_app_id("gpumonitor")
            .with_inner_size(size.unwrap_or([820.0, 600.0]))
            .with_min_inner_size([640.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native(
        "gpumonitor",
        options,
        Box::new(move |cc| {
            style(&cc.egui_ctx);
            let mut rows: Vec<Row> = cfg
                .remote
                .iter()
                .map(|r| Row::new(&r.name, &r.url))
                .collect();
            if rows.is_empty() {
                rows.push(Row::new("", "http://"));
            }
            let watch = match (cfg.gui.local, cfg.remote.is_empty()) {
                (true, true) => Watch::Local,
                (true, false) => Watch::Both,
                (false, _) => Watch::Remote,
            };
            Ok(Box::new(Wizard {
                page: first,
                installed: installed(),
                watch,
                local: spawn_test(&cc.egui_ctx, probe_local),
                rows,
                tested_on_entry: false,
                watch_chosen: false,
                autostart: autostart_was,
                autostart_was,
                error: None,
                shot,
            }))
        }),
    )
    .map_err(|e| e.to_string())
}

impl Wizard {
    fn plan(&self) -> Result<Plan, String> {
        let local = self.watch != Watch::Remote;
        let remotes = if self.watch == Watch::Local {
            Vec::new()
        } else {
            self.rows
                .iter()
                .map(Row::remote)
                .collect::<Result<Vec<_>, _>>()?
        };
        unique(&remotes)?;
        Ok(Plan {
            local,
            remotes,
            autostart: (self.autostart != self.autostart_was).then_some(self.autostart),
        })
    }

    /// Whether the page's answers let the wizard go on, and if not, why.
    fn blocker(&self) -> Option<String> {
        match self.page {
            Page::Watch if self.watch != Watch::Remote => match read(&self.local) {
                None => Some("Checking this machine's GPUs.".into()),
                Some(Err(_)) => Some(
                    "This machine has no NVIDIA GPU that can be read. Choose other computers, or fix the driver and run setup again."
                        .into(),
                ),
                Some(Ok(_)) => None,
            },
            Page::Remotes => {
                if self.rows.is_empty() {
                    return Some("Add a machine to watch.".into());
                }
                if let Err(e) = self.plan() {
                    return Some(e);
                }
                if self
                    .rows
                    .iter()
                    .any(|r| r.result().is_none_or(|x| x.is_err()))
                {
                    return Some(
                        "Test each machine; every one must answer before you go on.".into(),
                    );
                }
                None
            }
            _ => None,
        }
    }

    fn step(&mut self, by: isize) {
        let list = pages(self.watch);
        let at = list.iter().position(|&p| p == self.page).unwrap_or(0) as isize;
        let next = (at + by).clamp(0, list.len() as isize - 1) as usize;
        self.page = list[next];
        self.error = None;
    }

    fn finish(&mut self, ctx: &egui::Context) {
        let result = self
            .plan()
            .and_then(|plan| apply(&plan))
            .and_then(|_| open_window());
        match result {
            Ok(()) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Err(e) => self.error = Some(e),
        }
    }
}

/// One install check: `Some(true)` OK, `Some(false)` the word `bad`, `None` still checking.
fn check_line(ui: &mut egui::Ui, p: Pal, ok: Option<bool>, bad: &str, label: &str, value: &str) {
    ui.horizontal_top(|ui| {
        let (word, color) = match ok {
            Some(true) => ("OK", p.green),
            Some(false) => (bad, p.amber),
            None => ("...", p.dim),
        };
        ui.add_sized(
            [64.0, 18.0],
            egui::Label::new(RichText::new(word).strong().color(color)),
        );
        ui.add_sized(
            [110.0, 18.0],
            egui::Label::new(RichText::new(label).color(p.dim)),
        );
        ui.add(egui::Label::new(RichText::new(value).monospace()).wrap());
    });
}

fn result_line(ui: &mut egui::Ui, p: Pal, r: Option<&Result<String, String>>, running: bool) {
    match (r, running) {
        (_, true) => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("Testing").color(p.dim));
            });
        }
        (Some(Ok(s)), _) => {
            ui.label(RichText::new(format!("Answers: {s}")).color(p.green));
        }
        (Some(Err(e)), _) => {
            ui.label(RichText::new(format!("Failed: {e}")).color(p.red));
        }
        (None, _) => {
            ui.label(RichText::new("Not tested").color(p.faint));
        }
    }
}

impl eframe::App for Wizard {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let p = Pal::of(ui);
        let ctx = ui.ctx().clone();
        if !self.watch_chosen
            && self.watch != Watch::Remote
            && matches!(read(&self.local), Some(Err(_)))
        {
            self.watch = Watch::Remote;
        }
        let list = pages(self.watch);
        let at = list.iter().position(|&x| x == self.page).unwrap_or(0);
        egui::Panel::top("wizard-head")
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(20, 14)),
            )
            .show(ui, |ui| {
                ui.label(
                    RichText::new("SET UP GPUMONITOR")
                        .size(17.0)
                        .strong()
                        .color(p.cyan)
                        .extra_letter_spacing(3.0),
                );
                ui.label(
                    RichText::new(format!(
                        "Step {} of {}: {}",
                        at + 1,
                        list.len(),
                        self.page.title()
                    ))
                    .color(p.dim),
                );
            });
        let blocker = self.blocker();
        egui::Panel::bottom("wizard-buttons")
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(20, 12)),
            )
            .show(ui, |ui| {
                if let Some(e) = &self.error {
                    ui.label(RichText::new(e).color(p.red));
                } else if let Some(b) = &blocker {
                    ui.label(RichText::new(b).color(p.amber));
                }
                ui.horizontal(|ui| {
                    if ui
                        .button("Cancel")
                        .on_hover_text("Close setup without saving anything")
                        .clicked()
                    {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let last = self.page == Page::Review;
                        let label = if last { "Finish and open" } else { "Next" };
                        if ui
                            .add_enabled(blocker.is_none(), egui::Button::new(label))
                            .clicked()
                        {
                            if last {
                                self.finish(&ctx);
                            } else {
                                self.step(1);
                            }
                        }
                        if at > 0 && ui.button("Back").clicked() {
                            self.step(-1);
                        }
                    });
                });
            });
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.page {
                        Page::Install => self.install_page(ui, p),
                        Page::Watch => self.watch_page(ui, p),
                        Page::Remotes => self.remotes_page(ui, p, &ctx),
                        Page::Login => self.login_page(ui, p),
                        Page::Review => self.review_page(ui, p),
                    });
            });
        let busy = read(&self.local).is_none() || self.rows.iter().any(Row::testing);
        if busy {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
        self.maybe_screenshot(&ctx, busy);
    }
}

impl Wizard {
    fn maybe_screenshot(&mut self, ctx: &egui::Context, busy: bool) {
        let Some((path, started, ready)) = &mut self.shot else {
            return;
        };
        if !busy && ready.is_none() {
            *ready = Some(Instant::now());
        }
        let settled = ready.is_some_and(|t| t.elapsed() > Duration::from_secs(1));
        if !settled && started.elapsed() < Duration::from_secs(30) {
            ctx.request_repaint_after(Duration::from_millis(250));
            return;
        }
        let (path, closer) = (path.clone(), ctx.clone());
        self.shot = None;
        ctx.request_screenshot(move |image| {
            if let Err(e) = write_ppm(&path, &image) {
                eprintln!("gpumonitor: screenshot {}: {e}", path.display());
            }
            closer.send_viewport_cmd(egui::ViewportCommand::Close);
        });
        ctx.request_repaint();
    }
}

impl Wizard {
    fn install_page(&mut self, ui: &mut egui::Ui, p: Pal) {
        let i = &self.installed;
        card(ui, p, |ui| {
            card_title(ui, p, "The package", "");
            check_line(
                ui,
                p,
                Some(i.package.is_some()),
                "Missing",
                "Package",
                &i.package
                    .as_ref()
                    .map_or("gpumonitor is not installed from a package".into(), |v| {
                        format!("gpumonitor {v}")
                    }),
            );
            check_line(ui, p, Some(true), "", "Program", &i.exe);
            check_line(
                ui,
                p,
                Some(i.menu),
                "Missing",
                "Menu entry",
                if i.menu {
                    MENU_ENTRY
                } else {
                    "not in the applications menu"
                },
            );
            match read(&self.local) {
                None => check_line(ui, p, None, "", "This machine", "checking"),
                Some(Ok(s)) => check_line(ui, p, Some(true), "", "This machine", &s),
                Some(Err(e)) => check_line(ui, p, Some(false), "No GPU", "This machine", &e),
            }
        });
        if i.package.is_none() || !i.menu {
            card(ui, p, |ui| {
                card_title(ui, p, "Install the package first", "");
                ui.label("In the folder with the .deb and its .sha256 file, run this, then run gpumonitor setup again:");
                ui.label(
                    RichText::new(
                        "sha256sum -c gpumonitor_*_amd64.deb.sha256 && sudo apt install ./gpumonitor_*_amd64.deb",
                    )
                    .monospace()
                    .color(p.cyan),
                );
                ui.label(
                    RichText::new("You can also go on: setup works from this program, and the menu entry comes with the package.")
                        .color(p.dim),
                );
            });
        } else {
            ui.label(
                RichText::new(
                    "The program and its menu entry are installed. Next, choose what to watch.",
                )
                .color(p.dim),
            );
        }
    }

    fn watch_page(&mut self, ui: &mut egui::Ui, p: Pal) {
        let local = read(&self.local);
        card(ui, p, |ui| {
            card_title(ui, p, "What should gpumonitor watch?", "");
            for (w, label, note) in [
                (
                    Watch::Local,
                    "This computer",
                    "The NVIDIA GPUs in this machine.",
                ),
                (
                    Watch::Remote,
                    "Other computers",
                    "Machines running gpumonitor serve, read over HTTP on port 8790.",
                ),
                (
                    Watch::Both,
                    "Both",
                    "This machine first, then the others, each in the list on the left.",
                ),
            ] {
                if ui
                    .radio_value(&mut self.watch, w, RichText::new(label).strong())
                    .clicked()
                {
                    self.watch_chosen = true;
                }
                ui.indent(label, |ui| {
                    ui.label(RichText::new(note).color(p.dim));
                });
                ui.add_space(4.0);
            }
        });
        if self.watch != Watch::Remote {
            card(ui, p, |ui| {
                card_title(ui, p, "This computer", "");
                result_line(ui, p, local.as_ref(), local.is_none());
            });
        }
    }

    fn remotes_page(&mut self, ui: &mut egui::Ui, p: Pal, ctx: &egui::Context) {
        if !self.tested_on_entry {
            self.tested_on_entry = true;
            for r in &mut self.rows {
                if r.remote().is_ok() {
                    r.start_test(ctx);
                }
            }
        }
        card(ui, p, |ui| {
            card_title(
                ui,
                p,
                "Machines running gpumonitor serve",
                "each one is tested before it is saved",
            );
            let mut remove = None;
            for (i, row) in self.rows.iter_mut().enumerate() {
                Frame::new()
                    .fill(p.sunken)
                    .stroke(egui::Stroke::new(1.0, p.line))
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Name").color(p.dim));
                            ui.add(
                                egui::TextEdit::singleline(&mut row.name)
                                    .hint_text("gpu-rack")
                                    .desired_width(140.0),
                            );
                            ui.label(RichText::new("URL").color(p.dim));
                            ui.add(
                                egui::TextEdit::singleline(&mut row.url)
                                    .hint_text("http://gpu-host:8790")
                                    .desired_width(260.0),
                            );
                            if ui
                                .add_enabled(!row.testing(), egui::Button::new("Test"))
                                .clicked()
                            {
                                row.start_test(ctx);
                            }
                            if ui.small_button("Remove").clicked() {
                                remove = Some(i);
                            }
                        });
                        result_line(ui, p, row.result().as_ref(), row.testing());
                    });
                ui.add_space(6.0);
            }
            if let Some(i) = remove {
                self.rows.remove(i);
            }
            if ui.button("Add another machine").clicked() {
                self.rows.push(Row::new("", "http://"));
            }
        });
        ui.label(
            RichText::new(
                "On each machine, gpumonitor serve listens on port 8790 (see the service in /usr/share/doc/gpumonitor).",
            )
            .color(p.faint),
        );
    }

    fn login_page(&mut self, ui: &mut egui::Ui, p: Pal) {
        card(ui, p, |ui| {
            card_title(ui, p, "Start at login", "optional");
            ui.checkbox(
                &mut self.autostart,
                RichText::new("Open gpumonitor when I log in").strong(),
            );
            let path = autostart_path().map_or_else(String::new, |x| x.display().to_string());
            let what = match (self.autostart, self.autostart_was) {
                (true, false) => format!("Setup will write {path}."),
                (false, true) => format!("Setup will remove {path}."),
                (true, true) => format!("Already set: {path}."),
                (false, false) => {
                    "Nothing is written; open gpumonitor from the applications menu.".into()
                }
            };
            ui.label(RichText::new(what).color(p.dim));
        });
    }

    fn review_page(&mut self, ui: &mut egui::Ui, p: Pal) {
        card(ui, p, |ui| {
            card_title(ui, p, "Setup will", "");
            match self.plan() {
                Err(e) => {
                    ui.label(RichText::new(e).color(p.red));
                }
                Ok(plan) => {
                    let path =
                        remote::config_path().map_or_else(String::new, |x| x.display().to_string());
                    ui.label(format!("Save {path} with:"));
                    if plan.local {
                        ui.label(RichText::new("  this computer").monospace());
                    }
                    for r in &plan.remotes {
                        ui.label(RichText::new(format!("  {}  {}", r.name, r.url)).monospace());
                    }
                    match plan.autostart {
                        Some(true) => ui.label("Open gpumonitor at login."),
                        Some(false) => ui.label("Stop opening gpumonitor at login."),
                        None => ui.label(if self.autostart {
                            "Keep opening gpumonitor at login."
                        } else {
                            "Leave start at login off."
                        }),
                    };
                    ui.label("Then open the gpumonitor window.");
                }
            }
        });
        ui.label(
            RichText::new("Run gpumonitor setup again, or choose Set up from the menu entry, to change this later.")
                .color(p.faint),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_args() {
        let r = parse_remote_arg("rack=http://192.0.2.10:8790/").unwrap();
        assert_eq!(
            (r.name.as_str(), r.url.as_str()),
            ("rack", "http://192.0.2.10:8790")
        );
        assert!(parse_remote_arg("rack").is_err());
        assert!(parse_remote_arg("rack=192.0.2.10:8790").is_err());
        let two = [r.clone(), r];
        assert!(unique(&two).is_err());
        assert!(unique(&two[..1]).is_ok());
    }

    #[test]
    fn pages_skip_remotes_for_this_machine_only() {
        assert_eq!(Page::parse("remotes"), Some(Page::Remotes));
        assert_eq!(Page::parse("nope"), None);
        assert!(!pages(Watch::Local).contains(&Page::Remotes));
        assert_eq!(pages(Watch::Both).len(), 5);
        assert_eq!(pages(Watch::Remote)[2], Page::Remotes);
    }

    #[test]
    fn describe_counts_gpus() {
        let gpu = |n: &str| crate::model::Gpu {
            name: Some(n.into()),
            ..crate::model::Gpu::default()
        };
        let s = Snapshot {
            host: "rack".into(),
            gpus: Some(vec![gpu("A"), gpu("B")]),
            ..Snapshot::default()
        };
        assert_eq!(describe(&s).unwrap(), "rack: 2 GPUs, A, B");
        let none = Snapshot {
            gpus: Some(Vec::new()),
            errors: vec!["NVML not available".into()],
            ..Snapshot::default()
        };
        assert_eq!(
            describe(&none).unwrap_err(),
            "no NVIDIA GPU found: NVML not available"
        );
        let down = Snapshot {
            errors: vec!["http://x: refused".into()],
            ..Snapshot::default()
        };
        assert_eq!(describe(&down).unwrap_err(), "http://x: refused");
    }

    #[test]
    fn login_entry_skips_a_removed_program() {
        let e = autostart_entry(Path::new("/usr/bin/gpumonitor"));
        assert!(e.contains("\nExec=/usr/bin/gpumonitor gui\n"));
        assert!(e.contains("\nTryExec=/usr/bin/gpumonitor\n"));
    }

    #[test]
    fn a_row_result_belongs_to_its_values() {
        let mut row = Row::new("rack", "http://192.0.2.10:8790");
        row.test = Some(Arc::new(Mutex::new(Some(Tested {
            name: row.name.clone(),
            url: row.url.clone(),
            outcome: Ok("rack: 1 GPU, A".into()),
        }))));
        assert!(row.result().is_some_and(|r| r.is_ok()));
        row.url = "http://192.0.2.11:8790".into();
        assert!(row.result().is_none());
    }
}

//! The feeds: one thread per host keeps what it last read.

use super::*;

#[derive(Default, Clone)]
pub(super) struct Feed {
    pub(super) snap: Option<Snapshot>,
    /// Unix time of the last snapshot that carried GPU readings.
    pub(super) last_ok: Option<f64>,
    /// Why the latest refresh failed while an older snapshot is still shown.
    pub(super) failure: Option<String>,
    pub(super) hist: Option<HistoryView>,
    pub(super) events: Option<EventsView>,
    pub(super) driver: Option<Result<DriverReport, String>>,
}

impl Feed {
    /// A snapshot without readings does not replace one with readings: the old one stays, marked
    /// stale, as on the web page.
    pub(super) fn take_snapshot(&mut self, s: Snapshot) {
        if s.gpus.is_some() {
            self.last_ok = Some(s.taken);
            self.failure = None;
            self.snap = Some(s);
        } else {
            self.failure = Some(s.errors.join("; "));
            if self.snap.as_ref().is_none_or(|old| old.gpus.is_none()) {
                self.snap = Some(s);
            }
        }
    }

    pub(super) fn take_history(&mut self, h: HistoryView) {
        if h.gpus.is_some() || self.hist.is_none() {
            self.hist = Some(h);
        }
    }

    pub(super) fn take_events(&mut self, e: EventsView) {
        if e.events.is_some() || self.events.is_none() {
            self.events = Some(e);
        }
    }

    /// Ready for a screenshot: readings, history and events are in.
    pub(super) fn loaded(&self) -> bool {
        self.snap.as_ref().is_some_and(|s| s.gpus.is_some())
            && self.hist.is_some()
            && self.events.is_some()
    }
}

pub(super) struct Host {
    pub(super) name: String,
    /// The remote it reads; `None` for this machine.
    pub(super) remote: Option<Remote>,
    pub(super) feed: Arc<Mutex<Feed>>,
    pub(super) stop: Arc<AtomicBool>,
}

impl Host {
    pub(super) fn start(name: String, remote: Option<Remote>, ctx: &egui::Context) -> Self {
        let feed = Arc::new(Mutex::new(Feed::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (f, s, c) = (Arc::clone(&feed), Arc::clone(&stop), ctx.clone());
        match remote.clone() {
            Some(r) => thread::spawn(move || watch_remote(&r, &f, &s, &c)),
            None => thread::spawn(move || watch_local(&f, &s, &c)),
        };
        Host {
            name,
            remote,
            feed,
            stop,
        }
    }

    pub(super) fn feed(&self) -> Feed {
        self.feed.lock().map(|f| f.clone()).unwrap_or_default()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn update(feed: &Mutex<Feed>, f: impl FnOnce(&mut Feed)) {
    if let Ok(mut g) = feed.lock() {
        f(&mut g);
    }
}

/// When the slower routes of a service were last read.
#[derive(Default)]
struct Slow {
    history: Option<Instant>,
    driver: Option<Instant>,
}

fn due(last: &mut Option<Instant>, every: Duration) -> bool {
    if last.is_some_and(|t| t.elapsed() < every) {
        return false;
    }
    *last = Some(Instant::now());
    true
}

/// History, events and the driver report from a `gpumonitor serve`.
fn refresh_served(r: &Remote, feed: &Mutex<Feed>, slow: &mut Slow) {
    if due(&mut slow.history, HISTORY_EVERY) {
        let h = remote::fetch_history(r, HISTORY_MINUTES);
        let e = remote::fetch_events(r, EVENT_HOURS);
        update(feed, |f| {
            f.take_history(h);
            f.take_events(e);
        });
    }
    if due(&mut slow.driver, DRIVER_EVERY) {
        let d = crate::probe::remote_get(&r.url, "/v1/driver").and_then(|body| {
            serde_json::from_str::<DriverReport>(&body).map_err(|e| format!("bad driver JSON: {e}"))
        });
        update(feed, |f| f.driver = Some(d));
    }
}

fn pace(started: Instant, every: Duration) {
    thread::sleep(every.saturating_sub(started.elapsed()));
}

fn watch_remote(r: &Remote, feed: &Mutex<Feed>, stop: &AtomicBool, ctx: &egui::Context) {
    let mut slow = Slow::default();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let snap = remote::fetch(r);
        let answered = snap.gpus.is_some();
        update(feed, |f| f.take_snapshot(snap));
        if answered {
            refresh_served(r, feed, &mut slow);
        }
        ctx.request_repaint();
        pace(t, REMOTE_EVERY);
    }
}

fn watch_local(feed: &Mutex<Feed>, stop: &AtomicBool, ctx: &egui::Context) {
    let served = Remote::local();
    let mut direct: Option<(Collector, History)> = None;
    let mut slow = Slow::default();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let snap = remote::fetch_local(&served, || {
            let (c, _) = direct.get_or_insert_with(|| {
                let mut c = Collector::new(Options::continuous(true));
                c.warm_up();
                (c, History::new(crate::procinfo::hostname(), now_unix()))
            });
            c.sample()
        });
        match (snap.source, &mut direct) {
            (SampleSource::Direct, Some((_, h))) => {
                // No service here, so this window keeps its own history from its samples.
                h.record(&snap);
                let (hist, events) = (
                    h.view(snap.taken, HISTORY_MINUTES),
                    h.events().view(h.host(), snap.taken, EVENT_HOURS),
                );
                update(feed, |f| {
                    f.hist = Some(hist);
                    f.events = Some(events);
                    f.driver = Some(Err(format!(
                        "read from gpumonitor serve, and none answers on {}",
                        served.url
                    )));
                });
            }
            _ if snap.gpus.is_some() => refresh_served(&served, feed, &mut slow),
            _ => {}
        }
        update(feed, |f| f.take_snapshot(snap));
        ctx.request_repaint();
        pace(t, LOCAL_EVERY);
    }
}

/// The hosts several `--host` values name together, this machine first, each remote once.
pub(super) fn select_hosts(values: &[String], cfg: &Config) -> Result<(bool, Vec<Remote>), String> {
    let mut local = false;
    let mut remotes: Vec<Remote> = Vec::new();
    for v in values {
        let sel = remote::select(v, cfg)?;
        local |= sel.local;
        for r in sel.remotes {
            if !remotes.iter().any(|x| x.name == r.name) {
                remotes.push(r);
            }
        }
    }
    Ok((local, remotes))
}

/// A remote the add form describes, or why it cannot be added.
pub(super) fn new_remote(
    name: &str,
    url: &str,
    cfg: &Config,
    local_name: &str,
) -> Result<Remote, String> {
    let (name, url) = (name.trim(), url.trim().trim_end_matches('/'));
    if name.is_empty() {
        return Err("Give the host a name.".into());
    }
    if ["local", "all"].contains(&name) || name == local_name {
        return Err(format!(
            "{name:?} is taken: it names this machine or every host."
        ));
    }
    if cfg.remote.iter().any(|r| r.name == name) {
        return Err(format!("A host named {name:?} is already in the config."));
    }
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or("The URL starts with http:// or https://, for example http://gpu-host:8790.")?;
    if rest.is_empty() || rest.contains(char::is_whitespace) {
        return Err("The URL needs a host name or address.".into());
    }
    Ok(Remote {
        name: name.to_string(),
        url: url.to_string(),
    })
}

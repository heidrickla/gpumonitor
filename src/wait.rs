//! `gpumonitor wait`: block until a GPU's verdict is `free` (or `idle` or `free`) and has stayed so
//! for a hold time. The hold is what keeps a gap between two requests from counting: the condition
//! must be seen at every poll for the whole hold. An unreadable sample is never taken as met and
//! restarts the hold.

use std::str::FromStr;
use std::thread;
use std::time::{Duration, Instant};

use clap::ValueEnum;

use crate::classify::State;
use crate::collector::{Collector, METRICS_MIN_GAP, Options};
use crate::history::duration;
use crate::model::{SampleSource, Snapshot};
use crate::remote;

/// A remote whose sample time has not moved for this long is stale (its sampler stopped), not idle.
const STALE_AFTER: Duration = Duration::from_secs(10);
/// A host that stays unreadable this long, with no good reading in between, ends the wait.
const UNREADABLE_LIMIT_S: f64 = 30.0;
/// The service samples once a second, so polling faster only repeats a reading.
pub const MIN_INTERVAL: Duration = Duration::from_secs(1);

/// The state a GPU must reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Until {
    /// Only a verdict of `free`.
    Free,
    /// A verdict of `idle` or `free`: nothing is working, a loaded model server may remain.
    Idle,
}

impl Until {
    fn met_by(self, s: State) -> bool {
        match self {
            Until::Free => s == State::Free,
            Until::Idle => s != State::Busy,
        }
    }
}

/// Which GPUs the condition covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSel {
    All,
    One(u32),
}

impl FromStr for GpuSel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        if s == "all" {
            return Ok(GpuSel::All);
        }
        s.parse::<u32>()
            .map(GpuSel::One)
            .map_err(|_| format!("{s:?} is not a GPU index or `all`"))
    }
}

/// A duration as `10s`, `1.5s`, `30m` or `2h`; the unit is required.
pub fn parse_duration(s: &str) -> Result<Duration, String> {
    let bad = || format!("{s:?} is not a duration such as 10s, 30m or 2h");
    let (num, per) = if let Some(n) = s.strip_suffix('s') {
        (n, 1.0)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 60.0)
    } else if let Some(n) = s.strip_suffix('h') {
        (n, 3600.0)
    } else {
        return Err(bad());
    };
    let digits = !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit() || c == '.')
        && num.chars().any(|c| c.is_ascii_digit());
    if !digits {
        return Err(bad());
    }
    let n: f64 = num.parse().map_err(|_| bad())?;
    Duration::try_from_secs_f64(n * per).map_err(|_| bad())
}

/// One GPU's verdict string.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuVerdict {
    pub index: u32,
    pub verdict: String,
}

/// What one poll gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Reading {
    Verdicts(Vec<GpuVerdict>),
    /// The host did not answer, or its sample carries errors or no verdict: nothing is known.
    Unreadable(String),
    /// The request cannot be answered by any host reading (a GPU index the host does not have).
    Invalid(String),
}

/// The verdicts of the GPUs `sel` names, or why there are none to trust.
pub fn read_gpus(snap: &Snapshot, sel: GpuSel) -> Reading {
    let unreadable = Reading::Unreadable;
    let Some(gpus) = &snap.gpus else {
        let why = snap.errors.first().map_or("no answer", String::as_str);
        return unreadable(why.to_string());
    };
    if !snap.errors.is_empty() {
        return unreadable(snap.errors.join("; "));
    }
    let chosen: Vec<&crate::model::Gpu> = match sel {
        GpuSel::All => gpus.iter().collect(),
        GpuSel::One(i) => gpus.iter().filter(|g| g.index == i).collect(),
    };
    if chosen.is_empty() {
        return match sel {
            GpuSel::All => unreadable("the host lists no GPUs".into()),
            GpuSel::One(i) => Reading::Invalid(format!("{} has no GPU {i}", snap.host)),
        };
    }
    let mut out = Vec::new();
    for g in chosen {
        if State::of(&g.verdict).is_none() {
            return unreadable(format!("GPU {} has no verdict ({:?})", g.index, g.verdict));
        }
        out.push(GpuVerdict {
            index: g.index,
            verdict: g.verdict.clone(),
        });
    }
    Reading::Verdicts(out)
}

/// What the wait decided at a poll.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    Continue,
    Met {
        waited_s: f64,
        gpus: Vec<GpuVerdict>,
    },
    TimedOut {
        gpus: Vec<GpuVerdict>,
    },
    /// The host could not be read (or the request is invalid): exit 2.
    Failed(String),
}

/// The hold and timeout logic, with time passed in (seconds since the wait began).
#[derive(Debug)]
pub struct Waiter {
    until: Until,
    hold_s: f64,
    timeout_s: f64,
    held_since: Option<f64>,
    unreadable_since: Option<f64>,
    last: Option<Vec<GpuVerdict>>,
    last_source: Option<SampleSource>,
}

impl Waiter {
    pub fn new(until: Until, hold: Duration, timeout: Duration) -> Self {
        Waiter {
            until,
            hold_s: hold.as_secs_f64(),
            timeout_s: timeout.as_secs_f64(),
            held_since: None,
            unreadable_since: None,
            last: None,
            last_source: None,
        }
    }

    fn last_note(&self) -> String {
        self.last
            .as_deref()
            .map_or_else(String::new, |g| format!("; last verdict: {}", list(g)))
    }

    fn observe_snapshot(&mut self, at: f64, snap: &Snapshot, gpu: GpuSel) -> Step {
        if self.last_source.replace(snap.source) != Some(snap.source) {
            self.held_since = None;
        }
        self.observe(at, read_gpus(snap, gpu))
    }

    pub fn observe(&mut self, at: f64, reading: Reading) -> Step {
        match reading {
            Reading::Invalid(why) => Step::Failed(why),
            Reading::Unreadable(why) => {
                self.held_since = None;
                let since = *self.unreadable_since.get_or_insert(at);
                if at >= self.timeout_s || at - since >= UNREADABLE_LIMIT_S {
                    return Step::Failed(format!(
                        "cannot read the host: {why}{}",
                        self.last_note()
                    ));
                }
                Step::Continue
            }
            Reading::Verdicts(gpus) => {
                self.unreadable_since = None;
                let met = gpus
                    .iter()
                    .all(|g| State::of(&g.verdict).is_some_and(|s| self.until.met_by(s)));
                if met {
                    let since = *self.held_since.get_or_insert(at);
                    if at - since >= self.hold_s {
                        return Step::Met { waited_s: at, gpus };
                    }
                } else {
                    self.held_since = None;
                }
                if at >= self.timeout_s {
                    return Step::TimedOut { gpus };
                }
                self.last = Some(gpus);
                Step::Continue
            }
        }
    }
}

fn list(gpus: &[GpuVerdict]) -> String {
    gpus.iter()
        .map(|g| format!("GPU {}: {}", g.index, g.verdict))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The line printed when the condition was met.
pub fn met_line(gpus: &[GpuVerdict], waited_s: f64) -> String {
    format!("{}, waited {}", list(gpus), duration(waited_s))
}

/// The line printed on a timeout.
pub fn timeout_line(gpus: &[GpuVerdict], timeout: Duration) -> String {
    format!(
        "timed out after {}; last verdict: {}",
        duration(timeout.as_secs_f64()),
        list(gpus)
    )
}

/// Whether a remote's samples are still being replaced: its `taken` has to move.
#[derive(Debug, Default)]
struct Freshness {
    seen: Option<(f64, Instant)>,
}

impl Freshness {
    /// `Err(seconds)` when `taken` has stayed the same for longer than `STALE_AFTER`.
    fn check(&mut self, taken: f64, now: Instant) -> Result<(), f64> {
        match self.seen {
            Some((t, since)) if t == taken => {
                let age = now.saturating_duration_since(since);
                if age > STALE_AFTER {
                    return Err(age.as_secs_f64());
                }
            }
            _ => self.seen = Some((taken, now)),
        }
        Ok(())
    }
}

enum Source {
    Local {
        serve: remote::Remote,
        collector: Option<Box<Collector>>,
    },
    Remote(remote::Remote),
}

impl Source {
    fn open(host: &str) -> Result<Source, String> {
        if host == "all" {
            return Err("wait takes `local` or one remote's name, not `all`".into());
        }
        let cfg = remote::load_config()?;
        let sel = remote::select(host, &cfg)?;
        if let Some(r) = sel.remotes.into_iter().next() {
            return Ok(Source::Remote(r));
        }
        Ok(Source::Local {
            serve: remote::Remote::local(),
            collector: None,
        })
    }

    fn read(&mut self, fresh: &mut Freshness) -> Snapshot {
        let (mut snap, url) = match self {
            Source::Remote(r) => (remote::fetch(r), &r.url),
            Source::Local { serve, collector } => {
                let snap = remote::fetch_local(serve, || {
                    collector
                        .get_or_insert_with(|| {
                            let mut c = Collector::new(Options::continuous(true));
                            c.warm_up();
                            // Token rates need two readings this far apart.
                            thread::sleep(METRICS_MIN_GAP);
                            Box::new(c)
                        })
                        .sample()
                });
                if snap.source == SampleSource::Serve {
                    *collector = None;
                }
                (snap, &serve.url)
            }
        };
        if snap.source == SampleSource::Direct {
            *fresh = Freshness::default();
        } else if snap.gpus.is_some() {
            if let Err(age) = fresh.check(snap.taken, Instant::now()) {
                snap.gpus = None;
                snap.errors
                    .push(format!("{url}: its sample has not changed for {age:.0} s"));
            }
        }
        snap
    }
}

/// What the command line asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    pub host: String,
    pub gpu: GpuSel,
    pub until: Until,
    pub hold: Duration,
    pub timeout: Duration,
    pub interval: Duration,
}

fn check(a: &Args) -> Result<(), String> {
    if a.timeout.is_zero() {
        return Err("--timeout must be more than 0".into());
    }
    if a.interval < MIN_INTERVAL {
        return Err("--interval must be at least 1s: the service samples once a second".into());
    }
    Ok(())
}

/// Polls until the condition is met (0), the timeout passes (1) or the host cannot be read (2).
pub fn run(a: &Args) -> u8 {
    match wait(a) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("gpumonitor: {e}");
            2
        }
    }
}

fn wait(a: &Args) -> Result<u8, String> {
    check(a)?;
    let start = Instant::now();
    let mut source = Source::open(&a.host)?;
    let mut fresh = Freshness::default();
    let mut waiter = Waiter::new(a.until, a.hold, a.timeout);
    loop {
        let tick = Instant::now();
        let snap = source.read(&mut fresh);
        let at = start.elapsed().as_secs_f64();
        match waiter.observe_snapshot(at, &snap, a.gpu) {
            Step::Met { waited_s, gpus } => {
                println!("{} ({})", met_line(&gpus, waited_s), snap.source);
                return Ok(0);
            }
            Step::TimedOut { gpus } => {
                println!("{} ({})", timeout_line(&gpus, a.timeout), snap.source);
                return Ok(1);
            }
            Step::Failed(why) => return Err(format!("{why} ({})", snap.source)),
            Step::Continue => {}
        }
        let left = a.timeout.saturating_sub(start.elapsed());
        thread::sleep(a.interval.saturating_sub(tick.elapsed()).min(left));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Gpu;

    #[test]
    fn changing_sample_source_restarts_hold() {
        let mut waiter = Waiter::new(Until::Free, Duration::from_secs(2), Duration::from_secs(10));
        let mut sample = snap(
            Some(vec![Gpu {
                verdict: "free".into(),
                ..Gpu::default()
            }]),
            &[],
        );
        assert_eq!(
            waiter.observe_snapshot(0.0, &sample, GpuSel::All),
            Step::Continue
        );
        sample.source = SampleSource::Serve;
        assert_eq!(
            waiter.observe_snapshot(2.0, &sample, GpuSel::All),
            Step::Continue
        );
        assert!(matches!(
            waiter.observe_snapshot(4.0, &sample, GpuSel::All),
            Step::Met { .. }
        ));
    }

    fn v(index: u32, verdict: &str) -> GpuVerdict {
        GpuVerdict {
            index,
            verdict: verdict.into(),
        }
    }

    fn one(verdict: &str) -> Reading {
        Reading::Verdicts(vec![v(0, verdict)])
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    const BUSY: &str = "busy: trainer pid 9 (compute) 4.00 GiB, 90% GPU";
    const IDLE: &str = "idle: llama-server pid 1 (LLM, Bonsai) 8.00 GiB loaded";

    #[test]
    fn durations() {
        assert_eq!(parse_duration("10s"), Ok(secs(10)));
        assert_eq!(parse_duration("30m"), Ok(secs(1800)));
        assert_eq!(parse_duration("2h"), Ok(secs(7200)));
        assert_eq!(parse_duration("1.5s"), Ok(Duration::from_millis(1500)));
        assert_eq!(parse_duration("0s"), Ok(Duration::ZERO));
        for bad in [
            "", "s", "10", "10x", "-5s", "10 s", "inf s", "..s", "1e3s", "5ms",
        ] {
            assert!(parse_duration(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn gpu_selection() {
        assert_eq!("all".parse(), Ok(GpuSel::All));
        assert_eq!("1".parse(), Ok(GpuSel::One(1)));
        assert!("-1".parse::<GpuSel>().is_err());
        assert!("x".parse::<GpuSel>().is_err());
    }

    #[test]
    fn idle_is_met_by_idle_or_free_and_free_only_by_free() {
        let mut w = Waiter::new(Until::Idle, Duration::ZERO, secs(60));
        assert!(matches!(w.observe(0.0, one(IDLE)), Step::Met { .. }));
        let mut w = Waiter::new(Until::Idle, Duration::ZERO, secs(60));
        assert!(matches!(w.observe(0.0, one("free")), Step::Met { .. }));
        let mut w = Waiter::new(Until::Idle, Duration::ZERO, secs(60));
        assert_eq!(w.observe(0.0, one(BUSY)), Step::Continue);

        let mut w = Waiter::new(Until::Free, Duration::ZERO, secs(60));
        assert_eq!(w.observe(0.0, one(IDLE)), Step::Continue);
        assert!(matches!(w.observe(2.0, one("free")), Step::Met { .. }));
    }

    #[test]
    fn the_condition_must_hold_for_the_whole_hold() {
        let mut w = Waiter::new(Until::Idle, secs(10), secs(120));
        assert_eq!(w.observe(0.0, one(BUSY)), Step::Continue);
        assert_eq!(w.observe(2.0, one(IDLE)), Step::Continue);
        assert_eq!(w.observe(10.0, one(IDLE)), Step::Continue);
        // Busy again at 11 s: a gap between two requests does not count, the hold restarts.
        assert_eq!(w.observe(11.0, one(BUSY)), Step::Continue);
        assert_eq!(w.observe(13.0, one(IDLE)), Step::Continue);
        assert_eq!(w.observe(22.0, one("free")), Step::Continue);
        match w.observe(23.0, one("free")) {
            Step::Met { waited_s, gpus } => {
                assert_eq!(waited_s, 23.0);
                assert_eq!(gpus, vec![v(0, "free")]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_unreadable_sample_resets_the_hold_and_is_never_met() {
        let mut w = Waiter::new(Until::Idle, secs(10), secs(120));
        assert_eq!(w.observe(0.0, one(IDLE)), Step::Continue);
        assert_eq!(w.observe(8.0, one(IDLE)), Step::Continue);
        assert_eq!(
            w.observe(10.0, Reading::Unreadable("timed out".into())),
            Step::Continue
        );
        // Ten seconds after the first reading, but the unreadable one in between started it over.
        assert_eq!(w.observe(12.0, one(IDLE)), Step::Continue);
        assert_eq!(w.observe(20.0, one(IDLE)), Step::Continue);
        assert!(matches!(w.observe(22.0, one(IDLE)), Step::Met { .. }));

        // An unreadable first sample cannot satisfy a zero hold either.
        let mut w = Waiter::new(Until::Idle, Duration::ZERO, secs(120));
        assert_eq!(
            w.observe(0.0, Reading::Unreadable("down".into())),
            Step::Continue
        );
        assert!(matches!(w.observe(2.0, one("free")), Step::Met { .. }));
    }

    #[test]
    fn a_host_that_stays_unreadable_fails_the_wait() {
        let mut w = Waiter::new(Until::Idle, secs(4), secs(600));
        assert_eq!(w.observe(0.0, one(BUSY)), Step::Continue);
        let down = || Reading::Unreadable("connection refused".into());
        assert_eq!(w.observe(5.0, down()), Step::Continue);
        assert_eq!(w.observe(34.0, down()), Step::Continue);
        match w.observe(35.0, down()) {
            Step::Failed(why) => {
                assert!(why.contains("connection refused"), "{why}");
                assert!(why.contains("last verdict: GPU 0: busy"), "{why}");
            }
            other => panic!("{other:?}"),
        }
        // A good reading in between restarts the count.
        let mut w = Waiter::new(Until::Idle, secs(100), secs(600));
        assert_eq!(w.observe(0.0, down()), Step::Continue);
        assert_eq!(w.observe(29.0, down()), Step::Continue);
        assert_eq!(w.observe(30.0, one(BUSY)), Step::Continue);
        assert_eq!(w.observe(31.0, down()), Step::Continue);
        assert_eq!(w.observe(60.0, down()), Step::Continue);
        // An unreadable reading at the deadline is a failure, not a timeout.
        let mut w = Waiter::new(Until::Idle, secs(4), secs(30));
        assert_eq!(w.observe(0.0, one(BUSY)), Step::Continue);
        assert!(matches!(w.observe(30.0, down()), Step::Failed(_)));
        // A request that no host reading can answer ends it at once.
        let mut w = Waiter::new(Until::Idle, secs(4), secs(30));
        assert!(matches!(
            w.observe(0.0, Reading::Invalid("h has no GPU 7".into())),
            Step::Failed(_)
        ));
    }

    #[test]
    fn a_timeout_reports_the_last_verdict() {
        let mut w = Waiter::new(Until::Free, secs(4), secs(30));
        assert_eq!(w.observe(0.0, one(BUSY)), Step::Continue);
        assert_eq!(w.observe(28.0, one(BUSY)), Step::Continue);
        let step = w.observe(30.0, one(BUSY));
        assert_eq!(
            step,
            Step::TimedOut {
                gpus: vec![v(0, BUSY)]
            }
        );
        let Step::TimedOut { gpus } = step else {
            unreachable!()
        };
        let line = timeout_line(&gpus, secs(30));
        assert_eq!(
            line,
            format!("timed out after 30 s; last verdict: GPU 0: {BUSY}")
        );
        // Met on the deadline reading counts as met when the hold is already served.
        let mut w = Waiter::new(Until::Idle, secs(4), secs(30));
        assert_eq!(w.observe(24.0, one(IDLE)), Step::Continue);
        assert!(matches!(w.observe(28.0, one(IDLE)), Step::Met { .. }));
        // The condition seen at the deadline but not held long enough is a timeout.
        let mut w = Waiter::new(Until::Idle, secs(10), secs(30));
        assert_eq!(w.observe(26.0, one(IDLE)), Step::Continue);
        assert!(matches!(w.observe(30.0, one(IDLE)), Step::TimedOut { .. }));
    }

    #[test]
    fn all_gpus_must_meet_the_condition_together() {
        let both = |a: &str, b: &str| Reading::Verdicts(vec![v(0, a), v(1, b)]);
        let mut w = Waiter::new(Until::Idle, secs(2), secs(60));
        assert_eq!(w.observe(0.0, both("free", BUSY)), Step::Continue);
        assert_eq!(w.observe(2.0, both("free", IDLE)), Step::Continue);
        let Step::Met { waited_s, gpus } = w.observe(4.0, both(IDLE, "free")) else {
            panic!("not met");
        };
        assert_eq!(
            met_line(&gpus, waited_s),
            format!("GPU 0: {IDLE}; GPU 1: free, waited 4 s")
        );
    }

    fn gpu(index: u32, verdict: &str) -> Gpu {
        Gpu {
            index,
            verdict: verdict.into(),
            ..Gpu::default()
        }
    }

    fn snap(gpus: Option<Vec<Gpu>>, errors: &[&str]) -> Snapshot {
        Snapshot {
            host: "h".into(),
            gpus,
            errors: errors.iter().map(|e| e.to_string()).collect(),
            ..Snapshot::default()
        }
    }

    #[test]
    fn snapshots_become_readings() {
        let ok = snap(Some(vec![gpu(0, "free"), gpu(1, BUSY)]), &[]);
        assert_eq!(
            read_gpus(&ok, GpuSel::One(1)),
            Reading::Verdicts(vec![v(1, BUSY)])
        );
        let Reading::Verdicts(all) = read_gpus(&ok, GpuSel::All) else {
            panic!("all");
        };
        assert_eq!(all.len(), 2);
        assert!(
            matches!(read_gpus(&ok, GpuSel::One(5)), Reading::Invalid(m) if m.contains("GPU 5"))
        );

        // A host that did not answer, a sample with errors, no GPUs and no verdict: all unreadable.
        let down = snap(None, &["http://x: timed out"]);
        assert!(
            matches!(read_gpus(&down, GpuSel::All), Reading::Unreadable(m) if m.contains("timed out"))
        );
        let errs = snap(Some(vec![gpu(0, "free")]), &["GPU 1: lost"]);
        assert!(
            matches!(read_gpus(&errs, GpuSel::One(0)), Reading::Unreadable(m) if m.contains("GPU 1: lost"))
        );
        let none = snap(Some(Vec::new()), &["NVML not available"]);
        assert!(matches!(
            read_gpus(&none, GpuSel::All),
            Reading::Unreadable(_)
        ));
        let empty = snap(Some(Vec::new()), &[]);
        assert!(matches!(
            read_gpus(&empty, GpuSel::All),
            Reading::Unreadable(_)
        ));
        let blank = snap(Some(vec![gpu(0, "")]), &[]);
        assert!(matches!(
            read_gpus(&blank, GpuSel::All),
            Reading::Unreadable(_)
        ));
    }

    #[test]
    fn a_remote_whose_sample_stops_moving_is_stale() {
        let t0 = Instant::now();
        let mut f = Freshness::default();
        assert_eq!(f.check(100.0, t0), Ok(()));
        assert_eq!(f.check(100.0, t0 + secs(10)), Ok(()));
        let stale = f.check(100.0, t0 + secs(11));
        assert!(stale.is_err_and(|age| age > 10.0));
        // A new sample time clears it.
        assert_eq!(f.check(101.0, t0 + secs(12)), Ok(()));
        assert_eq!(f.check(101.0, t0 + secs(15)), Ok(()));
    }

    #[test]
    fn arguments_are_checked() {
        let ok = Args {
            host: "local".into(),
            gpu: GpuSel::All,
            until: Until::Idle,
            hold: secs(10),
            timeout: secs(30),
            interval: secs(2),
        };
        assert!(check(&ok).is_ok());
        assert!(
            check(&Args {
                timeout: Duration::ZERO,
                ..ok.clone()
            })
            .is_err()
        );
        assert!(
            check(&Args {
                interval: Duration::from_millis(500),
                ..ok.clone()
            })
            .is_err()
        );
        // A hold longer than the timeout is allowed: the wait then ends in a timeout.
        assert!(
            check(&Args {
                hold: secs(31),
                ..ok
            })
            .is_ok()
        );
    }
}

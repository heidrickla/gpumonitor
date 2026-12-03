//! Windows per-process GPU counters through PDH (the data Task Manager shows). They come from the
//! WDDM kernel, so they cover CUDA on GeForce cards where NVML's per-process lists read N/A.

use std::collections::{BTreeMap, HashMap};

use windows::Win32::System::Performance::{
    PDH_FMT, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY,
    PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
    PdhOpenQueryW,
};
use windows::core::{HSTRING, PCWSTR};

use crate::pdh_names::{parse_adapter_instance, parse_process_instance};

const PDH_MORE_DATA: u32 = 0x8000_07D2;
/// Not in the windows crate: values above 100 % are not capped.
const PDH_FMT_NOCAP100: u32 = 0x0000_8000;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Dedicated,
    Shared,
    Committed,
    Engine,
    AdapterShared,
}

/// Each key with its counter paths, preferred first. `Local Usage` is what is charged to a process
/// and sums to the adapter total; `Dedicated Usage` also counts surfaces shared from other processes.
const COUNTERS: &[(Key, &[&str])] = &[
    (
        Key::Dedicated,
        &[
            r"\GPU Process Memory(*)\Local Usage",
            r"\GPU Process Memory(*)\Dedicated Usage",
        ],
    ),
    (
        Key::Shared,
        &[
            r"\GPU Process Memory(*)\Non Local Usage",
            r"\GPU Process Memory(*)\Shared Usage",
        ],
    ),
    (Key::Committed, &[r"\GPU Process Memory(*)\Total Committed"]),
    (Key::Engine, &[r"\GPU Engine(*)\Utilization Percentage"]),
    (
        Key::AdapterShared,
        &[r"\GPU Adapter Memory(*)\Shared Usage"],
    ),
];

#[derive(Debug, Clone, Default)]
pub struct ProcCounters {
    pub dedicated: Option<f64>,
    pub shared: Option<f64>,
    pub committed: Option<f64>,
    pub engines: BTreeMap<String, f64>,
}

#[derive(Debug, Default)]
pub struct PdhSample {
    /// (adapter LUID, pid) to that process's counters on the adapter.
    pub procs: HashMap<(u64, u32), ProcCounters>,
    /// Adapter LUID to shared GPU memory in use.
    pub adapter_shared: HashMap<u64, f64>,
}

pub struct Pdh {
    query: PDH_HQUERY,
    counters: Vec<(Key, PDH_HCOUNTER)>,
}

impl Pdh {
    pub fn open() -> Result<Pdh, String> {
        let mut query = PDH_HQUERY::default();
        // SAFETY: query is a valid out-pointer.
        let rc = unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) };
        if rc != 0 {
            return Err(format!("PdhOpenQuery failed: 0x{rc:08X}"));
        }
        let mut counters = Vec::new();
        for (key, paths) in COUNTERS {
            for path in *paths {
                let mut c = PDH_HCOUNTER::default();
                // SAFETY: query is open; c is a valid out-pointer.
                let rc = unsafe { PdhAddEnglishCounterW(query, &HSTRING::from(*path), 0, &mut c) };
                if rc == 0 {
                    counters.push((*key, c));
                    break;
                }
            }
        }
        // Rate counters need a first sample to compare against.
        // SAFETY: query is open.
        unsafe { PdhCollectQueryData(query) };
        Ok(Pdh { query, counters })
    }

    fn read(&self, counter: PDH_HCOUNTER) -> Vec<(String, f64)> {
        let fmt = PDH_FMT(PDH_FMT_DOUBLE.0 | PDH_FMT_NOCAP100);
        let (mut size, mut count) = (0u32, 0u32);
        // SAFETY: a None buffer asks for the size.
        let rc = unsafe { PdhGetFormattedCounterArrayW(counter, fmt, &mut size, &mut count, None) };
        if rc != PDH_MORE_DATA || size == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u64; (size as usize).div_ceil(8)];
        let items = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        // SAFETY: buf holds `size` bytes, 8-byte aligned.
        let rc = unsafe {
            PdhGetFormattedCounterArrayW(counter, fmt, &mut size, &mut count, Some(items))
        };
        if rc != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            // SAFETY: PDH wrote `count` items; their names point into buf.
            unsafe {
                let it = &*items.add(i);
                if it.FmtValue.CStatus <= 1 {
                    let name = it.szName.to_string().unwrap_or_default();
                    out.push((name, it.FmtValue.Anonymous.doubleValue));
                }
            }
        }
        out
    }

    pub fn sample(&mut self) -> Result<PdhSample, String> {
        // SAFETY: query is open.
        let rc = unsafe { PdhCollectQueryData(self.query) };
        if rc != 0 {
            return Err(format!("PdhCollectQueryData failed: 0x{rc:08X}"));
        }
        let mut s = PdhSample::default();
        for &(key, counter) in &self.counters {
            for (name, value) in self.read(counter) {
                if key == Key::AdapterShared {
                    if let Some((luid, _)) = parse_adapter_instance(&name) {
                        *s.adapter_shared.entry(luid).or_default() += value;
                    }
                    continue;
                }
                let Some(inst) = parse_process_instance(&name) else {
                    continue;
                };
                let p = s.procs.entry((inst.luid, inst.pid)).or_default();
                let add = |slot: &mut Option<f64>| *slot = Some(slot.unwrap_or(0.0) + value);
                match key {
                    Key::Dedicated if inst.engine.is_none() => add(&mut p.dedicated),
                    Key::Shared if inst.engine.is_none() => add(&mut p.shared),
                    Key::Committed if inst.engine.is_none() => add(&mut p.committed),
                    Key::Engine => {
                        if let Some((_, ty)) = inst.engine {
                            *p.engines.entry(ty.to_string()).or_default() += value;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(s)
    }
}

impl Drop for Pdh {
    fn drop(&mut self) {
        // SAFETY: the query was opened in `open` and is closed once.
        unsafe { PdhCloseQuery(self.query) };
    }
}

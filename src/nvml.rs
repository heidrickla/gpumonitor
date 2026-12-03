//! NVIDIA device readings through NVML. The library is loaded at run time, so the binary starts on a
//! host without it. Every field is read on its own: an unsupported field is `None`, never 0.

use nvml_wrapper::Nvml;
use nvml_wrapper::bitmasks::device::ThrottleReasons;
use nvml_wrapper::enum_wrappers::device::{
    Clock, PcieUtilCounter, PerformanceState, TemperatureSensor,
};
use nvml_wrapper::error::NvmlError;

use crate::model::{Clocks, Gpu, Pcie};

pub struct NvmlReader {
    nvml: Option<Nvml>,
    needs_reset: bool,
    /// Why NVML is not loaded, reported once per sample.
    pub init_error: Option<String>,
}

/// NVML errors 1, 9 and 15: uninitialised, driver not loaded, GPU lost. The next sample re-inits.
fn is_reset(e: &NvmlError) -> bool {
    matches!(
        e,
        NvmlError::Uninitialized | NvmlError::DriverNotLoaded | NvmlError::GpuLost
    )
}

fn ok<T>(r: Result<T, NvmlError>, reset: &mut bool) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(e) => {
            *reset |= is_reset(&e);
            None
        }
    }
}

const THROTTLE: &[(ThrottleReasons, &str)] = &[
    (ThrottleReasons::APPLICATIONS_CLOCKS_SETTING, "app-clocks"),
    (ThrottleReasons::SW_POWER_CAP, "sw-power-cap"),
    (ThrottleReasons::HW_SLOWDOWN, "hw-slowdown"),
    (ThrottleReasons::SW_THERMAL_SLOWDOWN, "sw-thermal"),
    (ThrottleReasons::HW_THERMAL_SLOWDOWN, "hw-thermal"),
    (ThrottleReasons::HW_POWER_BRAKE_SLOWDOWN, "power-brake"),
];

fn pstate_number(p: PerformanceState) -> Option<u32> {
    use PerformanceState::*;
    Some(match p {
        Zero => 0,
        One => 1,
        Two => 2,
        Three => 3,
        Four => 4,
        Five => 5,
        Six => 6,
        Seven => 7,
        Eight => 8,
        Nine => 9,
        Ten => 10,
        Eleven => 11,
        Twelve => 12,
        Thirteen => 13,
        Fourteen => 14,
        Fifteen => 15,
        Unknown => return None,
    })
}

/// One process NVML lists on a device (Linux only; under WDDM these read N/A).
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Default)]
pub struct NvProcess {
    pub pid: u32,
    pub vram: Option<u64>,
    pub compute: bool,
    pub engines: std::collections::BTreeMap<String, f64>,
    /// False when NVML gave no utilization samples for the device at all.
    pub util_known: bool,
}

impl NvmlReader {
    pub fn new() -> Self {
        let mut r = NvmlReader {
            nvml: None,
            needs_reset: false,
            init_error: None,
        };
        r.ensure();
        r
    }

    fn ensure(&mut self) {
        if self.needs_reset {
            self.nvml = None;
            self.needs_reset = false;
        }
        if self.nvml.is_none() {
            match Nvml::init() {
                Ok(n) => {
                    self.nvml = Some(n);
                    self.init_error = None;
                }
                Err(e) => self.init_error = Some(format!("NVML not available: {e}")),
            }
        }
    }

    pub fn driver(&self) -> Option<String> {
        self.nvml.as_ref()?.sys_driver_version().ok()
    }

    pub fn cuda(&self) -> Option<String> {
        let v = self.nvml.as_ref()?.sys_cuda_driver_version().ok()?;
        Some(format!("{}.{}", v / 1000, (v % 1000) / 10))
    }

    /// Device readings for every GPU NVML can open; a failing GPU is skipped, not fatal.
    pub fn devices(&mut self, errors: &mut Vec<String>) -> Vec<Gpu> {
        self.ensure();
        let Some(nvml) = self.nvml.as_ref() else {
            errors.extend(self.init_error.clone());
            return Vec::new();
        };
        let mut reset = false;
        let count = ok(nvml.device_count(), &mut reset).unwrap_or(0);
        let mut out = Vec::new();
        for index in 0..count {
            let dev = match nvml.device_by_index(index) {
                Ok(d) => d,
                Err(e) => {
                    reset |= is_reset(&e);
                    errors.push(format!("GPU {index}: {e}"));
                    continue;
                }
            };
            let r = &mut reset;
            let mem = ok(dev.memory_info(), r);
            let util = ok(dev.utilization_rates(), r);
            #[cfg(windows)]
            let driver_model = ok(dev.driver_model(), r).map(|m| {
                match m.current {
                    nvml_wrapper::enum_wrappers::device::DriverModel::WDDM => "WDDM",
                    nvml_wrapper::enum_wrappers::device::DriverModel::WDM => "TCC",
                }
                .to_string()
            });
            #[cfg(not(windows))]
            let driver_model = None;
            let throttle = ok(dev.current_throttle_reasons(), r).map(|t| {
                THROTTLE
                    .iter()
                    .filter(|(bit, _)| t.contains(*bit))
                    .map(|(_, n)| (*n).to_string())
                    .collect()
            });
            let gpu = Gpu {
                index,
                name: ok(dev.name(), r),
                pci_bus: ok(dev.pci_info(), r).map(|p| p.bus_id),
                driver_model,
                mem_total: mem.as_ref().map(|m| m.total),
                mem_used: mem.as_ref().map(|m| m.used),
                mem_reserved: mem.as_ref().map(|m| m.reserved),
                shared_used: None,
                util_gpu: util.as_ref().map(|u| u.gpu),
                util_mem: util.as_ref().map(|u| u.memory),
                util_enc: ok(dev.encoder_utilization(), r).map(|u| u.utilization),
                util_dec: ok(dev.decoder_utilization(), r).map(|u| u.utilization),
                temp: ok(dev.temperature(TemperatureSensor::Gpu), r),
                power_w: ok(dev.power_usage(), r).map(|mw| f64::from(mw) / 1000.0),
                power_limit_w: ok(dev.enforced_power_limit(), r).map(|mw| f64::from(mw) / 1000.0),
                fan_pct: ok(dev.fan_speed(0), r),
                pstate: ok(dev.performance_state(), r).and_then(pstate_number),
                compute_cap: ok(dev.cuda_compute_capability(), r)
                    .map(|c| format!("{}.{}", c.major, c.minor)),
                clocks: Clocks {
                    graphics_mhz: ok(dev.clock_info(Clock::Graphics), r),
                    sm_mhz: ok(dev.clock_info(Clock::SM), r),
                    sm_max_mhz: ok(dev.max_clock_info(Clock::SM), r),
                    mem_mhz: ok(dev.clock_info(Clock::Memory), r),
                    video_mhz: ok(dev.clock_info(Clock::Video), r),
                },
                pcie: Pcie {
                    link_gen: ok(dev.current_pcie_link_gen(), r),
                    width: ok(dev.current_pcie_link_width(), r),
                    rx_kbs: ok(dev.pcie_throughput(PcieUtilCounter::Receive), r),
                    tx_kbs: ok(dev.pcie_throughput(PcieUtilCounter::Send), r),
                },
                throttle,
                verdict: String::new(),
                processes: Vec::new(),
            };
            out.push(gpu);
        }
        self.needs_reset |= reset;
        out
    }

    /// NVML's running compute and graphics processes on a device (a pid in both takes the max) and
    /// their latest utilization sample since `last_ts`, which is advanced.
    #[cfg(target_os = "linux")]
    pub fn processes(&mut self, index: u32, last_ts: &mut u64) -> Option<Vec<NvProcess>> {
        use nvml_wrapper::enums::device::UsedGpuMemory;
        use std::collections::HashMap;

        let nvml = self.nvml.as_ref()?;
        let mut reset = false;
        let dev = ok(nvml.device_by_index(index), &mut reset)?;
        let compute = ok(dev.running_compute_processes(), &mut reset);
        let graphics = ok(dev.running_graphics_processes(), &mut reset);
        let mut by_pid: HashMap<u32, NvProcess> = HashMap::new();
        for (list, is_compute) in [(compute, true), (graphics, false)] {
            for p in list.into_iter().flatten() {
                let vram = match p.used_gpu_memory {
                    UsedGpuMemory::Used(b) => Some(b),
                    UsedGpuMemory::Unavailable => None,
                };
                let e = by_pid.entry(p.pid).or_insert_with(|| NvProcess {
                    pid: p.pid,
                    ..NvProcess::default()
                });
                e.vram = match (e.vram, vram) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                e.compute |= is_compute;
            }
        }
        // NotFound means no samples since `last_ts`: every process was idle.
        let samples = match dev.process_utilization_stats(*last_ts) {
            Ok(s) => Some(s),
            Err(NvmlError::NotFound) => Some(Vec::new()),
            Err(e) => {
                reset |= is_reset(&e);
                None
            }
        };
        if let Some(samples) = &samples {
            let mut latest: HashMap<
                u32,
                &nvml_wrapper::struct_wrappers::device::ProcessUtilizationSample,
            > = HashMap::new();
            for s in samples {
                let keep = latest
                    .get(&s.pid)
                    .is_none_or(|old| s.timestamp > old.timestamp);
                if keep {
                    latest.insert(s.pid, s);
                }
                *last_ts = (*last_ts).max(s.timestamp);
            }
            for p in by_pid.values_mut() {
                p.util_known = true;
                let (sm, enc, dec) = latest
                    .get(&p.pid)
                    .map_or((0, 0, 0), |s| (s.sm_util, s.enc_util, s.dec_util));
                let main = if p.compute { "compute" } else { "3d" };
                p.engines.insert(main.into(), f64::from(sm));
                p.engines.insert("encode".into(), f64::from(enc));
                p.engines.insert("decode".into(), f64::from(dec));
            }
        }
        self.needs_reset |= reset;
        let mut out: Vec<NvProcess> = by_pid.into_values().collect();
        out.sort_by_key(|p| p.pid);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_errors_are_1_9_15() {
        assert!(is_reset(&NvmlError::Uninitialized));
        assert!(is_reset(&NvmlError::DriverNotLoaded));
        assert!(is_reset(&NvmlError::GpuLost));
        assert!(!is_reset(&NvmlError::NotSupported));
        let mut reset = false;
        assert_eq!(ok::<u32>(Err(NvmlError::NotSupported), &mut reset), None);
        assert!(!reset);
        assert_eq!(ok::<u32>(Err(NvmlError::GpuLost), &mut reset), None);
        assert!(reset);
    }

    #[test]
    fn pstates() {
        assert_eq!(pstate_number(PerformanceState::Eight), Some(8));
        assert_eq!(pstate_number(PerformanceState::Unknown), None);
    }
}

//! Windows GPU performance-counter instance names. Kept apart from the PDH calls so they are tested
//! on every platform.
#![cfg_attr(
    not(windows),
    allow(dead_code, reason = "used by the Windows collector, tested everywhere")
)]

/// A parsed `pid_<pid>_luid_0x<hi>_0x<lo>_phys_<n>[_eng_<n>_engtype_<type>]` instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instance {
    pub pid: u32,
    pub luid: u64,
    pub phys: u32,
    /// `(engine index, normalised engine type)` for `\GPU Engine` instances.
    pub engine: Option<(u32, &'static str)>,
}

fn hex(s: &str) -> Option<u64> {
    let digits = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    u64::from_str_radix(digits, 16).ok()
}

/// `0x<hi>_0x<lo>` into one LUID value.
fn luid(hi: &str, lo: &str) -> Option<u64> {
    Some((hex(hi)? << 32) | (hex(lo)? & 0xffff_ffff))
}

pub fn parse_process_instance(name: &str) -> Option<Instance> {
    let rest = name.strip_prefix("pid_")?;
    let (pid, rest) = rest.split_once('_')?;
    let rest = rest.strip_prefix("luid_")?;
    let (hi, rest) = rest.split_once('_')?;
    let (lo, rest) = rest.split_once('_')?;
    let rest = rest.strip_prefix("phys_")?;
    let (phys, tail) = match rest.split_once('_') {
        Some((p, t)) => (p, Some(t)),
        None => (rest, None),
    };
    let engine = match tail {
        None => None,
        Some(t) => {
            let t = t.strip_prefix("eng_")?;
            let (idx, ty) = t.split_once('_')?;
            let ty = ty.strip_prefix("engtype_")?;
            Some((idx.parse().ok()?, normalise_engine(ty)))
        }
    };
    Some(Instance {
        pid: pid.parse().ok()?,
        luid: luid(hi, lo)?,
        phys: phys.parse().ok()?,
        engine,
    })
}

/// `luid_0x<hi>_0x<lo>_phys_<n>` from `\GPU Adapter Memory`.
pub fn parse_adapter_instance(name: &str) -> Option<(u64, u32)> {
    let rest = name.strip_prefix("luid_")?;
    let (hi, rest) = rest.split_once('_')?;
    let (lo, rest) = rest.split_once('_')?;
    let phys = rest.strip_prefix("phys_")?;
    Some((luid(hi, lo)?, phys.parse().ok()?))
}

/// Engine types as Task Manager groups them: 3d, compute, copy, decode, encode, other.
pub fn normalise_engine(t: &str) -> &'static str {
    let t = t.to_lowercase();
    if t.starts_with("3d") {
        "3d"
    } else if t.starts_with("compute") || t.starts_with("cuda") {
        "compute"
    } else if t.starts_with("copy") {
        "copy"
    } else if t.starts_with("videodecode") {
        "decode"
    } else if t.starts_with("videoencode") {
        "encode"
    } else {
        "other"
    }
}

/// (bus, device, function) from NVML's `00000000:03:00.0`, to match a WDDM adapter's address.
pub fn parse_bus_id(bus_id: &str) -> Option<(u32, u32, u32)> {
    let mut parts = bus_id.rsplit(':');
    let devfn = parts.next()?;
    let bus = parts.next()?;
    let (dev, func) = devfn.split_once('.')?;
    Some((
        u32::from_str_radix(bus, 16).ok()?,
        u32::from_str_radix(dev, 16).ok()?,
        u32::from_str_radix(func, 16).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_ids() {
        assert_eq!(parse_bus_id("00000000:03:00.0"), Some((3, 0, 0)));
        assert_eq!(parse_bus_id("0000:1A:1F.1"), Some((0x1a, 0x1f, 1)));
        assert_eq!(parse_bus_id("garbage"), None);
    }

    #[test]
    fn process_memory_instance() {
        let i = parse_process_instance("pid_1234_luid_0x00000000_0x0000F2A1_phys_0").unwrap();
        assert_eq!(
            i,
            Instance {
                pid: 1234,
                luid: 0xF2A1,
                phys: 0,
                engine: None
            }
        );
        let hi = parse_process_instance("pid_7_luid_0x00000001_0x80000000_phys_1").unwrap();
        assert_eq!(hi.luid, (1 << 32) | 0x8000_0000);
        assert_eq!(hi.phys, 1);
    }

    #[test]
    fn engine_instance() {
        let i = parse_process_instance(
            "pid_9876_luid_0x00000000_0x0000D1F3_phys_0_eng_3_engtype_VideoDecode",
        )
        .unwrap();
        assert_eq!(i.pid, 9876);
        assert_eq!(i.engine, Some((3, "decode")));
        let c = parse_process_instance("pid_1_luid_0x0_0x1_phys_0_eng_0_engtype_Cuda").unwrap();
        assert_eq!(c.engine, Some((0, "compute")));
        let g = parse_process_instance("pid_1_luid_0x0_0x1_phys_0_eng_1_engtype_3D").unwrap();
        assert_eq!(g.engine, Some((1, "3d")));
    }

    #[test]
    fn rejects_other_shapes() {
        assert_eq!(parse_process_instance("_Total"), None);
        assert_eq!(parse_process_instance("pid_x_luid_0x0_0x1_phys_0"), None);
        assert_eq!(parse_process_instance("pid_1_luid_00_0x1_phys_0"), None);
        assert_eq!(
            parse_process_instance("pid_1_luid_0x0_0x1_phys_0_junk"),
            None
        );
    }

    #[test]
    fn adapter_instance() {
        assert_eq!(
            parse_adapter_instance("luid_0x00000000_0x0000F2A1_phys_0"),
            Some((0xF2A1, 0))
        );
        assert_eq!(parse_adapter_instance("pid_1_luid_0x0_0x1_phys_0"), None);
    }

    #[test]
    fn engine_names() {
        assert_eq!(normalise_engine("3D"), "3d");
        assert_eq!(normalise_engine("Compute_0"), "compute");
        assert_eq!(normalise_engine("Copy"), "copy");
        assert_eq!(normalise_engine("VideoEncode"), "encode");
        assert_eq!(normalise_engine("Security"), "other");
    }
}

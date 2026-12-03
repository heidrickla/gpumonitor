//! Process details from `/proc`. Reading another user's maps or fds needs CAP_SYS_PTRACE and
//! CAP_DAC_READ_SEARCH (the service has them); without them those processes are access denied.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::OnceLock;

use crate::procinfo::{Identity, Listen, loopback_for, parse_passwd};

pub fn hostname() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "localhost".into())
}

fn boot_time_and_ticks() -> (Option<f64>, f64) {
    static CACHE: OnceLock<(Option<f64>, f64)> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let btime = fs::read_to_string("/proc/stat").ok().and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("btime "))
                .and_then(|v| v.trim().parse::<f64>().ok())
        });
        // SAFETY: sysconf has no preconditions.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        (btime, if ticks > 0 { ticks as f64 } else { 100.0 })
    })
}

/// (ppid, start ticks since boot) from `/proc/<pid>/stat`; the name field may hold spaces and ')'.
pub fn parse_stat(stat: &str) -> Option<(u32, u64)> {
    let after = &stat[stat.rfind(')')? + 1..];
    let fields: Vec<&str> = after.split_whitespace().collect();
    // fields[0] is field 3 (state); ppid is field 4, starttime field 22.
    Some((fields.get(1)?.parse().ok()?, fields.get(19)?.parse().ok()?))
}

pub fn split_cmdline(raw: &[u8]) -> Vec<String> {
    let mut args: Vec<String> = raw
        .split(|&b| b == 0)
        .map(|a| String::from_utf8_lossy(a).into_owned())
        .collect();
    while args.last().is_some_and(|a| a.is_empty()) {
        args.pop();
    }
    args
}

/// A process's display name: argv[0]'s base name, which is what `setproctitle` changes
/// (`VLLM::EngineCore`), else `comm`.
pub fn display_name(cmdline: &[String], comm: &str) -> String {
    cmdline
        .first()
        .map(|a| a.trim())
        .filter(|a| !a.is_empty())
        .map(|a| {
            // A title written over argv may carry its arguments after a space.
            let first = if cmdline.len() == 1 {
                a.split(' ').next().unwrap_or(a)
            } else {
                a
            };
            crate::detect::basename(first).to_string()
        })
        .unwrap_or_else(|| comm.to_string())
}

/// The process start time alone, to notice a reused pid cheaply.
pub fn start_time(pid: u32) -> Option<f64> {
    let (btime, ticks) = boot_time_and_ticks();
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, start) = parse_stat(&stat)?;
    Some(btime? + start as f64 / ticks)
}

/// The real uid from the `Uid:` line of `/proc/<pid>/status` (real, effective, saved, fs).
pub fn parse_status_uid(status: &str) -> Option<u32> {
    status
        .lines()
        .find_map(|l| l.strip_prefix("Uid:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// The user name owning a process: from `/etc/passwd`, or the numeric uid when it has no entry.
/// `None` when `/proc/<pid>/status` cannot be read.
fn owner(pid: u32) -> Option<String> {
    let uid = parse_status_uid(&fs::read_to_string(format!("/proc/{pid}/status")).ok()?)?;
    let name = fs::read_to_string("/etc/passwd")
        .ok()
        .and_then(|t| parse_passwd(&t).remove(&uid));
    Some(name.unwrap_or_else(|| uid.to_string()))
}

pub fn identity(pid: u32) -> Identity {
    let base = format!("/proc/{pid}");
    let comm = fs::read_to_string(format!("{base}/comm"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let cmdline = fs::read(format!("{base}/cmdline"))
        .map(|b| split_cmdline(&b))
        .unwrap_or_default();
    let exe = fs::read_link(format!("{base}/exe"))
        .ok()
        .map(|p| p.to_string_lossy().into_owned());
    let (btime, ticks) = boot_time_and_ticks();
    let stat = fs::read_to_string(format!("{base}/stat"))
        .ok()
        .and_then(|s| parse_stat(&s));
    let started_at = match (btime, stat) {
        (Some(b), Some((_, start))) => Some(b + start as f64 / ticks),
        _ => None,
    };
    Identity {
        pid,
        name: display_name(&cmdline, &comm),
        exe,
        access_denied: comm.is_empty() && cmdline.is_empty(),
        cmdline,
        started_at,
        ppid: stat.map(|(ppid, _)| ppid),
        user: owner(pid),
    }
}

/// Distinct file paths in `/proc/<pid>/maps`. An error means the maps could not be read.
pub fn mapped_files(pid: u32) -> io::Result<Vec<String>> {
    let maps = fs::read_to_string(format!("/proc/{pid}/maps"))?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for line in maps.lines() {
        // address perms offset dev inode path; the path may contain spaces.
        let mut rest = line;
        for _ in 0..5 {
            rest = rest.trim_start();
            rest = rest.split_once(' ').map_or("", |(_, r)| r);
        }
        let path = rest.trim_start();
        if !path.is_empty() && seen.insert(path) {
            out.push(path.to_string());
        }
    }
    Ok(out)
}

/// Parses `0100007F:1F90` (IPv4) or the 32-hex-digit IPv6 form of `/proc/net/tcp*`.
pub fn parse_net_addr(s: &str) -> Option<(IpAddr, u16)> {
    let (addr, port) = s.split_once(':')?;
    let port = u16::from_str_radix(port, 16).ok()?;
    let ip = match addr.len() {
        8 => IpAddr::V4(Ipv4Addr::from(
            u32::from_str_radix(addr, 16).ok()?.to_le_bytes(),
        )),
        32 => {
            let mut bytes = [0u8; 16];
            for i in 0..4 {
                let word = u32::from_str_radix(&addr[i * 8..i * 8 + 8], 16).ok()?;
                bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            IpAddr::V6(Ipv6Addr::from(bytes))
        }
        _ => return None,
    };
    Some((ip, port))
}

/// Socket inode to listening address from one `/proc/net/tcp*` table.
pub fn parse_listen_table(text: &str) -> HashMap<u64, (IpAddr, u16)> {
    let mut out = HashMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 10 || f[3] != "0A" {
            continue;
        }
        if let (Some(addr), Ok(inode)) = (parse_net_addr(f[1]), f[9].parse::<u64>()) {
            out.insert(inode, addr);
        }
    }
    out
}

/// Listening TCP ports of the given processes.
pub fn listeners(pids: &[u32]) -> HashMap<u32, Vec<Listen>> {
    let mut table = HashMap::new();
    for f in ["/proc/net/tcp", "/proc/net/tcp6"] {
        if let Ok(text) = fs::read_to_string(f) {
            table.extend(parse_listen_table(&text));
        }
    }
    let mut out = HashMap::new();
    for &pid in pids {
        let Ok(dir) = fs::read_dir(format!("/proc/{pid}/fd")) else {
            continue;
        };
        let mut ports: Vec<Listen> = Vec::new();
        for entry in dir.flatten() {
            let Ok(link) = fs::read_link(entry.path()) else {
                continue;
            };
            let link = link.to_string_lossy();
            let Some(inode) = link
                .strip_prefix("socket:[")
                .and_then(|r| r.strip_suffix(']'))
                .and_then(|n| n.parse::<u64>().ok())
            else {
                continue;
            };
            if let Some(&(ip, port)) = table.get(&inode) {
                let l = Listen {
                    port,
                    loopback: loopback_for(ip),
                };
                if !ports.contains(&l) {
                    ports.push(l);
                }
            }
        }
        ports.sort_by_key(|l| l.port);
        out.insert(pid, ports);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_with_odd_names() {
        let stat = "380923 (llama-server) S 3853369 380923 1 0 -1 4194560 1 0 0 0 1 2 0 0 20 0 9 0 98765 1 2";
        assert_eq!(parse_stat(stat), Some((3853369, 98765)));
        let odd = "5 (a) b) R 4 5 5 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 777 0 0";
        assert_eq!(parse_stat(odd), Some((4, 777)));
    }

    #[test]
    fn status_uid() {
        let status = "Name:\tbash\nUmask:\t0022\nUid:\t1000\t1001\t1002\t1003\nGid:\t5\t5\t5\t5\n";
        assert_eq!(parse_status_uid(status), Some(1000));
        assert_eq!(parse_status_uid("Name:\tx\n"), None);
        assert_eq!(parse_status_uid("Uid:\tabc\n"), None);
    }

    #[test]
    fn cmdlines_and_names() {
        let c = split_cmdline(b"/bin/llama-server\0-m\0/m/a.gguf\0");
        assert_eq!(c, vec!["/bin/llama-server", "-m", "/m/a.gguf"]);
        assert_eq!(display_name(&c, "llama-server"), "llama-server");
        let title = split_cmdline(b"VLLM::EngineCore\0\0\0");
        assert_eq!(display_name(&title, "VLLM::EngineCor"), "VLLM::EngineCore");
        assert_eq!(display_name(&[], "kworker"), "kworker");
    }

    #[test]
    fn chrome_rewritten_gpu_title() {
        let cmdline = split_cmdline(b"/opt/google/chrome/chrome --type=gpu-process --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=123\0");
        let name = display_name(&cmdline, "chrome");
        assert_eq!(name, "chrome");
        assert_eq!(
            crate::classify::classify(&crate::classify::ClassInput {
                name: &name,
                runtimes: &[],
                model_kinds: &[],
                has_models: false,
                vllm: None,
                engines: &Default::default(),
            }),
            "browser"
        );
    }

    #[test]
    fn electron_rewritten_gpu_title() {
        let cmdline = split_cmdline(b"/usr/lib/chat-app/chat-app --type=gpu-process --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=123\0");
        assert_eq!(display_name(&cmdline, "Chat App"), "chat-app");
    }

    #[test]
    fn spaces_in_executable_with_separate_arguments() {
        let cmdline = split_cmdline(b"/opt/Some App/Some App\0--type=gpu-process\0");
        assert_eq!(display_name(&cmdline, "Some App"), "Some App");
    }

    #[test]
    fn net_tables() {
        assert_eq!(
            parse_net_addr("0100007F:1FC1"),
            Some((IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 8129))
        );
        assert_eq!(
            parse_net_addr("00000000000000000000000001000000:0050"),
            Some((IpAddr::V6(Ipv6Addr::LOCALHOST), 80))
        );
        let table = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:1FC1 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 4242 1 0
   1: 0100007F:1FC1 0100007F:9C40 01 00000000:00000000 00:00000000 00000000  1000        0 4243 1 0";
        let t = parse_listen_table(table);
        assert_eq!(t.len(), 1);
        assert_eq!(t[&4242].1, 8129);
    }

    #[test]
    fn own_process_reads() {
        let me = std::process::id();
        let id = identity(me);
        assert!(!id.access_denied);
        assert!(id.started_at.is_some());
        assert!(id.ppid.is_some());
        assert!(id.user.is_some_and(|u| !u.is_empty()));
        assert!(!mapped_files(me).unwrap().is_empty());
    }
}

//! Process identity, mapped files and listening ports, with one implementation per platform.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Identity {
    pub pid: u32,
    pub name: String,
    pub exe: Option<String>,
    pub cmdline: Vec<String>,
    /// Unix seconds; with the pid it tells a reused pid apart.
    pub started_at: Option<f64>,
    pub ppid: Option<u32>,
    /// The owning account; `None` when it could not be read.
    pub user: Option<String>,
    /// The process could not be opened to read its identity.
    pub access_denied: bool,
}

/// uid to user name from the text of `/etc/passwd`. The first entry for a uid wins, as `getpwuid`
/// does; comment, blank and malformed lines are skipped.
#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, reason = "used by the Linux reader, tested everywhere")
)]
pub fn parse_passwd(text: &str) -> std::collections::HashMap<u32, String> {
    let mut out = std::collections::HashMap::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // name:password:uid:gid:gecos:home:shell
        let mut f = line.split(':');
        let (Some(name), Some(_), Some(uid)) = (f.next(), f.next(), f.next()) else {
            continue;
        };
        if let (false, Ok(uid)) = (name.is_empty(), uid.parse::<u32>()) {
            out.entry(uid).or_insert_with(|| name.to_string());
        }
    }
    out
}

/// A listening TCP port and the local address a probe would use to reach it, when that address is
/// loopback (a server bound only to another interface is never probed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listen {
    pub port: u16,
    pub loopback: Option<String>,
}

/// The loopback address that reaches a listener bound to `addr`.
pub fn loopback_for(addr: std::net::IpAddr) -> Option<String> {
    use std::net::IpAddr;
    match addr {
        IpAddr::V4(a) if a.is_unspecified() => Some("127.0.0.1".into()),
        IpAddr::V4(a) if a.is_loopback() => Some(a.to_string()),
        IpAddr::V6(a) if a.is_unspecified() || a.is_loopback() => Some("[::1]".into()),
        IpAddr::V6(a) => a
            .to_ipv4_mapped()
            .and_then(|v4| loopback_for(IpAddr::V4(v4))),
        IpAddr::V4(_) => None,
    }
}

/// Splits a Windows command line the way `CommandLineToArgvW` does: argv[0] ends at the first space
/// or closing quote; later, 2n backslashes before a quote give n and toggle quoting, 2n+1 give n and a
/// literal quote, and `""` inside quotes is a literal quote.
#[cfg_attr(
    not(windows),
    allow(dead_code, reason = "used by the Windows reader, tested everywhere")
)]
pub fn split_windows_cmdline(line: &str) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut args = Vec::new();
    let mut i = 0;
    // argv[0]
    let mut first = String::new();
    if chars.first() == Some(&'"') {
        i = 1;
        while i < chars.len() && chars[i] != '"' {
            first.push(chars[i]);
            i += 1;
        }
        i += 1;
    } else {
        while i < chars.len() && !chars[i].is_whitespace() {
            first.push(chars[i]);
            i += 1;
        }
    }
    if !chars.is_empty() {
        args.push(first);
    }
    loop {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let mut arg = String::new();
        let mut quoted = false;
        while i < chars.len() {
            let c = chars[i];
            if c == '\\' {
                let start = i;
                while i < chars.len() && chars[i] == '\\' {
                    i += 1;
                }
                let n = i - start;
                if i < chars.len() && chars[i] == '"' {
                    arg.extend(std::iter::repeat_n('\\', n / 2));
                    if n % 2 == 1 {
                        arg.push('"');
                        i += 1;
                    }
                } else {
                    arg.extend(std::iter::repeat_n('\\', n));
                }
                continue;
            }
            if c == '"' {
                if quoted && chars.get(i + 1) == Some(&'"') {
                    arg.push('"');
                    i += 2;
                    continue;
                }
                quoted = !quoted;
                i += 1;
                continue;
            }
            if c.is_whitespace() && !quoted {
                break;
            }
            arg.push(c);
            i += 1;
        }
        args.push(arg);
    }
    args
}

#[cfg(target_os = "linux")]
pub use crate::proc_linux::{hostname, identity, listeners, mapped_files, start_time};
#[cfg(windows)]
pub use crate::proc_windows::{hostname, identity, listeners, mapped_files, start_time};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    #[test]
    fn windows_command_lines() {
        assert_eq!(
            split_windows_cmdline(
                r#""C:\Program Files\llama\llama-server.exe" -m "D:\m\a b.gguf" --api-key k"#
            ),
            vec![
                r"C:\Program Files\llama\llama-server.exe",
                "-m",
                r"D:\m\a b.gguf",
                "--api-key",
                "k"
            ]
        );
        assert_eq!(
            split_windows_cmdline(r#"a.exe C:\dir\ "x\"y" \\\"z "q""r" e\\"#),
            vec!["a.exe", r"C:\dir\", r#"x"y"#, r#"\"z"#, r#"q"r"#, r"e\\"]
        );
        assert!(split_windows_cmdline("").is_empty());
    }

    #[test]
    fn passwd_lines() {
        let text = "# comment\n\
root:x:0:0:root:/root:/bin/bash\n\
\n\
svc-llm:x:1000:1000:Service,,,:/home/svc-llm:/bin/bash\n\
badline\n\
:x:5:5::/:\n\
notnum:x:abc:1::/:\n\
alias:x:1000:1000::/home/alias:/bin/sh\n\
nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n\
short:x\n";
        let m = parse_passwd(text);
        assert_eq!(m.get(&0).map(String::as_str), Some("root"));
        // The first entry for a uid wins.
        assert_eq!(m.get(&1000).map(String::as_str), Some("svc-llm"));
        assert_eq!(m.get(&65534).map(String::as_str), Some("nobody"));
        assert_eq!(m.len(), 3);
        assert!(parse_passwd("").is_empty());
    }

    #[test]
    fn loopback_addresses() {
        assert_eq!(
            loopback_for(IpAddr::V4(Ipv4Addr::UNSPECIFIED)).as_deref(),
            Some("127.0.0.1")
        );
        assert_eq!(
            loopback_for(IpAddr::V4(Ipv4Addr::new(127, 0, 1, 1))).as_deref(),
            Some("127.0.1.1")
        );
        assert_eq!(loopback_for(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))), None);
        assert_eq!(
            loopback_for(IpAddr::V6(Ipv6Addr::UNSPECIFIED)).as_deref(),
            Some("[::1]")
        );
        assert_eq!(
            loopback_for(IpAddr::V6(Ipv4Addr::new(127, 0, 0, 1).to_ipv6_mapped())).as_deref(),
            Some("127.0.0.1")
        );
    }
}

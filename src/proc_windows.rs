//! Process details through Win32: image name, command line, start time, mapped files and listening
//! ports. A process that cannot be opened is marked access denied, never guessed.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::OnceLock;

use windows::Wdk::System::Threading::{NtQueryInformationProcess, ProcessCommandLineInformation};
use windows::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, UNICODE_STRING};
use windows::Win32::NetworkManagement::IpHelper::{
    GetExtendedTcpTable, MIB_TCP6ROW_OWNER_PID, MIB_TCPROW_OWNER_PID, TCP_TABLE_OWNER_PID_LISTENER,
};
use windows::Win32::Networking::WinSock::{AF_INET, AF_INET6};
use windows::Win32::Security::{
    GetTokenInformation, LookupAccountSidW, SID_NAME_USE, TOKEN_QUERY, TOKEN_USER, TokenUser,
};
use windows::Win32::Storage::FileSystem::QueryDosDeviceW;
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Memory::{
    MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQueryEx,
};
use windows::Win32::System::ProcessStatus::GetMappedFileNameW;
use windows::Win32::System::Threading::{
    GetProcessTimes, OpenProcess, OpenProcessToken, PROCESS_ACCESS_RIGHTS, PROCESS_NAME_WIN32,
    PROCESS_QUERY_INFORMATION, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ,
    QueryFullProcessImageNameW,
};
use windows::core::{PCWSTR, PWSTR};

use crate::procinfo::{Identity, Listen, loopback_for, split_windows_cmdline};

/// An open process handle, closed on drop.
struct Proc(HANDLE);

impl Proc {
    fn open(pid: u32, access: PROCESS_ACCESS_RIGHTS) -> Option<Proc> {
        // SAFETY: OpenProcess has no memory preconditions; the handle is closed in Drop.
        unsafe { OpenProcess(access, false, pid) }.ok().map(Proc)
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        // SAFETY: the handle came from OpenProcess and is closed once.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

pub fn hostname() -> String {
    std::env::var("COMPUTERNAME").unwrap_or_else(|_| "localhost".into())
}

fn wide_to_string(buf: &[u16]) -> String {
    String::from_utf16_lossy(buf)
}

fn filetime_to_unix(ft: FILETIME) -> Option<f64> {
    let ticks = (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
    if ticks == 0 {
        return None;
    }
    Some(ticks as f64 / 1e7 - 11_644_473_600.0)
}

fn process_start(h: &Proc) -> Option<f64> {
    let (mut create, mut exit, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: all four out-pointers are valid FILETIMEs.
    unsafe { GetProcessTimes(h.0, &mut create, &mut exit, &mut kernel, &mut user) }.ok()?;
    filetime_to_unix(create)
}

/// `DOMAIN\user` of the token owner. `None` when the token cannot be opened (a protected or
/// elevated process seen from an unelevated one) or the SID has no account name.
fn owner(h: &Proc) -> Option<String> {
    let mut token = HANDLE::default();
    // SAFETY: h.0 is an open process handle; token is a valid out-pointer and is closed below.
    unsafe { OpenProcessToken(h.0, TOKEN_QUERY, &mut token) }.ok()?;
    let token = Proc(token);
    let mut needed = 0u32;
    // The first call reports the size; it fails with a length mismatch by design.
    // SAFETY: a null buffer of length 0 is allowed; needed is a valid out-pointer.
    let _ = unsafe { GetTokenInformation(token.0, TokenUser, None, 0, &mut needed) };
    if (needed as usize) < size_of::<TOKEN_USER>() {
        return None;
    }
    let mut buf = vec![0u64; (needed as usize).div_ceil(8)];
    // SAFETY: buf is at least `needed` bytes and 8-byte aligned for TOKEN_USER.
    unsafe {
        GetTokenInformation(
            token.0,
            TokenUser,
            Some(buf.as_mut_ptr().cast::<c_void>()),
            needed,
            &mut needed,
        )
    }
    .ok()?;
    // SAFETY: on success the buffer starts with a TOKEN_USER whose SID points inside it.
    let sid = unsafe { (*buf.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    let (mut name_len, mut domain_len) = (256u32, 256u32);
    let mut name = vec![0u16; name_len as usize];
    let mut domain = vec![0u16; domain_len as usize];
    let mut sid_use = SID_NAME_USE::default();
    // SAFETY: both buffers hold the lengths passed; the SID stays valid while buf lives.
    unsafe {
        LookupAccountSidW(
            PCWSTR::null(),
            sid,
            Some(PWSTR(name.as_mut_ptr())),
            &mut name_len,
            Some(PWSTR(domain.as_mut_ptr())),
            &mut domain_len,
            &mut sid_use,
        )
    }
    .ok()?;
    let name = wide_to_string(&name[..name_len as usize]);
    let domain = wide_to_string(&domain[..domain_len as usize]);
    Some(if domain.is_empty() {
        name
    } else {
        format!("{domain}\\{name}")
    })
}

pub fn start_time(pid: u32) -> Option<f64> {
    process_start(&Proc::open(pid, PROCESS_QUERY_LIMITED_INFORMATION)?)
}

fn image_path(h: &Proc) -> Option<String> {
    let mut buf = vec![0u16; 32768];
    let mut len = buf.len() as u32;
    // SAFETY: buf holds len u16s; len is updated to the written length.
    unsafe {
        QueryFullProcessImageNameW(h.0, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
    }
    .ok()?;
    Some(wide_to_string(&buf[..len as usize]))
}

fn command_line(h: &Proc) -> Option<String> {
    let mut needed = 0u32;
    // The first call reports the size; it fails with a length mismatch by design.
    // SAFETY: a null buffer of length 0 is allowed; needed is a valid out-pointer.
    let _ = unsafe {
        NtQueryInformationProcess(
            h.0,
            ProcessCommandLineInformation,
            std::ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    if (needed as usize) < size_of::<UNICODE_STRING>() {
        return None;
    }
    let mut buf = vec![0u64; (needed as usize).div_ceil(8)];
    // SAFETY: buf is at least `needed` bytes and 8-byte aligned for UNICODE_STRING.
    let status = unsafe {
        NtQueryInformationProcess(
            h.0,
            ProcessCommandLineInformation,
            buf.as_mut_ptr().cast::<c_void>(),
            needed,
            &mut needed,
        )
    };
    if status.is_err() {
        return None;
    }
    // SAFETY: on success the buffer starts with a UNICODE_STRING whose Buffer points inside it.
    unsafe {
        let us = &*buf.as_ptr().cast::<UNICODE_STRING>();
        if us.Buffer.is_null() {
            return None;
        }
        let chars = std::slice::from_raw_parts(us.Buffer.0, usize::from(us.Length) / 2);
        Some(wide_to_string(chars))
    }
}

/// pid to (exe file name, parent pid) for every process.
fn process_table() -> HashMap<u32, (String, u32)> {
    let mut out = HashMap::new();
    // SAFETY: the snapshot handle is closed below; entry.dwSize is set as the API requires.
    unsafe {
        let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return out;
        };
        let mut entry = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut more = Process32FirstW(snap, &mut entry).is_ok();
        while more {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            out.insert(
                entry.th32ProcessID,
                (
                    wide_to_string(&entry.szExeFile[..len]),
                    entry.th32ParentProcessID,
                ),
            );
            more = Process32NextW(snap, &mut entry).is_ok();
        }
        let _ = CloseHandle(snap);
    }
    out
}

pub fn identity(pid: u32) -> Identity {
    let table_entry = process_table().remove(&pid);
    let mut id = Identity {
        pid,
        name: match pid {
            0 => "System Idle".into(),
            4 => "System".into(),
            _ => table_entry
                .as_ref()
                .map(|(n, _)| n.clone())
                .unwrap_or_else(|| format!("pid {pid}")),
        },
        ppid: table_entry.map(|(_, p)| p),
        ..Identity::default()
    };
    let Some(h) = Proc::open(pid, PROCESS_QUERY_LIMITED_INFORMATION) else {
        id.access_denied = true;
        return id;
    };
    id.exe = image_path(&h);
    id.started_at = process_start(&h);
    id.user = owner(&h);
    id.cmdline = command_line(&h)
        .map(|c| split_windows_cmdline(&c))
        .unwrap_or_default();
    id
}

/// `\Device\HarddiskVolume3` to `C:` for every drive letter.
fn dos_devices() -> &'static Vec<(String, String)> {
    static MAP: OnceLock<Vec<(String, String)>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut out = Vec::new();
        for letter in b'A'..=b'Z' {
            let drive = format!("{}:", letter as char);
            let wide: Vec<u16> = drive.encode_utf16().chain(Some(0)).collect();
            let mut buf = vec![0u16; 1024];
            // SAFETY: wide is NUL-terminated and buf is writable.
            let n =
                unsafe { QueryDosDeviceW(windows::core::PCWSTR(wide.as_ptr()), Some(&mut buf)) };
            if n > 0 {
                let end = buf.iter().position(|&c| c == 0).unwrap_or(n as usize);
                out.push((wide_to_string(&buf[..end]), drive));
            }
        }
        out
    })
}

fn to_dos_path(device_path: &str) -> String {
    for (device, drive) in dos_devices() {
        if let Some(rest) = device_path.strip_prefix(device.as_str()) {
            if rest.starts_with('\\') {
                return format!("{drive}{rest}");
            }
        }
    }
    device_path.to_string()
}

/// Files mapped into the process (images and file mappings), from VirtualQueryEx and
/// GetMappedFileNameW. An error means the process could not be opened.
pub fn mapped_files(pid: u32) -> io::Result<Vec<String>> {
    let h = Proc::open(pid, PROCESS_QUERY_INFORMATION | PROCESS_VM_READ)
        .ok_or_else(|| io::Error::from(io::ErrorKind::PermissionDenied))?;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut addr: usize = 0;
    let mut buf = vec![0u16; 1024];
    loop {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: mbi is a valid out-struct of the given size.
        let n = unsafe {
            VirtualQueryEx(
                h.0,
                Some(addr as *const c_void),
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 || mbi.RegionSize == 0 {
            break;
        }
        let first_of_allocation = mbi.BaseAddress == mbi.AllocationBase;
        if first_of_allocation && (mbi.Type == MEM_IMAGE || mbi.Type == MEM_MAPPED) {
            // SAFETY: buf is writable; the address is only used as a lookup key.
            let len = unsafe { GetMappedFileNameW(h.0, mbi.BaseAddress, &mut buf) } as usize;
            if len > 0 {
                let path = to_dos_path(&wide_to_string(&buf[..len]));
                if seen.insert(path.clone()) {
                    out.push(path);
                }
            }
        }
        match (mbi.BaseAddress as usize).checked_add(mbi.RegionSize) {
            Some(next) if next > addr => addr = next,
            _ => break,
        }
    }
    Ok(out)
}

fn tcp_table(family: u32) -> Vec<u8> {
    let mut size = 0u32;
    // SAFETY: a None buffer queries the size.
    unsafe {
        let _ = GetExtendedTcpTable(
            None,
            &mut size,
            false,
            family,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        );
    }
    if size == 0 {
        return Vec::new();
    }
    // Rows can be added between the calls; leave room.
    size += 4096;
    let mut buf = vec![0u64; (size as usize).div_ceil(8)];
    // SAFETY: buf holds `size` bytes, 8-byte aligned.
    let rc = unsafe {
        GetExtendedTcpTable(
            Some(buf.as_mut_ptr().cast::<c_void>()),
            &mut size,
            false,
            family,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        )
    };
    if rc != 0 {
        return Vec::new();
    }
    let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_ne_bytes()).collect();
    bytes[..size as usize].to_vec()
}

/// Rows of a MIB_TCP(6)TABLE_OWNER_PID: a u32 count, then rows aligned to 4 bytes.
fn rows<T: Copy>(table: &[u8]) -> Vec<T> {
    if table.len() < 4 {
        return Vec::new();
    }
    let n = u32::from_ne_bytes([table[0], table[1], table[2], table[3]]) as usize;
    let row = size_of::<T>();
    (0..n)
        .filter_map(|i| {
            let start = 4 + i * row;
            let bytes = table.get(start..start + row)?;
            // SAFETY: T is a plain C row struct and bytes holds exactly one row.
            Some(unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) })
        })
        .collect()
}

pub fn listeners(pids: &[u32]) -> HashMap<u32, Vec<Listen>> {
    let mut out: HashMap<u32, Vec<Listen>> = pids.iter().map(|&p| (p, Vec::new())).collect();
    let mut add = |pid: u32, ip: IpAddr, port_be: u32| {
        if let Some(list) = out.get_mut(&pid) {
            let l = Listen {
                port: u16::from_be((port_be & 0xffff) as u16),
                loopback: loopback_for(ip),
            };
            if !list.contains(&l) {
                list.push(l);
            }
        }
    };
    for r in rows::<MIB_TCPROW_OWNER_PID>(&tcp_table(u32::from(AF_INET.0))) {
        let ip = IpAddr::V4(Ipv4Addr::from(r.dwLocalAddr.to_ne_bytes()));
        add(r.dwOwningPid, ip, r.dwLocalPort);
    }
    for r in rows::<MIB_TCP6ROW_OWNER_PID>(&tcp_table(u32::from(AF_INET6.0))) {
        let ip = IpAddr::V6(Ipv6Addr::from(r.ucLocalAddr));
        add(r.dwOwningPid, ip, r.dwLocalPort);
    }
    for list in out.values_mut() {
        list.sort_by_key(|l| l.port);
    }
    out
}

use std::collections::HashSet;
use std::process::{Command, Stdio};

use crate::discovery::nvml::{decode_throttle_reasons, infer_revision};
use crate::models::{ClusterTopology, GpuTelemetry, HostTopology, MdnsAdvertisement};

/// Single-roundtrip remote probe collecting hostname, `nvidia-smi` GPU metrics (with fallback
/// to legacy `clocks_throttle_reasons.active`), `/proc/meminfo` (for unified-memory GPUs like
/// GB10 where NVML reports `[N/A]` VRAM), and active compute apps for Flare GPU attribution.
const REMOTE_TELEMETRY_CMD: &str = "\
hostname 2>/dev/null || echo remote; \
echo '---GPU---'; \
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits 2>/dev/null \
|| nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null \
|| nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null; \
echo '---MEM---'; \
awk '/^MemTotal:|^MemAvailable:/{print $1,$2}' /proc/meminfo 2>/dev/null; \
echo '---PROC---'; \
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>/dev/null || true";

/// Builds ordered candidate SSH destinations for a remote Flare instance.
///
/// - If `explicit_ssh_host` is provided, uses only that destination (supporting `user@host` or
///   any `~/.ssh/config` alias).
/// - Otherwise derives candidates from mDNS `srv_target` (short hostname first so `~/.ssh/config`
///   aliases match cleanly) and the URL's host/IP, applying `ssh_user` if specified.
pub fn candidate_ssh_targets(
    base_url: &str,
    mdns: Option<&MdnsAdvertisement>,
    explicit_ssh_host: Option<&str>,
    ssh_user: Option<&str>,
) -> Vec<String> {
    if let Some(explicit) = explicit_ssh_host
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return vec![apply_user(explicit, ssh_user)];
    }

    let mut targets = Vec::new();
    let mut push_unique = |raw: String| {
        let formatted = apply_user(&raw, ssh_user);
        if !formatted.is_empty() && !targets.contains(&formatted) {
            targets.push(formatted);
        }
    };

    if let Some(adv) = mdns {
        let srv = adv.srv_target.trim().trim_end_matches('.');
        if !srv.is_empty() {
            // Try short hostname first (e.g. `spark2` from `spark2.local`) so `~/.ssh/config`
            // entries with custom User/IdentityFile match before falling back to raw IP.
            if let Some(short) = srv.strip_suffix(".local")
                && !short.is_empty()
            {
                push_unique(short.to_string());
            }
            push_unique(srv.to_string());
        }
    }

    if let Some(host) = extract_url_host(base_url) {
        push_unique(host);
    }

    targets
}

fn apply_user(host: &str, ssh_user: Option<&str>) -> String {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed.contains('@') {
        return trimmed.to_string();
    }
    match ssh_user.map(str::trim).filter(|u| !u.is_empty()) {
        Some(u) => format!("{u}@{trimmed}"),
        None => trimmed.to_string(),
    }
}

pub fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let authority = rest.split('/').next()?.trim();
    if authority.is_empty() {
        return None;
    }
    // Strip optional userinfo@
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    if hostport.starts_with('[') {
        // IPv6 literal: [::1]:8000
        let end = hostport.find(']')?;
        let inner = &hostport[1..end];
        (!inner.is_empty()).then(|| inner.to_string())
    } else {
        let host = hostport.split(':').next()?;
        (!host.is_empty()).then(|| host.to_string())
    }
}

/// Probes candidate SSH targets in order and returns the first working `(ssh_target, topology)`.
pub fn probe_remote_topology(targets: &[String]) -> Option<(String, ClusterTopology)> {
    for target in targets {
        if let Ok(topo) = sample_remote_topology(target)
            && !topo.hosts.is_empty()
            && topo.hosts.iter().any(|h| !h.gpus.is_empty())
        {
            return Some((target.clone(), topo));
        }
    }
    None
}

/// Ensures a persistent OpenSSH ControlMaster socket exists for `ssh_target`.
///
/// Crucially, all stdio handles are directed to `/dev/null` so the backgrounded master daemon
/// (`-f -N -o ControlPersist=60`) never inherits stdout/stderr pipes from subsequent `.output()`
/// calls (which would otherwise block for 60s waiting on pipe EOF).
fn ensure_control_master(ssh_target: &str) -> bool {
    let check = Command::new("ssh")
        .args([
            "-n",
            "-O",
            "check",
            "-o",
            "ControlPath=/tmp/astrolabe-ssh-%C",
            "-o",
            "LogLevel=ERROR",
            ssh_target,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if check.is_ok_and(|s| s.success()) {
        return true;
    }

    Command::new("ssh")
        .args([
            "-n",
            "-f",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=2",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ControlMaster=yes",
            "-o",
            "ControlPersist=60",
            "-o",
            "ControlPath=/tmp/astrolabe-ssh-%C",
            "-o",
            "LogLevel=ERROR",
            ssh_target,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Queries GPU telemetry from a remote host over SSH using OpenSSH ControlMaster multiplexing
/// (`BatchMode=yes`, `ConnectTimeout=2`, stdin `/dev/null` so it never blocks or steals TUI input).
pub fn sample_remote_topology(ssh_target: &str) -> Result<ClusterTopology, String> {
    let has_master = ensure_control_master(ssh_target);
    let mut cmd = Command::new("ssh");
    cmd.args([
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=2",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ControlMaster=no",
        "-o",
        "LogLevel=ERROR",
    ]);
    if has_master {
        cmd.args(["-o", "ControlPath=/tmp/astrolabe-ssh-%C"]);
    }
    let output = cmd
        .arg(ssh_target)
        .arg(REMOTE_TELEMETRY_CMD)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to spawn ssh: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("ssh {ssh_target} exited with {}", output.status)
        } else {
            format!("ssh {ssh_target}: {stderr}")
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_remote_telemetry(&stdout, ssh_target)
}

pub(crate) fn parse_remote_telemetry(
    raw: &str,
    ssh_target: &str,
) -> Result<ClusterTopology, String> {
    let mut section = "HOST";
    let mut remote_host = String::new();
    let mut gpu_lines: Vec<&str> = Vec::new();
    let mut mem_total_bytes = 0u64;
    let mut mem_avail_bytes = 0u64;
    let mut flare_gpu_uuids: HashSet<String> = HashSet::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "---GPU---" => {
                section = "GPU";
                continue;
            }
            "---MEM---" => {
                section = "MEM";
                continue;
            }
            "---PROC---" => {
                section = "PROC";
                continue;
            }
            _ => {}
        }

        match section {
            "HOST" => {
                if remote_host.is_empty() {
                    remote_host = trimmed.to_string();
                }
            }
            "GPU" => gpu_lines.push(trimmed),
            "MEM" => {
                let mut parts = trimmed.split_whitespace();
                let key = parts.next().unwrap_or("");
                let val_kib = parts
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                if key == "MemTotal:" {
                    mem_total_bytes = val_kib.saturating_mul(1024);
                } else if key == "MemAvailable:" {
                    mem_avail_bytes = val_kib.saturating_mul(1024);
                }
            }
            "PROC" => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
                if cols.len() >= 3 {
                    let uuid = cols[0];
                    let proc_name = cols[2].to_ascii_lowercase();
                    if proc_name.contains("flare") || proc_name.contains("helios") {
                        flare_gpu_uuids.insert(uuid.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    if remote_host.is_empty() {
        remote_host = ssh_target
            .rsplit('@')
            .next()
            .unwrap_or(ssh_target)
            .to_string();
    }

    let mut gpus = Vec::new();
    for line in gpu_lines {
        if let Some(gpu) = parse_nvidia_smi_csv_line(
            line,
            &remote_host,
            mem_total_bytes,
            mem_avail_bytes,
            &flare_gpu_uuids,
        ) {
            gpus.push(gpu);
        }
    }

    if gpus.is_empty() {
        return Err(format!("no nvidia-smi GPUs parsed from {ssh_target}"));
    }

    // If compute-app query didn't match a named `flare`/`helios` process (e.g., container or
    // non-root host visibility), treat all GPUs on the remote serving box as active so live
    // telemetry cards and Discord summaries populate cleanly.
    if !gpus.iter().any(|g| g.used_by_flare) {
        for g in &mut gpus {
            g.used_by_flare = true;
        }
    }

    Ok(ClusterTopology {
        mode: "ssh-nvml".into(),
        cluster_name: None,
        group_name: None,
        group_id: None,
        hosts: vec![HostTopology {
            host: remote_host,
            address: Some(ssh_target.to_string()),
            source: "ssh-nvml".into(),
            reachable: true,
            error: None,
            gpus,
        }],
    })
}

fn parse_nvidia_smi_csv_line(
    line: &str,
    remote_host: &str,
    host_mem_total: u64,
    host_mem_avail: u64,
    flare_uuids: &HashSet<String>,
) -> Option<GpuTelemetry> {
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    // 13 columns with compute_cap, or 12 columns in legacy fallback without compute_cap
    let (has_cap, offset) = if cols.len() >= 13 {
        (true, 1usize)
    } else if cols.len() >= 12 {
        (false, 0usize)
    } else {
        return None;
    };

    let index: u32 = cols[0].parse().ok()?;
    let uuid = cols[1].to_string();
    let name = cols[2].to_string();
    let revision = if has_cap {
        let mut cap_parts = cols[3].split('.');
        let major = cap_parts.next().and_then(|v| v.parse::<i32>().ok());
        let minor = cap_parts.next().and_then(|v| v.parse::<i32>().ok());
        match (major, minor) {
            (Some(maj), Some(min)) => infer_revision(&name, maj, min),
            _ => infer_revision_from_name(&name),
        }
    } else {
        infer_revision_from_name(&name)
    };

    let mem_total_mib = parse_opt_f64(cols[3 + offset]);
    let mem_free_mib = parse_opt_f64(cols[4 + offset]);
    let (memory_total_bytes, memory_free_bytes) = match (mem_total_mib, mem_free_mib) {
        (Some(tot), Some(free)) if tot > 0.0 => (
            (tot * 1024.0 * 1024.0).round() as u64,
            (free * 1024.0 * 1024.0).round() as u64,
        ),
        _ => (host_mem_total, host_mem_avail),
    };

    let utilization_pct = parse_opt_f64(cols[5 + offset]).map(|v| v.round() as u32);
    let memory_utilization_pct = parse_opt_f64(cols[6 + offset]).map(|v| v.round() as u32);
    let temperature_c = parse_opt_f64(cols[7 + offset]).map(|v| v.round() as u32);
    let clock_mhz = parse_opt_f64(cols[8 + offset]).map(|v| v.round() as u32);
    let max_clock_mhz = parse_opt_f64(cols[9 + offset]).map(|v| v.round() as u32);
    let power_watts = parse_opt_f64(cols[10 + offset]);
    let throttle_reasons = parse_hex_mask(cols[11 + offset])
        .map(decode_throttle_reasons)
        .unwrap_or_default();

    let used_by_flare = flare_uuids.contains(&uuid);

    Some(GpuTelemetry {
        host: remote_host.to_string(),
        index,
        uuid,
        name,
        revision,
        memory_total_bytes,
        memory_free_bytes,
        utilization_pct,
        memory_utilization_pct,
        temperature_c,
        clock_mhz,
        max_clock_mhz,
        power_watts,
        throttle_reasons,
        used_by_flare,
        orbit_group: None,
        orbit_rank: None,
    })
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("n/a") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_hex_mask(s: &str) -> Option<u64> {
    let t = s.trim();
    let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn infer_revision_from_name(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("gb10") || lower.contains("spark") {
        "gb10".into()
    } else if lower.contains("gb300") {
        "gb300".into()
    } else if lower.contains("5090") || lower.contains("rtx pro 6000") {
        "gb202".into()
    } else if lower.contains("b200") || lower.contains("gb200") || lower.contains("b100") {
        "sm100".into()
    } else if lower.contains("h100") || lower.contains("h200") {
        "sm90".into()
    } else if lower.contains("4090") || lower.contains("l40") {
        "sm89".into()
    } else if lower.contains("a100") {
        "sm80".into()
    } else {
        "unknown".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gb10_unified_memory_and_float_temp() {
        let raw = "\
spark-b
---GPU---
0, GPU-e45aa375-2474-564a-b692-53bbf326ee08, NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU), 12.1, [N/A], [N/A], 64, 12, 54.59, 2340, 3003, 44.80, 0x0000000000000004
---MEM---
MemTotal: 126029516
MemAvailable: 52000000
---PROC---
GPU-e45aa375-2474-564a-b692-53bbf326ee08, 4210, /usr/local/bin/flare
";
        let topo = parse_remote_telemetry(raw, "spark-b").unwrap();
        assert_eq!(topo.mode, "ssh-nvml");
        assert_eq!(topo.hosts.len(), 1);
        assert_eq!(topo.hosts[0].host, "spark-b");
        let g = &topo.hosts[0].gpus[0];
        assert_eq!(g.revision, "gb10");
        assert_eq!(g.temperature_c, Some(55));
        assert_eq!(g.utilization_pct, Some(64));
        assert_eq!(g.clock_mhz, Some(2340));
        assert_eq!(g.power_watts, Some(44.8));
        assert_eq!(g.memory_total_bytes, 126029516 * 1024);
        assert_eq!(g.memory_free_bytes, 52000000 * 1024);
        assert_eq!(g.throttle_reasons, vec!["sw-power-cap"]);
        assert!(g.used_by_flare);
    }

    #[test]
    fn parses_multi_gpu_discrete_and_attributes_flare_subset() {
        let raw = "\
titan
---GPU---
0, GPU-aaa, NVIDIA GeForce RTX 5090, 12.0, 32607, 1200, 99, 88, 71, 2745, 3090, 482.5, 0x0000000000000000
1, GPU-bbb, NVIDIA GeForce RTX 5090, 12.0, 32607, 32000, 0, 0, 38, 210, 3090, 18.2, 0x0000000000000001
---MEM---
MemTotal: 264000000
MemAvailable: 200000000
---PROC---
GPU-aaa, 9123, flare
";
        let topo = parse_remote_telemetry(raw, "jason@192.168.1.99").unwrap();
        assert_eq!(topo.hosts[0].gpus.len(), 2);
        let g0 = &topo.hosts[0].gpus[0];
        let g1 = &topo.hosts[0].gpus[1];
        assert_eq!(g0.revision, "gb202");
        assert!(g0.used_by_flare);
        assert!(!g1.used_by_flare);
        assert!(g0.throttle_reasons.is_empty());
        assert!(g1.throttle_reasons.is_empty()); // 0x1 = gpu_idle ignored
        assert_eq!(g0.memory_total_bytes, 32607 * 1024 * 1024);
    }

    #[test]
    fn builds_ssh_candidates_from_mdns_and_url() {
        let adv = MdnsAdvertisement {
            srv_target: "spark2.local.".into(),
            ..Default::default()
        };
        let cands = candidate_ssh_targets("http://192.168.1.55:8000", Some(&adv), None, Some("jasonc"));
        assert_eq!(
            cands,
            vec!["jasonc@spark2", "jasonc@spark2.local", "jasonc@192.168.1.55"]
        );

        let explicit = candidate_ssh_targets(
            "http://192.168.1.55:8000",
            Some(&adv),
            Some("gpu-box"),
            None,
        );
        assert_eq!(explicit, vec!["gpu-box"]);
    }
}

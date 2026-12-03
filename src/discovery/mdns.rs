use std::time::{Duration, Instant};

use mdns_sd::{ServiceDaemon, ServiceEvent};

use crate::models::MdnsAdvertisement;

/// Service type advertised by Hyperflare PR #657 (`draft-su-ai-gateway-discovery-00`).
pub const AI_GATEWAY_SERVICE: &str = "_ai-gateway._tcp.local.";

/// Browse `_ai-gateway._tcp.local.` on the local link for `timeout` and return resolved endpoints.
/// Non-fatal on environments without multicast/mDNS support.
pub fn browse_ai_gateways(timeout: Duration) -> Vec<MdnsAdvertisement> {
    let Ok(daemon) = ServiceDaemon::new() else {
        return Vec::new();
    };
    let Ok(receiver) = daemon.browse(AI_GATEWAY_SERVICE) else {
        let _ = daemon.shutdown();
        return Vec::new();
    };

    let deadline = Instant::now() + timeout;
    let mut found = Vec::new();

    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        match receiver.recv_timeout(remaining.min(Duration::from_millis(100))) {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                let props = info.get_properties();
                let get_prop = |k: &str| {
                    props
                        .get(k)
                        .and_then(|p| p.val())
                        .and_then(|v| std::str::from_utf8(v).ok())
                        .map(str::to_owned)
                };

                let product = get_prop("product");
                let path = get_prop("path").unwrap_or_else(|| "/".to_string());
                let tls = get_prop("tls").as_deref() == Some("1");
                let auth_required = get_prop("auth").as_deref() == Some("1");
                let protocols = get_prop("protocols")
                    .map(|p| {
                        p.split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let run_id = get_prop("id");

                // Prefer IPv4 addresses first, then non-link-local IPv6.
                let mut v4 = Vec::new();
                let mut v6 = Vec::new();
                for addr in info.get_addresses() {
                    match addr {
                        std::net::IpAddr::V4(ip) => v4.push(ip.to_string()),
                        std::net::IpAddr::V6(ip) => {
                            let segs = ip.segments();
                            let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
                            if !is_link_local {
                                v6.push(format!("[{ip}]"));
                            }
                        }
                    }
                }
                v4.extend(v6);
                if v4.is_empty() {
                    continue;
                }

                let adv = MdnsAdvertisement {
                    instance_name: info.get_fullname().to_string(),
                    srv_target: info.get_hostname().to_string(),
                    addresses: v4,
                    port: info.get_port(),
                    product,
                    path,
                    tls,
                    auth_required,
                    protocols,
                    run_id,
                };
                if !found
                    .iter()
                    .any(|a: &MdnsAdvertisement| a.instance_name == adv.instance_name)
                {
                    found.push(adv);
                }
            }
            Ok(_) => {}
            Err(flume_or_timeout) => {
                // recv_timeout returns RecvTimeoutError::Timeout or Disconnected
                let msg = format!("{flume_or_timeout:?}");
                if msg.contains("Disconnected") {
                    break;
                }
            }
        }
    }

    let _ = daemon.stop_browse(AI_GATEWAY_SERVICE);
    let _ = daemon.shutdown();
    found
}

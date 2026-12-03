//! Pure-Rust Hyperflare Orbit v6 controller client for multi-host, multi-GPU telemetry.
//!
//! Speaks the encrypted Ed25519 + X25519 + ChaCha20-Poly1305 Orbit session protocol defined in
//! `flare-cli/src/orbit/session.rs` and queries `frame::METRICS` (tag 18) from every node in
//! `~/.config/flare/orbit.toml`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use ring::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::agreement::{self, EphemeralPrivateKey, X25519};
use ring::digest::{Context as ShaContext, SHA256};
use ring::hkdf;
use ring::signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use serde::Deserialize;
use serde_json::Value;

use crate::models::{ClusterTopology, GpuTelemetry, HostTopology};

const MAGIC: &[u8; 8] = b"FLAREFLT";
const PROTOCOL_VERSION: u32 = 6;
const RECORD_LIMIT: usize = 65535;
const TAG_LEN: usize = 16;
const RECORD_PLAINTEXT: usize = RECORD_LIMIT - TAG_LEN;
const HEADER_LEN: usize = 9;
const FRAME_OK: u8 = 1;
const FRAME_ERROR: u8 = 2;
const FRAME_METRICS: u8 = 18;
const TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Clone, Debug, Deserialize)]
pub struct OrbitNode {
    pub name: String,
    #[allow(dead_code)]
    #[serde(default)]
    pub fingerprint: String,
    pub public_key: String,
    pub address: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct OrbitCluster {
    pub nodes: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct OrbitGroupSpec {
    pub name: String,
    #[serde(default)]
    pub rank_zero: Vec<String>,
    #[serde(default)]
    pub nodes: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct OrbitConfig {
    #[serde(default)]
    pub node: Vec<OrbitNode>,
    #[serde(default)]
    pub cluster: BTreeMap<String, OrbitCluster>,
    #[serde(default)]
    pub group: Vec<OrbitGroupSpec>,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct OrbitEndpointHint {
    pub url: String,
    pub group_name: String,
    pub cluster_name: String,
}

#[derive(Clone)]
pub struct OrbitClient {
    config: OrbitConfig,
    controller_seed: [u8; 32],
    cluster_name: Option<String>,
    group_filter: Option<String>,
}

impl OrbitClient {
    pub fn try_load(
        config_override: Option<&Path>,
        cluster_name: Option<String>,
        group_filter: Option<String>,
    ) -> Option<Self> {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        let config_path = config_override
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".config/flare/orbit.toml"));
        let key_path = home.join(".config/flare/orbit/controller.key");

        if !config_path.is_file() || !key_path.is_file() {
            return None;
        }
        let text = fs::read_to_string(&config_path).ok()?;
        let config: OrbitConfig = toml::from_str(&text).ok()?;
        if config.node.is_empty() {
            return None;
        }
        let key_hex = fs::read_to_string(&key_path).ok()?;
        let controller_seed = unhex32(key_hex.trim()).ok()?;

        Some(Self {
            config,
            controller_seed,
            cluster_name,
            group_filter,
        })
    }

    pub fn select_nodes(&self) -> (String, Vec<OrbitNode>) {
        if let Some(ref cname) = self.cluster_name
            && let Some(c) = self.config.cluster.get(cname)
        {
            let nodes = c
                .nodes
                .iter()
                .filter_map(|n| self.config.node.iter().find(|x| &x.name == n).cloned())
                .collect();
            return (cname.clone(), nodes);
        }
        if self.config.cluster.len() == 1
            && let Some((cname, c)) = self.config.cluster.iter().next()
        {
            let nodes = c
                .nodes
                .iter()
                .filter_map(|n| self.config.node.iter().find(|x| &x.name == n).cloned())
                .collect();
            return (cname.clone(), nodes);
        }
        ("orbit".to_string(), self.config.node.clone())
    }

    /// Infer rank-0 serving HTTP URLs from Orbit groups + node addresses.
    pub fn discover_rank0_endpoints(&self) -> Vec<OrbitEndpointHint> {
        let (cluster_name, nodes) = self.select_nodes();
        let mut hints = Vec::new();
        for g in &self.config.group {
            let port = extract_port(&g.rank_zero).unwrap_or(8000);
            let rank0_node = g
                .nodes
                .first()
                .and_then(|n| self.config.node.iter().find(|x| &x.name == n))
                .or_else(|| nodes.first());
            if let Some(node) = rank0_node {
                let host = strip_port(&node.address);
                hints.push(OrbitEndpointHint {
                    url: format!("http://{host}:{port}"),
                    group_name: g.name.clone(),
                    cluster_name: cluster_name.clone(),
                });
            }
        }
        hints
    }

    /// Poll `frame::METRICS` from all nodes in parallel and build a unified multi-host `ClusterTopology`.
    pub fn poll_topology(&self) -> ClusterTopology {
        let (cluster_name, nodes) = self.select_nodes();
        let key_seed = self.controller_seed;
        let group_filter = self.group_filter.clone();

        let handles: Vec<_> = nodes
            .into_iter()
            .map(|node| {
                let gf = group_filter.clone();
                std::thread::spawn(move || poll_single_node(&node, &key_seed, gf.as_deref()))
            })
            .collect();

        let mut hosts = Vec::new();
        let mut detected_group_name = self.group_filter.clone();
        let mut detected_group_id = None;

        for h in handles {
            if let Ok((host_topo, grp_name, grp_id)) = h.join() {
                if detected_group_name.is_none() && grp_name.is_some() {
                    detected_group_name = grp_name;
                }
                if detected_group_id.is_none() && grp_id.is_some() {
                    detected_group_id = grp_id;
                }
                hosts.push(host_topo);
            }
        }

        ClusterTopology {
            mode: "orbit".to_string(),
            cluster_name: Some(cluster_name),
            group_name: detected_group_name,
            group_id: detected_group_id,
            hosts,
        }
    }
}

fn poll_single_node(
    node: &OrbitNode,
    controller_seed: &[u8; 32],
    group_filter: Option<&str>,
) -> (HostTopology, Option<String>, Option<String>) {
    let expected_pk = match unhex32(&node.public_key) {
        Ok(pk) => pk,
        Err(e) => {
            return (
                HostTopology {
                    host: node.name.clone(),
                    address: Some(node.address.clone()),
                    source: "orbit".into(),
                    reachable: false,
                    error: Some(format!("bad node public_key: {e}")),
                    gpus: Vec::new(),
                },
                None,
                None,
            );
        }
    };

    match query_node_metrics(&node.address, controller_seed, &expected_pk) {
        Ok(val) => {
            // Find matching running group on this node.
            let mut active_group_id: Option<String> = None;
            let mut active_group_name: Option<String> = None;
            let mut group_rank_by_id: BTreeMap<String, (String, usize, Vec<String>)> =
                BTreeMap::new();

            for g in val["groups"].as_array().into_iter().flatten() {
                let running = g["running"].as_bool().unwrap_or(false);
                if !running {
                    continue;
                }
                let id = g["id"].as_str().unwrap_or_default().to_string();
                let name = g["name"].as_str().unwrap_or_default().to_string();
                let rank = g["rank"].as_u64().unwrap_or(0) as usize;
                let gpus: Vec<String> = g["gpus"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|u| u.as_str().map(str::to_owned))
                    .collect();

                let matches_filter = group_filter
                    .map(|f| f == name || f == id)
                    .unwrap_or(true);
                if matches_filter && active_group_id.is_none() {
                    active_group_id = Some(id.clone());
                    active_group_name = Some(name.clone());
                }
                group_rank_by_id.insert(id, (name, rank, gpus));
            }

            let mut gpus = Vec::new();
            for g in val["gpus"].as_array().into_iter().flatten() {
                let uuid = g["uuid"].as_str().unwrap_or_default().to_string();
                let holder_id = g["group"].as_str().map(str::to_owned);
                let (orbit_group, orbit_rank, used_by_flare) = match &holder_id {
                    Some(hid) => {
                        if let Some((gname, rank, _)) = group_rank_by_id.get(hid) {
                            let matches = active_group_id.as_deref() == Some(hid.as_str())
                                || group_filter.is_none();
                            (Some(gname.clone()), Some(*rank), matches)
                        } else {
                            (Some(hid.clone()), None, group_filter.is_none())
                        }
                    }
                    None => (None, None, false),
                };

                gpus.push(GpuTelemetry {
                    host: node.name.clone(),
                    index: g["index"].as_u64().unwrap_or(0) as u32,
                    uuid,
                    name: g["name"].as_str().unwrap_or("GPU").to_string(),
                    revision: g["revision"].as_str().unwrap_or("").to_string(),
                    memory_total_bytes: g["memory_total"].as_u64().unwrap_or(0),
                    memory_free_bytes: g["memory_free"].as_u64().unwrap_or(0),
                    utilization_pct: g["utilization"].as_u64().map(|v| v as u32),
                    memory_utilization_pct: g["memory_utilization"].as_u64().map(|v| v as u32),
                    temperature_c: g["temperature"].as_u64().map(|v| v as u32),
                    clock_mhz: g["clock_mhz"].as_u64().map(|v| v as u32),
                    max_clock_mhz: None,
                    power_watts: g["power_watts"].as_f64(),
                    throttle_reasons: Vec::new(),
                    used_by_flare,
                    orbit_group,
                    orbit_rank,
                });
            }

            (
                HostTopology {
                    host: node.name.clone(),
                    address: Some(node.address.clone()),
                    source: "orbit".into(),
                    reachable: true,
                    error: None,
                    gpus,
                },
                active_group_name,
                active_group_id,
            )
        }
        Err(e) => (
            HostTopology {
                host: node.name.clone(),
                address: Some(node.address.clone()),
                source: "orbit".into(),
                reachable: false,
                error: Some(e.to_string()),
                gpus: Vec::new(),
            },
            None,
            None,
        ),
    }
}

fn query_node_metrics(
    address: &str,
    controller_seed: &[u8; 32],
    expected_node_pk: &[u8; 32],
) -> Result<Value> {
    let mut sess = OrbitSession::connect(address, controller_seed, expected_node_pk)?;
    sess.write_frame(FRAME_METRICS, b"{}")?;
    let (tag, body) = sess.read_frame()?;
    if tag == FRAME_ERROR {
        bail!("orbit agent error: {}", String::from_utf8_lossy(&body));
    }
    if tag != FRAME_OK {
        bail!("unexpected orbit reply tag {tag}");
    }
    let json: Value = serde_json::from_slice(&body).context("invalid orbit METRICS JSON")?;
    Ok(json)
}

struct Len(usize);
impl hkdf::KeyType for Len {
    fn len(&self) -> usize {
        self.0
    }
}

struct Direction {
    key: LessSafeKey,
    counter: u64,
}

impl Direction {
    fn new(key: &[u8]) -> Result<Self> {
        Ok(Self {
            key: LessSafeKey::new(
                UnboundKey::new(&aead::CHACHA20_POLY1305, key)
                    .map_err(|_| anyhow!("bad orbit session key"))?,
            ),
            counter: 0,
        })
    }

    fn nonce(&mut self) -> Result<Nonce> {
        let mut bytes = [0u8; aead::NONCE_LEN];
        bytes[4..].copy_from_slice(&self.counter.to_be_bytes());
        self.counter = self
            .counter
            .checked_add(1)
            .ok_or_else(|| anyhow!("nonce exhausted"))?;
        Ok(Nonce::assume_unique_for_key(bytes))
    }

    fn seal(&mut self, plaintext: &[u8]) -> Result<Vec<u8>> {
        let mut buf = plaintext.to_vec();
        let nonce = self.nonce()?;
        self.key
            .seal_in_place_append_tag(nonce, Aad::empty(), &mut buf)
            .map_err(|_| anyhow!("orbit seal failed"))?;
        Ok(buf)
    }

    fn open(&mut self, mut ciphertext: Vec<u8>) -> Result<Vec<u8>> {
        let nonce = self.nonce()?;
        let len = self
            .key
            .open_in_place(nonce, Aad::empty(), &mut ciphertext)
            .map_err(|_| anyhow!("orbit open failed"))?
            .len();
        ciphertext.truncate(len);
        Ok(ciphertext)
    }
}

struct OrbitSession {
    stream: TcpStream,
    send: Direction,
    receive: Direction,
}

impl OrbitSession {
    fn connect(
        address: &str,
        controller_seed: &[u8; 32],
        expected_node_pk: &[u8; 32],
    ) -> Result<Self> {
        let sock = address
            .to_socket_addrs()
            .with_context(|| format!("cannot resolve orbit node {address}"))?
            .next()
            .ok_or_else(|| anyhow!("cannot resolve orbit node {address}"))?;
        let mut stream = TcpStream::connect_timeout(&sock, TIMEOUT)
            .with_context(|| format!("cannot reach orbit node {address}"))?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;

        let keypair = Ed25519KeyPair::from_seed_unchecked(controller_seed)
            .map_err(|_| anyhow!("invalid controller Ed25519 seed"))?;

        let rng = ring::rand::SystemRandom::new();
        let ephemeral = EphemeralPrivateKey::generate(&X25519, &rng)
            .map_err(|_| anyhow!("x25519 entropy failure"))?;
        let mine = ephemeral
            .compute_public_key()
            .map_err(|_| anyhow!("bad ephemeral public key"))?;

        let mut msg1 = Vec::with_capacity(8 + 4 + 32);
        msg1.extend_from_slice(MAGIC);
        msg1.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        msg1.extend_from_slice(mine.as_ref());
        stream.write_all(&msg1)?;

        let mut theirs = [0u8; 32];
        stream.read_exact(&mut theirs)?;

        let shared = agreement::agree_ephemeral(
            ephemeral,
            &agreement::UnparsedPublicKey::new(&X25519, &theirs),
            |secret| secret.to_vec(),
        )
        .map_err(|_| anyhow!("orbit x25519 agreement failed"))?;

        let ephemerals = sha256_parts(&[&msg1, &theirs]);
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &ephemerals).extract(&shared);
        let mut i2r = [0u8; 32];
        let mut r2i = [0u8; 32];
        prk.expand(&[b"flare-fleet initiator"], Len(32))
            .and_then(|okm| okm.fill(&mut i2r))
            .map_err(|_| anyhow!("orbit hkdf i2r failed"))?;
        prk.expand(&[b"flare-fleet responder"], Len(32))
            .and_then(|okm| okm.fill(&mut r2i))
            .map_err(|_| anyhow!("orbit hkdf r2i failed"))?;

        let mut send = Direction::new(&i2r)?;
        let mut receive = Direction::new(&r2i)?;

        let record2 = read_record(&mut stream)?;
        let proof2 = receive.open(record2.clone())?;
        if proof2.len() != 96 {
            bail!("malformed responder auth record");
        }
        let remote_pk = &proof2[..32];
        if remote_pk != expected_node_pk {
            bail!("orbit node public key mismatch");
        }
        let mut auth_msg = Vec::with_capacity(9 + 32 + 32);
        auth_msg.extend_from_slice(b"responder");
        auth_msg.extend_from_slice(&ephemerals);
        auth_msg.extend_from_slice(remote_pk);
        UnparsedPublicKey::new(&ED25519, remote_pk)
            .verify(&auth_msg, &proof2[32..])
            .map_err(|_| anyhow!("orbit responder signature verification failed"))?;

        let transcript = sha256_parts(&[&msg1, &theirs, &record2]);
        let my_pk = keypair.public_key().as_ref();
        let mut my_auth = Vec::with_capacity(9 + 32 + 32);
        my_auth.extend_from_slice(b"initiator");
        my_auth.extend_from_slice(&transcript);
        my_auth.extend_from_slice(my_pk);
        let sig = keypair.sign(&my_auth);
        let mut proof3 = Vec::with_capacity(96);
        proof3.extend_from_slice(my_pk);
        proof3.extend_from_slice(sig.as_ref());
        let record3 = send.seal(&proof3)?;
        write_record(&mut stream, &record3)?;

        Ok(Self {
            stream,
            send,
            receive,
        })
    }

    fn write_frame(&mut self, tag: u8, body: &[u8]) -> Result<()> {
        let mut first = Vec::with_capacity(HEADER_LEN + body.len().min(RECORD_PLAINTEXT));
        first.push(tag);
        first.extend_from_slice(&(body.len() as u64).to_le_bytes());
        let split = body.len().min(RECORD_PLAINTEXT - HEADER_LEN);
        first.extend_from_slice(&body[..split]);
        let enc = self.send.seal(&first)?;
        write_record(&mut self.stream, &enc)?;
        for chunk in body[split..].chunks(RECORD_PLAINTEXT) {
            let enc = self.send.seal(chunk)?;
            write_record(&mut self.stream, &enc)?;
        }
        self.stream.flush()?;
        Ok(())
    }

    fn read_frame(&mut self) -> Result<(u8, Vec<u8>)> {
        let first = self.receive.open(read_record(&mut self.stream)?)?;
        if first.len() < HEADER_LEN {
            bail!("truncated orbit frame header");
        }
        let tag = first[0];
        let total = u64::from_le_bytes(first[1..HEADER_LEN].try_into().unwrap()) as usize;
        if total > 4 * 1024 * 1024 {
            bail!("orbit frame exceeds 4 MiB safety limit");
        }
        let mut body = Vec::with_capacity(total);
        body.extend_from_slice(&first[HEADER_LEN..]);
        while body.len() < total {
            let chunk = self.receive.open(read_record(&mut self.stream)?)?;
            body.extend_from_slice(&chunk);
        }
        body.truncate(total);
        Ok((tag, body))
    }
}

fn write_record(stream: &mut TcpStream, ciphertext: &[u8]) -> Result<()> {
    stream.write_all(&(ciphertext.len() as u16).to_be_bytes())?;
    stream.write_all(ciphertext)?;
    Ok(())
}

fn read_record(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 2];
    stream.read_exact(&mut len_buf)?;
    let mut buf = vec![0u8; u16::from_be_bytes(len_buf) as usize];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut ctx = ShaContext::new(&SHA256);
    for p in parts {
        ctx.update(p);
    }
    ctx.finish().as_ref().try_into().unwrap()
}

fn unhex32(text: &str) -> Result<[u8; 32]> {
    if text.len() != 64 {
        bail!("expected 64 hex chars, got {}", text.len());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(out)
}

fn extract_port(args: &[String]) -> Option<u16> {
    for i in 0..args.len() {
        if args[i] == "--port"
            && let Some(p) = args.get(i + 1).and_then(|v| v.parse().ok())
        {
            return Some(p);
        }
        if let Some(rest) = args[i].strip_prefix("--port=")
            && let Ok(p) = rest.parse()
        {
            return Some(p);
        }
    }
    None
}

fn strip_port(addr: &str) -> &str {
    if addr.starts_with('[') {
        addr.rsplit_once("]:").map_or(addr, |(h, _)| h)
    } else {
        addr.rsplit_once(':').map_or(addr, |(h, _)| h)
    }
}

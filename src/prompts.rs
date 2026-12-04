use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

use crate::models::DecodeDomain;

const ADJECTIVES: &[&str] = &[
    "orbital", "photonic", "meridian", "spectral", "cryogenic", "kinetic", "harmonic", "azimuthal",
    "heliocentric", "barometric", "elliptical", "laminar", "stochastic", "coherent", "radiative",
    "isothermal", "resonant", "chromatic", "geodesic", "modular", "asymptotic", "crystalline",
    "magnetic", "transient", "inertial", "calibrated", "differential", "deterministic",
];

const NOUNS: &[&str] = &[
    "telemetry", "spectrometer", "interferometer", "ephemeris", "aperture", "collimator",
    "transponder", "gyroscope", "chronometer", "photodiode", "capacitor", "waveguide",
    "manifold", "bolometer", "resonator", "actuator", "integrator", "oscillator", "coronagraph",
    "sextant", "astrolabe", "magnetometer", "thermocouple", "diffraction", "trajectory",
    "quadrature", "fluxgate", "perigee",
];

const VERBS: &[&str] = &[
    "records", "stabilizes", "modulates", "tracks", "integrates", "validates", "propagates",
    "attenuates", "synchronizes", "transforms", "evaluates", "measures", "reconstructs",
    "calibrates", "filters", "projects",
];

const LOCATIONS: &[&str] = &[
    "sector-alpha", "ridge-north", "bay-delta", "dome-west", "vault-sigma", "pier-omega",
    "array-kappa", "deck-theta", "spire-zeta", "basin-tau", "channel-rho", "tower-lambda",
];

#[derive(Clone, Debug)]
pub struct ColdPrefillPrompt {
    pub text: String,
    pub needle: String,
}

/// Generates a deterministic, seeded, prefix-cache-busting prompt with a unique leading salt
/// (`run_nonce` ensures zero cross-run GPU or Selene host prefix-cache hits while keeping the
/// prompt body, length, and needle 100% deterministic from `seed` + `salt`).
pub fn build_cold_prefill_prompt(
    seed: u64,
    salt: u64,
    run_nonce: u64,
    block_count: usize,
) -> ColdPrefillPrompt {
    let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt);
    let bust_token: u64 = rng.r#gen();
    let needle_code: u32 = rng.gen_range(100_000..999_999);
    let needle = format!("ASTRO-{needle_code:06}");

    let blocks = block_count.max(1);
    let needle_pos = (blocks * 3) / 5;

    let mut out = String::with_capacity(blocks * 110 + 256);
    // Place the fresh fixed-width per-run nonce at character 0 so token 0 is immediately unique
    // and guarantees zero GPU or Selene host prefix-cache reuse even across repeated runs.
    out.push_str(&format!(
        "{run_nonce:016x}:{bust_token:016x}:{salt:08x} Telemetry archive begins.\n"
    ));

    for i in 0..blocks {
        if i == needle_pos {
            out.push_str(&format!(
                "CHECKPOINT ENTRY {i:06}: THE CANONICAL CALIBRATION CODE IS {needle}. Record this exact token.\n"
            ));
        } else {
            let a = ADJECTIVES[rng.gen_range(0..ADJECTIVES.len())];
            let n1 = NOUNS[rng.gen_range(0..NOUNS.len())];
            let v = VERBS[rng.gen_range(0..VERBS.len())];
            let n2 = NOUNS[rng.gen_range(0..NOUNS.len())];
            let loc = LOCATIONS[rng.gen_range(0..LOCATIONS.len())];
            let val: u32 = rng.gen_range(1000..9999);
            let frac: u32 = rng.gen_range(10..99);
            out.push_str(&format!(
                "Log {i:06} ({loc}): {a} {n1} {v} {n2} at {val}.{frac} units.\n"
            ));
        }
    }

    out.push_str(
        "\n\nRecall the CANONICAL CALIBRATION CODE from the telemetry archive above. Reply with ONLY that code (format ASTRO-XXXXXX).",
    );

    ColdPrefillPrompt { text: out, needle }
}

/// Deterministic, cache-busted decode prompts per domain crafted to reliably produce long outputs
/// (777+ tokens) without premature EOS. `run_nonce` ensures repeated runs against the same Flare
/// instance never hit prior runs' prefix cache while keeping prompt structure identical.
pub fn decode_prompt(
    domain: DecodeDomain,
    seed: u64,
    run_nonce: u64,
    variant: usize,
    target_tokens: usize,
) -> String {
    let mut rng = SmallRng::seed_from_u64(
        seed ^ ((domain as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ (variant as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let salt: u64 = rng.r#gen();
    let approx_words = ((target_tokens as f64) * 0.85).round().max(300.0) as usize;

    let body = match domain {
        DecodeDomain::Prose => {
            const TOPICS: &[&str] = &[
                "a winter observatory perched above an arctic fjord where three astronomers track a rare solar storm",
                "a maritime clockmaker in 1890s Lisbon building a chronometer to survive a voyage around Cape Horn",
                "an archivist restoring charred celestial maps discovered beneath an abandoned railway viaduct",
                "a deep-sea cable repair crew spending fourteen days at sea during an autumn equinox gale",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write a vivid, richly detailed narrative story of at least {approx_words} words about {topic}. \
                 Include dialogue, sensory detail, scene transitions, and a clear three-act arc. Do not summarize or cut short."
            )
        }
        DecodeDomain::Stem => {
            const TOPICS: &[&str] = &[
                "deriving the continuous-time Kalman-Bucy filter from Bayesian state estimation, including Riccati equation stability and numerical discretization via Runge-Kutta",
                "explaining paged KV-cache memory management, FlashAttention tiling in shared SRAM, and roofline analysis between prefill compute-bound and decode memory-bandwidth-bound regimes",
                "deriving Maxwell's equations in covariant tensor form, showing gauge invariance, the stress-energy tensor, and radiation pressure on solar sails",
                "analyzing phase transitions in the 2D Ising model using Onsager's solution, transfer matrices, correlation lengths, and Monte Carlo Wolff cluster updates",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write a rigorous, graduate-level technical monograph of at least {approx_words} words {topic}. \
                 Include step-by-step equations, worked numerical examples, edge cases, and failure modes."
            )
        }
        DecodeDomain::Business => {
            const TOPICS: &[&str] = &[
                "a 5-year capital allocation and unit-economics operating plan for an industrial robotics manufacturer scaling from 200 to 5,000 units/year",
                "a post-merger integration playbook for combining two regional cold-chain logistics networks across ERP, fleet routing, SLA contracts, and working capital",
                "a comprehensive enterprise go-to-market, pricing tier architecture, and gross-margin sensitivity analysis for an on-premises AI hardware appliance",
                "a board-level risk register, supply-chain dual-sourcing strategy, and quarterly KPI scorecard for a semiconductor packaging startup",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Draft an executive strategy memo of at least {approx_words} words detailing {topic}. \
                 Include structured sections, quantitative assumptions, sensitivity tables, concrete milestones, and risk mitigations."
            )
        }
        DecodeDomain::Coding => {
            const TOPICS: &[&str] = &[
                "a complete, production-quality Rust implementation of an async lock-free ring buffer, bounded SPSC/MPMC channel, and backpressure scheduler with full unit tests",
                "a complete Rust implementation of an HTTP/1.1 + SSE streaming parser and connection pool with chunked transfer decoding, keep-alive timeouts, and exhaustive tests",
                "a complete Rust implementation of a B+Tree key-value storage engine with write-ahead logging, crash recovery, page splits/merges, and range iterators",
                "a complete Rust implementation of a deterministic discrete-event network simulator supporting priority queues, token-bucket rate limiters, TCP AIMD congestion control, and metrics export",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write {topic}. Output clean, idiomatic, fully implemented Rust code (no TODOs or placeholders) with thorough comments and comprehensive tests, totaling at least {approx_words} words."
            )
        }
    };

    format!("[case:{run_nonce:016x}:{salt:012x}:v{variant}] {body}")
}

/// Standard tool definition for smoke & mixed-traffic tool-calling tests (OpenAI format).
pub fn openai_weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_observatory_telemetry",
            "description": "Retrieve current atmospheric seeing and temperature for an observatory site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site": {
                        "type": "string",
                        "description": "Observatory name, e.g. Mauna Kea"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "kelvin"]
                    }
                },
                "required": ["site"]
            }
        }
    })
}

/// Equivalent tool definition in Anthropic `/v1/messages` schema.
pub fn anthropic_weather_tool() -> Value {
    json!({
        "name": "get_observatory_telemetry",
        "description": "Retrieve current atmospheric seeing and temperature for an observatory site.",
        "input_schema": {
            "type": "object",
            "properties": {
                "site": {
                    "type": "string",
                    "description": "Observatory name, e.g. Mauna Kea"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "kelvin"]
                }
            },
            "required": ["site"]
        }
    })
}

/// Strict JSON Schema for structured-output smoke test.
pub fn smoke_json_schema() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "star_record",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "star": { "type": "string" },
                    "spectral_class": { "type": "string" },
                    "distance_ly": { "type": "number" }
                },
                "required": ["star", "spectral_class", "distance_ly"],
                "additionalProperties": false
            }
        }
    })
}

/// Returns a cache-busted `(system, user)` prompt pair for the unbounded Tetris one-shot benchmark.
/// `run_nonce` sits at char 0 of `system` so repeated runs never hit GPU/Selene prefix caches.
pub fn tetris_prompts(run_nonce: u64) -> (String, String) {
    let system = format!(
        "[run:{run_nonce:016x}] You are a master creative coder and game engineer. \
         Produce complete, polished, self-contained HTML5 applications with zero placeholders or truncation."
    );
    let user = "Recreate Tetris as a complete, self-contained single-file HTML5 game (`<!DOCTYPE html>`) \
         with stunning visuals (glowing neon/celestial aesthetics, smooth piece motion, line-clear particle bursts, \
         ghost piece preview, hold queue, next-piece queue, combo & level popups, and subtle screen shake) \
         and synthesized Web Audio API music and sound effects (a catchy classic Korobeiniki-inspired chiptune loop \
         plus rotate, move, hard-drop, line-clear, and game-over SFX with a mute toggle). \
         Include responsive keyboard controls (arrows, space hard drop, C/Shift hold, P pause, M mute) and score/level/lines HUD. \
         Output the entire working HTML file with no placeholders or omissions."
        .to_string();
    (system, user)
}

/// Returns a tiny valid 8x8 solid-red PNG encoded as a data URI for optional vision smoke tests.
pub fn tiny_red_png_data_uri() -> String {
    // Pre-encoded valid 1x1 red PNG (68 bytes) — zero external image dependencies.
    const PNG_B64: &str =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    format!("data:image/png;base64,{PNG_B64}")
}

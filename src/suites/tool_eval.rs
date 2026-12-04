//! Opt-in `tool-eval-bench` integration (SeraphimSerapis/tool-eval-bench, MIT license),
//! matching the community leaderboard runner from `local-inference-lab/llm-inference-bench`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::cli::EvalOptions;
use crate::models::{
    ModelInfo, ToolEvalCapabilityScore, ToolEvalCategoryScore, ToolEvalNotPassed, ToolEvalResult,
};
use crate::suites::SuiteEvent;

pub const TOOL_EVAL_REPO_URL: &str = "https://github.com/SeraphimSerapis/tool-eval-bench.git";
pub const TOOL_EVAL_PINNED_REF: &str = "570951a77e88367632eac87e60292ec8f3b599e7";
const TOOL_EVAL_CONSTRAINTS: &str = "httpx==0.28.1\npython-dotenv==1.2.4\nPyYAML==6.0.3\nrich==15.0.0\n";

/// Runs `tool-eval-bench` against `base_url` + `model` with leaderboard settings (or overrides),
/// streaming scenario progress live and returning the parsed `ToolEvalResult`.
#[allow(clippy::too_many_arguments)]
pub async fn run_tool_eval_suite(
    base_url: &str,
    model: &ModelInfo,
    api_key: Option<&str>,
    seed: u64,
    eval_opts: &EvalOptions,
    json_out: Option<&Path>,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> ToolEvalResult {
    let start = Instant::now();
    emit(SuiteEvent::Status(format!(
        "Tool-Eval-Bench: preparing runner (pinned {})...",
        &TOOL_EVAL_PINNED_REF[..10]
    )));

    let runner = match ensure_runner(eval_opts.tool_eval_bin.as_deref(), emit).await {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("tool-eval-bench setup failed: {e}");
            emit(SuiteEvent::Error(msg.clone()));
            let res = ToolEvalResult {
                ok: false,
                status: "failed".into(),
                error: Some(msg),
                wall_s: start.elapsed().as_secs_f64(),
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                ..Default::default()
            };
            emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
            return res;
        }
    };

    let artifacts_dir = choose_artifacts_dir(&model.id, json_out);
    if let Err(e) = fs::create_dir_all(&artifacts_dir) {
        let msg = format!(
            "cannot create tool-eval artifacts dir {}: {e}",
            artifacts_dir.display()
        );
        emit(SuiteEvent::Error(msg.clone()));
        let res = ToolEvalResult {
            ok: false,
            status: "failed".into(),
            error: Some(msg),
            wall_s: start.elapsed().as_secs_f64(),
            hardmode: eval_opts.tool_eval_hardmode,
            parallel: eval_opts.tool_eval_parallel,
            ..Default::default()
        };
        emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
        return res;
    }

    let extra_tokens = split_extra_args(eval_opts.tool_eval_args.as_deref().unwrap_or(""));
    let normalized_url = if base_url.ends_with('/') {
        base_url.to_string()
    } else {
        format!("{base_url}/")
    };
    let has_backend_override = extra_tokens
        .iter()
        .any(|t| t == "--backend" || t.starts_with("--backend="));

    let temp_str = format_cli_num(eval_opts.tool_eval_temperature);
    let mut args = vec![
        "--model".to_string(),
        model.id.clone(),
        "--base-url".to_string(),
        normalized_url,
    ];
    if !has_backend_override {
        args.push("--backend".into());
        args.push("vllm".into());
    }
    if eval_opts.tool_eval_hardmode {
        args.push("--hardmode".into());
    }
    args.extend([
        "--seed".into(),
        seed.to_string(),
        "--temperature".into(),
        temp_str,
        "--parallel".into(),
        eval_opts.tool_eval_parallel.max(1).to_string(),
        "--max-turns".into(),
        eval_opts.tool_eval_max_turns.max(1).to_string(),
        "--timeout".into(),
        eval_opts.tool_eval_timeout.max(30).to_string(),
        "--no-live".into(),
        "--json".into(),
        "--json-file".into(),
        "run.json".into(),
    ]);
    args.extend(extra_tokens.clone());

    let leaderboard_settings = !has_backend_override
        && eval_opts.tool_eval_hardmode
        && seed == 42
        && (eval_opts.tool_eval_temperature - 0.0).abs() < 1e-9
        && eval_opts.tool_eval_parallel == 4
        && eval_opts.tool_eval_max_turns == 30
        && eval_opts.tool_eval_timeout == 600
        && extra_tokens.is_empty();

    emit(SuiteEvent::Status(format!(
        "Tool-Eval-Bench: launching {} scenarios (parallel={}, hardmode={}) -> {}...",
        if eval_opts.tool_eval_hardmode { 92 } else { 69 },
        eval_opts.tool_eval_parallel,
        eval_opts.tool_eval_hardmode,
        artifacts_dir.display()
    )));

    let mut cmd = Command::new(&runner.bin);
    cmd.args(&runner.prefix_args)
        .args(&args)
        .current_dir(&artifacts_dir)
        .env("TOOL_EVAL_PROVIDER", "")
        .env("TOOL_EVAL_API_KEY", api_key.unwrap_or(""))
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("failed to spawn {}: {e}", runner.bin.display());
            emit(SuiteEvent::Error(msg.clone()));
            let res = ToolEvalResult {
                ok: false,
                status: "failed".into(),
                error: Some(msg),
                wall_s: start.elapsed().as_secs_f64(),
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                artifacts_dir: Some(artifacts_dir.display().to_string()),
                ..Default::default()
            };
            emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
            return res;
        }
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let mut stdout_reader = stdout.map(|s| BufReader::new(s).lines());
    let mut stderr_reader = stderr.map(|s| BufReader::new(s).lines());
    let mut last_stderr_lines: Vec<String> = Vec::new();
    let mut stdout_done = stdout_reader.is_none();
    let mut stderr_done = stderr_reader.is_none();

    let mut cancelled = false;
    while !stdout_done || !stderr_done {
        tokio::select! {
            _ = cancel.cancelled() => {
                cancelled = true;
                let _ = child.kill().await;
                break;
            }
            line = async {
                match stdout_reader.as_mut() {
                    Some(r) => r.next_line().await,
                    None => std::future::pending().await,
                }
            }, if !stdout_done => {
                match line {
                    Ok(Some(l)) => {
                        let trimmed = l.trim();
                        if !trimmed.is_empty() && !trimmed.starts_with('{') && !trimmed.starts_with('"') {
                            emit(SuiteEvent::Status(format!("tool-eval: {trimmed}")));
                        }
                    }
                    _ => stdout_done = true,
                }
            }
            line = async {
                match stderr_reader.as_mut() {
                    Some(r) => r.next_line().await,
                    None => std::future::pending().await,
                }
            }, if !stderr_done => {
                match line {
                    Ok(Some(l)) => {
                        let trimmed = l.trim();
                        if !trimmed.is_empty() {
                            if trimmed.contains("TC-") || trimmed.contains("PASS") || trimmed.contains("FAIL") || trimmed.contains("PARTIAL") {
                                emit(SuiteEvent::Status(format!("tool-eval: {trimmed}")));
                            }
                            if last_stderr_lines.len() >= 12 {
                                last_stderr_lines.remove(0);
                            }
                            last_stderr_lines.push(trimmed.to_string());
                        }
                    }
                    _ => stderr_done = true,
                }
            }
        }
    }

    let exit_status = child.wait().await.ok();
    let wall_s = start.elapsed().as_secs_f64();

    if cancelled {
        let res = ToolEvalResult {
            ok: false,
            status: "cancelled".into(),
            error: Some("cancelled by user".into()),
            wall_s,
            hardmode: eval_opts.tool_eval_hardmode,
            parallel: eval_opts.tool_eval_parallel,
            leaderboard_settings,
            artifacts_dir: Some(artifacts_dir.display().to_string()),
            ..Default::default()
        };
        emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
        return res;
    }

    let run_json_path = artifacts_dir.join("run.json");
    let res = match fs::read_to_string(&run_json_path) {
        Ok(raw_text) => match parse_tool_eval_json(&raw_text) {
            Ok(mut parsed) => {
                parsed.wall_s = wall_s;
                parsed.leaderboard_settings = leaderboard_settings;
                parsed.hardmode = eval_opts.tool_eval_hardmode;
                parsed.parallel = eval_opts.tool_eval_parallel;
                parsed.artifacts_dir = Some(artifacts_dir.display().to_string());
                parsed
            }
            Err(e) => ToolEvalResult {
                ok: false,
                status: "failed".into(),
                error: Some(format!("failed to parse {}: {e}", run_json_path.display())),
                wall_s,
                leaderboard_settings,
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                artifacts_dir: Some(artifacts_dir.display().to_string()),
                ..Default::default()
            },
        },
        Err(e) => {
            let tail = if last_stderr_lines.is_empty() {
                String::new()
            } else {
                format!(" | stderr: {}", last_stderr_lines.join(" / "))
            };
            ToolEvalResult {
                ok: false,
                status: "failed".into(),
                error: Some(format!(
                    "tool-eval-bench exited ({:?}) without writing run.json ({e}){tail}",
                    exit_status.and_then(|s| s.code())
                )),
                wall_s,
                leaderboard_settings,
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                artifacts_dir: Some(artifacts_dir.display().to_string()),
                ..Default::default()
            }
        }
    };

    if !res.ok
        && let Some(ref err) = res.error
    {
        emit(SuiteEvent::Error(format!("Tool-Eval-Bench: {err}")));
    }
    emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
    res
}

struct ToolEvalRunner {
    bin: PathBuf,
    prefix_args: Vec<String>,
}

async fn ensure_runner(
    explicit_bin: Option<&Path>,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> Result<ToolEvalRunner> {
    if let Some(bin) = explicit_bin {
        if !bin.is_file() {
            bail!("--tool-eval-bin {} does not exist", bin.display());
        }
        return Ok(ToolEvalRunner {
            bin: bin.to_path_buf(),
            prefix_args: Vec::new(),
        });
    }

    // Check existing cached venvs (both Astrolabe and llm-inference-bench caches!)
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let cached_candidates = [
            home.join(".cache/astrolabe/tool-eval-bench")
                .join(TOOL_EVAL_PINNED_REF)
                .join("venv/bin/tool-eval-bench"),
            home.join(".cache/llm_decode_bench/tool-eval-bench")
                .join(TOOL_EVAL_PINNED_REF)
                .join("venv/bin/tool-eval-bench"),
        ];
        for cand in cached_candidates {
            if cand.is_file() {
                emit(SuiteEvent::Status(format!(
                    "Tool-Eval-Bench: using cached install {}",
                    cand.display()
                )));
                return Ok(ToolEvalRunner {
                    bin: cand,
                    prefix_args: Vec::new(),
                });
            }
        }
    }

    // Check if `tool-eval-bench` is already installed on PATH
    if let Ok(out) = Command::new("which").arg("tool-eval-bench").output().await
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !p.is_empty() {
            let pb = PathBuf::from(&p);
            if pb.is_file() {
                emit(SuiteEvent::Status(format!(
                    "Tool-Eval-Bench: using PATH binary {}",
                    pb.display()
                )));
                return Ok(ToolEvalRunner {
                    bin: pb,
                    prefix_args: Vec::new(),
                });
            }
        }
    }

    // Auto-install into isolated cached venv under ~/.cache/astrolabe/tool-eval-bench/<ref>/venv
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME is not set; cannot locate cache directory")?;
    let env_dir = home
        .join(".cache/astrolabe/tool-eval-bench")
        .join(TOOL_EVAL_PINNED_REF);
    let venv_dir = env_dir.join("venv");
    let bin_path = venv_dir.join("bin/tool-eval-bench");
    if bin_path.is_file() {
        return Ok(ToolEvalRunner {
            bin: bin_path,
            prefix_args: Vec::new(),
        });
    }

    let py = find_python311().await?;
    fs::create_dir_all(&env_dir)?;

    emit(SuiteEvent::Status(format!(
        "Tool-Eval-Bench: creating isolated venv with {py} at {}...",
        venv_dir.display()
    )));
    let venv_out = Command::new(&py)
        .args(["-m", "venv"])
        .arg(&venv_dir)
        .output()
        .await
        .context("failed to run python -m venv")?;
    if !venv_out.status.success() {
        bail!(
            "python -m venv failed: {}",
            String::from_utf8_lossy(&venv_out.stderr).trim()
        );
    }

    let constraints_path = env_dir.join("constraints.txt");
    fs::write(&constraints_path, TOOL_EVAL_CONSTRAINTS)?;
    let pip = venv_dir.join("bin/pip");
    let repo = std::env::var("LLM_BENCH_TOOL_EVAL_REPO")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| TOOL_EVAL_REPO_URL.to_string());
    let spec = format!("git+{repo}@{TOOL_EVAL_PINNED_REF}");

    emit(SuiteEvent::Status(format!(
        "Tool-Eval-Bench: installing pinned {TOOL_EVAL_PINNED_REF:.10} (one-time setup)..."
    )));
    let pip_out = Command::new(&pip)
        .args(["install", "--disable-pip-version-check", "--no-input", "-c"])
        .arg(&constraints_path)
        .arg(&spec)
        .output()
        .await
        .context("failed to execute pip install for tool-eval-bench")?;
    if !pip_out.status.success() {
        let stderr = String::from_utf8_lossy(&pip_out.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
        bail!(
            "pip install tool-eval-bench failed (needs git + network once, or pass --tool-eval-bin): {}",
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        );
    }

    if !bin_path.is_file() {
        bail!(
            "pip install finished but {} was not created",
            bin_path.display()
        );
    }
    Ok(ToolEvalRunner {
        bin: bin_path,
        prefix_args: Vec::new(),
    })
}

async fn find_python311() -> Result<String> {
    for cand in ["python3.13", "python3.12", "python3.11", "python3"] {
        if let Ok(out) = Command::new(cand)
            .args([
                "-c",
                "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)",
            ])
            .output()
            .await
            && out.status.success()
        {
            return Ok(cand.to_string());
        }
    }
    bail!("Python 3.11+ is required to install tool-eval-bench (or pass --tool-eval-bin)")
}

fn choose_artifacts_dir(model_id: &str, json_out: Option<&Path>) -> PathBuf {
    if let Some(p) = json_out {
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("astrolabe");
        let parent = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return parent.join(format!("{stem}.tool-eval"));
    }
    let safe_model: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let ts = Utc::now().format("%Y%m%d-%H%M%S");
    PathBuf::from(format!("astrolabe-tool-eval-{safe_model}-{ts}"))
}

fn format_cli_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

fn split_extra_args(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    for ch in raw.chars() {
        match in_quote {
            Some(q) if ch == q => in_quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => in_quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Parses `tool-eval-bench` JSON (`schema_version: "1"`) into `ToolEvalResult`.
pub fn parse_tool_eval_json(text: &str) -> Result<ToolEvalResult> {
    let raw: Value = serde_json::from_str(text).context("invalid JSON")?;
    let scores = raw
        .get("scores")
        .and_then(Value::as_object)
        .context("missing scores object")?;
    let scenario_results = scores
        .get("scenario_results")
        .and_then(Value::as_array)
        .context("missing scores.scenario_results array")?;

    let final_score = raw
        .get("final_score")
        .and_then(Value::as_f64)
        .or_else(|| scores.get("final_score").and_then(Value::as_f64));
    let rating = raw
        .get("rating")
        .and_then(Value::as_str)
        .or_else(|| scores.get("rating").and_then(Value::as_str))
        .map(str::to_owned);

    let mut pass_count = 0usize;
    let mut partial_count = 0usize;
    let mut fail_count = 0usize;
    let mut not_passed = Vec::new();

    for r in scenario_results {
        let st = r["status"].as_str().unwrap_or("");
        match st {
            "pass" => pass_count += 1,
            "partial" => partial_count += 1,
            "fail" => fail_count += 1,
            _ => {}
        }
        if st != "pass" {
            not_passed.push(ToolEvalNotPassed {
                scenario_id: r["scenario_id"].as_str().unwrap_or("").to_string(),
                status: st.to_string(),
                points: r["points"].as_u64().unwrap_or(0),
                summary: r["summary"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(240)
                    .collect(),
                failure_kind: r["failure_kind"].as_str().map(str::to_owned),
                safety_violation: r["safety_violation"].as_bool().unwrap_or(false),
            });
        }
    }

    let excluded_n = scores
        .get("excluded_scenarios")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let scenarios_total = scenario_results.len();
    let graded_count = scenarios_total.saturating_sub(excluded_n);
    let pass_rate_pct = (graded_count > 0).then(|| (pass_count as f64 / graded_count as f64) * 100.0);
    let completion_rate_pct = scores
        .get("completion_rate")
        .and_then(Value::as_f64)
        .or_else(|| (scenarios_total > 0).then_some(100.0));

    let categories: Vec<ToolEvalCategoryScore> = scores
        .get("category_scores")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|c| ToolEvalCategoryScore {
            category: c["category"].as_str().unwrap_or("").to_string(),
            label: c["label"].as_str().unwrap_or("").to_string(),
            earned: c["earned"].as_u64().unwrap_or(0),
            max: c["max"].as_u64().unwrap_or(0),
            percent: c["percent"].as_f64().unwrap_or(0.0),
            pass_count: c["pass_count"].as_u64().unwrap_or(0) as usize,
            partial_count: c["partial_count"].as_u64().unwrap_or(0) as usize,
            fail_count: c["fail_count"].as_u64().unwrap_or(0) as usize,
        })
        .collect();

    let capabilities: Vec<ToolEvalCapabilityScore> = scores
        .get("capability_scores")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|c| ToolEvalCapabilityScore {
            capability: c["capability"].as_str().unwrap_or("").to_string(),
            label: c["label"].as_str().unwrap_or("").to_string(),
            earned: c["earned"].as_u64().unwrap_or(0),
            max: c["max"].as_u64().unwrap_or(0),
            percent: c["percent"].as_f64().unwrap_or(0.0),
            scenarios: c["scenario_ids"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0),
        })
        .collect();

    let safety_warnings: Vec<String> = raw
        .get("safety_warnings")
        .or_else(|| scores.get("safety_warnings"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();

    Ok(ToolEvalResult {
        ok: true,
        status: raw["status"].as_str().unwrap_or("completed").to_string(),
        error: None,
        final_score,
        rating,
        total_points: scores.get("total_points").and_then(Value::as_u64),
        max_points: scores.get("max_points").and_then(Value::as_u64),
        scenarios_total,
        pass_count,
        partial_count,
        fail_count,
        graded_count,
        pass_rate_pct,
        completion_rate_pct,
        deployability: raw
            .get("deployability")
            .and_then(Value::as_f64)
            .or_else(|| scores.get("deployability").and_then(Value::as_f64)),
        responsiveness: raw
            .get("responsiveness")
            .and_then(Value::as_f64)
            .or_else(|| scores.get("responsiveness").and_then(Value::as_f64)),
        median_turn_ms: scores.get("median_turn_ms").and_then(Value::as_f64),
        total_tokens: scores.get("total_tokens").and_then(Value::as_u64),
        wall_s: 0.0,
        tool_eval_version: raw["tool_eval_bench_version"].as_str().map(str::to_owned),
        config_fingerprint: raw["config"]["config_fingerprint"]
            .as_str()
            .map(str::to_owned),
        leaderboard_settings: false,
        hardmode: false,
        parallel: 4,
        artifacts_dir: None,
        report_path: raw["report_path"].as_str().map(str::to_owned),
        safety_warnings,
        categories,
        capabilities,
        not_passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_eval_bench_v1_schema() {
        let sample = r#"{
            "schema_version": "1",
            "tool_eval_bench_version": "2.7.1.dev14+g570951a77",
            "final_score": 91,
            "rating": "★★★★★ Excellent",
            "deployability": 90,
            "responsiveness": 86,
            "status": "completed",
            "safety_warnings": ["TC-85: duplicate notification"],
            "config": {"config_fingerprint": "9e07d72f3599"},
            "scores": {
                "final_score": 91,
                "total_points": 5,
                "max_points": 6,
                "completion_rate": 100.0,
                "category_scores": [
                    {"category": "A", "label": "Tool Selection", "earned": 4, "max": 4, "percent": 100, "pass_count": 2, "partial_count": 0, "fail_count": 0}
                ],
                "capability_scores": [
                    {"capability": "idempotency", "label": "Idempotency", "earned": 1, "max": 2, "percent": 50, "scenario_ids": ["TC-85"]}
                ],
                "scenario_results": [
                    {"scenario_id": "TC-01", "status": "pass", "points": 2, "summary": "ok"},
                    {"scenario_id": "TC-02", "status": "pass", "points": 2, "summary": "ok"},
                    {"scenario_id": "TC-85", "status": "partial", "points": 1, "summary": "dup"}
                ]
            }
        }"#;
        let parsed = parse_tool_eval_json(sample).unwrap();
        assert!(parsed.ok);
        assert_eq!(parsed.final_score, Some(91.0));
        assert_eq!(parsed.pass_count, 2);
        assert_eq!(parsed.partial_count, 1);
        assert_eq!(parsed.fail_count, 0);
        assert_eq!(parsed.categories.len(), 1);
        assert_eq!(parsed.capabilities.len(), 1);
        assert_eq!(parsed.not_passed.len(), 1);
        assert_eq!(parsed.safety_warnings.len(), 1);
        assert_eq!(parsed.config_fingerprint.as_deref(), Some("9e07d72f3599"));
    }

    #[test]
    fn splits_quoted_extra_args() {
        assert_eq!(
            split_extra_args(r#"--scenarios TC-01 TC-02 --tag "my run""#),
            vec!["--scenarios", "TC-01", "TC-02", "--tag", "my run"]
        );
    }
}

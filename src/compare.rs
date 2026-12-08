use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::models::AstrolabeReport;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetricDiff {
    pub group: String,
    pub label: String,
    pub unit: String,
    pub higher_is_better: bool,
    pub baseline: f64,
    pub candidate: f64,
    pub delta_pct: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub warnings: Vec<String>,
    pub diffs: Vec<MetricDiff>,
}

pub fn load_report(path: &Path) -> Result<AstrolabeReport> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read report {}", path.display()))?;
    let report: AstrolabeReport = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse Astrolabe JSON {}", path.display()))?;
    Ok(report)
}

pub fn compare_reports(base: &AstrolabeReport, cand: &AstrolabeReport) -> ComparisonReport {
    let mut warnings = Vec::new();
    let mut diffs = Vec::new();

    if base.provenance.config.seed != cand.provenance.config.seed {
        warnings.push(format!(
            "Seed mismatch: baseline={} vs candidate={}",
            base.provenance.config.seed, cand.provenance.config.seed
        ));
    }
    if base.provenance.config.profile != cand.provenance.config.profile {
        warnings.push(format!(
            "Profile mismatch: baseline={:?} vs candidate={:?}",
            base.provenance.config.profile, cand.provenance.config.profile
        ));
    }
    let base_model = base.provenance.model.as_ref().map(|m| m.id.as_str());
    let cand_model = cand.provenance.model.as_ref().map(|m| m.id.as_str());
    if base_model != cand_model {
        warnings.push(format!(
            "Model mismatch: baseline={:?} vs candidate={:?}",
            base_model, cand_model
        ));
    }
    let base_temp = base
        .provenance
        .model
        .as_ref()
        .and_then(|m| m.resolve_temperature(base.provenance.config.decode_temperature).effective)
        .or(base.provenance.config.decode_temperature);
    let cand_temp = cand
        .provenance
        .model
        .as_ref()
        .and_then(|m| m.resolve_temperature(cand.provenance.config.decode_temperature).effective)
        .or(cand.provenance.config.decode_temperature);
    if let (Some(bt), Some(ct)) = (base_temp, cand_temp)
        && (bt - ct).abs() > 1e-6
    {
        warnings.push(format!(
            "Effective temperature mismatch: baseline=T={bt:.2} vs candidate=T={ct:.2}"
        ));
    }
    if base.telemetry.any_throttled {
        warnings.push(format!(
            "Baseline run experienced GPU throttling: {}",
            base.telemetry.throttle_events.join(", ")
        ));
    }
    if cand.telemetry.any_throttled {
        warnings.push(format!(
            "Candidate run experienced GPU throttling: {}",
            cand.telemetry.throttle_events.join(", ")
        ));
    }
    if base.provenance.cancelled_early || cand.provenance.cancelled_early {
        warnings.push("One or both runs were cancelled early (partial results).".into());
    }

    let push_diff = |diffs: &mut Vec<MetricDiff>,
                     group: &str,
                     label: String,
                     unit: &str,
                     higher_is_better: bool,
                     b: f64,
                     c: f64| {
        if b.is_finite() && c.is_finite() && b.abs() > 1e-9 {
            let delta_pct = ((c - b) / b) * 100.0;
            diffs.push(MetricDiff {
                group: group.to_string(),
                label,
                unit: unit.to_string(),
                higher_is_better,
                baseline: b,
                candidate: c,
                delta_pct,
            });
        }
    };

    // Prefill diffs matched by label
    if let (Some(bp), Some(cp)) = (&base.prefill, &cand.prefill) {
        for bpt in &bp.points {
            if let Some(cpt) = cp.points.iter().find(|p| p.label == bpt.label) {
                if let (Some(bv), Some(cv)) = (bpt.prefill_tok_s, cpt.prefill_tok_s) {
                    push_diff(
                        &mut diffs,
                        "Prefill",
                        format!("{} prefill", bpt.label),
                        "tok/s",
                        true,
                        bv,
                        cv,
                    );
                }
                if let (Some(bv), Some(cv)) = (bpt.ttft_ms, cpt.ttft_ms) {
                    push_diff(
                        &mut diffs,
                        "Prefill",
                        format!("{} TTFT", bpt.label),
                        "ms",
                        false,
                        bv,
                        cv,
                    );
                }
            }
        }
    }

    // Decode diffs matched by (domain, concurrency)
    if let (Some(bd), Some(cd)) = (&base.decode, &cand.decode) {
        for bc in &bd.cells {
            if let Some(cc) = cd
                .cells
                .iter()
                .find(|c| c.domain == bc.domain && c.concurrency == bc.concurrency)
            {
                let tag = format!("{} C{}", bc.domain.label(), bc.concurrency);
                push_diff(
                    &mut diffs,
                    "Decode",
                    format!("{tag} agg"),
                    "tok/s",
                    true,
                    bc.aggregate_tok_s,
                    cc.aggregate_tok_s,
                );
                if let (Some(bp), Some(cp)) = (bc.peak_1s_agg_tok_s, cc.peak_1s_agg_tok_s) {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} 1s-peak"),
                        "tok/s",
                        true,
                        bp,
                        cp,
                    );
                }
                if let (Some(bs), Some(cs)) = (bc.verify_steps_per_sec, cc.verify_steps_per_sec) {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} steps"),
                        "steps/s",
                        true,
                        bs,
                        cs,
                    );
                }
                if let (Some(bm), Some(cm)) = (bc.mtp_acceptance_rate, cc.mtp_acceptance_rate) {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} MTP"),
                        "%",
                        true,
                        bm * 100.0,
                        cm * 100.0,
                    );
                }
                if bc.itl_ms.count > 0 && cc.itl_ms.count > 0 {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} ITL p95"),
                        "ms",
                        false,
                        bc.itl_ms.p95,
                        cc.itl_ms.p95,
                    );
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} ITL max"),
                        "ms",
                        false,
                        bc.itl_ms.max,
                        cc.itl_ms.max,
                    );
                }
            }
        }
    }

    // Mixed traffic diffs
    if let (Some(bm), Some(cm)) = (&base.mixed, &cand.mixed) {
        if bm.trace_sha256 != cm.trace_sha256 {
            warnings.push(format!(
                "Mixed trace SHA mismatch: baseline={} vs candidate={}",
                &bm.trace_sha256[..bm.trace_sha256.len().min(12)],
                &cm.trace_sha256[..cm.trace_sha256.len().min(12)]
            ));
        }
        push_diff(
            &mut diffs,
            "Mixed",
            "Aggregate".into(),
            "tok/s",
            true,
            bm.aggregate_tok_s,
            cm.aggregate_tok_s,
        );
        if bm.itl_ms.count > 0 && cm.itl_ms.count > 0 {
            push_diff(
                &mut diffs,
                "Mixed",
                "ITL p95".into(),
                "ms",
                false,
                bm.itl_ms.p95,
                cm.itl_ms.p95,
            );
            push_diff(
                &mut diffs,
                "Mixed",
                "ITL max".into(),
                "ms",
                false,
                bm.itl_ms.max,
                cm.itl_ms.max,
            );
        }
        if let (Some(bs), Some(cs)) = (bm.verify_steps_per_sec, cm.verify_steps_per_sec) {
            push_diff(
                &mut diffs,
                "Mixed",
                "Verify steps".into(),
                "steps/s",
                true,
                bs,
                cs,
            );
        }
    }

    // Opt-in eval profile diffs matched by profile_id
    for be in &base.evals {
        if let Some(ce) = cand.evals.iter().find(|e| e.profile_id == be.profile_id) {
            push_diff(
                &mut diffs,
                "Eval",
                format!("{} pass%", be.profile_id),
                "%",
                true,
                be.pass_rate_pct,
                ce.pass_rate_pct,
            );
            if be.completion_tokens.count > 0 && ce.completion_tokens.count > 0 {
                push_diff(
                    &mut diffs,
                    "Eval",
                    format!("{} tok p50", be.profile_id),
                    "tok",
                    false,
                    be.completion_tokens.p50,
                    ce.completion_tokens.p50,
                );
            }
        }
    }

    // tool-eval-bench diff
    if let (Some(bt), Some(ct)) = (&base.tool_eval, &cand.tool_eval)
        && let (Some(bs), Some(cs)) = (bt.final_score, ct.final_score)
    {
        push_diff(
            &mut diffs,
            "ToolEval",
            "tool-eval-bench".into(),
            "pts",
            true,
            bs,
            cs,
        );
    }

    // SPEED-Bench diffs (Qualitative macro + per-domain τ & Throughput cells)
    if let (Some(bsb), Some(csb)) = (&base.speed_bench, &cand.speed_bench) {
        if bsb.per_category_cap != csb.per_category_cap {
            warnings.push(format!(
                "SPEED-Bench per-category cap mismatch: baseline={:?} vs candidate={:?}",
                bsb.per_category_cap, csb.per_category_cap
            ));
        }
        if bsb.skipped_placeholder_count != csb.skipped_placeholder_count {
            warnings.push(format!(
                "SPEED-Bench skipped gated rows mismatch: baseline={} vs candidate={}",
                bsb.skipped_placeholder_count, csb.skipped_placeholder_count
            ));
        }
        if let (Some(bt), Some(ct)) = (bsb.macro_acceptance_len, csb.macro_acceptance_len) {
            push_diff(
                &mut diffs,
                "SPEED-Qual",
                "Macro τ".into(),
                "tok/stp",
                true,
                bt,
                ct,
            );
        }
        for bc in &bsb.qualitative {
            if let Some(cc) = csb.qualitative.iter().find(|c| c.category == bc.category) {
                if let (Some(bt), Some(ct)) = (bc.mean_acceptance_len, cc.mean_acceptance_len) {
                    push_diff(
                        &mut diffs,
                        "SPEED-Qual",
                        format!("{} τ", bc.category),
                        "tok/stp",
                        true,
                        bt,
                        ct,
                    );
                }
                if bc.request_decode_tok_s.count > 0 && cc.request_decode_tok_s.count > 0 {
                    push_diff(
                        &mut diffs,
                        "SPEED-Qual",
                        format!("{} dec", bc.category),
                        "tok/s",
                        true,
                        bc.request_decode_tok_s.mean,
                        cc.request_decode_tok_s.mean,
                    );
                }
            }
        }
        for bc in &bsb.throughput {
            if let Some(cc) = csb.throughput.iter().find(|c| {
                c.isl_label == bc.isl_label
                    && c.entropy_tier == bc.entropy_tier
                    && c.concurrency == bc.concurrency
            }) {
                let tag = format!("{} {} C{}", bc.isl_label, bc.entropy_tier, bc.concurrency);
                push_diff(
                    &mut diffs,
                    "SPEED-TP",
                    format!("{tag} agg"),
                    "tok/s",
                    true,
                    bc.aggregate_tok_s,
                    cc.aggregate_tok_s,
                );
                if let (Some(bt), Some(ct)) = (bc.mean_acceptance_len, cc.mean_acceptance_len) {
                    push_diff(
                        &mut diffs,
                        "SPEED-TP",
                        format!("{tag} τ"),
                        "tok/stp",
                        true,
                        bt,
                        ct,
                    );
                }
            }
        }
    }

    ComparisonReport { warnings, diffs }
}

pub fn format_comparison_table(comp: &ComparisonReport) -> String {
    let mut out = String::new();
    if !comp.warnings.is_empty() {
        out.push_str("WARNINGS:\n");
        for w in &comp.warnings {
            out.push_str(&format!("  ! {w}\n"));
        }
        out.push('\n');
    }
    out.push_str(&format!(
        "{:<8}  {:<26}  {:>12}  {:>12}  {:>10}  {}\n",
        "SUITE", "METRIC", "BASELINE", "CANDIDATE", "DELTA", "STATUS"
    ));
    out.push_str(&"-".repeat(82));
    out.push('\n');

    for d in &comp.diffs {
        let improved = if d.higher_is_better {
            d.delta_pct > 2.0
        } else {
            d.delta_pct < -2.0
        };
        let regressed = if d.higher_is_better {
            d.delta_pct < -2.0
        } else {
            d.delta_pct > 2.0
        };
        let status = if improved {
            "BETTER"
        } else if regressed {
            "REGRESSED"
        } else {
            "~FLAT"
        };
        out.push_str(&format!(
            "{:<8}  {:<26}  {:>9.2} {:<3} {:>9.2} {:<3} {:>+9.1}%  {}\n",
            d.group,
            d.label,
            d.baseline,
            d.unit,
            d.candidate,
            d.unit,
            d.delta_pct,
            status
        ));
    }
    out
}

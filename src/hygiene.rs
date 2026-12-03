use crate::models::HygieneReport;

const LEAKED_MARKERS: &[&str] = &[
    "<|endoftext|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜>",
    "</s>",
];

/// Lightweight zero-allocation-heavy scanner for silent model/kernel/template corruption.
pub fn scan_output(text: &str, reasoning: &str, expect_non_empty: bool) -> HygieneReport {
    let combined_len = text.trim().len() + reasoning.trim().len();
    let empty_output = expect_non_empty && combined_len == 0;

    let replacement_char_count = text.chars().filter(|&c| c == '\u{FFFD}').count()
        + reasoning.chars().filter(|&c| c == '\u{FFFD}').count();

    let mut leaked_special_tokens = Vec::new();
    for &marker in LEAKED_MARKERS {
        if text.contains(marker) || reasoning.contains(marker) {
            leaked_special_tokens.push(marker.to_string());
        }
    }

    let degenerate_repetition = detect_repetition_loop(text) || detect_repetition_loop(reasoning);

    let mut notes = Vec::new();
    if empty_output {
        notes.push("empty response".into());
    }
    if replacement_char_count > 0 {
        notes.push(format!("{replacement_char_count} U+FFFD replacement chars"));
    }
    if !leaked_special_tokens.is_empty() {
        notes.push(format!(
            "leaked template tokens: {}",
            leaked_special_tokens.join(", ")
        ));
    }
    if degenerate_repetition {
        notes.push("degenerate n-gram repetition loop detected".into());
    }

    HygieneReport {
        replacement_char_count,
        degenerate_repetition,
        leaked_special_tokens,
        empty_output,
        notes,
    }
}

/// Detects sustained tail repetition (e.g. a 12-to-80 char phrase repeated 6+ times consecutively).
fn detect_repetition_loop(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 160 {
        return false;
    }
    // Check last 800 bytes for consecutive repeated periods.
    let tail = &bytes[bytes.len().saturating_sub(800)..];
    for period in 8..=80 {
        let needed = period * 6;
        if tail.len() < needed {
            continue;
        }
        let window = &tail[tail.len() - needed..];
        let pat = &window[..period];
        // Ignore pure whitespace padding (e.g. indentation or markdown tables).
        if pat.iter().all(|b| b.is_ascii_whitespace() || *b == b'-' || *b == b'=') {
            continue;
        }
        if window.chunks_exact(period).all(|c| c == pat) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_corrupt_and_repetitive_outputs() {
        let clean = scan_output("Hello, world! This is a coherent sentence.", "", true);
        assert!(clean.is_clean());

        let leaked = scan_output("answer<|im_end|>garbage", "", true);
        assert!(!leaked.is_clean());
        assert_eq!(leaked.leaked_special_tokens, vec!["<|im_end|>"]);

        let loop_text = "The kernel failed. ".repeat(12);
        let rep = scan_output(&loop_text, "", true);
        assert!(rep.degenerate_repetition);
        assert!(!rep.is_clean());
    }
}

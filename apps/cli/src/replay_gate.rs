//! Four-dimensional real-history voice regression gate (`clade:PM-33` P0 #1).
//!
//! Enforces four hard engineering redlines before any voice or personalization PR ships:
//! 1. **Zero regression on 100 curated real-history cases**
//!    (`benchmarks/voice_replay_gate_100.json`), with optional per-case comparison against a saved
//!    baseline JSON report.
//! 2. **0.0% false-positive corruption rate** on anti-hijack / anti-corruption probes (`Hugging
//!    Face`, `Face ID`, `Rust AI`, `Pitoc`, idioms, ordinary prose).
//! 3. **Warm real-WAV latency redline** (`P50 < 200 ms`, long-utterance `>= 8s` `P95 < 500 ms`)
//!    when `--wav-dir` is supplied, plus live `voice_debug_log` latency observability from `--db`.
//! 4. **Offline implicit-edit miner Precision >= 98.0%** on a read-only audit of `user_store.db`.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail};
use chime_lexicon::{
    CompiledDict, PersonalConfusionEntry, UserStore, contains_sensitive_or_noise_pattern,
    is_safe_confusion_pair, normalize_confusion_slip,
};
use chime_rewrite::{verify_and_repair_entity_fidelity, verify_and_repair_numeric_fidelity};
use chime_voice::{
    PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, Qwen3AsrEngine, VoiceOutputStyle,
    finalize_voice_deterministic, polish_voice_transcript,
};
use serde::{Deserialize, Serialize};

/// CLI options for `chime replay-gate`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct ReplayGateOptions {
    /// Path to the curated 100-case JSON suite.
    pub suite_path: PathBuf,
    /// Optional compiled `.imedict` for English dictionary protection.
    pub en_dict_path: Option<PathBuf>,
    /// Optional `tech-developer.imepack` directory for domain OOV & anti-hijack probes.
    pub tech_pack_path: Option<PathBuf>,
    /// Optional path to `user_store.db` for read-only Dimension-4 miner Precision & latency stats.
    pub db_path: Option<PathBuf>,
    /// Optional directory containing real `.wav` debug recordings for Dimension-3 warm latency.
    pub wav_dir: Option<PathBuf>,
    /// Optional voice ASR model directory used with `--wav-dir`.
    pub voice_model_dir: Option<PathBuf>,
    /// Maximum number of `.wav` files to benchmark in Dimension-3.
    pub max_wavs: usize,
    /// Optional path to save structured JSON report.
    pub report_out: Option<PathBuf>,
    /// Optional path to a previous JSON report; any PASS->FAIL case fails the gate.
    pub baseline_path: Option<PathBuf>,
    /// Warm overall latency P50 budget in ms (Dimension-3).
    pub max_p50_ms: u64,
    /// Warm long-utterance (`>= 8s`) latency P95 budget in ms (Dimension-3).
    pub max_long_p95_ms: u64,
    /// Minimum offline `mine_implicit_edits` precision percentage (Dimension-4).
    pub min_miner_precision_pct: f64,
    /// Minimum overall 100-case pass rate percentage (Dimension-1).
    pub min_pass_rate_pct: f64,
}

#[derive(Debug, Deserialize)]
struct ReplaySuite {
    version: String,
    #[serde(default)]
    description: String,
    cases: Vec<ReplayCase>,
}

#[derive(Debug, Deserialize)]
struct ReplayCase {
    id: String,
    category: String,
    mode: String,
    draft: String,
    #[serde(default)]
    polished: Option<String>,
    #[serde(default)]
    personal_terms: Vec<String>,
    #[serde(default)]
    confusions: Vec<ReplayConfusionSpec>,
    #[serde(default)]
    use_tech_pack: bool,
    #[serde(default)]
    anti_corruption: bool,
    #[serde(default)]
    must_contain: Vec<String>,
    #[serde(default)]
    must_not_contain: Vec<String>,
    #[serde(default)]
    expect_exact: Option<String>,
    #[serde(default)]
    min_len_ratio: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct ReplayConfusionSpec {
    slip: String,
    canonical: String,
    #[serde(default = "default_confirm_count")]
    confirm_count: u32,
    #[serde(default = "default_true")]
    enabled: bool,
}

const fn default_confirm_count() -> u32 {
    2
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CaseOutcome {
    id: String,
    category: String,
    anti_corruption: bool,
    passed: bool,
    output: String,
    reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CategoryStats {
    total: usize,
    passed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WavLatencyReport {
    wav_count: usize,
    long_wav_count: usize,
    overall_p50_ms: u64,
    overall_p95_ms: u64,
    long_p95_ms: Option<u64>,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LiveLogLatencySummary {
    sample_count: usize,
    short_p50_ms: Option<u64>,
    long_p95_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MinerPrecisionReport {
    db_path: String,
    total_mined: usize,
    clean_mined: usize,
    noisy_examples: Vec<String>,
    precision_pct: f64,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReplayGateReport {
    suite_version: String,
    total_cases: usize,
    passed_cases: usize,
    pass_rate_pct: f64,
    anti_corruption_total: usize,
    anti_corruption_failures: usize,
    false_positive_corruption_pct: f64,
    baseline_regressions: Vec<String>,
    by_category: HashMap<String, CategoryStats>,
    wav_latency: Option<WavLatencyReport>,
    live_log_latency: Option<LiveLogLatencySummary>,
    miner_precision: Option<MinerPrecisionReport>,
    elapsed_ms: u64,
    all_redlines_passed: bool,
    cases: Vec<CaseOutcome>,
}

fn evaluate_suite_cases(
    cases: &[ReplayCase],
    en_dict: Option<&CompiledDict>,
    tech_pack: Option<&PackDictRag>,
    empty_pack: &PackDictRag,
) -> (
    Vec<CaseOutcome>,
    HashMap<String, CategoryStats>,
    usize,
    usize,
    usize,
) {
    let mut outcomes = Vec::with_capacity(cases.len());
    let mut by_category: HashMap<String, CategoryStats> = HashMap::new();
    let mut passed_cases = 0usize;
    let mut ac_total = 0usize;
    let mut ac_failures = 0usize;

    for case in cases {
        let pack_ref = if case.use_tech_pack {
            tech_pack.unwrap_or(empty_pack)
        } else {
            empty_pack
        };
        let output = evaluate_case(case, en_dict, pack_ref);
        let reasons = check_assertions(case, &output);
        let passed = reasons.is_empty();
        if passed {
            passed_cases += 1;
        }
        if case.anti_corruption {
            ac_total += 1;
            if !passed {
                ac_failures += 1;
            }
        }
        let stats = by_category
            .entry(case.category.clone())
            .or_insert(CategoryStats {
                total: 0,
                passed: 0,
            });
        stats.total += 1;
        if passed {
            stats.passed += 1;
        }
        outcomes.push(CaseOutcome {
            id: case.id.clone(),
            category: case.category.clone(),
            anti_corruption: case.anti_corruption,
            passed,
            output,
            reasons,
        });
    }
    (outcomes, by_category, passed_cases, ac_total, ac_failures)
}

fn find_baseline_regressions(
    baseline_path: Option<&Path>,
    outcomes: &[CaseOutcome],
) -> Result<Vec<String>> {
    let Some(base_path) = baseline_path else {
        return Ok(Vec::new());
    };
    let base_json = fs::read_to_string(base_path)
        .with_context(|| format!("failed to read baseline {}", base_path.display()))?;
    let base_report: ReplayGateReport = serde_json::from_str(&base_json)
        .with_context(|| format!("failed to parse baseline {}", base_path.display()))?;
    let prev_passed: HashSet<&str> = base_report
        .cases
        .iter()
        .filter(|c| c.passed)
        .map(|c| c.id.as_str())
        .collect();
    Ok(outcomes
        .iter()
        .filter(|cur| !cur.passed && prev_passed.contains(cur.id.as_str()))
        .map(|cur| cur.id.clone())
        .collect())
}

/// Runs all four dimensions of `chime replay-gate` and returns an error if any redline fails.
pub fn run_replay_gate(opts: &ReplayGateOptions) -> Result<()> {
    let t0 = Instant::now();
    let raw_json = fs::read_to_string(&opts.suite_path)
        .with_context(|| format!("failed to read replay suite {}", opts.suite_path.display()))?;
    let suite: ReplaySuite = serde_json::from_str(&raw_json)
        .with_context(|| format!("failed to parse replay suite {}", opts.suite_path.display()))?;

    if suite.cases.is_empty() {
        bail!(
            "replay suite {} contains zero cases",
            opts.suite_path.display()
        );
    }

    let en_dict = resolve_en_dict(opts.en_dict_path.as_deref());
    let tech_pack = resolve_tech_pack(opts.tech_pack_path.as_deref());
    let empty_pack = PackDictRag::from_paths::<&Path>(&[]);

    let (outcomes, by_category, passed_cases, ac_total, ac_failures) = evaluate_suite_cases(
        &suite.cases,
        en_dict.as_ref(),
        tech_pack.as_ref(),
        &empty_pack,
    );
    let baseline_regressions = find_baseline_regressions(opts.baseline_path.as_deref(), &outcomes)?;

    // Dimension 3: optional real-WAV warm latency gate.
    let wav_latency = if let Some(wav_dir) = opts.wav_dir.as_deref() {
        Some(run_wav_latency_gate(
            wav_dir,
            opts.voice_model_dir.as_deref(),
            opts.max_wavs,
            opts.max_p50_ms,
            opts.max_long_p95_ms,
            en_dict.as_ref(),
            tech_pack.as_ref().unwrap_or(&empty_pack),
        )?)
    } else {
        None
    };

    // Dimension 4 + live log observability on read-only copy of user_store.db.
    let db_resolved = resolve_db_path(opts.db_path.as_deref());
    let (miner_precision, live_log_latency) = if let Some(db_path) = db_resolved.as_deref() {
        let miner = audit_miner_precision(db_path, en_dict.as_ref(), opts.min_miner_precision_pct)?;
        let live_lat = summarize_live_voice_debug_log(db_path);
        (Some(miner), live_lat)
    } else {
        (None, None)
    };

    #[allow(clippy::cast_precision_loss)]
    let pass_rate_pct = (passed_cases as f64) * 100.0 / (suite.cases.len() as f64);
    #[allow(clippy::cast_precision_loss)]
    let fp_pct = if ac_total == 0 {
        0.0
    } else {
        (ac_failures as f64) * 100.0 / (ac_total as f64)
    };

    let dim1_ok = pass_rate_pct >= opts.min_pass_rate_pct && baseline_regressions.is_empty();
    let dim2_ok = ac_failures == 0;
    let dim3_ok = wav_latency.as_ref().is_none_or(|r| r.passed);
    let dim4_ok = miner_precision.as_ref().is_none_or(|r| r.passed);
    let all_redlines_passed = dim1_ok && dim2_ok && dim3_ok && dim4_ok;

    let elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    let report = ReplayGateReport {
        suite_version: suite.version,
        total_cases: suite.cases.len(),
        passed_cases,
        pass_rate_pct,
        anti_corruption_total: ac_total,
        anti_corruption_failures: ac_failures,
        false_positive_corruption_pct: fp_pct,
        baseline_regressions,
        by_category,
        wav_latency,
        live_log_latency,
        miner_precision,
        elapsed_ms,
        all_redlines_passed,
        cases: outcomes,
    };

    print_summary(&report, opts, &suite.description);

    if let Some(out_path) = opts.report_out.as_deref() {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("failed to write report to {}", out_path.display()))?;
        println!(
            "Saved structured replay-gate report -> {}",
            out_path.display()
        );
    }

    if !report.all_redlines_passed {
        bail!("chime replay-gate FAILED one or more PM-33 redlines");
    }
    Ok(())
}

fn evaluate_case(
    case: &ReplayCase,
    en_dict: Option<&CompiledDict>,
    pack_rag: &PackDictRag,
) -> String {
    let phonetic_memory =
        PhoneticMemoryIndex::from_terms(case.personal_terms.iter().map(String::as_str));
    let confusion_entries: Vec<PersonalConfusionEntry> = case
        .confusions
        .iter()
        .map(|spec| PersonalConfusionEntry {
            slip_raw: spec.slip.clone(),
            slip_norm: normalize_confusion_slip(&spec.slip),
            canonical: spec.canonical.clone(),
            context_tags: String::new(),
            confidence: 0.95,
            source: "replay_gate".to_string(),
            confirm_count: spec.confirm_count,
            enabled: spec.enabled,
            last_seen_secs: 0,
        })
        .collect();
    let confusions = PersonalConfusionGraph::from_entries(confusion_entries);
    let rag_hits = case.personal_terms.clone();

    match case.mode.as_str() {
        "finalize_only" => finalize_voice_deterministic(
            &phonetic_memory,
            pack_rag,
            &confusions,
            en_dict,
            &rag_hits,
            &case.draft,
        ),
        "polish_transcript" => {
            polish_voice_transcript(&case.draft, VoiceOutputStyle::LightClean, true)
        }
        "entity_guard" => {
            let candidate = case.polished.as_deref().unwrap_or(&case.draft);
            verify_and_repair_entity_fidelity(&case.draft, candidate)
        }
        "numeric_guard" => {
            let candidate = case.polished.as_deref().unwrap_or(&case.draft);
            verify_and_repair_numeric_fidelity(&case.draft, candidate)
        }
        "full_pipeline" => {
            let polished = polish_voice_transcript(&case.draft, VoiceOutputStyle::LightClean, true);
            let finalized = finalize_voice_deterministic(
                &phonetic_memory,
                pack_rag,
                &confusions,
                en_dict,
                &rag_hits,
                &polished,
            );
            let entity_safe = verify_and_repair_entity_fidelity(&case.draft, &finalized);
            verify_and_repair_numeric_fidelity(&case.draft, &entity_safe)
        }
        other => format!("[UNSUPPORTED_MODE:{other}]"),
    }
}

fn check_assertions(case: &ReplayCase, output: &str) -> Vec<String> {
    let mut reasons = Vec::new();
    if let Some(exact) = case.expect_exact.as_deref()
        && output != exact
    {
        reasons.push(format!("expected exact `{exact}`, got `{output}`"));
    }
    for needle in &case.must_contain {
        if !output.contains(needle.as_str()) {
            reasons.push(format!("missing `{needle}` in `{output}`"));
        }
    }
    for forbidden in &case.must_not_contain {
        if output.contains(forbidden.as_str()) {
            reasons.push(format!("forbidden `{forbidden}` appeared in `{output}`"));
        }
    }
    if let Some(min_ratio) = case.min_len_ratio {
        let draft_chars = case.draft.chars().filter(|c| !c.is_whitespace()).count();
        let out_chars = output.chars().filter(|c| !c.is_whitespace()).count();
        #[allow(clippy::cast_precision_loss)]
        let ratio = if draft_chars == 0 {
            1.0
        } else {
            (out_chars as f64) / (draft_chars as f64)
        };
        if ratio < min_ratio {
            reasons.push(format!(
                "length ratio {ratio:.3} < min {min_ratio:.3} (possible truncation/swallow)"
            ));
        }
    }
    reasons
}

fn resolve_en_dict(explicit: Option<&Path>) -> Option<CompiledDict> {
    let mut candidates = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    candidates.push(PathBuf::from("dist/core.imedict"));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(&home)
                .join("Library/Input Methods/Chime.app/Contents/Resources/core.imedict"),
        );
    }
    for path in candidates {
        if path.is_file()
            && let Ok(dict) = CompiledDict::open_mmap(&path)
        {
            return Some(dict);
        }
    }
    None
}

fn resolve_tech_pack(explicit: Option<&Path>) -> Option<PackDictRag> {
    let mut candidates = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    candidates.push(PathBuf::from("dist/packs/tech-developer.imepack"));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(&home)
                .join("Library/Application Support/Chime/packs/tech-developer.imepack"),
        );
    }
    for path in candidates {
        if path.exists() {
            let rag = PackDictRag::from_paths(&[&path]);
            if !rag.is_empty() {
                return Some(rag);
            }
        }
    }
    None
}

fn resolve_db_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_file().then(|| p.to_path_buf());
    }
    if let Ok(home) = std::env::var("HOME") {
        let default_db =
            PathBuf::from(home).join("Library/Application Support/Chime/user_store.db");
        if default_db.is_file() {
            return Some(default_db);
        }
    }
    None
}

fn resolve_voice_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_dir().then(|| p.to_path_buf());
    }
    if let Ok(home) = std::env::var("HOME") {
        let base = PathBuf::from(home).join("Library/Application Support/Chime/voice-models");
        for sub in ["pro-1.7b-a8e4d4-g64", "qwen3-asr-0.6b-a4e8d4-g64"] {
            let dir = base.join(sub);
            if dir.join("voice_config.json").is_file() && dir.join("model.safetensors").is_file() {
                return Some(dir);
            }
        }
        if let Ok(entries) = fs::read_dir(&base) {
            for ent in entries.flatten() {
                let dir = ent.path();
                if dir.is_dir()
                    && dir.join("voice_config.json").is_file()
                    && dir.join("model.safetensors").is_file()
                {
                    return Some(dir);
                }
            }
        }
    }
    None
}

fn read_wav_mono_16k_f32(path: &Path) -> Result<(Vec<f32>, u64)> {
    let bytes = fs::read(path).with_context(|| format!("failed to read WAV {}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header in {}", path.display());
    }
    let mut offset = 12usize;
    let mut sample_rate = 16_000u32;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut pcm_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let data_end = data_start.saturating_add(chunk_len).min(bytes.len());
        if chunk_id == b"fmt " && data_end - data_start >= 16 {
            channels = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
        } else if chunk_id == b"data" {
            pcm_slice = Some(&bytes[data_start..data_end]);
            break;
        }
        offset = data_end + (chunk_len % 2);
    }

    let raw =
        pcm_slice.ok_or_else(|| anyhow::anyhow!("missing data chunk in {}", path.display()))?;
    if bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        bail!(
            "unsupported WAV format in {} ({}Hz, {}ch, {}bit)",
            path.display(),
            sample_rate,
            channels,
            bits_per_sample
        );
    }
    let stride = usize::from(channels) * 2;
    let frame_count = raw.len() / stride;
    let mut mono = Vec::with_capacity(frame_count);
    for frame in raw.chunks_exact(stride) {
        let s = i16::from_le_bytes([frame[0], frame[1]]);
        mono.push(f32::from(s) / 32_768.0);
    }
    let audio_ms = (mono.len() as u64).saturating_mul(1000) / u64::from(sample_rate);
    Ok((mono, audio_ms))
}

fn percentile_u64(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_wav_latency_gate(
    wav_dir: &Path,
    explicit_model_dir: Option<&Path>,
    max_wavs: usize,
    max_p50_ms: u64,
    max_long_p95_ms: u64,
    en_dict: Option<&CompiledDict>,
    pack_rag: &PackDictRag,
) -> Result<WavLatencyReport> {
    let model_dir = resolve_voice_model_dir(explicit_model_dir).ok_or_else(|| {
        anyhow::anyhow!("--wav-dir requested but no voice model found (pass --voice-model)")
    })?;
    let engine = Qwen3AsrEngine::load_from_dir(&model_dir).with_context(|| {
        format!(
            "failed to load voice ASR engine from {}",
            model_dir.display()
        )
    })?;

    let mut wavs: Vec<PathBuf> = fs::read_dir(wav_dir)
        .with_context(|| format!("failed to read wav dir {}", wav_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        })
        .collect();
    wavs.sort();
    wavs.reverse(); // Most recent debug recordings first.

    let mut samples: Vec<(Vec<f32>, u64)> = Vec::new();
    for path in wavs {
        if samples.len() >= max_wavs {
            break;
        }
        if let Ok((pcm, audio_ms)) = read_wav_mono_16k_f32(&path)
            && audio_ms >= 400
            && pcm.len() <= 16_000 * 35
        {
            samples.push((pcm, audio_ms));
        }
    }
    if samples.is_empty() {
        bail!(
            "no valid >= 400ms WAV recordings found in {}",
            wav_dir.display()
        );
    }

    // Warmup Metal shaders & KV cache once before measuring warm latency.
    let _ = engine.transcribe(&samples[0].0, "", 64);

    let empty_mem = PhoneticMemoryIndex::from_terms(std::iter::empty::<&str>());
    let empty_conf = PersonalConfusionGraph::from_entries(Vec::new());
    let mut all_ms = Vec::with_capacity(samples.len());
    let mut long_ms = Vec::new();

    for (pcm, audio_ms) in &samples {
        let t = Instant::now();
        let raw = engine.transcribe(pcm, "", 160).unwrap_or_default();
        let _finalized =
            finalize_voice_deterministic(&empty_mem, pack_rag, &empty_conf, en_dict, &[], &raw);
        let elapsed = u64::try_from(t.elapsed().as_millis()).unwrap_or(u64::MAX);
        all_ms.push(elapsed);
        if *audio_ms >= 8_000 {
            long_ms.push(elapsed);
        }
    }

    all_ms.sort_unstable();
    long_ms.sort_unstable();
    let overall_p50_ms = percentile_u64(&all_ms, 0.50);
    let overall_p95_ms = percentile_u64(&all_ms, 0.95);
    let long_p95_ms = (!long_ms.is_empty()).then(|| percentile_u64(&long_ms, 0.95));
    let passed = overall_p50_ms < max_p50_ms && long_p95_ms.is_none_or(|p95| p95 < max_long_p95_ms);

    Ok(WavLatencyReport {
        wav_count: samples.len(),
        long_wav_count: long_ms.len(),
        overall_p50_ms,
        overall_p95_ms,
        long_p95_ms,
        passed,
    })
}

fn audit_miner_precision(
    db_path: &Path,
    en_dict: Option<&CompiledDict>,
    min_precision_pct: f64,
) -> Result<MinerPrecisionReport> {
    // Copy DB to a temp file so the gate NEVER writes to or migrates the live user database.
    let tmp_path =
        std::env::temp_dir().join(format!("chime_replay_gate_audit_{}.db", std::process::id()));
    fs::copy(db_path, &tmp_path).with_context(|| {
        format!(
            "failed to snapshot {} for read-only audit",
            db_path.display()
        )
    })?;
    let store = UserStore::open_sqlite(&tmp_path)
        .with_context(|| format!("failed to open snapshot {}", tmp_path.display()))?;
    let mined = store.mine_implicit_edits_since(0, 10_000);
    drop(store);
    let _ = fs::remove_file(&tmp_path);

    let mut clean = 0usize;
    let mut noisy_examples = Vec::new();
    let _ = en_dict;
    for item in &mined {
        let mut bad_reason: Option<&str> = None;
        if contains_sensitive_or_noise_pattern(&item.slip)
            || contains_sensitive_or_noise_pattern(&item.canonical)
        {
            bad_reason = Some("sensitive_or_noise");
        } else if !is_safe_confusion_pair(&item.slip, &item.canonical) {
            bad_reason = Some("unsafe_confusion_pair");
        } else if item.slip.is_ascii()
            && item.canonical.is_ascii()
            && item.canonical.len() <= 3
            && item
                .slip
                .to_ascii_lowercase()
                .starts_with(&item.canonical.to_ascii_lowercase())
        {
            bad_reason = Some("mid_backspace_prefix_truncation");
        } else if item
            .slip
            .chars()
            .any(|c| matches!(c, '。' | '！' | '？' | '\n'))
            || item
                .canonical
                .chars()
                .any(|c| matches!(c, '。' | '！' | '？' | '\n'))
        {
            bad_reason = Some("cross_sentence_punct");
        }

        if let Some(reason) = bad_reason {
            if noisy_examples.len() < 10 {
                noisy_examples.push(format!(
                    "`{}` -> `{}` ({reason})",
                    item.slip, item.canonical
                ));
            }
        } else {
            clean += 1;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let precision_pct = if mined.is_empty() {
        100.0
    } else {
        (clean as f64) * 100.0 / (mined.len() as f64)
    };
    let passed = precision_pct >= min_precision_pct;

    Ok(MinerPrecisionReport {
        db_path: db_path.display().to_string(),
        total_mined: mined.len(),
        clean_mined: clean,
        noisy_examples,
        precision_pct,
        passed,
    })
}

fn summarize_live_voice_debug_log(db_path: &Path) -> Option<LiveLogLatencySummary> {
    let conn =
        rusqlite::Connection::open_with_flags(db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .ok()?;
    let mut stmt = conn
        .prepare(
            "SELECT audio_ms, pass1_ms, pass2_ms FROM voice_debug_log WHERE audio_ms >= 400 AND \
             pass1_ms > 0 ORDER BY id DESC LIMIT 50",
        )
        .ok()?;
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .ok()?;

    let mut short_totals = Vec::new();
    let mut long_totals = Vec::new();
    let mut count = 0usize;
    for r in rows.flatten() {
        count += 1;
        let total = u64::try_from(r.1.saturating_add(r.2)).unwrap_or(0);
        if r.0 >= 8_000 {
            long_totals.push(total);
        } else {
            short_totals.push(total);
        }
    }
    if count == 0 {
        return None;
    }
    short_totals.sort_unstable();
    long_totals.sort_unstable();
    Some(LiveLogLatencySummary {
        sample_count: count,
        short_p50_ms: (!short_totals.is_empty()).then(|| percentile_u64(&short_totals, 0.50)),
        long_p95_ms: (!long_totals.is_empty()).then(|| percentile_u64(&long_totals, 0.95)),
    })
}

fn print_summary(report: &ReplayGateReport, opts: &ReplayGateOptions, desc: &str) {
    println!("============================================================");
    println!(
        "Chime Replay Gate (PM-33) · Suite v{} ({} cases) · {} ms",
        report.suite_version, report.total_cases, report.elapsed_ms
    );
    if !desc.is_empty() {
        println!("{desc}");
    }
    println!("============================================================");

    let d1_tag = if report.pass_rate_pct >= opts.min_pass_rate_pct
        && report.baseline_regressions.is_empty()
    {
        "PASS"
    } else {
        "FAIL"
    };
    println!(
        "[Dim 1 · Accuracy & Zero Regression] [{d1_tag}] {}/{} ({:.2}%, min {:.1}%, baseline \
         regressions: {})",
        report.passed_cases,
        report.total_cases,
        report.pass_rate_pct,
        opts.min_pass_rate_pct,
        report.baseline_regressions.len(),
    );

    let mut cats: Vec<(&String, &CategoryStats)> = report.by_category.iter().collect();
    cats.sort_by_key(|(k, _)| *k);
    for (cat, st) in cats {
        println!("    - {cat:<28} {:>3}/{}", st.passed, st.total);
    }

    let d2_tag = if report.anti_corruption_failures == 0 {
        "PASS"
    } else {
        "FAIL"
    };
    println!(
        "[Dim 2 · Anti-Corruption Redline]    [{d2_tag}] false-positive corruption {}/{} ({:.2}%, \
         redline 0.00%)",
        report.anti_corruption_failures,
        report.anti_corruption_total,
        report.false_positive_corruption_pct,
    );

    if let Some(wav) = &report.wav_latency {
        let d3_tag = if wav.passed { "PASS" } else { "FAIL" };
        println!(
            "[Dim 3 · Warm Real-WAV Latency]      [{d3_tag}] n={} P50={}ms (<{}ms) P95={}ms | \
             long(n={}) P95={:?}ms (<{}ms)",
            wav.wav_count,
            wav.overall_p50_ms,
            opts.max_p50_ms,
            wav.overall_p95_ms,
            wav.long_wav_count,
            wav.long_p95_ms,
            opts.max_long_p95_ms,
        );
    } else if let Some(live) = &report.live_log_latency {
        println!(
            "[Dim 3 · Live Flight-Recorder Obs]   [INFO] last {} utts: short P50={:?}ms, \
             long(>=8s) P95={:?}ms (pass --wav-dir to enforce live inference)",
            live.sample_count, live.short_p50_ms, live.long_p95_ms,
        );
    } else {
        println!(
            "[Dim 3 · Warm Real-WAV Latency]      [SKIP] pass --wav-dir <DIR> to run live WAV \
             latency gate"
        );
    }

    if let Some(miner) = &report.miner_precision {
        let d4_tag = if miner.passed { "PASS" } else { "FAIL" };
        println!(
            "[Dim 4 · Implicit-Edit Miner Audit]  [{d4_tag}] {}/{} clean ({:.2}%, redline >= \
             {:.1}%)",
            miner.clean_mined, miner.total_mined, miner.precision_pct, opts.min_miner_precision_pct,
        );
        for noisy in &miner.noisy_examples {
            println!("    ! noisy mined pair: {noisy}");
        }
    } else {
        println!("[Dim 4 · Implicit-Edit Miner Audit]  [SKIP] no local user_store.db found");
    }

    let failures: Vec<&CaseOutcome> = report.cases.iter().filter(|c| !c.passed).collect();
    if !failures.is_empty() {
        println!("\nFailed cases ({}):", failures.len());
        for f in failures.iter().take(25) {
            println!(
                "  - [{}] {} (anti_corruption={}): {}",
                f.category,
                f.id,
                f.anti_corruption,
                f.reasons.join("; ")
            );
        }
    }
    if !report.baseline_regressions.is_empty() {
        println!(
            "\nBaseline regressions (PASS -> FAIL): {:?}",
            report.baseline_regressions
        );
    }
    println!("============================================================");
}

//! Joint dual-track lattice decoder (Pinyin + Fuzzy + Typo + English Code-Switching)
//! with Beam Search, step-by-step prefix word candidates, `NeuralReranker` hook,
//! and 60ms Anti-Jitter Freeze Window.

#![forbid(unsafe_code)]

mod finalize;
mod lattice;
mod linguistics;
mod pinyin_keys;
#[cfg(test)]
mod tests;

use chime_lexicon::{HabitMemoryPort, Lexicon, UserStore};
use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, TouchKeyHint, classify_code_switch,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::{
    lattice::{PruneScratch, materialize_node_text, node_surface},
    linguistics::{
        combine_beam_kind, extract_context_anchors, format_corrected_english_surface,
        is_grammatical_affix, is_transparent_particle, prosodic_clitic_cohesion,
        select_neural_checkpoints, syntactic_transition_penalty,
    },
    pinyin_keys::is_mid_syllable_canonical_long,
};
pub use crate::{
    linguistics::{
        apply_anti_jitter_freeze_window, apply_unmarked_pronoun_symmetry,
        promote_top_completion_into_bar,
    },
    pinyin_keys::valid_next_pinyin_keys,
};

/// Provenance of a decoded candidate span, used for UI hints (e.g. subtle typo underline).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchKind {
    /// Exact Pinyin, Shuangpin, or English match.
    Exact,
    /// Matched via enabled fuzzy Pinyin equivalence.
    Fuzzy,
    /// Matched via initial-letter abbreviation skeleton (`zgr` -> `中国人`).
    Abbreviation,
    /// Recovered via QWERTY spatial neighbor or transposition typo correction.
    TypoCorrected,
    /// Modeless English / raw code pass-through.
    CodeSwitch,
    /// Prefix verse, idiom, proverb, or English auto-completion (`tianshengwocai` ->
    /// `天生我材必有用`).
    Completion,
    /// Offline Unicode Emoji or Kaomoji suggestion (never steals `#1`, never pollutes LM context).
    Emoji,
}

/// Sanitizes externally supplied floating-point scores so `NaN` or `±Inf` never poison the
/// lattice beam or candidate ranking.
#[inline]
pub(crate) const fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Decoded candidate returned to the UI layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Rendered surface string (with Pangu spacing applied when configured).
    pub text: String,
    /// Total log-score (higher is better).
    pub score: f32,
    /// Dominant match kind across the candidate's spans.
    pub kind: MatchKind,
    /// Byte length of the raw input consumed by this candidate (`< raw_input.len()` for partial
    /// prefix selection).
    pub consumed_bytes: usize,
}

/// Request context supplied on every keystroke decode.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct DecodeContext<'a> {
    /// Left surrounding text before the cursor (up to ~64 chars for prefix KV-cache / bigram).
    pub left_context: &'a str,
    /// Active `macOS` host application bundle identifier (e.g. `com.microsoft.VSCode`).
    pub app_bundle_id: &'a str,
    /// Active keyboard scheme (Full Pinyin or Shuangpin).
    pub scheme: ShuangpinScheme,
    /// Fuzzy Pinyin configuration.
    pub fuzzy: FuzzyConfig,
    /// Whether to insert Pangu half-width spaces at Chinese-English boundaries.
    pub pangu_spacing: bool,
    /// Treat leading uppercase input (`Hello`, `Mac`) as direct English input.
    pub uppercase_triggers_english: bool,
    /// Automatically recover misspelled English words in standalone and mixed-language spans.
    pub english_auto_correct: bool,
    /// Current UNIX timestamp in seconds (for user habit decay).
    pub now_epoch_secs: u64,
    /// Optional per-keystroke 2D touch-zone neighbor hints (`touch_hints.len() == raw_input.len()`
    /// when supplied by a mobile touchscreen keyboard; empty on hardware keyboards).
    pub touch_hints: &'a [TouchKeyHint],
    /// Full Pinyin only: when the whole input is a single initial letter (`d`, `h`, `m`), resolve
    /// it to the most frequent characters of that initial, exactly as Shuangpin already does for a
    /// trailing initial (default `false`, GitHub #56).
    pub single_initial: bool,
}

impl DecodeContext<'_> {
    /// `true` when `lower` is a single Full Pinyin initial (`d`, `h`, `m`, ...): a bare consonant
    /// that is not a syllable of its own.
    pub(crate) fn is_lone_initial(&self, lower: &str) -> bool {
        self.scheme == ShuangpinScheme::Full
            && lower.len() == 1
            && chime_phonetics::is_pinyin_initial(lower)
    }
}

impl Default for DecodeContext<'_> {
    fn default() -> Self {
        Self {
            left_context: "",
            app_bundle_id: "",
            scheme: ShuangpinScheme::Full,
            fuzzy: FuzzyConfig::default(),
            pangu_spacing: true,
            uppercase_triggers_english: true,
            english_auto_correct: true,
            now_epoch_secs: 0,
            touch_hints: &[],
            single_initial: false,
        }
    }
}

/// Pluggable Stage-2 neural language model reranker (`SafetensorsReranker` or `macOS` 15 `CoreML
/// MLState`).
pub trait NeuralReranker: std::fmt::Debug + Send + Sync {
    /// Scores a batch of complete candidate surface texts given immutable `left_context` and
    /// `app_bundle_id`. Returns one additive log-likelihood score per candidate.
    fn score_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32>;

    /// Scores open mid-sentence beam prefixes (disabling right-boundary punctuation closure) to
    /// guide long-sentence beam search without early homophone collapse.
    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let _ = (left_context, app_bundle_id);
        vec![0.0; candidates.len()]
    }

    /// Scores mid-sentence contextual single-syllable or OOV stepwise continuations without
    /// right-boundary punctuation closure while keeping full contextual weight.
    fn score_contextual_open_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.score_open_prefix_batch(left_context, app_bundle_id, candidates)
    }

    /// Returns `true` if [`Self::score_batch`] actively reranks completed candidates during
    /// [`LatticeDecoder::decode_with_context`]. Prefix-only adapters (when Stage-2 runs
    /// asynchronously in the caller) should return `false` so incremental prefix caching stays
    /// enabled and the full 20-candidate overflow pool is preserved.
    fn supports_final_rerank(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LatticeEdge {
    end: usize,
    surface: String,
    score: f32,
    kind: MatchKind,
    is_english: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct BeamState {
    text: String,
    last_is_english: bool,
    score: f32,
    kind: MatchKind,
    edge_count: u8,
    max_word_chars: u8,
    has_bigram_link: bool,
}

/// Compact `Copy` DAG node for zero-allocation beam search. Strings are only materialized for the
/// top-K neural checkpoint prefixes and final terminal beams.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BeamNode {
    parent: u32,
    edge_start: u16,
    edge_idx: u16,
    prev_content_node: u32,
    last_word_node: u32,
    last_is_english: bool,
    score: f32,
    kind: MatchKind,
    edge_count: u8,
    max_word_chars: u8,
    has_bigram_link: bool,
    char_count: u16,
    text_hash: u64,
    prev1_hash: u64,
    prev2_hash: u64,
    head2_hash: u64,
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv1a_char(mut hash: u64, ch: char) -> u64 {
    let code = ch as u32;
    hash ^= (code & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash ^= ((code >> 8) & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash ^= ((code >> 16) & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash
}

#[inline]
const fn fnv1a_byte(mut hash: u64, byte: u8) -> u64 {
    hash ^= byte as u64;
    hash.wrapping_mul(FNV_PRIME)
}

#[inline]
const fn fnv1a_u32(mut hash: u64, val: u32) -> u64 {
    let bytes = val.to_le_bytes();
    hash = fnv1a_byte(hash, bytes[0]);
    hash = fnv1a_byte(hash, bytes[1]);
    hash = fnv1a_byte(hash, bytes[2]);
    fnv1a_byte(hash, bytes[3])
}

#[inline]
const fn fnv1a_u64(mut hash: u64, val: u64) -> u64 {
    let bytes = val.to_le_bytes();
    hash = fnv1a_byte(hash, bytes[0]);
    hash = fnv1a_byte(hash, bytes[1]);
    hash = fnv1a_byte(hash, bytes[2]);
    hash = fnv1a_byte(hash, bytes[3]);
    hash = fnv1a_byte(hash, bytes[4]);
    hash = fnv1a_byte(hash, bytes[5]);
    hash = fnv1a_byte(hash, bytes[6]);
    fnv1a_byte(hash, bytes[7])
}

#[inline]
fn extend_touch_hint_fp(mut hash: u64, pos: usize, hint: &TouchKeyHint) -> u64 {
    hash = fnv1a_u64(hash, u64::try_from(pos).unwrap_or(u64::MAX));
    hash = fnv1a_u32(
        hash,
        u32::try_from(hint.neighbors.len()).unwrap_or(u32::MAX),
    );
    for alt in &hint.neighbors {
        hash = fnv1a_byte(hash, alt.key.to_ascii_lowercase());
        let cost_bits = if alt.cost.is_nan() {
            u32::MAX
        } else if alt.cost == 0.0 {
            0
        } else {
            alt.cost.to_bits()
        };
        hash = fnv1a_u32(hash, cost_bits);
    }
    hash
}

/// Computes cumulative FNV-1a prefix fingerprints (`fps[k]` = fingerprint of positions `0..k`)
/// aligned to `input_len`. When `hints.len() != input_len`, every position hashes as an empty hint
/// to match [`LatticeDecoder::build_syllable_spans`].
fn compute_touch_hint_prefix_fps(hints: &[TouchKeyHint], input_len: usize) -> Vec<u64> {
    let mut fps = Vec::with_capacity(input_len + 1);
    let mut h = FNV_OFFSET_BASIS;
    fps.push(h);
    if hints.len() == input_len {
        for (pos, hint) in hints.iter().enumerate() {
            h = extend_touch_hint_fp(h, pos, hint);
            fps.push(h);
        }
    } else {
        let empty = TouchKeyHint::default();
        for pos in 0..input_len {
            h = extend_touch_hint_fp(h, pos, &empty);
            fps.push(h);
        }
    }
    fps
}

/// Session-scoped incremental lattice & beam cache for monotonic keystroke appending.
#[derive(Debug, Default, Clone)]
pub struct IncrementalDecodeCache {
    raw_input: String,
    left_context: String,
    app_bundle_id: String,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    english_auto_correct: bool,
    full_is_canonical: bool,
    touch_hints_prefix_fp: Vec<u64>,
    last_reuse_until: usize,
    node_count_before_pos: Vec<usize>,
    edges_by_start: Vec<Vec<LatticeEdge>>,
    nodes: Vec<BeamNode>,
    beams: Vec<Vec<u32>>,
}

impl IncrementalDecodeCache {
    /// Clears all cached lattice edges and beam states (e.g. on session commit or reset).
    pub fn clear(&mut self) {
        self.raw_input.clear();
        self.touch_hints_prefix_fp.clear();
        self.last_reuse_until = 0;
        self.node_count_before_pos.clear();
        self.edges_by_start.clear();
        self.nodes.clear();
        self.beams.clear();
    }

    /// Returns the prefix byte offset reused from cached lattice/beam state on the most recent
    /// [`LatticeDecoder::decode_incremental`] call (`0` indicates a full recomputation).
    #[must_use]
    pub const fn last_reuse_until(&self) -> usize {
        self.last_reuse_until
    }
}

/// Stage-1 + optional synchronous Stage-2 decoder over raw preedit keystrokes.
#[derive(Debug, Default)]
pub struct LatticeDecoder {
    reranker: Option<Box<dyn NeuralReranker>>,
}

impl LatticeDecoder {
    /// Creates a new lattice decoder without an attached synchronous neural reranker.
    #[must_use]
    pub fn new() -> Self {
        Self { reranker: None }
    }

    /// Attaches a synchronous Stage-2 neural reranker.
    #[must_use]
    pub fn with_reranker(mut self, reranker: Box<dyn NeuralReranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    /// Updates or clears the attached neural reranker in place.
    pub fn set_reranker(&mut self, reranker: Option<Box<dyn NeuralReranker>>) {
        self.reranker = reranker;
    }

    /// Decodes `raw_input` into ranked full-sentence candidates followed by step-by-step prefix
    /// word candidates.
    #[must_use]
    pub fn decode<H: HabitMemoryPort + ?Sized>(
        &self,
        raw_input: &str,
        lexicon: &Lexicon,
        user_store: &H,
        ctx: &DecodeContext<'_>,
    ) -> Vec<Candidate> {
        let mut scratch = IncrementalDecodeCache::default();
        self.decode_incremental(raw_input, lexicon, user_store, ctx, &mut scratch)
    }

    /// Incrementally decodes `raw_input`, reusing prefix lattice edges and zero-copy beam nodes
    /// from `cache` when the user monotonically appends keystrokes to a long sentence.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn decode_incremental<H: HabitMemoryPort + ?Sized>(
        &self,
        raw_input: &str,
        lexicon: &Lexicon,
        user_store: &H,
        ctx: &DecodeContext<'_>,
        cache: &mut IncrementalDecodeCache,
    ) -> Vec<Candidate> {
        if raw_input.is_empty() {
            cache.clear();
            return Vec::new();
        }

        let is_ms_shuangpin_ing =
            ctx.scheme == ShuangpinScheme::Microsoft && raw_input.contains(';');
        let starts_upper_english =
            ctx.uppercase_triggers_english && raw_input.as_bytes()[0].is_ascii_uppercase();
        if !is_ms_shuangpin_ing
            && (starts_upper_english
                || classify_code_switch(raw_input) == CodeSwitchSignal::HardRawCode)
        {
            cache.clear();
            let mut out = vec![Candidate {
                text: raw_input.to_string(),
                score: 0.0,
                kind: MatchKind::CodeSwitch,
                consumed_bytes: raw_input.len(),
            }];
            if raw_input.len() >= 2 && raw_input.bytes().all(|b| b.is_ascii_alphabetic()) {
                let lower_q = raw_input.to_ascii_lowercase();
                let mut added_comp = false;
                for comp in lexicon.complete_english_prefix(&lower_q, 3) {
                    if comp.surface != raw_input
                        && (comp.is_tech_term || comp.log_prob > -4.5)
                        && !out.iter().any(|c| c.text == comp.surface)
                    {
                        out.push(Candidate {
                            text: comp.surface,
                            score: comp.log_prob,
                            kind: MatchKind::Completion,
                            consumed_bytes: raw_input.len(),
                        });
                        added_comp = true;
                    }
                }
                if ctx.english_auto_correct
                    && !added_comp
                    && (3..=18).contains(&raw_input.len())
                    && !raw_input[1..].bytes().any(|b| b.is_ascii_uppercase())
                    && !lexicon.is_known_valid_english(&lower_q)
                {
                    for (idx_c, (corr, r_score, _)) in lexicon
                        .correct_english_word(&lower_q, 2)
                        .into_iter()
                        .enumerate()
                    {
                        let surf = format_corrected_english_surface(raw_input, &corr.surface);
                        if surf != raw_input && !out.iter().any(|c| c.text == surf) {
                            let cand = Candidate {
                                text: surf,
                                score: if idx_c == 0 { 0.50 } else { r_score },
                                kind: MatchKind::TypoCorrected,
                                consumed_bytes: raw_input.len(),
                            };
                            if idx_c == 0 {
                                out.insert(0, cand);
                            } else {
                                out.push(cand);
                            }
                        }
                    }
                }
            }
            return out;
        }

        let is_dev_app = UserStore::is_developer_app(ctx.app_bundle_id);
        let n = raw_input.len();
        let lower_all = raw_input.to_ascii_lowercase();
        let full_is_canonical =
            ctx.scheme == ShuangpinScheme::Full && chime_phonetics::can_segment_exact(&lower_all);
        // When typing a long Chinese sentence (`n >= 9`), half of all keystrokes temporarily end
        // with an unfinished 1..5-byte syllable prefix (`...gongyuanz`, `...jintia`, `...zhon`)
        // right after a 100% canonical Pinyin prefix. Treating that mid-syllable state as
        // `effectively_canonical` keeps `IncrementalDecodeCache` hot across every keystroke and
        // avoids launching ~2,500 bogus typo spans + ~200 English spellchecks across bytes 0..n!
        let effectively_canonical = full_is_canonical
            || (ctx.scheme == ShuangpinScheme::Full && is_mid_syllable_canonical_long(&lower_all));

        // Reuse prefix lattice edges & beam states when monotonically appending to a cached long
        // sentence with identical context/settings and matching 2D touch-hint prefix fingerprint!
        // Another key can change admissible Shuangpin abbreviations at the very start.
        let has_final_reranker = self
            .reranker
            .as_ref()
            .is_some_and(|r| r.supports_final_rerank());
        let touch_fps = compute_touch_hint_prefix_fps(ctx.touch_hints, n);
        let cached_len = cache.raw_input.len();
        let touch_prefix_matches = cache
            .touch_hints_prefix_fp
            .get(cached_len)
            .zip(touch_fps.get(cached_len))
            .is_some_and(|(cached_fp, cur_fp)| cached_fp == cur_fp);
        let can_reuse = ctx.scheme == ShuangpinScheme::Full
            && !has_final_reranker
            && !cache.raw_input.is_empty()
            && raw_input.len() > cached_len
            && raw_input.starts_with(&cache.raw_input)
            && touch_prefix_matches
            && cache.left_context == ctx.left_context
            && cache.app_bundle_id == ctx.app_bundle_id
            && cache.scheme == ctx.scheme
            && cache.fuzzy == ctx.fuzzy
            && cache.pangu_spacing == ctx.pangu_spacing
            && cache.english_auto_correct == ctx.english_auto_correct
            && cache.full_is_canonical == effectively_canonical
            && cached_len > 18;

        let reuse_until = if can_reuse {
            cached_len.saturating_sub(18)
        } else {
            0
        };

        let mut edges_by_start = if reuse_until > 0 {
            let mut prev = std::mem::take(&mut cache.edges_by_start);
            prev.truncate(reuse_until);
            prev.resize_with(n, Vec::new);
            self.build_edges_from(
                raw_input,
                &lower_all,
                effectively_canonical,
                reuse_until,
                lexicon,
                user_store,
                ctx,
                is_dev_app,
                &mut prev,
            );
            prev
        } else {
            let mut fresh = vec![Vec::new(); n];
            self.build_edges_from(
                raw_input,
                &lower_all,
                effectively_canonical,
                0,
                lexicon,
                user_store,
                ctx,
                is_dev_app,
                &mut fresh,
            );
            fresh
        };

        let checkpoints = select_neural_checkpoints(n);
        let mut next_cp_idx = checkpoints.partition_point(|&cp| cp < reuse_until);

        let (seed_prev_content, seed_last_word) = extract_context_anchors(ctx.left_context);
        let (mut nodes, mut beams, mut node_count_before_pos) = if reuse_until > 0
            && cache.beams.len() > reuse_until
            && cache.node_count_before_pos.len() > reuse_until
        {
            let mut nodes = std::mem::take(&mut cache.nodes);
            let mut beams = std::mem::take(&mut cache.beams);
            let mut node_counts = std::mem::take(&mut cache.node_count_before_pos);
            let keep_nodes = node_counts[reuse_until].min(nodes.len());
            nodes.truncate(keep_nodes);
            beams.truncate(reuse_until + 1);
            beams.resize_with(n + 1, Vec::new);
            // Restore beam transitions created at `edge_start < reuse_until` whose span crosses
            // past `reuse_until` (e.g. a 12-byte 4-char phrase at `0..12` when `reuse_until = 2`).
            for (nid_usize, nd) in nodes.iter().enumerate().skip(1) {
                let es = usize::from(nd.edge_start);
                let ei = usize::from(nd.edge_idx);
                if es < reuse_until
                    && let Some(edge) = edges_by_start.get(es).and_then(|v| v.get(ei))
                    && edge.end > reuse_until
                    && edge.end <= n
                    && let Ok(nid) = u32::try_from(nid_usize)
                {
                    beams[edge.end].push(nid);
                }
            }
            node_counts.truncate(reuse_until + 1);
            node_counts.resize(n + 1, nodes.len());
            (nodes, beams, node_counts)
        } else {
            let mut nodes = Vec::with_capacity(n * 32 + 64);
            nodes.push(BeamNode {
                parent: u32::MAX,
                edge_start: u16::MAX,
                edge_idx: u16::MAX,
                prev_content_node: u32::MAX,
                last_word_node: u32::MAX,
                last_is_english: false,
                score: 0.0,
                kind: MatchKind::CodeSwitch,
                edge_count: 0,
                max_word_chars: 0,
                has_bigram_link: false,
                char_count: 0,
                text_hash: FNV_OFFSET_BASIS,
                prev1_hash: FNV_OFFSET_BASIS,
                prev2_hash: FNV_OFFSET_BASIS,
                head2_hash: FNV_OFFSET_BASIS,
            });
            let mut beams: Vec<Vec<u32>> = vec![Vec::new(); n + 1];
            beams[0].push(0);
            let node_counts = vec![1; n + 1];
            (nodes, beams, node_counts)
        };

        let mut prune_scratch = PruneScratch::with_capacity(40);
        for i in reuse_until..=n {
            node_count_before_pos[i] = nodes.len();
            if beams[i].is_empty() {
                continue;
            }
            if i > reuse_until {
                Self::prune_bucket_once(&mut beams[i], &nodes, 40, &mut prune_scratch);
            }
            if i == n {
                break;
            }
            if raw_input.as_bytes()[i] == b'\'' {
                let carried = beams[i].clone();
                beams[i + 1].extend_from_slice(&carried);
                continue;
            }

            // Margin-gated mid-sentence open-prefix neural beam guidance on long sentences:
            // skip GPU dispatch whenever Top-1 already leads Top-2 decisively (> 2.80 nats)!
            if let Some(&cp_target) = checkpoints.get(next_cp_idx)
                && i >= cp_target
                && !edges_by_start[i].is_empty()
            {
                let top0_score = nodes[beams[i][0] as usize].score;
                #[allow(clippy::cast_precision_loss)]
                let cur_rate = top0_score / (i.max(1) as f32);
                let has_better_span_ahead = ((i + 1)..=n.min(i + 6)).any(|j| {
                    #[allow(clippy::cast_precision_loss)]
                    let ahead_ok = !beams[j].is_empty()
                        && (!edges_by_start.get(j).is_none_or(Vec::is_empty) || j == n)
                        && (beams[j]
                            .iter()
                            .map(|&nid| nodes[nid as usize].score)
                            .fold(f32::NEG_INFINITY, f32::max)
                            / (j as f32))
                            > cur_rate + 0.05;
                    ahead_ok
                });
                if !has_better_span_ahead {
                    next_cp_idx += 1;
                    if let Some(reranker) = &self.reranker
                        && beams[i].len() >= 2
                    {
                        let take_k = beams[i].len().min(12);
                        let prefix_batch: Vec<Candidate> = beams[i][..take_k]
                            .iter()
                            .map(|&nid| {
                                let nd = nodes[nid as usize];
                                Candidate {
                                    text: materialize_node_text(
                                        nid,
                                        &nodes,
                                        &edges_by_start,
                                        ctx.pangu_spacing,
                                    ),
                                    score: nd.score,
                                    kind: nd.kind,
                                    consumed_bytes: i,
                                }
                            })
                            .collect();
                        let deltas = reranker.score_open_prefix_batch(
                            ctx.left_context,
                            ctx.app_bundle_id,
                            &prefix_batch,
                        );
                        if deltas.iter().any(|&d| d.is_finite() && d.abs() > 1e-4) {
                            let env_before = top0_score;
                            let min_delta = deltas
                                .iter()
                                .copied()
                                .filter(|d| d.is_finite())
                                .fold(0.0_f32, f32::min);
                            let mut env_after = f32::NEG_INFINITY;
                            for (&nid, delta) in beams[i][..take_k].iter().zip(deltas) {
                                if delta.is_finite() {
                                    let st = &mut nodes[nid as usize];
                                    let next_score = st.score + delta;
                                    if next_score.is_finite() {
                                        st.score = next_score;
                                        env_after = env_after.max(st.score);
                                    }
                                }
                            }
                            let tail_shift = (min_delta - 0.35).min(-0.35);
                            for &nid in &beams[i][take_k..] {
                                nodes[nid as usize].score += tail_shift;
                            }
                            let drift = env_after - env_before;
                            if env_after.is_finite() && env_before.is_finite() && drift.is_finite()
                            {
                                for &nid in &beams[i] {
                                    nodes[nid as usize].score -= drift;
                                }
                            }
                            beams[i].sort_by(|&a, &b| {
                                nodes[b as usize].score.total_cmp(&nodes[a as usize].score)
                            });
                        }
                    }
                }
            }

            let current_ids = beams[i].clone();
            let edge_start_u16 = u16::try_from(i).unwrap_or(u16::MAX);
            for (e_idx, edge) in edges_by_start[i].iter().enumerate() {
                let edge_idx_u16 = u16::try_from(e_idx).unwrap_or(u16::MAX);
                let is_utterance_end = edge.end == n;
                let edge_chars = u8::try_from(edge.surface.chars().count()).unwrap_or(u8::MAX);
                let edge_is_transparent = is_transparent_particle(&edge.surface);
                let edge_is_affix = is_grammatical_affix(&edge.surface);
                beams[edge.end].reserve(current_ids.len());
                let mut bg_cache: SmallVec<[(&str, f32); 16]> = SmallVec::new();
                let mut tg_cache: SmallVec<[(&str, &str, f32); 16]> = SmallVec::new();

                for &st_id in &current_ids {
                    let st = nodes[st_id as usize];
                    let last_word =
                        node_surface(st.last_word_node, &nodes, &edges_by_start, &seed_last_word);
                    let prev_content_word = node_surface(
                        st.prev_content_node,
                        &nodes,
                        &edges_by_start,
                        &seed_prev_content,
                    );
                    let needs_space = st.char_count > 0
                        && ctx.pangu_spacing
                        && (st.last_is_english != edge.is_english);

                    let mut h = st.text_hash;
                    let mut p1 = st.prev1_hash;
                    let mut p2 = st.prev2_hash;
                    let mut h2 = st.head2_hash;
                    let mut cc = st.char_count;
                    if needs_space {
                        p2 = p1;
                        p1 = h;
                        h = fnv1a_char(h, ' ');
                        cc = cc.saturating_add(1);
                        if cc <= 2 {
                            h2 = h;
                        }
                    }
                    for ch in edge.surface.chars() {
                        p2 = p1;
                        p1 = h;
                        h = fnv1a_char(h, ch);
                        cc = cc.saturating_add(1);
                        if cc <= 2 {
                            h2 = h;
                        }
                    }

                    let next_kind = if st.char_count == 0 {
                        edge.kind
                    } else {
                        combine_beam_kind(st.kind, edge.kind)
                    };
                    let last_is_transparent = is_transparent_particle(last_word);
                    let direct_bg = if let Some(&(_, cached)) =
                        bg_cache.iter().find(|&&(w, _)| w == last_word)
                    {
                        cached
                    } else {
                        let v = lexicon.bigram_bonus(last_word, &edge.surface)
                            + finite_or_zero(user_store.bigram_boost(last_word, &edge.surface))
                                .clamp(-10.0, 10.0);
                        if bg_cache.len() < 16 {
                            bg_cache.push((last_word, v));
                        }
                        v
                    };
                    let skip_bg = if last_is_transparent {
                        let v = if let Some(&(_, cached)) =
                            bg_cache.iter().find(|&&(w, _)| w == prev_content_word)
                        {
                            cached
                        } else {
                            let val = lexicon.bigram_bonus(prev_content_word, &edge.surface)
                                + finite_or_zero(
                                    user_store.bigram_boost(prev_content_word, &edge.surface),
                                )
                                .clamp(-10.0, 10.0);
                            if bg_cache.len() < 16 {
                                bg_cache.push((prev_content_word, val));
                            }
                            val
                        };
                        v * 0.9
                    } else {
                        0.0
                    };
                    let tg = if let Some(&(_, _, cached)) = tg_cache
                        .iter()
                        .find(|&&(p2, p1, _)| p2 == prev_content_word && p1 == last_word)
                    {
                        cached
                    } else {
                        let v = lexicon.trigram_bonus(prev_content_word, last_word, &edge.surface);
                        if tg_cache.len() < 16 {
                            tg_cache.push((prev_content_word, last_word, v));
                        }
                        v
                    };
                    let next_prev_content_node = if edge_is_transparent {
                        if last_is_transparent {
                            st.prev_content_node
                        } else {
                            st.last_word_node
                        }
                    } else if last_is_transparent {
                        st.prev_content_node
                    } else {
                        st.last_word_node
                    };

                    let clitic_bonus =
                        prosodic_clitic_cohesion(last_word, &edge.surface, st.kind, edge.kind);
                    let adjacent_en_split_pen = if st.last_is_english && edge.is_english {
                        // Never fracture one unbroken ASCII word into space-separated fragments
                        // (`Ch rome`, `act ion`, `mile stone`, `Ins ights`, GitHub #40).
                        -3.8
                    } else {
                        0.0
                    };
                    let boundary_cost = if clitic_bonus > 0.0 {
                        0.0
                    } else if edge_is_affix || is_grammatical_affix(last_word) {
                        0.08
                    } else {
                        0.40
                    };
                    let syntax_pen = syntactic_transition_penalty(
                        prev_content_word,
                        last_word,
                        &edge.surface,
                        edge.kind,
                        is_utterance_end,
                        n,
                    );

                    let linked_bigram = st.char_count > 0
                        && (direct_bg.max(skip_bg) > 0.10 || tg > 0.10 || clitic_bonus > 0.0);
                    let new_id = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
                    nodes.push(BeamNode {
                        parent: st_id,
                        edge_start: edge_start_u16,
                        edge_idx: edge_idx_u16,
                        prev_content_node: next_prev_content_node,
                        last_word_node: new_id,
                        last_is_english: edge.is_english,
                        score: st.score + edge.score + direct_bg.max(skip_bg) + tg - boundary_cost
                            + clitic_bonus
                            + syntax_pen
                            + adjacent_en_split_pen,
                        kind: next_kind,
                        edge_count: st.edge_count.saturating_add(1),
                        max_word_chars: st.max_word_chars.max(edge_chars),
                        has_bigram_link: st.has_bigram_link || linked_bigram,
                        char_count: cc,
                        text_hash: h,
                        prev1_hash: p1,
                        prev2_hash: p2,
                        head2_hash: h2,
                    });
                    beams[edge.end].push(new_id);
                }
            }
        }

        let terminal_beams: Vec<BeamState> = beams[n]
            .iter()
            .map(|&nid| {
                let nd = nodes[nid as usize];
                BeamState {
                    text: materialize_node_text(nid, &nodes, &edges_by_start, ctx.pangu_spacing),
                    last_is_english: nd.last_is_english,
                    score: nd.score,
                    kind: nd.kind,
                    edge_count: nd.edge_count,
                    max_word_chars: nd.max_word_chars,
                    has_bigram_link: nd.has_bigram_link,
                }
            })
            .collect();

        let out = self.finalize_candidates(
            raw_input,
            &terminal_beams,
            &edges_by_start[0],
            lexicon,
            user_store,
            ctx,
        );

        // Persist cache for incremental appending on the next keystroke!
        if ctx.scheme == ShuangpinScheme::Full && !has_final_reranker && n >= 8 {
            cache.raw_input.clear();
            cache.raw_input.push_str(raw_input);
            cache.left_context.clear();
            cache.left_context.push_str(ctx.left_context);
            cache.app_bundle_id.clear();
            cache.app_bundle_id.push_str(ctx.app_bundle_id);
            cache.scheme = ctx.scheme;
            cache.fuzzy = ctx.fuzzy;
            cache.pangu_spacing = ctx.pangu_spacing;
            cache.english_auto_correct = ctx.english_auto_correct;
            cache.full_is_canonical = effectively_canonical;
            cache.touch_hints_prefix_fp = touch_fps;
            cache.last_reuse_until = reuse_until;
            cache.node_count_before_pos = node_count_before_pos;
            cache.edges_by_start = std::mem::take(&mut edges_by_start);
            cache.nodes = nodes;
            cache.beams = beams;
        } else {
            cache.clear();
        }

        out
    }
}

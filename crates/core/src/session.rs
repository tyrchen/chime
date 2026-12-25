//! Orthogonal, lifecycle-closed session sub-state machines composing [`InputSession`].
//!
//! Splitting the flat 36-field session bag into cohesive sub-structs (`ComposingState`,
//! `InlineEnglishState`, `GhostState`, `VoiceFeedbackState`, `RollingContext`) guarantees that
//! every reset, edit, commit, or teardown closes its entire state boundary in one call.

#[cfg(feature = "neural-mlx")]
use std::time::Instant;

use chime_decoder::{Candidate, IncrementalDecodeCache};
use chime_phonetics::TouchKeyHint;

use crate::{
    domain::{GenerationId, KeyStrokeBuffer, RollingContext, SessionId},
    punctuation::PunctuationState,
};

/// Reversible undo snapshot for the most recent inline-English auto-correction.
#[derive(Debug, Clone)]
pub(crate) struct EnAutoCorrectUndo {
    pub(crate) original_word: String,
    pub(crate) emitted_chars: usize,
}

/// Metadata for the immediately preceding auto-committed phrase so an idle `Backspace`
/// symmetrically reverts `user_habits`, `custom_words`, and `app_affinity`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LastAutoCommit {
    pub(crate) reading: String,
    pub(crate) surface: String,
    pub(crate) app_bundle_id: String,
}

/// Asynchronous neural reranking cadence and in-flight generation tracking.
#[cfg(feature = "neural-mlx")]
#[derive(Debug, Clone, Default)]
pub(crate) struct AsyncRerankState {
    pub(crate) last_recompute_at: Option<Instant>,
    pub(crate) ema_key_gap_ms: f32,
    pub(crate) last_route_a_checkpoint_len: usize,
    pub(crate) pending_route_a_gen: Option<GenerationId>,
    pub(crate) pending_tier2_gen: Option<GenerationId>,
}

#[cfg(feature = "neural-mlx")]
impl AsyncRerankState {
    pub(crate) fn clear(&mut self) {
        self.last_recompute_at = None;
        self.ema_key_gap_ms = 0.0;
        self.last_route_a_checkpoint_len = 0;
        self.pending_route_a_gen = None;
        self.pending_tier2_gen = None;
    }
}

/// Active Pinyin composition state (keys, partial prefix, ranked candidates, and async markers).
#[derive(Debug, Clone)]
pub(crate) struct ComposingState {
    /// Already-selected prefix words during step-by-step sentence composition.
    pub(crate) partial_prefix: String,
    /// Full original raw keys accumulated for the current sentence (for habit learning).
    pub(crate) full_sentence_keys: String,
    /// Full-span `#1` candidate rejected when the user enters step-by-step partial selection;
    /// automatically cleared on any subsequent key edit (`push_key` after partial or `backspace`).
    pub(crate) initial_rejected_top1: Option<String>,
    /// Remaining unconsumed raw ASCII keys and 1:1 aligned 2D touch-zone hints.
    pub(crate) keys: KeyStrokeBuffer,
    /// Ranked candidate list covering all pages.
    pub(crate) all_candidates: Vec<Candidate>,
    pub(crate) selected_global_idx: usize,
    pub(crate) grid_expanded: bool,
    /// Locks candidates against background neural swaps once the user navigates or picks partials.
    pub(crate) user_touched_candidates: bool,
    /// Untyped prefix/verse completion (`MatchKind::Completion`), exclusively accepted via `Tab`.
    pub(crate) tab_completion: Option<Candidate>,
    pub(crate) typo_rollback_prev_idx: Option<usize>,
    pub(crate) decode_cache: IncrementalDecodeCache,
    pub(crate) generation: GenerationId,
    #[cfg(feature = "neural-mlx")]
    pub(crate) async_rerank: AsyncRerankState,
}

impl Default for ComposingState {
    fn default() -> Self {
        Self {
            partial_prefix: String::new(),
            full_sentence_keys: String::new(),
            initial_rejected_top1: None,
            keys: KeyStrokeBuffer::new(),
            all_candidates: Vec::new(),
            selected_global_idx: 0,
            grid_expanded: false,
            user_touched_candidates: false,
            tab_completion: None,
            typo_rollback_prev_idx: None,
            decode_cache: IncrementalDecodeCache::default(),
            generation: GenerationId::default(),
            #[cfg(feature = "neural-mlx")]
            async_rerank: AsyncRerankState::default(),
        }
    }
}

impl ComposingState {
    /// Returns `true` when either unconsumed raw keys or a committed partial prefix exist.
    #[must_use]
    pub(crate) fn is_active(&self) -> bool {
        !self.keys.is_empty() || !self.partial_prefix.is_empty()
    }

    /// Appends a composing key and aligned touch hint. Invalidates `initial_rejected_top1`
    /// whenever keys are appended after a partial prefix so negative feedback never mismatches.
    pub(crate) fn push_key(&mut self, ascii: u8, hint: TouchKeyHint) {
        if !self.partial_prefix.is_empty() {
            self.initial_rejected_top1 = None;
        }
        self.keys.push(ascii, hint);
        self.full_sentence_keys.push(char::from(ascii));
    }

    /// Deletes one trailing key (or trailing partial character if `keys` is empty) and
    /// unconditionally invalidates any captured `initial_rejected_top1`.
    pub(crate) fn backspace(&mut self) {
        self.initial_rejected_top1 = None;
        if self.keys.is_empty() {
            self.partial_prefix.pop();
        } else {
            let _ = self.keys.pop();
            self.full_sentence_keys.pop();
        }
    }

    /// Commits a partial prefix segment (`consume` bytes), stripping stray leading apostrophes
    /// from the remaining buffer and marking user interaction.
    pub(crate) fn accept_partial(&mut self, consume: usize, text: &str) {
        self.user_touched_candidates = true;
        self.partial_prefix.push_str(text);
        self.keys.drain_prefix(consume);
        self.keys.strip_leading_apostrophes();
    }

    /// Resets every composing field atomically — impossible to leave stale partial, candidate,
    /// rejection, or async generation state behind.
    pub(crate) fn clear(&mut self) {
        self.partial_prefix.clear();
        self.full_sentence_keys.clear();
        self.initial_rejected_top1 = None;
        self.keys.clear();
        self.all_candidates.clear();
        self.selected_global_idx = 0;
        self.grid_expanded = false;
        self.user_touched_candidates = false;
        self.tab_completion = None;
        self.typo_rollback_prev_idx = None;
        self.decode_cache.clear();
        #[cfg(feature = "neural-mlx")]
        self.async_rerank.clear();
    }

    /// Trims cached decode structures on macOS memory warnings.
    pub(crate) fn trim_memory(&mut self) {
        self.decode_cache.clear();
        if !self.is_active() {
            self.all_candidates.clear();
            self.all_candidates.shrink_to_fit();
            self.keys.clear();
            self.keys.shrink_to_fit();
        }
    }
}

/// Inline-English pass-through token tracking, auto-correct undo, and `<word> <num>` capture.
#[derive(Debug, Clone, Default)]
pub(crate) struct InlineEnglishState {
    pub(crate) word_buffer: String,
    pub(crate) token_tainted: bool,
    pub(crate) last_autocorrect: Option<EnAutoCorrectUndo>,
    pub(crate) suppressed_words: Vec<String>,
    pub(crate) prev_word: Option<String>,
    pub(crate) digit_buffer: String,
}

impl InlineEnglishState {
    /// Clears transient token tracking while preserving session-level `suppressed_words`.
    pub(crate) fn clear_tracking(&mut self) {
        self.word_buffer.clear();
        self.token_tainted = false;
        self.last_autocorrect = None;
        self.prev_word = None;
        self.digit_buffer.clear();
    }

    /// Suppresses future auto-correction for `word` (capped at 64 entries FIFO).
    pub(crate) fn suppress_word(&mut self, word: &str) {
        let lower = word.to_ascii_lowercase();
        if !self.suppressed_words.contains(&lower) {
            if self.suppressed_words.len() >= 64 {
                self.suppressed_words.remove(0);
            }
            self.suppressed_words.push(lower);
        }
    }

    /// Trims suppression cache on memory warnings.
    pub(crate) fn trim_memory(&mut self) {
        self.suppressed_words.clear();
        self.suppressed_words.shrink_to_fit();
    }
}

/// Next-clause Tab ghost suggestion state.
#[derive(Debug, Clone, Default)]
pub(crate) struct GhostState {
    pub(crate) suggestion: Option<String>,
    pub(crate) dismissed: bool,
}

impl GhostState {
    pub(crate) fn clear(&mut self) {
        self.suggestion = None;
        self.dismissed = false;
    }

    pub(crate) fn dismiss(&mut self) {
        self.suggestion = None;
        self.dismissed = true;
    }

    pub(crate) fn text_or_empty(&self) -> String {
        self.suggestion.clone().unwrap_or_default()
    }
}

/// Cross-modal post-voice commit & in-field manual edit observation state.
#[derive(Debug, Clone, Default)]
pub(crate) struct VoiceFeedbackState {
    pub(crate) last_voice_commit: Option<(String, u64)>,
    pub(crate) last_voice_log_id: i64,
    pub(crate) observed_voice_edits: Vec<(i64, String, String)>,
}

/// Per-controller IME session composed of orthogonal, lifecycle-closed sub-state machines.
#[derive(Debug, Clone)]
pub(crate) struct InputSession {
    pub(crate) id: SessionId,
    pub(crate) app_bundle_id: String,
    pub(crate) inline_english_mode: bool,
    pub(crate) composing: ComposingState,
    pub(crate) context: RollingContext,
    pub(crate) punctuation: PunctuationState,
    pub(crate) ghost: GhostState,
    pub(crate) english: InlineEnglishState,
    pub(crate) voice: VoiceFeedbackState,
    pub(crate) last_committed_word: String,
    pub(crate) last_auto_committed: Option<LastAutoCommit>,
}

impl InputSession {
    pub(crate) fn new(id: SessionId, app_bundle_id: String) -> Self {
        Self {
            id,
            app_bundle_id,
            inline_english_mode: false,
            composing: ComposingState::default(),
            context: RollingContext::default(),
            punctuation: PunctuationState::default(),
            ghost: GhostState::default(),
            english: InlineEnglishState::default(),
            voice: VoiceFeedbackState::default(),
            last_committed_word: String::new(),
            last_auto_committed: None,
        }
    }

    #[inline]
    pub(crate) fn is_composing(&self) -> bool {
        self.composing.is_active()
    }

    #[inline]
    pub(crate) fn clear_composing(&mut self) {
        self.composing.clear();
    }

    #[inline]
    pub(crate) fn clear_en_tracking(&mut self) {
        self.english.clear_tracking();
    }

    #[inline]
    pub(crate) fn record_emitted_text(&mut self, emitted: &str) {
        self.context.record_emitted(emitted);
    }

    #[inline]
    pub(crate) fn pop_left_context_chars(&mut self, count: usize) {
        self.context.pop_chars(count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composing_state_edit_and_clear_close_all_lifecycle_edges() {
        let mut comp = ComposingState::default();
        for &b in b"zhang'xiao" {
            comp.push_key(b, TouchKeyHint::default());
        }
        comp.initial_rejected_top1 = Some("掌小".to_string());
        comp.accept_partial(5, "张");
        assert_eq!(comp.partial_prefix, "张");
        assert_eq!(comp.keys.as_str(), "xiao");
        assert_eq!(comp.initial_rejected_top1.as_deref(), Some("掌小"));

        // Appending after partial invalidates stale rejection.
        comp.push_key(b's', TouchKeyHint::default());
        assert_eq!(comp.initial_rejected_top1, None);

        // Backspace also invalidates any captured rejection.
        comp.initial_rejected_top1 = Some("dummy".to_string());
        comp.backspace();
        assert_eq!(comp.initial_rejected_top1, None);
        assert_eq!(comp.keys.as_str(), "xiao");

        // Clear closes every field atomically.
        comp.grid_expanded = true;
        comp.user_touched_candidates = true;
        comp.clear();
        assert!(!comp.is_active());
        assert!(comp.full_sentence_keys.is_empty());
        assert!(!comp.grid_expanded);
        assert!(!comp.user_touched_candidates);
    }
}

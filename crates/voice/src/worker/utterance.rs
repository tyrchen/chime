//! Active voice dictation utterance state, hotword trie seeding, and background sentence
//! pre-polishing dispatch.

use std::{
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
    thread,
    time::Instant,
};

use chime_lexicon::CompiledDict;

use super::{
    deliver::{
        PrepolishState, collect_pass2_ctx, is_safe_semantic_repair_edit, retrieve_pass2_rag_hits,
        split_completed_sentences,
    },
    prompt_cache::WorkerPromptCache,
};
use crate::{
    VoiceOutputStyle,
    mel::SAMPLE_RATE,
    model::StreamCache,
    phonetic_rag::{PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex},
    postprocess::clean_transcript_with_style,
};

pub(super) struct ActiveUtterance {
    pub(super) session_id: u64,
    pub(super) system_prompt: String,
    pub(super) history_context: Option<String>,
    pub(super) phonetic_memory: Arc<PhoneticMemoryIndex>,
    pub(super) pack_rag: Arc<PackDictRag>,
    pub(super) personal_confusions: Arc<PersonalConfusionGraph>,
    pub(super) en_dict: Option<Arc<CompiledDict>>,
    pub(super) debug_dir: Option<PathBuf>,
    pub(super) prev_commit: String,
    pub(super) live_preview: bool,
    pub(super) output_style: VoiceOutputStyle,
    pub(super) max_samples: usize,
    pub(super) total_samples: usize,
    pub(super) committed_prefix: String,
    pub(super) active_pcm: Vec<f32>,
    pub(super) trailing_silence_samples: usize,
    pub(super) last_preview_samples: usize,
    pub(super) last_preview_speech_end: usize,
    pub(super) silence_settled_speech_end: Option<usize>,
    pub(super) next_preview_not_before: Instant,
    pub(super) last_emitted: String,
    pub(super) last_emitted_replace: bool,
    pub(super) prev_preview_completed: Vec<String>,
    pub(super) prepolish: Arc<(Mutex<PrepolishState>, Condvar)>,
    pub(super) stream_cache: StreamCache,
    pub(super) vad_cache: crate::vad::VadStreamCache,
}

impl ActiveUtterance {
    pub(super) fn new(
        session_id: u64,
        system_prompt: &str,
        prev_commit: &str,
        live_preview: bool,
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
        prompt_cache: &mut WorkerPromptCache,
    ) -> Self {
        let clamped_secs = max_record_secs.clamp(10, 1800);
        let max_samples = usize::try_from(clamped_secs).unwrap_or(600) * SAMPLE_RATE;
        let (
            pass1_prompt,
            phonetic_memory,
            debug_dir,
            pack_rag,
            en_dict,
            history_context,
            personal_confusions,
        ) = prompt_cache.resolve(system_prompt);
        Self {
            session_id,
            system_prompt: pass1_prompt,
            history_context,
            phonetic_memory,
            pack_rag,
            personal_confusions,
            en_dict,
            debug_dir,
            prev_commit: prev_commit.trim().to_string(),
            live_preview,
            output_style,
            max_samples,
            total_samples: 0,
            committed_prefix: String::new(),
            active_pcm: Vec::with_capacity(SAMPLE_RATE * 10),
            trailing_silence_samples: 0,
            last_preview_samples: 0,
            last_preview_speech_end: 0,
            silence_settled_speech_end: None,
            next_preview_not_before: Instant::now(),
            last_emitted: String::new(),
            last_emitted_replace: false,
            prev_preview_completed: Vec::new(),
            prepolish: Arc::new((Mutex::new(PrepolishState::default()), Condvar::new())),
            stream_cache: StreamCache::default(),
            vad_cache: crate::vad::VadStreamCache::new(),
        }
    }

    /// Returns `true` when Pass 1 uses decoding-time [`crate::hotword_trie::HotwordBiasTrie`]
    /// instead of injecting terms into `system_prompt`, keeping preview and final `system_prompt`
    /// identical (`""`) so `StreamCache` audio features and speculative preview drafts stay warm.
    pub(super) fn uses_empty_pass1_prompt_for_trie(&self) -> bool {
        crate::hotword_trie::HotwordTrieConfig::default().enabled
            && (!self.phonetic_memory.is_empty()
                || !self.personal_confusions.is_empty()
                || !self.system_prompt.trim().is_empty())
    }

    /// Collects the ordered hotword terms shared identically by streaming preview and `fn_up`
    /// finalization so the cached `HotwordBiasTrie` keeps `PreviewVerifyDrafter` 100% aligned.
    pub(super) fn collect_hotword_terms(&self) -> Vec<String> {
        if !crate::hotword_trie::HotwordTrieConfig::default().enabled {
            return Vec::new();
        }
        let mut terms = self.personal_confusions.hotword_seed_terms();
        for t in self.phonetic_memory.all_terms() {
            if !terms.iter().any(|e| e.eq_ignore_ascii_case(&t)) {
                terms.push(t);
            }
        }
        for t in self
            .system_prompt
            .trim_start_matches("terms:")
            .split([',', '，', ';', '\n'])
        {
            let clean = t.trim();
            if !clean.is_empty() && !terms.iter().any(|e| e.eq_ignore_ascii_case(clean)) {
                terms.push(clean.to_string());
            }
        }
        for t in self.pack_rag.hotword_seed_terms() {
            if !terms.iter().any(|e| e.eq_ignore_ascii_case(t)) {
                terms.push(t.clone());
            }
        }
        terms
    }

    /// Opportunistically dispatches background pre-polishing on the idle `--rewrite-worker` Unix
    /// socket for completed leading sentences that have been `LocalAgreement-2` frozen across two
    /// consecutive previews and are already followed by newer speech (zero visual interruption).
    pub(super) fn maybe_dispatch_background_prepolish(&mut self, preview_text: &str) {
        if self.output_style != VoiceOutputStyle::WrittenPolish {
            return;
        }
        let (completed, trailing) = split_completed_sentences(preview_text);
        let eligible_len = if trailing.trim().is_empty() {
            completed.len().saturating_sub(1)
        } else {
            completed.len()
        };
        for (idx, sent) in completed.iter().take(eligible_len).enumerate() {
            if sent.chars().count() < 8 || self.prev_preview_completed.get(idx) != Some(sent) {
                continue;
            }
            let reserved = self.prepolish.0.lock().is_ok_and(|mut st| {
                if st.cache.contains_key(sent)
                    || st.failed.contains(sent)
                    || st.cache.len() >= 16
                    || st.inflight.len() >= 2
                {
                    return false;
                }
                st.inflight.insert(sent.clone())
            });
            if !reserved {
                continue;
            }
            let rag_hits = retrieve_pass2_rag_hits(self, sent);
            let ctx = collect_pass2_ctx(&rag_hits, &[]);
            let sent_owned = sent.clone();
            let hist_owned = self.history_context.clone();
            let prepolish_ref = Arc::clone(&self.prepolish);
            let _ = thread::Builder::new()
                .name("chime-voice-prepolish".into())
                .spawn(move || {
                    let polished_opt =
                        chime_rewrite::try_remote_voice_unified_prepolish_with_history(
                            &sent_owned,
                            &ctx,
                            hist_owned.as_deref(),
                        )
                        .filter(|resp| resp.supported && !resp.cancel && !resp.replace_prev)
                        .and_then(|resp| {
                            let out = match resp.repaired {
                                Some(ref edited)
                                    if is_safe_semantic_repair_edit(&sent_owned, edited) =>
                                {
                                    edited.clone()
                                }
                                None => clean_transcript_with_style(
                                    &sent_owned,
                                    VoiceOutputStyle::WrittenPolish,
                                ),
                                Some(_) => String::new(),
                            };
                            (!out.is_empty()).then_some(out)
                        });
                    if let Ok(mut st) = prepolish_ref.0.lock() {
                        if let Some(polished) = polished_opt {
                            st.cache.insert(sent_owned.clone(), polished);
                        } else if st.failed.len() < 64 {
                            st.failed.insert(sent_owned.clone());
                        }
                        st.inflight.remove(&sent_owned);
                        prepolish_ref.1.notify_all();
                    }
                });
        }
        self.prev_preview_completed = completed;
    }

    pub(super) fn allows_replace(&self, native_written: bool) -> bool {
        native_written
            && self.output_style == VoiceOutputStyle::WrittenPolish
            && !self.prev_commit.is_empty()
            && self.committed_prefix.is_empty()
    }

    pub(super) fn effective_prompt(&self, native_written: bool) -> String {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            let mut lines = Vec::with_capacity(3);
            lines.push("mode: written".to_string());
            if !self.prev_commit.is_empty() {
                lines.push(format!("prev: {}", self.prev_commit));
            }
            let bias = self.system_prompt.trim();
            if !bias.is_empty() {
                lines.push(bias.to_string());
            }
            lines.join("\n")
        } else {
            self.system_prompt.clone()
        }
    }

    pub(super) fn join_with_prefix(&self, tail: &str) -> String {
        let tail = tail.trim();
        if self.committed_prefix.is_empty() {
            tail.to_owned()
        } else if tail.is_empty() {
            self.committed_prefix.clone()
        } else {
            let needs_space = self
                .committed_prefix
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric())
                && tail
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if needs_space {
                format!("{} {tail}", self.committed_prefix)
            } else {
                format!("{}{tail}", self.committed_prefix)
            }
        }
    }
}

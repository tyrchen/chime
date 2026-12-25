//! Voice closed-loop integration for [`ChimeEngine`]: personal & screen entity biasing,
//! flight-recorder debug logging, cross-modal phonetic repair learning, and `BI-12L` filler
//! pruning.

mod entities;
mod polish;
mod repair;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

#[cfg(feature = "neural-mlx")]
use chime_neural::AsyncRerankHandle;

use self::entities::{
    entity_information_score, has_dominant_common_homophone, push_canonical_entity,
};
#[cfg(feature = "neural-mlx")]
use self::polish::{
    prune_sentence_fillers_with_lm, rescue_lexicon_homophones_with_lm, split_voice_sentences,
};
pub(crate) use self::{
    entities::{
        extract_surrounding_entities, is_high_information_entity, is_oov_personal_cjk_phrase,
    },
    polish::strip_custom_voice_fillers,
    repair::{derive_entity_reading, extract_correction_diff, find_phonetic_repair_span},
};
#[cfg(test)]
pub(crate) use self::{
    polish::generate_filler_deletion_proposals, repair::is_phonetic_repair_of_voice,
};
use crate::{ChimeEngine, discover_installed_packs};

impl ChimeEngine {
    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from
    /// high-information personal entities and the active session's rolling context.
    #[must_use]
    pub fn voice_bias_prompt(&self, session_id: u64, now_epoch_secs: u64) -> String {
        self.voice_bias_prompt_with_context(session_id, "", now_epoch_secs)
    }

    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from:
    /// 1. High-information personal entities (`user_store`, including 2-char domain words like
    ///    `基座`/`苹方`/`幂等` filtered purely by unigram surprisal rather than length hacks),
    /// 2. High-information domain/technical entities extracted once at keydown from the focused
    ///    editor's `surrounding_text`, and
    /// 3. The session's short rolling context tail.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn voice_bias_prompt_with_context(
        &self,
        session_id: u64,
        surrounding_text: &str,
        _now_epoch_secs: u64,
    ) -> String {
        if !self.config.voice.context_biasing {
            return String::new();
        }
        let sid = crate::domain::SessionId(session_id);
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map_or("", |s| s.app_bundle_id.as_str());
        // 1. Pre-speech Pass 1 context (Line 1): ONLY high-information entities currently visible
        //    in the focused document (`surrounding_text`) — or, when AX returns empty (terminals /
        //    Electron / canvas apps), this app's own 3-min rolling committed context — plus live
        //    entities scoped to THIS `app_id` (or explicit cross-app user corrections). Never dump
        //    stale passive text captured in another app (e.g. browser chat prose) into Pass 1's
        //    unconditional pre-speech acoustic prompt (#131/#132).
        let mut terms = extract_surrounding_entities(&self.lexicon, surrounding_text, 8);
        if terms.is_empty()
            && let Some(rolling) = self.entity_bus.active_app_rolling_context(app_id)
        {
            terms = extract_surrounding_entities(&self.lexicon, rolling, 8);
        }
        terms.retain(|t| !self.user_store.is_suppressed_entity(t));
        let app_live_entities = self.active_live_entities_for_app(app_id);
        for ent in &app_live_entities {
            if terms.len() >= 10 {
                break;
            }
            if !self.user_store.is_suppressed_entity(ent)
                && !terms.iter().any(|t| t.eq_ignore_ascii_case(ent))
            {
                terms.push(ent.clone());
            }
        }
        let live_entities = self.active_live_entities();

        // 2. Unified Lifetime Bilingual Personal Memory (`memory:` line): prioritize verified
        //    daily-consolidated personal entities (`consolidated_entities`, `clade:RFC-119`) and
        //    RAM-only live screen/clipboard & 1-correction entities at the very front, followed by
        //    high-information lifetime habits across BOTH CJK (2..=6 chars) AND
        //    ASCII/alphanumeric/mixed terms. Explicitly excludes suppressed/corrected-away slips.
        let consolidated = self.user_store.top_consolidated_entities(450);
        let raw_entities = self.user_store.all_lifetime_personal_entities(1400);
        let weight_by_lower: HashMap<String, f32> = raw_entities
            .iter()
            .map(|(s, w)| (s.to_ascii_lowercase(), *w))
            .collect();
        let mut memory_scored: Vec<(f32, String)> = Vec::new();
        for (surface, weight) in raw_entities {
            if self.user_store.is_suppressed_entity(&surface) {
                continue;
            }
            let char_cnt = surface.chars().count();
            let is_cjk = (2..=6).contains(&char_cnt)
                && surface
                    .chars()
                    .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
            let is_ascii_entity =
                (2..=24).contains(&char_cnt) && surface.chars().any(|c| c.is_ascii_alphanumeric());
            if !is_cjk && !is_ascii_entity {
                continue;
            }
            let app_cnt = self.user_store.app_affinity_count(app_id, &surface);
            if is_cjk && ((char_cnt == 2 && weight < 3.0) || (char_cnt == 3 && weight < 2.0)) {
                continue;
            }
            // Information-theoretic homophone-dominance guard: never inject a global 2-char CJK
            // habit (`文体`) into unconditional voice RAG when an exact homophone (`问题`) is >= 8x
            // more common in general Chinese, UNLESS it is active in this app's L2 scene memory or
            // live L1 screen context.
            if is_cjk
                && char_cnt == 2
                && app_cnt < 2
                && !live_entities.iter().any(|l| l == &surface)
                && has_dominant_common_homophone(&self.lexicon, &surface)
            {
                continue;
            }
            if is_ascii_entity {
                // Reject single-trailing-lowercase-letter alphanumeric typos (`A100c` when `A100`
                // exists with stronger verified habit weight).
                if surface.len() >= 4
                    && surface
                        .bytes()
                        .last()
                        .is_some_and(|b| b.is_ascii_lowercase())
                    && surface
                        .as_bytes()
                        .get(surface.len() - 2)
                        .is_some_and(u8::is_ascii_digit)
                {
                    let stem = surface[..surface.len() - 1].to_ascii_lowercase();
                    if weight_by_lower.get(&stem).is_some_and(|&sw| sw > weight) {
                        continue;
                    }
                }
                let has_digit = surface.bytes().any(|b| b.is_ascii_digit());
                let upper_cnt = surface.bytes().filter(u8::is_ascii_uppercase).count();
                let has_internal_upper = surface.bytes().skip(1).any(|b| b.is_ascii_uppercase());
                let is_structural_code = has_digit || upper_cnt >= 2 || has_internal_upper;
                if !is_structural_code && weight < 2.5 {
                    continue;
                }
            }
            if !is_high_information_entity(&self.lexicon, &surface) {
                continue;
            }
            let surprisal = entity_information_score(&self.lexicon, &surface);
            let app_mult = if app_cnt >= 2 { 1.35 } else { 1.0 };
            let score = surprisal * (1.0 + weight).ln().max(0.25) * app_mult;
            memory_scored.push((score, surface));
        }
        memory_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut memory_terms: Vec<String> = Vec::with_capacity(450);
        let mut memory_ascii_idx: HashMap<String, usize> = HashMap::new();
        for ent in live_entities {
            if !self.user_store.is_suppressed_entity(&ent) {
                push_canonical_entity(&mut memory_terms, &mut memory_ascii_idx, ent, 450);
            }
        }
        for (surface, _) in consolidated {
            if !self.user_store.is_suppressed_entity(&surface)
                && (is_high_information_entity(&self.lexicon, &surface)
                    || is_oov_personal_cjk_phrase(&self.lexicon, &surface))
            {
                push_canonical_entity(&mut memory_terms, &mut memory_ascii_idx, surface, 450);
            }
        }
        for (_, surface) in memory_scored {
            push_canonical_entity(&mut memory_terms, &mut memory_ascii_idx, surface, 450);
        }

        // Line 1: strictly compact high-surprisal pre-speech terms for Pass 1.
        // Line 2 (optional): `memory: ...` consumed exclusively by Pass 1 -> Pass 2 Phonetic RAG.
        // Line 3 (optional): `debug_dir: ...` when `voice.debug_mode` is enabled.
        // Line 4 (optional): `pack_dicts: ...` zero-copy `mmap` `.imepack` dictionaries (poetry,
        // idioms, xiehouyu, proverbs, developer jargon) for `< 0.5 ms` Pass 1 -> Pass 2 RAG.
        let mut out_lines = Vec::with_capacity(4);
        let line1 = terms.join(", ");
        if !line1.is_empty() {
            out_lines.push(line1);
        }
        if !memory_terms.is_empty() {
            out_lines.push(format!("memory: {}", memory_terms.join(", ")));
        }
        if self.config.voice.debug_mode
            && let Some(dir) = &self.app_support_dir
        {
            out_lines.push(format!("debug_dir: {}", dir.join("voice-debug").display()));
        }
        if let Some(dir) = &self.app_support_dir {
            let mut pack_dict_paths: Vec<String> = Vec::new();
            for pack in discover_installed_packs(dir) {
                if let Some(dict_path) = pack.dict_path {
                    pack_dict_paths.push(dict_path.display().to_string());
                }
            }
            if !pack_dict_paths.is_empty() {
                out_lines.push(format!("pack_dicts: {}", pack_dict_paths.join("|")));
            }
        }
        if let Some(core_path) = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists())
        {
            out_lines.push(format!("en_dict: {}", core_path.display()));
        }
        if let Some(hist) = self.active_discourse_history(app_id) {
            let escaped = hist.trim().replace('\r', "").replace('\n', "\\n");
            if !escaped.is_empty() {
                out_lines.push(format!("history: {escaped}"));
            }
        }
        // Line 7 (optional): `confusions: ...` verified personal acoustic confusion graph
        // (`clade:RFC-121` §3.1) for Pass-1 hotword seeding, Pass-2 soft `[CTX]` bias, and
        // `confirm_count >= 2` deterministic OOV/phrase direct repair.
        let active_confs = self.user_store.active_personal_confusions();
        if !active_confs.is_empty() {
            let parts: Vec<String> = active_confs
                .into_iter()
                .take(64)
                .map(|c| {
                    let s = c
                        .slip_raw
                        .replace(['|', '\n', '\r'], " ")
                        .replace("=>", " ");
                    let t = c
                        .canonical
                        .replace(['|', '\n', '\r'], " ")
                        .replace("=>", " ");
                    format!("{s}=>{t}=>{}", c.confirm_count)
                })
                .collect();
            if !parts.is_empty() {
                out_lines.push(format!("confusions: {}", parts.join(" | ")));
            }
        }
        out_lines.join("\n")
    }

    /// Records a flight-recorder voice utterance trace + unified input timeline row into local
    /// `SQLite` (`voice_debug_log` & `input_timeline`), and detects cross-modal voice-after-delete
    /// repairs within a 60-second window.
    #[allow(clippy::too_many_lines)]
    pub fn record_voice_debug_event_json(
        &mut self,
        session_id: u64,
        payload_json: &str,
        now_ms: u64,
    ) {
        #[derive(serde::Deserialize)]
        struct VoiceDebugPayload {
            #[serde(default)]
            stop_reason: String,
            #[serde(default)]
            audio_ms: u64,
            #[serde(default)]
            pass1_ms: u64,
            #[serde(default)]
            pass2_ms: u64,
            #[serde(default)]
            pass1_draft: String,
            #[serde(default)]
            rag_terms: String,
            #[serde(default)]
            prev_commit: String,
            #[serde(default)]
            pass2_raw: String,
            #[serde(default)]
            final_text: String,
            #[serde(default)]
            noop_guarded: bool,
            #[serde(default)]
            wav_path: String,
            #[serde(default)]
            model_version: String,
            #[serde(default)]
            stage_trace: String,
        }

        let Ok(p) = serde_json::from_str::<VoiceDebugPayload>(payload_json) else {
            return;
        };
        let sid = crate::domain::SessionId(session_id);
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map_or_default(|s| s.app_bundle_id.clone());

        let row_id = self.user_store.record_voice_debug_event(
            now_ms,
            &app_id,
            &p.stop_reason,
            p.audio_ms,
            p.pass1_ms,
            p.pass2_ms,
            &p.pass1_draft,
            &p.rag_terms,
            &p.prev_commit,
            &p.pass2_raw,
            &p.final_text,
            p.noop_guarded,
            &p.wav_path,
            env!("CHIME_BUILD_VERSION"),
            &p.model_version,
            &p.stage_trace,
        );

        let now_secs = now_ms / 1000;
        let final_trimmed = p.final_text.trim();
        let mut repaired_old = String::new();
        let mut repaired_new = String::new();
        let mut prior_log_id = 0i64;
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
            // Detect cross-modal voice-after-delete repair (user deleted a wrong word in the
            // prior voice utterance and immediately re-spoke the corrected 2..=6 char entity).
            if let Some((prev_voice, prev_ts)) = sess.voice.last_voice_commit.as_ref()
                && now_secs.saturating_sub(*prev_ts) <= 60
                && !final_trimmed.is_empty()
                && final_trimmed.chars().count() <= 8
                && let Some(wrong_span) = find_phonetic_repair_span(prev_voice, final_trimmed)
            {
                repaired_old = wrong_span;
                repaired_new = final_trimmed.to_string();
                prior_log_id = sess.voice.last_voice_log_id;
            }
            if row_id > 0 {
                sess.voice.last_voice_log_id = row_id;
            }
        }
        if repaired_new.is_empty() {
            self.user_store.record_timeline_event(
                now_ms,
                "voice",
                &app_id,
                final_trimmed,
                "",
                "",
                row_id,
            );
        } else {
            if let Some(reading) = derive_entity_reading(&repaired_new) {
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
            }
            let _ = self.promote_live_entity(&repaired_new);
            let _ = self.user_store.upsert_personal_confusion(
                &repaired_old,
                &repaired_new,
                &app_id,
                "voice_repair",
                now_secs,
                1,
            );
            if let Some((tpl_slip, tpl_canon)) =
                chime_lexicon::synthesize_numeral_slot_template(&repaired_old, &repaired_new)
            {
                let _ = self.user_store.upsert_personal_confusion(
                    &tpl_slip,
                    &tpl_canon,
                    &app_id,
                    "voice_repair_template",
                    now_secs,
                    2,
                );
            }
            self.user_store.record_timeline_event(
                now_ms,
                "voice_repair",
                &app_id,
                final_trimmed,
                &repaired_old,
                &repaired_new,
                prior_log_id,
            );
        }
    }

    /// Records a finalized voice dictation commit into the active session's ephemeral L1 rolling
    /// context and short-window correction tracker.
    ///
    /// First-principles memory hygiene: unverified ASR outputs NEVER write directly into
    /// persistent `user_habits` (`L3`). Otherwise ASR hallucinations (`IFC`, `NAPS`, `TestFly`,
    /// `ISDN`, `轮训`) self-poison `user_habits` and loop straight back into Phonetic RAG.
    /// Persistent `L3` memory is updated strictly by explicit keyboard commits and explicit user
    /// corrections (`record_voice_correction`).
    pub fn record_voice_commit(&mut self, session_id: u64, committed: &str, now_epoch_secs: u64) {
        let trimmed = committed.trim();
        if trimmed.is_empty() {
            return;
        }
        // Keep unverified ASR text out of `app_rolling_context` and `user_habits` so OOV ASR
        // hallucinations (`cineapps`, `IFC`) can never self-loop back into Pass 1's pre-speech
        // acoustic prompt, while recording it into Pass 2's read-only `[HISTORY]` discourse stream.
        let sid = crate::domain::SessionId(session_id);
        let mut discourse_app = String::new();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
            sess.record_emitted_text(trimmed);
            sess.voice.last_voice_commit = Some((trimmed.to_string(), now_epoch_secs));
            discourse_app.clone_from(&sess.app_bundle_id);
        }
        if !discourse_app.is_empty() {
            self.record_app_discourse_history(&discourse_app, trimmed);
            self.record_app_discourse_history(&discourse_app, "\n");
        }
    }

    /// Unified closed-loop voice correction funnel invoked on pure-voice `[REPLACE]` repairs or
    /// Selection-as-Replace overrides (`old_text -> new_text`). Extracts the minimal changed span,
    /// demotes/purges the mistaken `old_span` from `user_habits`, and promotes `new_span` directly
    /// into verified personal entity memory so subsequent utterances carry it automatically.
    pub fn record_voice_correction(
        &mut self,
        session_id: u64,
        old_text: &str,
        new_text: &str,
        now_epoch_secs: u64,
    ) -> Option<String> {
        let sid = crate::domain::SessionId(session_id);
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map_or_default(|s| s.app_bundle_id.clone());
        let new_trimmed = new_text.trim();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
            if new_trimmed.is_empty() {
                sess.voice.last_voice_commit = None;
            } else {
                sess.record_emitted_text(new_trimmed);
                sess.voice.last_voice_commit = Some((new_trimmed.to_string(), now_epoch_secs));
            }
        }
        if !new_trimmed.is_empty() && !app_id.is_empty() {
            self.record_app_rolling_context(&app_id, new_trimmed);
            self.record_app_rolling_context(&app_id, "\n");
        }
        let (old_span, new_span) = extract_correction_diff(old_text, new_text)?;
        let reading = derive_entity_reading(&new_span)?;
        if !old_span.is_empty()
            && old_span != new_span
            && let Some(old_reading) = derive_entity_reading(&old_span)
        {
            self.user_store
                .demote_or_purge_misrecognition(&old_reading, &old_span);
        }
        // Direct user correction receives a 2x initial boost so it immediately surfaces in
        // `active_personal_entities` on the very next utterance, and records a cross-modal
        // preference (`old_span -> new_span`) in `user_store` when both spans are concise.
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        if !old_span.is_empty()
            && old_span != new_span
            && old_span.chars().count() <= 8
            && new_span.chars().count() <= 8
        {
            self.user_store
                .record_negative_feedback(&reading, &old_span, &new_span);
        }
        if !old_span.is_empty() && old_span != new_span {
            let _ = self.user_store.upsert_personal_confusion(
                &old_span,
                &new_span,
                &app_id,
                "user_manual_edit",
                now_epoch_secs,
                2,
            );
            if let Some((tpl_slip, tpl_canon)) =
                chime_lexicon::synthesize_numeral_slot_template(&old_span, &new_span)
            {
                let _ = self.user_store.upsert_personal_confusion(
                    &tpl_slip,
                    &tpl_canon,
                    &app_id,
                    "user_manual_edit_template",
                    now_epoch_secs,
                    2,
                );
            }
        }
        self.entity_bus.record_recent_entity(&new_span);
        let _ = self.promote_live_entity(&new_span);
        Some(new_span)
    }

    /// Post-processes a finalized voice dictation transcript according to `voice.output_style` and
    /// `voice.custom_fillers` (legacy path assuming non-native written model).
    #[must_use]
    pub fn polish_voice_transcript(&mut self, session_id: u64, transcript: &str) -> String {
        self.polish_voice_transcript_ex(session_id, transcript, false)
    }

    /// Returns a thread-safe client handle (`0 MB` extra memory) for dispatching voice LM
    /// surprisal & phonetically-constrained homophone rescue jobs directly to the single resident
    /// `BI-12L` Metal actor (`clade:RFC-99` P0).
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn voice_lm_rescue_client(&self) -> Option<chime_neural::VoiceLmRescueClient> {
        self.async_reranker
            .as_ref()
            .map(AsyncRerankHandle::voice_rescue_client)
    }

    /// Post-processes a finalized voice dictation transcript. When `native_written == true`
    /// (Wave 3/4 models that natively perform spoken->written rewriting from acoustics), legacy
    /// hardcoded filler-pruning heuristics are bypassed; only explicit user `custom_fillers` and
    /// probabilistic `.imepack` `BI-12L` homophone rescue remain active.
    #[must_use]
    pub fn polish_voice_transcript_ex(
        &mut self,
        session_id: u64,
        transcript: &str,
        native_written: bool,
    ) -> String {
        let trimmed = transcript.trim();
        if trimmed.is_empty() || self.config.voice.output_style == "raw" {
            return trimmed.to_string();
        }

        let text = strip_custom_voice_fillers(trimmed, &self.config.voice.custom_fillers);
        let apply_variants = |s: String| -> String {
            if self.config.normalize_variants {
                self.variant_normalizer.normalize(&s).into_owned()
            } else {
                s
            }
        };
        // Native two-pass `mode: deliver` / Wave 3+ models already run unified bilingual
        // `PhoneticMemoryIndex` + zero-copy `.imepack` `PackDictRag` inside Pass 2 with full
        // acoustic grounding. Bypass legacy post-hoc `BI-12L` text-only homophone swapping so it
        // neither adds hidden latency nor overwrites valid domain terms (`剪枝 -> 建制`, #136).
        if native_written {
            return apply_variants(text);
        }
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = session_id;
            apply_variants(text)
        }
        #[cfg(feature = "neural-mlx")]
        {
            let Some(worker) = self.async_reranker.as_ref() else {
                return apply_variants(text);
            };

            let sid = crate::domain::SessionId(session_id);
            let mut running_ctx = self
                .sessions
                .iter()
                .find(|s| s.id == sid)
                .map_or_default(|s| s.context.left().to_string());

            let run_legacy_filler_pruner = self.config.voice.output_style == "written_polish";
            let sentences = split_voice_sentences(&text);
            let mut polished = String::with_capacity(text.len());
            for sent in sentences {
                // 1. Acoustic-phonetic lexicon + lifetime personal memory homophone rescue: fixes
                //    OOV ASR slips (`受精体 -> 瘦金体`, `圣下门 -> 上下文`) using BOTH lifetime
                //    `user_store` entities AND installed `.imepack` dictionaries scored by
                //    `BI-12L`.
                let rescued = rescue_lexicon_homophones_with_lm(
                    worker,
                    &self.lexicon,
                    &self.user_store,
                    &running_ctx,
                    sent,
                );
                let refined = if run_legacy_filler_pruner {
                    prune_sentence_fillers_with_lm(worker, &running_ctx, &rescued)
                } else {
                    rescued
                };
                polished.push_str(&refined);
                running_ctx.push_str(&refined);
                if running_ctx.chars().count() > 128 {
                    let tail: String = running_ctx
                        .chars()
                        .rev()
                        .take(128)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    running_ctx = tail;
                }
            }
            if polished.trim().is_empty() {
                apply_variants(trimmed.to_string())
            } else {
                apply_variants(polished)
            }
        }
    }
}

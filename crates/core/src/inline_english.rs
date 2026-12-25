//! Inline-English pass-through mode: boundary Pangu spacing, spelling auto-correct with
//! single-key Backspace undo, `<word> <num>` spoken-numeral capture, and cross-modal English
//! entity & post-voice phonetic repair learning.

use chime_lexicon::{EnglishEditKind, UserStore};

use crate::{
    ChimeEngine, EngineResponse, KeyEvent, VirtualKey, is_cjk_hanzi, is_terminal_app, sanitize,
    session::EnAutoCorrectUndo, voice_bridge,
};

impl ChimeEngine {
    pub(crate) fn handle_inline_english_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let ch = event.ascii_char;
        let base_unhandled = EngineResponse {
            handled: false,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        };

        // 1. Single-key `Backspace` instant undo of the just-applied auto-correction!
        if event.virtual_key() == VirtualKey::Delete {
            return self.handle_inline_english_backspace(idx, base_unhandled);
        }

        // 2. Navigation / special keys clear token tracking and stale left_context.
        if ch == 0 {
            return self.handle_inline_english_control(
                idx,
                event.virtual_key(),
                now_epoch_secs,
                base_unhandled,
            );
        }

        // 3. Alphabetic characters accumulate silently into `word_buffer` (`handled = false`).
        if ch.is_ascii_alphabetic() {
            return self.handle_inline_english_alpha(idx, ch, base_unhandled);
        }

        // 4. Word-boundary delimiters (`Space` or sentence punctuation) trigger spelling check and
        //    cross-modal personal English entity learning (non-secure, untainted tokens only).
        if matches!(ch, b' ' | b',' | b'.' | b'!' | b'?' | b';' | b':') {
            return self.handle_inline_english_delimiter(idx, ch, now_epoch_secs, base_unhandled);
        }

        // 5. Digits following a recent English word (`phase 1`, `phase 2`, `RFC 121`) accumulate
        //    into `digit_buffer` so `<word> <num>` phrases enter `input_timeline` & live memory.
        if ch.is_ascii_digit()
            && self.sessions[idx].english.prev_word.is_some()
            && self.sessions[idx].english.word_buffer.is_empty()
            && self.sessions[idx].english.digit_buffer.len() < 4
        {
            self.sessions[idx].english.digit_buffer.push(char::from(ch));
            self.sessions[idx].english.token_tainted = true;
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
            return base_unhandled;
        }

        // 6. Other digits, underscores, slashes, hyphens, apostrophes (`don't`) taint the token.
        self.sessions[idx].clear_en_tracking();
        self.sessions[idx].english.token_tainted = true;
        if self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .context
                .last_char()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                ..base_unhandled
            };
        }
        if ch.is_ascii_graphic() {
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
        }
        base_unhandled
    }

    fn handle_inline_english_backspace(
        &mut self,
        idx: usize,
        base_unhandled: EngineResponse,
    ) -> EngineResponse {
        if let Some(undo) = self.sessions[idx].english.last_autocorrect.take() {
            self.sessions[idx]
                .english
                .suppress_word(&undo.original_word);
            self.sessions[idx].pop_left_context_chars(undo.emitted_chars);
            self.sessions[idx].record_emitted_text(&undo.original_word);
            self.sessions[idx]
                .english
                .word_buffer
                .clone_from(&undo.original_word);
            self.sessions[idx].english.token_tainted = false;
            return EngineResponse {
                handled: true,
                committed_text: undo.original_word.clone(),
                replace_prev_chars: undo.emitted_chars,
                toast_override: format!("已撤回 → {}", undo.original_word),
                ..base_unhandled
            };
        }
        self.sessions[idx].english.word_buffer.pop();
        if self.sessions[idx].english.word_buffer.is_empty() {
            self.sessions[idx].english.token_tainted = false;
        }
        self.sessions[idx].pop_left_context_chars(1);
        base_unhandled
    }

    fn handle_inline_english_control(
        &mut self,
        idx: usize,
        vk: VirtualKey,
        now_epoch_secs: u64,
        base_unhandled: EngineResponse,
    ) -> EngineResponse {
        if vk == VirtualKey::Return {
            self.flush_inline_english_numeral_phrase(idx, now_epoch_secs);
            let typed_word = std::mem::take(&mut self.sessions[idx].english.word_buffer);
            let was_tainted =
                std::mem::replace(&mut self.sessions[idx].english.token_tainted, false);
            if !was_tainted && !typed_word.is_empty() {
                self.learn_inline_english_word(idx, &typed_word, now_epoch_secs);
            }
            self.sessions[idx].record_emitted_text("\n");
        } else if matches!(
            vk,
            VirtualKey::Tab
                | VirtualKey::Left
                | VirtualKey::Right
                | VirtualKey::Up
                | VirtualKey::Down
                | VirtualKey::PageUp
                | VirtualKey::PageDown
                | VirtualKey::Other(0x73 | 0x77)
        ) {
            self.sessions[idx].context.clear_left();
        }
        self.sessions[idx].clear_en_tracking();
        base_unhandled
    }

    fn handle_inline_english_alpha(
        &mut self,
        idx: usize,
        ch: u8,
        base_unhandled: EngineResponse,
    ) -> EngineResponse {
        self.sessions[idx].english.last_autocorrect = None;
        let prev_ch = self.sessions[idx].context.last_char();
        if self.sessions[idx].english.word_buffer.is_empty()
            && !self.sessions[idx].english.token_tainted
            && prev_ch.is_some_and(|c| {
                c.is_ascii_digit()
                    || matches!(
                        c,
                        '/' | '.' | '@' | ':' | '_' | '-' | '~' | '$' | '#' | '\\'
                    )
            })
        {
            self.sessions[idx].english.token_tainted = true;
        }
        if !self.sessions[idx].english.token_tainted {
            if self.sessions[idx].english.word_buffer.len() < 24 {
                self.sessions[idx].english.word_buffer.push(char::from(ch));
            } else {
                self.sessions[idx].english.word_buffer.clear();
                self.sessions[idx].english.token_tainted = true;
            }
        }
        if self.config.pangu_spacing && prev_ch.is_some_and(is_cjk_hanzi) {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                ..base_unhandled
            };
        }
        self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
        base_unhandled
    }

    fn handle_inline_english_delimiter(
        &mut self,
        idx: usize,
        ch: u8,
        now_epoch_secs: u64,
        base_unhandled: EngineResponse,
    ) -> EngineResponse {
        self.sessions[idx].english.last_autocorrect = None;
        self.flush_inline_english_numeral_phrase(idx, now_epoch_secs);
        let typed_word = std::mem::take(&mut self.sessions[idx].english.word_buffer);
        let was_tainted = std::mem::replace(&mut self.sessions[idx].english.token_tainted, false);
        if !was_tainted
            && let Some(auto_resp) =
                self.try_autocorrect_inline_english(idx, &typed_word, char::from(ch))
        {
            if ch == b' ' {
                self.sessions[idx].english.prev_word = Some(typed_word);
            } else {
                self.sessions[idx].english.prev_word = None;
            }
            return auto_resp;
        }
        if !was_tainted && !typed_word.is_empty() {
            self.learn_inline_english_word(idx, &typed_word, now_epoch_secs);
            if ch == b' ' {
                // Check 2-word spoken-numeral phrase (`phase one`, `phase two`).
                if let Some(prev) = self.sessions[idx].english.prev_word.take() {
                    let pair = format!("{prev} {typed_word}");
                    if chime_lexicon::decompose_word_numeral_phrase(&pair).is_some() {
                        self.record_inline_english_phrase(idx, &pair, now_epoch_secs);
                    }
                }
                self.sessions[idx].english.prev_word = Some(typed_word);
            } else if let Some(prev) = self.sessions[idx].english.prev_word.take() {
                let pair = format!("{prev} {typed_word}");
                if chime_lexicon::decompose_word_numeral_phrase(&pair).is_some() {
                    self.record_inline_english_phrase(idx, &pair, now_epoch_secs);
                }
            }
        } else if ch != b' ' {
            self.sessions[idx].english.prev_word = None;
        }
        self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
        base_unhandled
    }

    fn flush_inline_english_numeral_phrase(&mut self, idx: usize, now_epoch_secs: u64) {
        if self.sessions[idx].english.digit_buffer.is_empty() {
            return;
        }
        let digits = std::mem::take(&mut self.sessions[idx].english.digit_buffer);
        if let Some(prev) = self.sessions[idx].english.prev_word.take() {
            let phrase = format!("{prev} {digits}");
            self.record_inline_english_phrase(idx, &phrase, now_epoch_secs);
        }
    }

    fn record_inline_english_phrase(&mut self, idx: usize, phrase: &str, now_epoch_secs: u64) {
        let trimmed = phrase.trim();
        if trimmed.len() < 3
            || trimmed.len() > 28
            || sanitize::is_sensitive_or_secret_text(trimmed)
            || chime_lexicon::contains_sensitive_or_noise_pattern(trimmed)
        {
            return;
        }
        let app_id = self.sessions[idx].app_bundle_id.clone();
        let now_ms = now_epoch_secs.saturating_mul(1000);
        self.user_store
            .record_timeline_event(now_ms, "keyboard_en", &app_id, trimmed, "", "", 0);
        let _ = self.promote_live_entity(trimmed);

        // If the user just typed `phase 1` / `phase 2` within 60s of a voice commit containing a
        // phonetic slip (`face one` / `Face Two` / `Face六`), record & generalize immediately!
        if let Some((voice_text, voice_ts)) = self.sessions[idx].voice.last_voice_commit.clone()
            && now_epoch_secs.saturating_sub(voice_ts) <= 60
            && let Some((canon_stem, canon_num)) =
                chime_lexicon::decompose_word_numeral_phrase(trimmed)
        {
            let words: Vec<&str> = voice_text
                .split(|c: char| !c.is_ascii_alphanumeric() && !is_cjk_hanzi(c))
                .filter(|w| !w.is_empty())
                .collect();
            for win in words.windows(2) {
                let candidate = format!("{} {}", win[0], win[1]);
                if let Some((slip_stem, slip_num)) =
                    chime_lexicon::decompose_word_numeral_phrase(&candidate)
                    && slip_num == canon_num
                    && !slip_stem.eq_ignore_ascii_case(&canon_stem)
                    && chime_lexicon::acoustic_plausibility(&slip_stem, &canon_stem) >= 0.55
                {
                    let last_voice_log_id = self.sessions[idx].voice.last_voice_log_id;
                    self.user_store.record_timeline_event(
                        now_ms,
                        "user_manual_edit",
                        &app_id,
                        trimmed,
                        &candidate,
                        trimmed,
                        last_voice_log_id,
                    );
                    let _ = self.user_store.upsert_personal_confusion(
                        &candidate,
                        trimmed,
                        &app_id,
                        "user_manual_edit",
                        now_epoch_secs,
                        2,
                    );
                    if let Some((tpl_slip, tpl_canon)) =
                        chime_lexicon::synthesize_numeral_slot_template(&candidate, trimmed)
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
                    break;
                }
            }
        }
    }

    /// Learns high-information technical/proper English words typed in inline English mode
    /// (`Synapse`, `Capsid`, `Fluor`, `Cilia`, `ligand`, `Kubernetes`, `Chronos`) into persistent
    /// `user_store` and RAM-only `live_context_entities`, and detects post-voice English phonetic
    /// repairs (`cineapps`/`Cinaps` -> `Synapse`, `Phlour`/`Flare` -> `Fluor`) within 60 seconds.
    fn learn_inline_english_word(&mut self, idx: usize, typed_word: &str, now_epoch_secs: u64) {
        let trimmed = typed_word.trim();
        if !(3..=24).contains(&trimmed.len()) || !trimmed.bytes().all(|b| b.is_ascii_alphabetic()) {
            return;
        }
        if !voice_bridge::is_high_information_entity(&self.lexicon, trimmed) {
            return;
        }
        let Some(reading) = voice_bridge::derive_entity_reading(trimmed) else {
            return;
        };
        let app_id = self.sessions[idx].app_bundle_id.clone();
        self.user_store
            .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
        self.user_store.record_timeline_event(
            now_epoch_secs.saturating_mul(1000),
            "keyboard_en",
            &app_id,
            trimmed,
            "",
            "",
            0,
        );
        let _ = self.promote_live_entity(trimmed);

        if let Some((voice_text, voice_ts)) = self.sessions[idx].voice.last_voice_commit.clone()
            && now_epoch_secs.saturating_sub(voice_ts) <= 60
            && let Some(wrong_span) = voice_bridge::find_phonetic_repair_span(&voice_text, trimmed)
        {
            if let Some(wrong_reading) = voice_bridge::derive_entity_reading(&wrong_span) {
                self.user_store
                    .demote_or_purge_misrecognition(&wrong_reading, &wrong_span);
            }
            self.user_store
                .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
            self.user_store
                .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
            self.user_store
                .record_negative_feedback(&reading, &wrong_span, trimmed);
            let _ = self.user_store.upsert_personal_confusion(
                &wrong_span,
                trimmed,
                &app_id,
                "keyboard_repair",
                now_epoch_secs,
                1,
            );
            let now_ms = now_epoch_secs.saturating_mul(1000);
            let last_voice_log_id = self.sessions[idx].voice.last_voice_log_id;
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard_repair",
                &app_id,
                trimmed,
                &wrong_span,
                trimmed,
                last_voice_log_id,
            );
        }
    }

    fn try_autocorrect_inline_english(
        &mut self,
        idx: usize,
        typed_word: &str,
        delim: char,
    ) -> Option<EngineResponse> {
        if !self.config.english_auto_correct || !(3..=18).contains(&typed_word.len()) {
            return None;
        }
        let app_id = &self.sessions[idx].app_bundle_id;
        if is_terminal_app(app_id) {
            return None;
        }
        let is_ide = UserStore::is_developer_app(app_id);
        if is_ide && typed_word.len() < 5 {
            return None;
        }
        // Exempt camelCase (`useEffect`, `iPhone`) and ALLCAPS (`HTTP`, `NASA`, `PR`).
        if typed_word[1..].bytes().any(|b| b.is_ascii_uppercase())
            || (typed_word.len() >= 2 && typed_word.bytes().all(|b| b.is_ascii_uppercase()))
        {
            return None;
        }

        let lower = typed_word.to_ascii_lowercase();
        if self.sessions[idx].english.suppressed_words.contains(&lower)
            || self.lexicon.is_known_valid_english(&lower)
        {
            return None;
        }
        if self
            .lexicon
            .complete_english_prefix(&lower, 1)
            .into_iter()
            .any(|c| c.is_tech_term && c.surface.len() <= lower.len() + 2)
        {
            return None;
        }

        let (best, _, edit_kind) = self
            .lexicon
            .correct_english_word(&lower, 1)
            .into_iter()
            .next()?;
        if is_ide
            && (best.log_prob < -3.90
                || (edit_kind == EnglishEditKind::NeighborOrVowelSub && typed_word.len() < 6))
        {
            return None;
        }

        let best_lower = best.surface.to_ascii_lowercase();
        let corrected = if delim == '.' && typed_word == lower {
            best_lower
        } else if best.surface != best_lower {
            best.surface
        } else if typed_word.as_bytes()[0].is_ascii_uppercase() {
            let mut chars = best.surface.chars();
            let first = chars.next()?.to_ascii_uppercase();
            format!("{first}{}", chars.as_str())
        } else {
            best.surface
        };
        if corrected == typed_word {
            return None;
        }

        let replace_len = typed_word.chars().count();
        self.sessions[idx].pop_left_context_chars(replace_len);
        let committed = format!("{corrected}{delim}");
        let emitted_chars = committed.chars().count();
        self.sessions[idx].record_emitted_text(&committed);
        self.sessions[idx].english.last_autocorrect = Some(EnAutoCorrectUndo {
            original_word: typed_word.to_string(),
            emitted_chars,
        });

        Some(EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: replace_len,
            toast_override: format!("{typed_word} → {corrected}"),
            generation_id: self.sessions[idx].composing.generation.raw(),
            ..EngineResponse::default()
        })
    }
}

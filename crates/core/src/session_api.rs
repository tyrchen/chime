//! Session pool lifecycle (`create_session`, `destroy_session`, `reset_session`), surrounding
//! context synchronization, in-field manual edit observation, live screen entity ingestion, and
//! runtime mode toggles.

use crate::{
    ChimeEngine, EngineResponse, MAX_ACTIVE_SESSIONS, ShiftCommitMode,
    apply_boundary_pangu_spacing,
    domain::{EntityScope, SessionId},
    sanitize,
    session::InputSession,
    voice_bridge,
};

impl ChimeEngine {
    /// Allocates a lightweight `session_id`, evicting the oldest session if over
    /// `MAX_ACTIVE_SESSIONS`.
    pub fn create_session(&mut self, app_bundle_id: impl Into<String>) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            self.sessions.pop_front();
        }
        let mut sess = InputSession::new(SessionId(id), app_bundle_id.into());
        sess.inline_english_mode = self.inline_english_mode;
        self.sessions.push_back(sess);
        id
    }

    /// Destroys a session when `deactivateServer` fires on `macOS`.
    pub fn destroy_session(&mut self, session_id: u64) {
        let sid = SessionId(session_id);
        self.sessions.retain(|s| s.id != sid);
    }

    /// Resets any active preedit buffer in `session_id`.
    pub fn reset_session(&mut self, session_id: u64) {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        let sid = SessionId(session_id);
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
            sess.clear_composing();
            sess.clear_en_tracking();
            sess.ghost.clear();
        }
    }

    /// Handles `IMKInputController.commitComposition(_:)`: clears active preedit ONLY when
    /// composing, preserving any post-commit `ghost_suggestion` (`⇥ 联想`) so `一路 Tab` works!
    pub fn commit_composition_if_active(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if self.sessions[idx].is_composing() {
            self.sessions[idx].clear_composing();
        }
        self.build_snapshot(idx, false, String::new())
    }

    /// Synchronizes the session's sliding context window (`left_context`, up to 128 chars) with
    /// real surrounding document text observed via `IMKTextInput.attributedSubstring` when idle.
    /// Passing an empty string explicitly clears stale `left_context` (e.g., cursor at start of
    /// field/line or after `Cmd+A/V/X/Z`) so Pangu auto-spacing never fires against stale CJK.
    pub fn sync_surrounding_context(&mut self, session_id: u64, surrounding_left: &str) {
        self.sync_surrounding_context_with_right(session_id, surrounding_left, "");
    }

    /// Extended surrounding-context sync that also captures up to 32 characters immediately after
    /// the cursor (`surrounding_right`, `clade:RFC-64` M2.6) so mid-line insertion switches Route A
    /// to [`ScoringMode::OpenContextual`].
    pub fn sync_surrounding_context_with_right(
        &mut self,
        session_id: u64,
        surrounding_left: &str,
        surrounding_right: &str,
    ) {
        let sid = SessionId(session_id);
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map_or_default(|s| s.app_bundle_id.clone());
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid)
            && !sess.is_composing()
            && sess
                .context
                .sync_surrounding(surrounding_left, surrounding_right)
        {
            sess.clear_en_tracking();
        }
        if !surrounding_left.is_empty() {
            let combined = if surrounding_right.is_empty() {
                surrounding_left.to_string()
            } else {
                format!("{surrounding_left}{surrounding_right}")
            };
            let _ = self.ingest_live_context_text_for_app(&combined, &app_id);
        }
    }

    /// Ingests sanitized, RAM-only entities from live macOS screen context (active window title,
    /// focused document text, or newly updated non-secret clipboard snippet) into the shared
    /// cross-modal entity bus feeding BOTH Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG`).
    /// Automatically scopes passive captures to the currently active session's app bundle ID so
    /// stale prose from one app never hijacks Pass 1 acoustics in another app.
    pub fn ingest_live_context_text(&mut self, raw_text: &str) -> usize {
        let active_app_id = self
            .sessions
            .back()
            .map_or_default(|s| s.app_bundle_id.clone());
        self.ingest_live_context_text_for_app(raw_text, &active_app_id)
    }

    /// App-scoped variant of [`Self::ingest_live_context_text`].
    ///
    /// Also runs the zero-prompt Post-Voice In-Field Manual Edit Observer (`clade:RFC-121`): if
    /// the user manually edited a recently committed voice utterance in-place (e.g. changing
    /// `"face one, face two"` to `"phase 1, phase 2"` using English typing or arrow keys), the
    /// exact diff is recorded as `user_manual_edit`, promoted immediately to
    /// `personal_confusion_map` (`confirm_count = 2` + automatic `<word> <n>` template), and
    /// pushed into the same-session live entity bus.
    pub fn ingest_live_context_text_for_app(
        &mut self,
        raw_text: &str,
        app_bundle_id: &str,
    ) -> usize {
        let trimmed = raw_text.trim();
        if trimmed.is_empty() || sanitize::is_sensitive_or_secret_text(trimmed) {
            return 0;
        }
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.observe_in_field_manual_edits(trimmed, app_bundle_id, now_secs);

        let extracted = voice_bridge::extract_surrounding_entities(&self.lexicon, trimmed, 24);
        let mut count = 0usize;
        for surface in extracted {
            if self.promote_live_entity_scoped(&surface, app_bundle_id, false) {
                count += 1;
            }
        }
        count
    }

    /// Detects in-place manual user edits of a recently committed voice utterance (`<= 90 s`)
    /// directly from live `AXValue` / `IMKTextInput` text snapshots, capturing English retypes,
    /// cursor back-edits, and multi-word phrase fixes (`face one -> phase 1`, `F C -> RFC`)
    /// immediately on the first correction.
    fn observe_in_field_manual_edits(
        &mut self,
        observed_field: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) {
        let mut candidates: Vec<(usize, i64, String, String)> = Vec::new();
        for (idx, sess) in self.sessions.iter().enumerate() {
            if !app_bundle_id.is_empty()
                && !sess.app_bundle_id.is_empty()
                && sess.app_bundle_id != app_bundle_id
            {
                continue;
            }
            let Some((voice_text, voice_ts)) = sess.voice.last_voice_commit.as_ref() else {
                continue;
            };
            if now_secs > 0 && now_secs.saturating_sub(*voice_ts) > 90 {
                continue;
            }
            for (old_span, new_span) in
                chime_lexicon::extract_in_field_manual_edits(voice_text, observed_field)
            {
                let slip_norm = chime_lexicon::normalize_confusion_slip(&old_span);
                let already_seen = sess.voice.observed_voice_edits.iter().any(|(vid, s, c)| {
                    *vid == sess.voice.last_voice_log_id && s == &slip_norm && c == &new_span
                });
                if !already_seen {
                    candidates.push((idx, sess.voice.last_voice_log_id, old_span, new_span));
                }
            }
        }
        if candidates.is_empty() {
            return;
        }
        let now_ms = now_secs.saturating_mul(1000);
        for (sess_idx, voice_log_id, old_span, new_span) in candidates {
            let slip_norm = chime_lexicon::normalize_confusion_slip(&old_span);
            if let Some(sess) = self.sessions.get_mut(sess_idx) {
                sess.voice
                    .observed_voice_edits
                    .push((voice_log_id, slip_norm, new_span.clone()));
                if sess.voice.observed_voice_edits.len() > 32 {
                    let drop_n = sess.voice.observed_voice_edits.len() - 32;
                    sess.voice.observed_voice_edits.drain(..drop_n);
                }
            }
            self.user_store.record_timeline_event(
                now_ms,
                "user_manual_edit",
                app_bundle_id,
                &new_span,
                &old_span,
                &new_span,
                voice_log_id,
            );
            // Gold-standard explicit user edit: confirm_count = 2 so the very next utterance
            // immediately benefits without forcing a second manual fix.
            let _ = self.user_store.upsert_personal_confusion(
                &old_span,
                &new_span,
                app_bundle_id,
                "user_manual_edit",
                now_secs,
                2,
            );
            if let Some((tpl_slip, tpl_canon)) =
                chime_lexicon::synthesize_numeral_slot_template(&old_span, &new_span)
            {
                let _ = self.user_store.upsert_personal_confusion(
                    &tpl_slip,
                    &tpl_canon,
                    app_bundle_id,
                    "user_manual_edit_template",
                    now_secs,
                    2,
                );
            }
            let _ = self.promote_live_entity(&new_span);
        }
    }

    /// Clears all RAM-only live screen/clipboard entities immediately.
    pub fn clear_live_context(&mut self) {
        self.entity_bus.clear_live();
    }

    /// Returns currently active (within 10-min TTL) live screen/clipboard & 1-correction entities
    /// across all apps, newest first (used by Keyboard Stage-1/Route A and Pass 2 Phonetic RAG).
    #[must_use]
    pub fn active_live_entities(&self) -> Vec<String> {
        self.entity_bus.active_live_entities()
    }

    /// Returns live entities scoped to `app_bundle_id` plus explicit cross-app user corrections
    /// (`EntityScope::Global`), newest first.
    #[must_use]
    pub(crate) fn active_live_entities_for_app(&self, app_bundle_id: &str) -> Vec<String> {
        self.entity_bus.active_live_entities_for_app(app_bundle_id)
    }

    /// Promotes an explicit user correction or verified entity globally across apps.
    pub(crate) fn promote_live_entity(&mut self, surface: &str) -> bool {
        self.entity_bus
            .promote_live(&self.lexicon, surface, EntityScope::Global, true)
    }

    pub(crate) fn promote_live_entity_scoped(
        &mut self,
        surface: &str,
        app_bundle_id: &str,
        is_explicit_correction: bool,
    ) -> bool {
        self.entity_bus.promote_live(
            &self.lexicon,
            surface,
            EntityScope::from_bundle_id(app_bundle_id),
            is_explicit_correction,
        )
    }

    /// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to
    /// `config.toml`.
    pub fn toggle_punctuation(&mut self, session_id: u64) -> EngineResponse {
        self.config.chinese_punctuation = !self.config.chinese_punctuation;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles automatic half-width Pangu spacing around English & numbers, persisting to
    /// `config.toml`.
    pub fn toggle_pangu_spacing(&mut self, session_id: u64) -> EngineResponse {
        self.config.pangu_spacing = !self.config.pangu_spacing;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
    pub fn toggle_grid_expanded(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].composing.all_candidates.is_empty() {
            self.sessions[idx].composing.grid_expanded =
                !self.sessions[idx].composing.grid_expanded;
        }
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles inline English mode on a clean modifier tap (or commits raw ASCII while staying in
    /// Chinese mode when `shift_commit_mode == CommitKeepChinese` during active preedit).
    pub fn toggle_inline_english(&mut self, session_id: u64) -> EngineResponse {
        let pangu = self.config.pangu_spacing;
        let shift_mode = self.config.shift_commit_mode;
        let Some(idx) = self.touch_session(session_id) else {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
            return EngineResponse {
                handled: true,
                inline_english_mode: self.inline_english_mode,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        let was_composing = self.sessions[idx].is_composing();
        if !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese) {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
        }
        let sess = &mut self.sessions[idx];
        sess.ghost.clear();
        sess.clear_en_tracking();
        let mut raw_commit = std::mem::take(&mut sess.composing.partial_prefix);
        raw_commit.push_str(&sess.composing.keys.take_raw());
        sess.clear_composing();
        let committed = apply_boundary_pangu_spacing(sess.context.left(), &raw_commit, pangu);
        if !committed.is_empty() {
            sess.record_emitted_text(&committed);
        }
        let gen_id = sess.composing.generation.raw();
        EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: self.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast
                && !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese),
            generation_id: gen_id,
            ..EngineResponse::default()
        }
    }
}

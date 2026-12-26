//! RAM-only cross-window & cross-modal entity and discourse context bus shared across Keyboard
//! (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1/Pass 2).
//!
//! Uses explicit [`EntityScope`] (`Global` vs `App(bundle_id)`) instead of empty-string sentinels,
//! enforces strict TTLs and capacity caps, and never writes sensitive text to disk.

use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant},
};

use chime_lexicon::Lexicon;

use crate::{domain::EntityScope, sanitize, voice_bridge};

/// RAM-only live screen/window/clipboard or explicit-correction entity.
#[derive(Debug, Clone)]
pub(crate) struct LiveContextEntity {
    pub(crate) surface: String,
    pub(crate) compact_key: String,
    pub(crate) is_ascii: bool,
    pub(crate) scope: EntityScope,
    pub(crate) last_seen: Instant,
}

/// Unified RAM-only entity & per-app sliding context bus owned by [`crate::ChimeEngine`].
#[derive(Debug)]
pub(crate) struct EntityContextBus {
    /// Cross-window recently committed CJK entities `(surface, last_committed_at)` (max 64, 30m
    /// TTL).
    recent_entities: VecDeque<(String, Instant)>,
    /// Live screen/clipboard & explicit-correction entities (max 64, 10m TTL).
    live_entities: VecDeque<LiveContextEntity>,
    /// Per-app verified rolling committed context (20m TTL, block-sliding 1,200-char cap).
    app_rolling_context: HashMap<String, (String, Instant)>,
    /// Per-app cross-modal discourse history for Voice Pass-2 `[HISTORY]` (20m TTL, 1,200-char
    /// cap).
    app_discourse_history: HashMap<String, (String, Instant)>,
}

impl Default for EntityContextBus {
    fn default() -> Self {
        Self::new()
    }
}

impl EntityContextBus {
    const MAX_ENTITIES: usize = 64;
    const LIVE_TTL: Duration = Duration::from_mins(10);
    const RECENT_TTL: Duration = Duration::from_mins(30);
    const APP_WINDOW_TTL: Duration = Duration::from_mins(20);

    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            recent_entities: VecDeque::with_capacity(Self::MAX_ENTITIES),
            live_entities: VecDeque::with_capacity(Self::MAX_ENTITIES),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
        }
    }

    /// Clears all live screen/clipboard entities immediately.
    pub(crate) fn clear_live(&mut self) {
        self.live_entities.clear();
    }

    /// Drops all transient RAM caches and shrinks allocations on macOS memory warnings.
    pub(crate) fn trim_memory(&mut self) {
        self.recent_entities.clear();
        self.recent_entities.shrink_to_fit();
        self.live_entities.clear();
        self.live_entities.shrink_to_fit();
        self.app_rolling_context.clear();
        self.app_rolling_context.shrink_to_fit();
        self.app_discourse_history.clear();
        self.app_discourse_history.shrink_to_fit();
    }

    /// Returns currently active (within 10-min TTL) live entities across all apps, newest first.
    #[must_use]
    pub(crate) fn active_live_entities(&self) -> Vec<String> {
        let now = Instant::now();
        self.live_entities
            .iter()
            .rev()
            .filter(|e| now.saturating_duration_since(e.last_seen) < Self::LIVE_TTL)
            .map(|e| e.surface.clone())
            .collect()
    }

    /// Returns live entities visible inside `app_bundle_id` (`EntityScope::Global` plus entries
    /// whose `EntityScope::App` matches `app_bundle_id`), newest first.
    #[must_use]
    pub(crate) fn active_live_entities_for_app(&self, app_bundle_id: &str) -> Vec<String> {
        let now = Instant::now();
        self.live_entities
            .iter()
            .rev()
            .filter(|e| {
                now.saturating_duration_since(e.last_seen) < Self::LIVE_TTL
                    && e.scope.visible_in_app(app_bundle_id)
            })
            .map(|e| e.surface.clone())
            .collect()
    }

    /// Iterates live entities newest-first (caller filters by TTL).
    pub(crate) fn live_entities_rev(&self) -> impl Iterator<Item = &LiveContextEntity> {
        self.live_entities.iter().rev()
    }

    /// Returns `true` if no live entities are currently stored.
    #[must_use]
    pub(crate) fn live_is_empty(&self) -> bool {
        self.live_entities.is_empty()
    }

    /// Promotes an entity into the live bus with an explicit [`EntityScope`].
    /// Passive captures (`!is_explicit_correction`) are gated by Shannon surprisal entropy.
    pub(crate) fn promote_live(
        &mut self,
        lexicon: &Lexicon,
        surface: &str,
        scope: EntityScope,
        is_explicit_correction: bool,
    ) -> bool {
        let trimmed = surface.trim();
        if trimmed.is_empty() || sanitize::is_sensitive_or_secret_text(trimmed) {
            return false;
        }
        if !is_explicit_correction && !voice_bridge::is_high_information_entity(lexicon, trimmed) {
            return false;
        }
        let is_ascii = trimmed.is_ascii();
        let compact_key = if is_ascii {
            let key: String = trimmed
                .bytes()
                .filter(u8::is_ascii_alphanumeric)
                .map(|b| char::from(b.to_ascii_lowercase()))
                .collect();
            if key.len() < 2 || key.len() > 28 || !key.bytes().any(|b| b.is_ascii_alphabetic()) {
                return false;
            }
            key
        } else {
            let char_cnt = trimmed.chars().count();
            if !(2..=6).contains(&char_cnt) {
                return false;
            }
            let overrides: HashMap<&str, &str> = HashMap::new();
            let Some(py_spaced) = chime_lexicon::annotate_chinese_word(trimmed, &overrides) else {
                return false;
            };
            let key: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
            if key.len() < 4 {
                return false;
            }
            key
        };

        let now = Instant::now();
        let mut upgraded_global = scope.is_global();
        self.live_entities.retain(|e| {
            let fresh = now.saturating_duration_since(e.last_seen) < Self::LIVE_TTL;
            let same = if e.is_ascii && is_ascii {
                e.compact_key == compact_key
            } else {
                e.surface == trimmed
            };
            if fresh && same && e.scope.is_global() {
                upgraded_global = true;
            }
            fresh && !same
        });
        if self.live_entities.len() >= Self::MAX_ENTITIES {
            self.live_entities.pop_front();
        }
        self.live_entities.push_back(LiveContextEntity {
            surface: trimmed.to_string(),
            compact_key,
            is_ascii,
            scope: if upgraded_global {
                EntityScope::Global
            } else {
                scope
            },
            last_seen: now,
        });
        true
    }

    /// Records a committed 2..=6 char non-functional CJK entity into cross-window hot memory.
    pub(crate) fn record_recent_entity(&mut self, text: &str) {
        let trimmed = text.trim();
        let char_len = trimmed.chars().count();
        if !(2..=6).contains(&char_len) {
            return;
        }
        let has_cjk = trimmed
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
        if !has_cjk {
            return;
        }
        if trimmed.chars().all(|c| {
            matches!(
                c,
                '的' | '地'
                    | '得'
                    | '了'
                    | '在'
                    | '是'
                    | '有'
                    | '和'
                    | '不'
                    | '也'
                    | '就'
                    | '都'
                    | '我'
                    | '你'
                    | '他'
                    | '她'
                    | '它'
                    | '们'
                    | '这'
                    | '那'
                    | '个'
                    | '一'
                    | '么'
                    | '什'
                    | '可'
                    | '以'
                    | '要'
                    | '会'
                    | '能'
                    | '到'
                    | '上'
                    | '下'
                    | '里'
                    | '去'
                    | '来'
                    | '对'
                    | '说'
                    | '看'
                    | '好'
                    | '很'
                    | '把'
                    | '被'
                    | '给'
                    | '吗'
                    | '呢'
                    | '吧'
                    | '啊'
            )
        }) {
            return;
        }
        let now = Instant::now();
        self.recent_entities.retain(|(e, ts)| {
            e != trimmed && now.saturating_duration_since(*ts) < Self::RECENT_TTL
        });
        if self.recent_entities.len() >= Self::MAX_ENTITIES {
            self.recent_entities.pop_front();
        }
        self.recent_entities.push_back((trimmed.to_string(), now));
    }

    /// Returns recent cross-window committed CJK entities within the 30-min TTL.
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub(crate) fn active_recent_entities(&self) -> Vec<String> {
        let now = Instant::now();
        self.recent_entities
            .iter()
            .filter(|(_, ts)| now.saturating_duration_since(*ts) < Self::RECENT_TTL)
            .map(|(e, _)| e.clone())
            .collect()
    }

    /// Records verified text into both per-app rolling fallback context and discourse history.
    pub(crate) fn record_app_rolling_context(&mut self, app_bundle_id: &str, text: &str) {
        if app_bundle_id.is_empty()
            || text.is_empty()
            || sanitize::is_sensitive_or_secret_text(text)
        {
            return;
        }
        append_block_sliding_window(&mut self.app_rolling_context, app_bundle_id, text);
        append_block_sliding_window(&mut self.app_discourse_history, app_bundle_id, text);
    }

    /// Records unverified/voice text strictly into per-app discourse history (`[HISTORY]`).
    pub(crate) fn record_app_discourse_history(&mut self, app_bundle_id: &str, text: &str) {
        if app_bundle_id.is_empty()
            || text.is_empty()
            || sanitize::is_sensitive_or_secret_text(text)
        {
            return;
        }
        append_block_sliding_window(&mut self.app_discourse_history, app_bundle_id, text);
    }

    /// Returns fresh per-app rolling committed context (within 20-min TTL), if non-empty.
    #[must_use]
    pub(crate) fn active_app_rolling_context(&self, app_bundle_id: &str) -> Option<&str> {
        if app_bundle_id.is_empty() {
            return None;
        }
        self.app_rolling_context
            .get(app_bundle_id)
            .filter(|(rolling, ts)| {
                !rolling.trim().is_empty() && ts.elapsed() < Self::APP_WINDOW_TTL
            })
            .map(|(rolling, _)| rolling.as_str())
    }

    /// Returns fresh per-app cross-modal discourse history (`[HISTORY]`, within 20-min TTL).
    #[must_use]
    pub(crate) fn active_discourse_history(&self, app_bundle_id: &str) -> Option<&str> {
        if app_bundle_id.is_empty() {
            return None;
        }
        self.app_discourse_history
            .get(app_bundle_id)
            .filter(|(hist, ts)| !hist.trim().is_empty() && ts.elapsed() < Self::APP_WINDOW_TTL)
            .map(|(hist, _)| hist.as_str())
    }
}

/// Appends `text` into a per-app RAM-only block-sliding window (`MAX_CHARS = 1200`, `20 min` TTL).
///
/// Only trims when the buffer exceeds `MAX_CHARS`, compacting to the newest `~600` chars on a
/// `\n` turn boundary so GPU KV-cache prefixes stay invariant across consecutive turns.
pub(crate) fn append_block_sliding_window(
    store: &mut HashMap<String, (String, Instant)>,
    app_bundle_id: &str,
    text: &str,
) {
    const MAX_WINDOW_CHARS: usize = 1200;
    const COMPACT_TARGET_CHARS: usize = 600;
    let now = Instant::now();
    let entry = store
        .entry(app_bundle_id.to_string())
        .or_insert_with(|| (String::new(), now));
    if now.saturating_duration_since(entry.1) >= Duration::from_mins(20) {
        entry.0.clear();
    }
    entry.0.push_str(text);
    let char_cnt = entry.0.chars().count();
    if char_cnt > MAX_WINDOW_CHARS {
        let min_drop_chars = char_cnt.saturating_sub(COMPACT_TARGET_CHARS);
        let fallback_byte = entry
            .0
            .char_indices()
            .nth(min_drop_chars)
            .map_or(entry.0.len(), |(b, _)| b);
        let cut_byte = entry.0[fallback_byte..]
            .find('\n')
            .map(|rel| fallback_byte + rel + 1)
            .filter(|&b| b < entry.0.len())
            .unwrap_or(fallback_byte);
        entry.0.drain(..cut_byte);
    }
    entry.1 = now;
}

#[cfg(test)]
mod tests {
    use chime_lexicon::Lexicon;

    use super::*;

    #[test]
    fn entity_bus_isolates_apps_upgrades_global_and_trims_cleanly() {
        let lex = Lexicon::new();
        let mut bus = EntityContextBus::new();

        assert!(bus.promote_live(
            &lex,
            "张小三",
            EntityScope::App("com.apple.Notes".to_string()),
            true,
        ));
        assert_eq!(
            bus.active_live_entities_for_app("com.apple.Notes"),
            vec!["张小三"]
        );
        assert!(
            bus.active_live_entities_for_app("com.mitchellh.ghostty")
                .is_empty()
        );

        // Upgrading to Global makes it visible everywhere and preserves Global on later app
        // touches.
        assert!(bus.promote_live(&lex, "张小三", EntityScope::Global, true));
        assert!(bus.promote_live(
            &lex,
            "张小三",
            EntityScope::App("com.apple.Notes".to_string()),
            true,
        ));
        assert_eq!(
            bus.active_live_entities_for_app("com.mitchellh.ghostty"),
            vec!["张小三"]
        );

        bus.record_app_rolling_context("com.apple.Notes", "昨天讨论了重构方案。");
        assert!(bus.active_app_rolling_context("com.apple.Notes").is_some());
        assert!(bus.active_discourse_history("com.apple.Notes").is_some());

        bus.trim_memory();
        assert!(bus.live_is_empty());
        assert!(bus.active_app_rolling_context("com.apple.Notes").is_none());
        assert!(bus.active_discourse_history("com.apple.Notes").is_none());
    }
}

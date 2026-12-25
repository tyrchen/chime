//! Strongly typed domain value objects that enforce session, context, and scope invariants at
//! compile time (zero-cost abstractions with zero hot-path allocations).

use chime_phonetics::TouchKeyHint;

/// Strongly typed session identifier preventing accidental mix-ups with `GenerationId` or
/// timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct SessionId(pub u64);

impl SessionId {
    /// Returns the raw FFI `u64` value.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Monotonic keystroke generation identifier used for anti-jitter async neural rerank validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct GenerationId(pub u64);

impl GenerationId {
    /// Returns the raw FFI `u64` value.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Advances the counter monotonically and returns the new generation ID.
    #[must_use]
    pub fn bump(&mut self) -> Self {
        self.0 = self.0.wrapping_add(1);
        *self
    }
}

/// Explicit visibility scope for RAM-only live context entities, eliminating empty-string magic
/// sentinels across the entity bus.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EntityScope {
    /// Globally visible across all host applications (explicit user corrections & voice repairs).
    Global,
    /// Strictly isolated to a single host application bundle ID (passive screen/AX captures and
    /// unverified keyboard OOV promotions).
    App(String),
}

impl EntityScope {
    /// Builds an [`EntityScope`] from a raw bundle ID string (`""` maps to [`Self::Global`]).
    #[must_use]
    pub fn from_bundle_id(bundle_id: &str) -> Self {
        if bundle_id.is_empty() {
            Self::Global
        } else {
            Self::App(bundle_id.to_string())
        }
    }

    /// Returns `true` if this entity is globally visible across apps.
    #[must_use]
    pub const fn is_global(&self) -> bool {
        matches!(self, Self::Global)
    }

    /// Returns `true` when this entity is visible inside `app_bundle_id` (Pass-1 isolation rule).
    #[must_use]
    pub fn visible_in_app(&self, app_bundle_id: &str) -> bool {
        match self {
            Self::Global => true,
            Self::App(owner) => !app_bundle_id.is_empty() && owner == app_bundle_id,
        }
    }
}

/// Lockstep raw ASCII keystroke buffer and 2D touch-zone neighbor hints.
///
/// Guarantees the strict invariant `raw.len() == hints.len()` across every push, pop, prefix
/// drain, apostrophe strip, clear, and take operation while preserving zero-copy `&str` /
/// `&[TouchKeyHint]` slices for Stage-1 decoding.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KeyStrokeBuffer {
    raw: String,
    hints: Vec<TouchKeyHint>,
}

impl KeyStrokeBuffer {
    /// Creates an empty keystroke buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            raw: String::new(),
            hints: Vec::new(),
        }
    }

    /// Returns the buffered raw ASCII keystrokes as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns the 1:1 aligned touch-zone neighbor hints slice.
    #[must_use]
    pub fn hints(&self) -> &[TouchKeyHint] {
        &self.hints
    }

    /// Returns the byte length (identical to `hints().len()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// Returns `true` when no unconsumed keys remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Appends one ASCII byte and its corresponding 2D touch hint in lockstep.
    pub fn push(&mut self, ascii: u8, hint: TouchKeyHint) {
        self.raw.push(char::from(ascii));
        self.hints.push(hint);
        debug_assert_eq!(self.raw.len(), self.hints.len());
    }

    /// Pops the trailing ASCII byte and its aligned touch hint, returning the popped character.
    pub fn pop(&mut self) -> Option<char> {
        let popped = self.raw.pop();
        if popped.is_some() {
            let _ = self.hints.pop();
        }
        debug_assert_eq!(self.raw.len(), self.hints.len());
        popped
    }

    /// Drains the first `consume` bytes (clamped to buffer length) from both `raw` and `hints`.
    pub fn drain_prefix(&mut self, consume: usize) {
        let n = consume.min(self.raw.len());
        self.raw.drain(..n);
        let h = n.min(self.hints.len());
        self.hints.drain(..h);
        debug_assert_eq!(self.raw.len(), self.hints.len());
    }

    /// Strips any stray leading syllable-separator apostrophes (`'`) remaining after a partial
    /// prefix drain, keeping `hints` aligned.
    pub fn strip_leading_apostrophes(&mut self) {
        let leading = self.raw.bytes().take_while(|&b| b == b'\'').count();
        if leading > 0 {
            self.drain_prefix(leading);
        }
    }

    /// Replaces the entire raw buffer with a synthesized ASCII string (e.g. voice-reedit preedit),
    /// clearing touch hints cleanly.
    pub fn replace_without_hints(&mut self, ascii_text: &str) {
        self.raw.clear();
        self.raw.push_str(ascii_text);
        self.hints.clear();
        self.hints
            .resize_with(self.raw.len(), TouchKeyHint::default);
        debug_assert_eq!(self.raw.len(), self.hints.len());
    }

    /// Clears both keys and touch hints.
    pub fn clear(&mut self) {
        self.raw.clear();
        self.hints.clear();
    }

    /// Takes the owned raw key string and clears the aligned touch hints.
    pub fn take_raw(&mut self) -> String {
        self.hints.clear();
        std::mem::take(&mut self.raw)
    }

    /// Releases excess heap capacity on memory pressure warnings.
    pub fn shrink_to_fit(&mut self) {
        self.raw.shrink_to_fit();
        self.hints.shrink_to_fit();
    }
}

/// Rolling surrounding document context for one [`crate::session::InputSession`].
///
/// Guarantees that `left`, `right`, `last_char`, and the `128`/`32`-char sliding window caps
/// always remain synchronized across commits, Backspace pops, cursor moves, Emoji commits,
/// shortcuts, and `IMKTextInput` surrounding-context syncs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RollingContext {
    left: String,
    right: String,
    last_char: Option<char>,
}

impl RollingContext {
    const MAX_LEFT_CHARS: usize = 128;
    const MAX_RIGHT_CHARS: usize = 32;

    /// Returns the trailing left context (up to 128 chars).
    #[must_use]
    pub fn left(&self) -> &str {
        &self.left
    }

    /// Returns the leading right context after the cursor (up to 32 chars).
    #[must_use]
    pub fn right(&self) -> &str {
        &self.right
    }

    /// Returns the immediately preceding character (cached in sync with `left`).
    #[must_use]
    pub const fn last_char(&self) -> Option<char> {
        self.last_char
    }

    /// Appends emitted text into `left`, updating `last_char` and enforcing the 128-char cap.
    pub fn record_emitted(&mut self, emitted: &str) {
        if let Some(last_ch) = emitted.chars().last() {
            self.last_char = Some(last_ch);
        }
        self.left.push_str(emitted);
        if self.left.chars().count() > Self::MAX_LEFT_CHARS {
            self.left = self
                .left
                .chars()
                .rev()
                .take(Self::MAX_LEFT_CHARS)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        }
    }

    /// Pops `count` trailing characters (e.g. idle Backspace or English auto-correct replacement)
    /// and resynchronizes `last_char`.
    pub fn pop_chars(&mut self, count: usize) {
        for _ in 0..count {
            self.left.pop();
        }
        self.last_char = self.left.chars().last();
    }

    /// Clears `left` and `last_char` together (e.g. cursor navigation, Emoji commit, idle Tab).
    pub fn clear_left(&mut self) {
        self.left.clear();
        self.last_char = None;
    }

    /// Replaces `left` and `right` from observed host-client surrounding text.
    /// Returns `true` when `surrounding_left` was empty (signaling callers to clear inline
    /// English token tracking as well).
    pub fn sync_surrounding(&mut self, surrounding_left: &str, surrounding_right: &str) -> bool {
        let cleared_left = if surrounding_left.is_empty() {
            self.clear_left();
            true
        } else {
            let chars: Vec<char> = surrounding_left.chars().collect();
            let start = chars.len().saturating_sub(Self::MAX_LEFT_CHARS);
            self.left = chars[start..].iter().collect();
            self.last_char = self.left.chars().last();
            false
        };
        if surrounding_right.is_empty() {
            self.right.clear();
        } else {
            self.right = surrounding_right
                .chars()
                .take(Self::MAX_RIGHT_CHARS)
                .collect();
        }
        cleared_left
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_stroke_buffer_maintains_lockstep_alignment() {
        let mut buf = KeyStrokeBuffer::new();
        for &b in b"zhang'xiao" {
            buf.push(b, TouchKeyHint::default());
        }
        assert_eq!(buf.len(), 10);
        assert_eq!(buf.hints().len(), 10);

        buf.drain_prefix(5);
        assert_eq!(buf.as_str(), "'xiao");
        assert_eq!(buf.hints().len(), 5);

        buf.strip_leading_apostrophes();
        assert_eq!(buf.as_str(), "xiao");
        assert_eq!(buf.hints().len(), 4);

        assert_eq!(buf.pop(), Some('o'));
        assert_eq!(buf.as_str(), "xia");
        assert_eq!(buf.hints().len(), 3);

        let taken = buf.take_raw();
        assert_eq!(taken, "xia");
        assert!(buf.is_empty());
        assert!(buf.hints().is_empty());
    }

    #[test]
    fn rolling_context_closes_sync_pop_and_clear_lifecycle() {
        let mut ctx = RollingContext::default();
        ctx.record_emitted("你好");
        assert_eq!(ctx.left(), "你好");
        assert_eq!(ctx.last_char(), Some('好'));

        ctx.pop_chars(1);
        assert_eq!(ctx.left(), "你");
        assert_eq!(ctx.last_char(), Some('你'));

        ctx.clear_left();
        assert_eq!(ctx.left(), "");
        assert_eq!(ctx.last_char(), None);

        let cleared = ctx.sync_surrounding("", "world");
        assert!(cleared);
        assert_eq!(ctx.right(), "world");

        let cleared2 = ctx.sync_surrounding("abc", "");
        assert!(!cleared2);
        assert_eq!(ctx.left(), "abc");
        assert_eq!(ctx.last_char(), Some('c'));
        assert_eq!(ctx.right(), "");
    }

    #[test]
    fn entity_scope_enforces_explicit_app_isolation() {
        let global = EntityScope::from_bundle_id("");
        assert!(global.is_global());
        assert!(global.visible_in_app("com.apple.Notes"));
        assert!(global.visible_in_app(""));

        let notes = EntityScope::from_bundle_id("com.apple.Notes");
        assert!(!notes.is_global());
        assert!(notes.visible_in_app("com.apple.Notes"));
        assert!(!notes.visible_in_app("com.mitchellh.ghostty"));
        assert!(!notes.visible_in_app(""));
    }
}

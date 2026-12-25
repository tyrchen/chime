//! Read-only lexicon query traits decoupling decoders, neural merge policies, and voice/entity
//! classifiers from concrete `Lexicon` storage internals.

use chime_phonetics::{ShuangpinScheme, SyllableId};

use crate::{Lexicon, WordEntry};

/// Read-only lookup contract over layered static `.imedict` packs and dynamic overlay entries.
///
/// Consumed generically (`<L: StaticLexiconLookup + ?Sized>`) on hot paths so Rust monomorphizes
/// calls with zero dynamic dispatch overhead while allowing lightweight stub implementations in
/// unit tests.
pub trait StaticLexiconLookup {
    /// Queries exact `syllables` across static layers and dynamic overlay.
    fn lookup_exact(&self, syllables: &[SyllableId]) -> Vec<WordEntry>;

    /// Zero-allocation exact lookup of `surface` under `syllables` across static layers
    /// (excluding user-imported dictionary packs).
    fn lookup_exact_static_surface_log_prob(
        &self,
        syllables: &[SyllableId],
        surface: &str,
    ) -> Option<f32>;

    /// Zero-allocation heteronym-aware lookup of a pure-CJK `surface` (`1..=6` chars) across
    /// static layers (excluding user-imported dictionary packs).
    fn lookup_cjk_static_log_prob(&self, surface: &str) -> Option<f32>;

    /// Returns whether `(raw_lower, surface)` matches any user-imported `.imedict` pack under
    /// `scheme`.
    fn is_user_dict_match(&self, raw_lower: &str, surface: &str, scheme: ShuangpinScheme) -> bool;

    /// Returns bigram co-occurrence bonus for `(prev, next)`.
    fn bigram_bonus(&self, prev: &str, next: &str) -> f32;
}

impl StaticLexiconLookup for Lexicon {
    #[inline]
    fn lookup_exact(&self, syllables: &[SyllableId]) -> Vec<WordEntry> {
        Self::lookup_exact(self, syllables)
    }

    #[inline]
    fn lookup_exact_static_surface_log_prob(
        &self,
        syllables: &[SyllableId],
        surface: &str,
    ) -> Option<f32> {
        Self::lookup_exact_static_surface_log_prob(self, syllables, surface)
    }

    #[inline]
    fn lookup_cjk_static_log_prob(&self, surface: &str) -> Option<f32> {
        Self::lookup_cjk_static_log_prob(self, surface)
    }

    #[inline]
    fn is_user_dict_match(&self, raw_lower: &str, surface: &str, scheme: ShuangpinScheme) -> bool {
        Self::is_user_dict_match(self, raw_lower, surface, scheme)
    }

    #[inline]
    fn bigram_bonus(&self, prev: &str, next: &str) -> f32 {
        Self::bigram_bonus(self, prev, next)
    }
}

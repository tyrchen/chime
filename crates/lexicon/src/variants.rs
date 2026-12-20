//! Context-free Mainland standard Chinese variant normalization (`GitHub #76`).
//!
//! Normalizes corpus-leaked non-standard/variant orthography (`部份 → 部分`, `想像 → 想象`,
//! `为甚么 → 为什么`, `像征 → 象征`, …) with an optional user-editable `variants.tsv` table
//! (`<app_support_dir>/variants.tsv`).

use std::{borrow::Cow, collections::HashMap, path::Path};

/// Built-in strictly context-free non-standard → Mainland standard variant pairs.
///
/// Every entry here is non-standard in ALL modern Simplified Chinese contexts (never includes
/// context-dependent pairs such as `登陆` vs `登录`).
pub const DEFAULT_VARIANT_RULES: &[(&str, &str)] = &[
    ("为甚么", "为什么"),
    ("部份", "部分"),
    ("想像", "想象"),
    ("甚么", "什么"),
    ("像征", "象征"),
    ("接著", "接着"),
    ("机率", "几率"),
    ("帐户", "账户"),
    ("其它", "其他"),
    ("座标", "坐标"),
    ("帐号", "账号"),
    ("布署", "部署"),
];

/// Longest-match-first deterministic variant normalizer combining built-in Mainland rules with an
/// optional user-editable `variants.tsv` file (`non_std\tstd`; mapping a form to itself disables
/// the built-in rule for that form).
#[derive(Debug, Clone)]
pub struct VariantNormalizer {
    /// Sorted by descending source byte length so longer phrases (`为甚么`) win over substrings
    /// (`甚么`).
    rules: Vec<(String, String)>,
}

impl Default for VariantNormalizer {
    fn default() -> Self {
        Self::with_builtin_rules()
    }
}

impl VariantNormalizer {
    /// Creates a normalizer initialized with [`DEFAULT_VARIANT_RULES`].
    #[must_use]
    pub fn with_builtin_rules() -> Self {
        Self::from_pairs(
            DEFAULT_VARIANT_RULES
                .iter()
                .map(|&(from, to)| (from.to_string(), to.to_string())),
        )
    }

    /// Loads built-in rules merged with an optional user `variants.tsv` file if it exists.
    ///
    /// TSV format (UTF-8 / UTF-16 / GB18030):
    /// - `# comment` and blank lines are ignored.
    /// - `非规范形<TAB>规范形` (or space-separated) adds or overrides a rule.
    /// - `非规范形<TAB>非规范形` explicitly disables the built-in rule for that phrase.
    #[must_use]
    pub fn load_with_user_file(path: Option<&Path>) -> Self {
        let Some(p) = path else {
            return Self::with_builtin_rules();
        };
        let Ok(bytes) = std::fs::read(p) else {
            return Self::with_builtin_rules();
        };
        let text = crate::importers::decode_dict_text_bytes(&bytes);
        Self::with_user_tsv(&text)
    }

    /// Builds a normalizer by merging [`DEFAULT_VARIANT_RULES`] with user-supplied TSV content.
    #[must_use]
    pub fn with_user_tsv(tsv: &str) -> Self {
        let mut merged: HashMap<String, String> = DEFAULT_VARIANT_RULES
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect();

        for raw_line in tsv.lines() {
            let line = raw_line.trim_start_matches('\u{FEFF}').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = if line.contains('\t') {
                line.split('\t')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                line.split_whitespace().collect()
            };
            if parts.len() < 2 {
                continue;
            }
            let from = parts[0];
            let to = parts[1];
            if from.is_empty() || to.is_empty() {
                continue;
            }
            if from == to {
                merged.remove(from);
            } else {
                merged.insert(from.to_string(), to.to_string());
            }
        }
        Self::from_pairs(merged)
    }

    fn from_pairs<I: IntoIterator<Item = (String, String)>>(pairs: I) -> Self {
        let mut rules: Vec<(String, String)> = pairs
            .into_iter()
            .filter(|(from, to)| !from.is_empty() && !to.is_empty() && from != to)
            .collect();
        rules.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        Self { rules }
    }

    /// Returns the number of active replacement rules.
    #[must_use]
    pub const fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if no replacement rules are active.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Normalizes all matching non-standard variants in `text` using single-pass
    /// longest-match-first replacement. Returns [`Cow::Borrowed`] with zero allocation when no rule
    /// matches.
    #[must_use]
    pub fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if text.is_empty() || self.rules.is_empty() || text.is_ascii() {
            return Cow::Borrowed(text);
        }
        // Fast scan: avoid allocating unless at least one rule actually occurs in `text`.
        if !self
            .rules
            .iter()
            .any(|(from, _)| text.contains(from.as_str()))
        {
            return Cow::Borrowed(text);
        }

        let mut out = String::with_capacity(text.len());
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((from, to)) = self
                .rules
                .iter()
                .find(|(f, _)| rest.starts_with(f.as_str()))
            {
                out.push_str(to);
                pos += from.len();
            } else if let Some(ch) = rest.chars().next() {
                out.push(ch);
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
        Cow::Owned(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue76_builtin_variants_normalize_cleanly_without_false_positives() {
        let norm = VariantNormalizer::with_builtin_rules();

        // 1. Exact reported repro cases from GitHub #76.
        assert_eq!(norm.normalize("难以想像"), "难以想象");
        assert_eq!(norm.normalize("一部份人"), "一部分人");
        assert_eq!(norm.normalize("为甚么会这样"), "为什么会这样");
        assert_eq!(norm.normalize("这是像征性的"), "这是象征性的");

        // 2. Sibling built-in rules & longest-match precedence (`为甚么` vs `甚么`).
        assert_eq!(
            norm.normalize("接著看其它帐户的机率"),
            "接着看其他账户的几率"
        );
        assert_eq!(norm.normalize("甚么座标和帐号布署"), "什么坐标和账号部署");

        // 3. Boundary counter-examples: already-standard text & pure ASCII stay zero-alloc
        //    borrowed.
        let clean = norm.normalize("难以想象一部分人为什么登录系统");
        assert!(matches!(clean, Cow::Borrowed(_)));
        assert_eq!(clean, "难以想象一部分人为什么登录系统");

        let ascii = norm.normalize("Rust Metal 3.1");
        assert!(matches!(ascii, Cow::Borrowed(_)));
    }

    #[test]
    fn issue76_user_tsv_extends_overrides_and_disables_builtin_rules() {
        let tsv =
            "\u{FEFF}# User custom variant rules\n其它\t其它\n帐篷\t帐篷\n连结\t连接\n软体 軟體\n";
        let norm = VariantNormalizer::with_user_tsv(tsv);

        // Disabled built-in (`其它 -> 其它`) stays untouched.
        assert_eq!(norm.normalize("其它地方"), "其它地方");
        // Built-in still active for others.
        assert_eq!(norm.normalize("难以想像"), "难以想象");
        // User-added TSV and space-separated custom pairs apply cleanly.
        assert_eq!(norm.normalize("点击连结安装软体"), "点击连接安装軟體");
    }
}

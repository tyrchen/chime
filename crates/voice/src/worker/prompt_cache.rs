//! Control-line prompt payload parser and persistent per-worker cache for phonetic RAG,
//! `.imedict` pack indexes, personal confusion graphs, and optional English spellcheck dict.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::UNIX_EPOCH,
};

use chime_lexicon::CompiledDict;

use crate::phonetic_rag::{
    PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, parse_confusions_control_line,
};

/// Parsed `HostMsg::Init::system_prompt` fields prior to index construction/caching.
#[derive(Debug)]
pub struct ParsedPromptPayload {
    /// Prompt lines passed directly to Pass 1 ASR (stripped of control lines).
    pub pass1_prompt: String,
    unified_terms_key: String,
    unified_terms: Vec<String>,
    debug_dir: Option<PathBuf>,
    pack_dict_paths: Vec<PathBuf>,
    en_dict_path: Option<PathBuf>,
    /// Optional isolated history context extracted from `history:` control line.
    pub history_context: Option<String>,
    confusions_key: String,
    personal_confusions: Vec<chime_lexicon::PersonalConfusionEntry>,
}

/// Parses control lines (`memory:`, `history:`, `pack_dicts:`, `en_dict:`, `confusions:`) out of
/// `raw_prompt` so Pass 1 ASR never sees raw history text.
#[must_use]
pub fn parse_prompt_payload(raw_prompt: &str) -> ParsedPromptPayload {
    let mut pass1_lines = Vec::new();
    let mut screen_terms: Vec<&str> = Vec::new();
    let mut memory_terms: Vec<&str> = Vec::new();
    let mut debug_dir: Option<PathBuf> = None;
    let mut pack_dict_paths: Vec<PathBuf> = Vec::new();
    let mut en_dict_path: Option<PathBuf> = None;
    let mut history_context: Option<String> = None;
    let mut confusions_key = String::new();
    let mut personal_confusions = Vec::new();
    for line in raw_prompt.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("memory:") {
            for term in rest.split(',') {
                let t = term.trim();
                if !t.is_empty() {
                    memory_terms.push(t);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("debug_dir:") {
            let p = rest.trim();
            if !p.is_empty() {
                debug_dir = Some(PathBuf::from(p));
            }
        } else if let Some(rest) = trimmed.strip_prefix("pack_dicts:") {
            for p in rest.split('|') {
                let pt = p.trim();
                if !pt.is_empty() {
                    pack_dict_paths.push(PathBuf::from(pt));
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("en_dict:") {
            let p = rest.trim();
            if !p.is_empty() {
                en_dict_path = Some(PathBuf::from(p));
            }
        } else if let Some(rest) = trimmed.strip_prefix("history:") {
            let unescaped = rest.trim().replace("\\n", "\n");
            if !unescaped.trim().is_empty() {
                history_context = Some(unescaped);
            }
        } else if let Some(rest) = trimmed.strip_prefix("confusions:") {
            let raw_conf = rest.trim();
            if !raw_conf.is_empty() {
                confusions_key = raw_conf.to_string();
                personal_confusions = parse_confusions_control_line(raw_conf);
            }
        } else if !trimmed.is_empty() {
            if pass1_lines.is_empty() {
                for term in trimmed.split(',') {
                    let t = term.trim();
                    if !t.is_empty() {
                        screen_terms.push(t);
                    }
                }
            }
            pass1_lines.push(trimmed);
        }
    }
    let unified_terms: Vec<String> = screen_terms
        .into_iter()
        .chain(memory_terms)
        .map(str::to_owned)
        .collect();
    let unified_terms_key = unified_terms.join("\x1f");
    ParsedPromptPayload {
        pass1_prompt: pass1_lines.join("\n"),
        unified_terms_key,
        unified_terms,
        debug_dir,
        pack_dict_paths,
        en_dict_path,
        history_context,
        confusions_key,
        personal_confusions,
    }
}

/// Cross-utterance cache retained on the warm `--voice-worker` loop so consecutive dictations
/// reuse `PhoneticMemoryIndex`, `mmap`-backed `PackDictRag`, and `core.imedict` in ~0 µs instead
/// of rebuilding 450+ term indices and reopening `.imedict` files on every hotkey press.
#[derive(Default)]
pub(super) struct WorkerPromptCache {
    terms_key: String,
    phonetic_memory: Arc<PhoneticMemoryIndex>,
    pack_sig: Vec<(PathBuf, u64, u128)>,
    pack_rag: Arc<PackDictRag>,
    en_dict_sig: Option<(PathBuf, u64, u128)>,
    en_dict: Option<Arc<CompiledDict>>,
    confusions_key: String,
    personal_confusions: Arc<PersonalConfusionGraph>,
}

pub(super) type ResolvedPromptAssets = (
    String,
    Arc<PhoneticMemoryIndex>,
    Option<PathBuf>,
    Arc<PackDictRag>,
    Option<Arc<CompiledDict>>,
    Option<String>,
    Arc<PersonalConfusionGraph>,
);

impl WorkerPromptCache {
    pub(super) fn resolve(&mut self, raw_prompt: &str) -> ResolvedPromptAssets {
        let parsed = parse_prompt_payload(raw_prompt);
        if parsed.unified_terms_key != self.terms_key {
            self.phonetic_memory = Arc::new(PhoneticMemoryIndex::from_terms(
                parsed.unified_terms.iter().map(String::as_str),
            ));
            self.terms_key = parsed.unified_terms_key;
        }
        let next_sig = pack_paths_signature(&parsed.pack_dict_paths);
        if next_sig != self.pack_sig {
            self.pack_rag = Arc::new(PackDictRag::from_paths(&parsed.pack_dict_paths));
            self.pack_sig = next_sig;
        }
        let resolved_en_path = parsed.en_dict_path.or_else(discover_default_en_dict_path);
        let next_en_sig = resolved_en_path.as_ref().and_then(|p| {
            pack_paths_signature(std::slice::from_ref(p))
                .into_iter()
                .next()
        });
        if next_en_sig != self.en_dict_sig {
            self.en_dict = resolved_en_path
                .as_deref()
                .and_then(|p| CompiledDict::open_mmap(p).ok())
                .map(Arc::new);
            self.en_dict_sig = next_en_sig;
        }
        if parsed.confusions_key != self.confusions_key {
            self.personal_confusions = Arc::new(PersonalConfusionGraph::from_entries(
                parsed.personal_confusions,
            ));
            self.confusions_key = parsed.confusions_key;
        }
        (
            parsed.pass1_prompt,
            Arc::clone(&self.phonetic_memory),
            parsed.debug_dir,
            Arc::clone(&self.pack_rag),
            self.en_dict.clone(),
            parsed.history_context,
            Arc::clone(&self.personal_confusions),
        )
    }
}

fn discover_default_en_dict_path() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(contents_dir) = exe.parent().and_then(Path::parent)
    {
        let bundle_dict = contents_dir.join("Resources/core.imedict");
        if bundle_dict.is_file() {
            return Some(bundle_dict);
        }
    }
    None
}

fn pack_paths_signature(paths: &[PathBuf]) -> Vec<(PathBuf, u64, u128)> {
    paths
        .iter()
        .map(|p| {
            let (len, mtime) = fs::metadata(p).map_or((0, 0), |m| {
                let mt = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                (m.len(), mt)
            });
            (p.clone(), len, mtime)
        })
        .collect()
}

/// Splits the incoming `HostMsg::Init::system_prompt` payload into its four components (used by
/// tests and one-shot utterance setup).
#[cfg(test)]
pub(super) fn split_bias_and_memory(
    raw_prompt: &str,
) -> (String, PhoneticMemoryIndex, Option<PathBuf>, PackDictRag) {
    let parsed = parse_prompt_payload(raw_prompt);
    (
        parsed.pass1_prompt,
        PhoneticMemoryIndex::from_terms(parsed.unified_terms.iter().map(String::as_str)),
        parsed.debug_dir,
        PackDictRag::from_paths(&parsed.pack_dict_paths),
    )
}

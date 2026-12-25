//! Compact byte/character/subword vocabulary with greedy longest-match UTF-8 tokenization and
//! CJK/ASCII boundary metadata.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Compact vocabulary mapping UTF-8 word/character/subword pieces to token indices
/// (`0..vocab_size`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactVocab {
    pub(crate) pieces: HashMap<String, u32>,
    pub(crate) unk_token: u32,
    pub(crate) bos_token: u32,
}

impl CompactVocab {
    /// Constructs a vocabulary from an ordered slice of token strings (`[BOS, UNK, ...]`).
    #[must_use]
    pub fn from_tokens(tokens: &[String]) -> Self {
        let mut pieces = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            if let Ok(id) = u32::try_from(idx) {
                pieces.insert(tok.clone(), id);
            }
        }
        Self {
            pieces,
            bos_token: 0,
            unk_token: 1.min(u32::try_from(tokens.len().saturating_sub(1)).unwrap_or(0)),
        }
    }

    /// Greedy longest-match subword/character tokenizer over `text` (up to 6-char pieces).
    /// Encodes `text` using canonical BPE merge-rank order (lower token ID = earlier merge) so
    /// Stage-2 neural scoring sees the exact same subword segmentation as Qwen3 pretraining
    /// (e.g. `非常好了` -> `["非常", "好了"]` instead of OOD greedy `["非常好", "了"]`, `挺好的` ->
    /// `["挺", "好的"]`).
    #[must_use]
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.chars().count() + usize::from(prepend_bos));
        if prepend_bos {
            ids.push(self.bos_token);
        }
        let mut spans: smallvec::SmallVec<[(usize, usize); 64]> = smallvec::SmallVec::new();
        for run in text.split_whitespace() {
            spans.clear();
            let mut it = run.char_indices().peekable();
            while let Some((b0, _)) = it.next() {
                let b1 = it.peek().map_or(run.len(), |&(next_b, _)| next_b);
                spans.push((b0, b1));
            }
            while spans.len() > 1 {
                // Canonical BPE: merge the adjacent pair whose combined token has the smallest ID.
                let mut best: Option<(u32, usize, usize)> = None; // (token_id, start_idx, width)
                for idx in 0..spans.len() - 1 {
                    let slice = &run[spans[idx].0..spans[idx + 1].1];
                    if let Some(&tid) = self.pieces.get(slice)
                        && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                    {
                        best = Some((tid, idx, 2));
                    }
                }
                // Pruned-vocab fallback: if no 2-piece merge exists, allow a direct 3-piece span
                // when an intermediate 2-char token was pruned from the compact vocabulary.
                if best.is_none() && spans.len() >= 3 {
                    for idx in 0..spans.len() - 2 {
                        let slice = &run[spans[idx].0..spans[idx + 2].1];
                        if let Some(&tid) = self.pieces.get(slice)
                            && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                        {
                            best = Some((tid, idx, 3));
                        }
                    }
                }
                let Some((_, idx, width)) = best else {
                    break;
                };
                let merged_end = spans[idx + width - 1].1;
                spans[idx].1 = merged_end;
                for _ in 1..width {
                    spans.remove(idx + 1);
                }
            }
            for &(b0, b1) in &spans {
                let tid = self
                    .pieces
                    .get(&run[b0..b1])
                    .copied()
                    .unwrap_or(self.unk_token);
                ids.push(tid);
            }
        }
        ids
    }

    /// Encodes `text` using canonical BPE merge-rank order while preserving exact UTF-8 byte spans
    /// `(token_id, byte_start, byte_end)` in `text` (`clade:RFC-99` P0).
    #[must_use]
    pub fn encode_with_spans(&self, text: &str) -> Vec<(u32, usize, usize)> {
        let mut out = Vec::with_capacity(text.chars().count());
        let mut spans: smallvec::SmallVec<[(usize, usize); 64]> = smallvec::SmallVec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() {
                if let Some(ch) = text[i..].chars().next()
                    && ch.is_whitespace()
                {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            if i >= bytes.len() {
                break;
            }
            let run_start = i;
            while i < bytes.len() {
                if let Some(ch) = text[i..].chars().next()
                    && !ch.is_whitespace()
                {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            let run = &text[run_start..i];
            spans.clear();
            let mut it = run.char_indices().peekable();
            while let Some((b0, _)) = it.next() {
                let b1 = it.peek().map_or(run.len(), |&(next_b, _)| next_b);
                spans.push((b0, b1));
            }
            while spans.len() > 1 {
                let mut best: Option<(u32, usize, usize)> = None;
                for idx in 0..spans.len() - 1 {
                    let slice = &run[spans[idx].0..spans[idx + 1].1];
                    if let Some(&tid) = self.pieces.get(slice)
                        && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                    {
                        best = Some((tid, idx, 2));
                    }
                }
                if best.is_none() && spans.len() >= 3 {
                    for idx in 0..spans.len() - 2 {
                        let slice = &run[spans[idx].0..spans[idx + 2].1];
                        if let Some(&tid) = self.pieces.get(slice)
                            && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                        {
                            best = Some((tid, idx, 3));
                        }
                    }
                }
                let Some((_, idx, width)) = best else {
                    break;
                };
                let merged_end = spans[idx + width - 1].1;
                spans[idx].1 = merged_end;
                for _ in 1..width {
                    spans.remove(idx + 1);
                }
            }
            for &(b0, b1) in &spans {
                let tid = self
                    .pieces
                    .get(&run[b0..b1])
                    .copied()
                    .unwrap_or(self.unk_token);
                out.push((tid, run_start + b0, run_start + b1));
            }
        }
        out
    }

    /// Looks up the exact token ID for a single piece (e.g. clause-boundary punctuation).
    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.pieces.get(piece).copied()
    }
}

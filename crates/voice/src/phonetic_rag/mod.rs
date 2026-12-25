//! Sub-millisecond Lifetime Personal Memory Phonetic RAG (`Pass 1 -> Pass 2`).
//!
//! Indexes up to hundreds of lifetime personal entities (typed keyboard habits + past spoken
//! entities + custom `.imepack` phrases) by Mandarin fuzzy-normalized syllable signatures so that
//! right after Pass 1 emits an acoustic draft, Chime retrieves matching personal terms in
//! `< 0.5 ms` and injects them dynamically into Pass 2's `terms:` prompt.

mod confusions;
mod memory;
mod pack_rag;
mod phonetics;
#[cfg(test)]
mod tests;

pub use self::{
    confusions::{PersonalConfusionGraph, parse_confusions_control_line},
    memory::PhoneticMemoryIndex,
    pack_rag::PackDictRag,
    phonetics::normalize_fuzzy_syllable,
};

use chime_lexicon::Lexicon;

use super::{entities::is_high_information_entity, *};
use crate::ChimeConfig;

#[test]
fn four_char_conversational_clauses_rejected_by_shannon_surprisal() {
    let mut lex = Lexicon::new();
    for (py, surf, lp) in [
        ("hao hao", "好好", -3.8),
        ("xiang xiang", "想想", -4.1),
        ("ni", "你", -2.5),
        ("jue de", "觉得", -3.4),
        ("ne", "呢", -3.1),
        ("bu yao", "不要", -3.2),
        ("yi ge", "一个", -2.6),
        ("ming", "明", -4.2),
        ("you wen ti", "有问题", -4.0),
        ("shou jin ti", "瘦金体", -8.5),
        ("zi ku", "字库", -6.4),
        ("liang hua", "量化", -6.8),
        ("gan zhi", "感知", -5.9),
        ("xun lian", "训练", -5.2),
    ] {
        assert!(lex.insert_pinyin_word(surf, py, lp, false));
    }

    // Everyday compositional 4-char conversational clauses MUST be rejected.
    assert!(!is_high_information_entity(&lex, "好好想想"));
    assert!(!is_high_information_entity(&lex, "你觉得呢"));
    assert!(!is_high_information_entity(&lex, "不要一个"));
    assert!(!is_high_information_entity(&lex, "明有问题"));
    // Genuine high-surprisal multi-character domain entities MUST be preserved.
    assert!(is_high_information_entity(&lex, "瘦金体字库"));
    assert!(is_high_information_entity(&lex, "量化感知训练"));
}

#[test]
fn extract_surrounding_entities_keeps_short_tech_tokens_and_drops_prose() {
    let mut lex = Lexicon::new();
    for (word, lp, is_tech) in [
        ("the", -2.1, false),
        ("and", -2.3, false),
        ("for", -2.8, false),
        ("test", -5.2, false),
        ("lib", -7.5, true),
        ("git", -7.2, true),
        ("sql", -7.8, true),
        ("debug", -7.0, true),
    ] {
        lex.insert_english_term(word, lp, is_tech);
    }
    let terms = extract_surrounding_entities(
        &lex,
        "run cargo test --workspace --lib and cargo clippy --all-targets for git sql debug",
        12,
    );
    for expected in [
        "cargo",
        "workspace",
        "lib",
        "clippy",
        "all-targets",
        "git",
        "sql",
        "debug",
    ] {
        assert!(
            terms.iter().any(|t| t == expected),
            "expected technical token `{expected}` in {terms:?}"
        );
    }
    for prose in ["the", "and", "for", "test"] {
        assert!(
            !terms.iter().any(|t| t == prose),
            "unexpected prose word `{prose}` in {terms:?}"
        );
    }
}

#[test]
fn passive_live_entities_are_app_scoped_for_pass1_but_cross_app_for_rag() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let chrome_sid = engine.create_session("com.google.Chrome");
    let ghostty_sid = engine.create_session("com.mitchellh.ghostty");

    engine.sync_surrounding_context(chrome_sid, "讨论了一下 OpenLibrary 和 ClaudeHaiku");
    let _ = engine.promote_live_entity("SlimBadge");

    let ghostty_prompt = engine.voice_bias_prompt_with_context(ghostty_sid, "", 1_700_000_000);
    let mut prompt_lines = ghostty_prompt.lines();
    let pass1_line = prompt_lines.next().unwrap_or("");
    let mem_line = prompt_lines
        .find(|l| l.starts_with("memory:"))
        .unwrap_or("");

    // Explicit cross-app correction (`SlimBadge`) stays in Line 1, whereas passive Chrome
    // screen entities (`OpenLibrary`, `ClaudeHaiku`) MUST NOT leak into Ghostty's Pass 1
    // pre-speech prompt while remaining available in Line 2 (`memory:`) Phonetic RAG.
    assert!(pass1_line.contains("SlimBadge"), "pass1={pass1_line}");
    assert!(!pass1_line.contains("OpenLibrary"), "pass1={pass1_line}");
    assert!(!pass1_line.contains("ClaudeHaiku"), "pass1={pass1_line}");
    assert!(mem_line.contains("OpenLibrary"), "mem={mem_line}");
    assert!(mem_line.contains("ClaudeHaiku"), "mem={mem_line}");
}

#[test]
fn rfc119_filters_terminal_noise_hashes_and_truncations_and_preserves_casing() {
    let mut lex = Lexicon::new();
    lex.insert_english_term("microbiome", -8.0, false);
    let text =
        "ttys017 ttys004 e2cfe1790 out-root esc ctrl Dec icrobiome mailflow Mailflow PyTorch";
    let terms = extract_surrounding_entities(&lex, text, 12);
    for noise in [
        "ttys017",
        "ttys004",
        "e2cfe1790",
        "out-root",
        "esc",
        "ctrl",
        "Dec",
        "icrobiome",
        "mailflow",
    ] {
        assert!(
            !terms.iter().any(|t| t == noise),
            "noise token `{noise}` leaked into surrounding entities: {terms:?}"
        );
    }
    assert!(terms.iter().any(|t| t == "Mailflow"), "terms={terms:?}");
    assert!(terms.iter().any(|t| t == "PyTorch"), "terms={terms:?}");
}

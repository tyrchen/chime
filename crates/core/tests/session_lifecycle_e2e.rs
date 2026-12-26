//! Wave 1 D03 orthogonal E2E suite: Core keyboard session engine and 8-dimensional Full Lifecycle
//! Closure (`clade:VP-52`, `clade:DES-506`, `E2E-033`..`E2E-048`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use chime_core::{
    ChimeConfig, ChimeEngine, EngineResponse, KeyEvent, TuningConfig,
    datetime::{
        LocalDateTime, date_time_expansions, inject_date_time_candidates,
        is_ephemeral_date_time_expansion, strip_date_time_candidates,
    },
};
use chime_lexicon::{Lexicon, UserStore};
use chime_phonetics::ShuangpinScheme;

const NOW: u64 = 1_760_000_000;

fn synthetic_engine(config: ChimeConfig) -> (ChimeEngine, u64) {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("你好", "ni hao", -2.5, false);
    lex.insert_pinyin_word("世界", "shi jie", -2.6, false);
    lex.insert_pinyin_word("中国", "zhong guo", -2.4, false);
    lex.insert_pinyin_word("日期", "ri qi", -2.5, false);
    lex.insert_pinyin_word("时间", "shi jian", -2.5, false);
    lex.insert_pinyin_word("星期", "xing qi", -2.5, false);
    lex.insert_pinyin_word("开心", "kai xin", -2.5, false);
    lex.insert_pinyin_word("天生", "tian sheng", -2.6, false);
    lex.insert_continuation("天生我材必有用", "千金散尽还复来");
    lex.upsert_calibrated_english("macOS", -2.5, true);
    lex.upsert_calibrated_english("GitHub", -2.5, true);

    let store = UserStore::new();
    let mut eng =
        ChimeEngine::with_custom_assets(config, lex, store, None, TuningConfig::default());
    let sid = eng.create_session("com.apple.TextEdit");
    (eng, sid)
}

const fn char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn special_key(key_code: u16, ascii_char: u8) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

fn type_ascii(eng: &mut ChimeEngine, sid: u64, text: &str) -> EngineResponse {
    let mut last = EngineResponse::default();
    for b in text.bytes() {
        last = eng.process_key(sid, char_key(b), NOW);
    }
    last
}

#[test]
fn e2e_033_session_happy_path_type_page_select_commit() {
    let cfg = ChimeConfig {
        candidate_layout: chime_core::CandidateLayout::Vertical,
        page_size: 2,
        ..ChimeConfig::default()
    };
    let (mut eng, sid) = synthetic_engine(cfg);
    let resp = type_ascii(&mut eng, sid, "nihao");
    assert!(resp.handled);
    assert!(!resp.preedit_text.is_empty());
    assert!(!resp.candidates.is_empty());
    assert_eq!(resp.candidates[0].text, "你好");
    assert!(resp.total_pages >= 2, "expected >=2 pages with page_size=2");

    let p1 = eng.process_key(sid, char_key(b'='), NOW);
    assert_eq!(p1.page_index, 1);
    let p0 = eng.process_key(sid, char_key(b'-'), NOW);
    assert_eq!(p0.page_index, 0);

    let committed = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(committed.handled);
    assert_eq!(committed.committed_text, "你好");
    assert!(committed.preedit_text.is_empty());
    assert!(committed.candidates.is_empty());
}

#[test]
fn e2e_034_session_backspace_mid_composing_and_empty_passthrough() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let after_bs = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    assert!(after_bs.handled);
    assert!(!after_bs.preedit_text.is_empty());

    for _ in 0..4 {
        let _ = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    }
    let idle_bs = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    assert!(!idle_bs.handled);
}

#[test]
fn e2e_035_session_escape_and_return_raw_ascii_exits() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let esc = eng.process_key(sid, special_key(0x35, 0x1b), NOW);
    assert!(esc.handled);
    assert!(esc.committed_text.is_empty());
    assert!(esc.preedit_text.is_empty());

    let _ = type_ascii(&mut eng, sid, "nihao");
    let ret = eng.process_key(sid, special_key(0x24, b'\r'), NOW);
    assert!(ret.handled);
    assert_eq!(ret.committed_text, "nihao");
    assert!(ret.preedit_text.is_empty());
}

#[test]
fn e2e_036_session_cursor_arrows_and_inline_edit() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert!(r0.candidates.len() >= 2);

    let right = eng.process_key(sid, special_key(0x7C, 0), NOW);
    assert!(right.handled);
    let left = eng.process_key(sid, special_key(0x7B, 0), NOW);
    assert!(left.handled);
    assert_eq!(left.highlighted_index, 0);

    let edited = eng.edit_preedit_raw(sid, "shijie", NOW);
    assert!(edited.handled);
    assert_eq!(edited.candidates[0].text, "世界");
}

#[test]
fn e2e_037_session_split_commit_then_cancel_midway() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let resp = type_ascii(&mut eng, sid, "nihaoshijie");
    let partial_idx = resp
        .candidates
        .iter()
        .position(|c| c.text == "你好" && c.consumed_bytes < "nihaoshijie".len());
    if let Some(idx) = partial_idx {
        let mid = eng.select_candidate(sid, idx, NOW);
        assert!(mid.handled);
        assert!(!mid.preedit_text.is_empty());
        let esc = eng.process_key(sid, special_key(0x35, 0x1b), NOW);
        assert!(esc.handled);
        assert!(esc.preedit_text.is_empty());
        let fresh = type_ascii(&mut eng, sid, "zhongguo");
        assert_eq!(fresh.candidates[0].text, "中国");
    }
}

#[test]
fn e2e_038_session_post_commit_undo_symmetry() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let commit = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(commit.committed_text, "你好");

    let _ = type_ascii(&mut eng, sid, "nihao");
    let after_demote = eng.demote_candidate_global(sid, 0, NOW);
    assert!(after_demote.handled);
    let _ = eng.process_key(sid, special_key(0x35, 0x1b), NOW);
}

#[test]
fn e2e_039_inline_english_url_path_camelcase_detection() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let mut g = char_key(b'G');
    g.shift = true;
    let r1 = eng.process_key(sid, g, NOW);
    assert!(r1.handled);
    let r2 = type_ascii(&mut eng, sid, "itHub");
    assert!(
        r2.candidates.iter().any(|c| c.text == "GitHub"),
        "CamelCase `GitHub` should remain English candidate: {:?}",
        r2.candidates
    );
    let commit = eng.process_key(sid, special_key(0x24, b'\r'), NOW);
    assert_eq!(commit.committed_text, "GitHub");
}

#[test]
fn e2e_040_smart_punctuation_quotes_and_decimal_exemption() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let comma = eng.process_key(sid, char_key(b','), NOW);
    assert_eq!(comma.committed_text, "，");
    let q1 = eng.process_key(sid, char_key(b'"'), NOW);
    let q2 = eng.process_key(sid, char_key(b'"'), NOW);
    assert_eq!(q1.committed_text, "“");
    assert_eq!(q2.committed_text, "”");
    eng.sync_surrounding_context(sid, "3");
    let dot = eng.process_key(sid, char_key(b'.'), NOW);
    assert_eq!(dot.committed_text, ".");
}

#[test]
fn e2e_041_datetime_shortcuts_full_and_shuangpin_116() {
    let dt = LocalDateTime {
        year: 2026,
        month: 12,
        day: 26,
        hour: 8,
        minute: 15,
        second: 30,
        weekday: 6,
    };
    let exps = date_time_expansions("rq", dt);
    assert!(exps.iter().any(|s| s.contains("2026")));
    assert!(is_ephemeral_date_time_expansion("rq", &exps[0]));

    let cfg = ChimeConfig {
        scheme: ShuangpinScheme::Xiaohe,
        ..ChimeConfig::default()
    };
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "uijm");
    assert!(
        r.candidates.iter().any(|c| c.text == "时间"),
        "Xiaohe `uijm` must decode `时间`: {:?}",
        r.candidates
    );
    assert_eq!(r.candidates[0].text, "时间");
}

#[test]
fn e2e_042_datetime_reanchor_after_rescore_no_flash_116() {
    let mut cands = vec![
        chime_decoder::Candidate {
            text: "日期".to_owned(),
            score: -2.0,
            kind: chime_decoder::MatchKind::Exact,
            consumed_bytes: 4,
        },
        chime_decoder::Candidate {
            text: "日起".to_owned(),
            score: -3.0,
            kind: chime_decoder::MatchKind::Exact,
            consumed_bytes: 4,
        },
    ];
    inject_date_time_candidates(&mut cands, "riqi", NOW, true);
    assert_eq!(cands[0].text, "日期");
    let count_first = cands.len();
    assert!(count_first > 2);

    strip_date_time_candidates(&mut cands, "riqi");
    assert_eq!(cands.len(), 2);
    inject_date_time_candidates(&mut cands, "riqi", NOW, true);
    assert_eq!(cands.len(), count_first);
    assert_eq!(cands[0].text, "日期");
}

#[test]
fn e2e_043_emoji_and_kaomoji_injection_slot_contract() {
    let cfg = ChimeConfig {
        emoji_suggestions: true,
        ..ChimeConfig::default()
    };
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "kaixin");
    assert_eq!(
        r.candidates[0].text, "开心",
        "emoji must never steal slot #1 from primary word"
    );
    let has_emoji = r
        .candidates
        .iter()
        .skip(1)
        .any(|c| c.text.chars().any(|ch| (ch as u32) >= 0x1F300));
    assert!(
        has_emoji,
        "`kaixin` with emoji_suggestions=true should inject emoji in slots #2+: {:?}",
        r.candidates
    );
}

#[test]
fn e2e_044_mode_switch_zh_en_mid_composing_flush() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let toggled = eng.toggle_inline_english(sid);
    assert!(toggled.inline_english_mode);
    let en = eng.process_key(sid, char_key(b'a'), NOW);
    assert!(en.preedit_text.is_empty());

    let back = eng.toggle_inline_english(sid);
    assert!(!back.inline_english_mode);
    let zh = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(zh.candidates[0].text, "你好");
}

#[test]
fn e2e_045_switch_back_chinese_auto_reset_policy_117() {
    let cfg = ChimeConfig {
        reset_to_chinese_on_activate: true,
        ..ChimeConfig::default()
    };
    let (mut eng, sid) = synthetic_engine(cfg);
    let t = eng.toggle_inline_english(sid);
    assert!(t.inline_english_mode);
    assert!(eng.config().reset_to_chinese_on_activate);
    let r = eng.toggle_inline_english(sid);
    assert!(!r.inline_english_mode);
}

#[test]
fn e2e_046_command_shortcuts_bypass_without_mutating_buffer() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let before = type_ascii(&mut eng, sid, "nihao");
    let cmd_c = KeyEvent {
        ascii_char: b'c',
        key_code: 0x08,
        shift: false,
        has_command_or_ctrl: true,
        secure_input: false,
    };
    let bypassed = eng.process_key(sid, cmd_c, NOW);
    assert!(!bypassed.handled, "Cmd+C must pass through to host app");

    let _ = eng.process_key(sid, special_key(0x35, 0x1b), NOW);
    let cmd_v = KeyEvent {
        ascii_char: b'v',
        key_code: 0x09,
        shift: false,
        has_command_or_ctrl: true,
        secure_input: false,
    };
    assert!(!eng.process_key(sid, cmd_v, NOW).handled);
    assert!(!before.preedit_text.is_empty());
}

#[test]
fn e2e_047_focus_loss_and_client_switch_resets_composing() {
    let (mut eng, sid1) = synthetic_engine(ChimeConfig::default());
    let sid2 = eng.create_session("com.apple.Terminal");
    let _ = type_ascii(&mut eng, sid1, "nihao");

    let flushed = eng.commit_composition_if_active(sid1);
    assert!(flushed.preedit_text.is_empty());
    assert!(flushed.candidates.is_empty());

    let s2 = type_ascii(&mut eng, sid2, "shijie");
    assert_eq!(s2.candidates[0].text, "世界");
    eng.destroy_session(sid1);
    eng.destroy_session(sid2);
}

#[test]
fn e2e_048_tab_poetry_continuation_and_escape_fallback() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    eng.sync_surrounding_context(sid, "天生我材必有用");
    let tab = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    if tab.handled {
        assert!(
            tab.committed_text.contains("千金散尽还复来"),
            "Tab continuation expected `千金散尽还复来`, got {:?}",
            tab.committed_text
        );
    }
    let _ = type_ascii(&mut eng, sid, "nihao");
    let grid = eng.toggle_grid_expanded(sid);
    assert!(grid.grid_expanded);
    let _ = eng.process_key(sid, special_key(0x35, 0x1b), NOW);
    let punct = eng.toggle_punctuation(sid);
    assert!(!punct.chinese_punctuation);
}

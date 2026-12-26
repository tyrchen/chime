//! Batch 3A D03 orthogonal E2E matrix suite: 4-axis keyboard session lifecycle coverage
//! (Axis E: combinatorial feature-flag & mode interaction matrix; Axis F: 8-dimensional full
//! lifecycle closure & SQLite persistence across restarts; Axis G: differential, algebraic &
//! metamorphic oracle verification; Axis H: fault injection, hostile inputs & churn torture)
//! (`clade:VP-55`, `E2E-1153`..`E2E-1216`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty
)]

use std::collections::HashSet;

use chime_core::{
    CandidateLayout, ChimeConfig, ChimeEngine, EngineResponse, KeyEvent, MAX_ACTIVE_SESSIONS,
    PunctuationState, ShiftCommitMode, TouchKeyHint,
    datetime::{
        LocalDateTime, date_time_expansions, inject_date_time_candidates,
        is_ephemeral_date_time_expansion, strip_date_time_candidates, utc_from_epoch_secs,
    },
    emoji::{EmojiSuggestionOptions, inject_emoji_and_kaomoji, strip_emoji_candidates},
};
use chime_decoder::{Candidate, MatchKind};
use chime_phonetics::ShuangpinScheme;

const NOW: u64 = 1_765_000_000;

fn synthetic_engine(config: ChimeConfig) -> (ChimeEngine, u64) {
    let mut eng = ChimeEngine::new(config);
    seed_vocab(&mut eng);
    let sid = eng.create_session("com.apple.Notes");
    (eng, sid)
}

fn seed_vocab(eng: &mut ChimeEngine) {
    let lex = eng.lexicon_mut();
    for (w, py, lp) in [
        ("你好", "ni hao", -2.0),
        ("拟好", "ni hao", -3.8),
        ("霓好", "ni hao", -4.4),
        ("泥豪", "ni hao", -5.0),
        ("腻好", "ni hao", -5.5),
        ("逆号", "ni hao", -6.0),
        ("世界", "shi jie", -2.1),
        ("视界", "shi jie", -4.2),
        ("中国", "zhong guo", -2.0),
        ("人民", "ren min", -2.3),
        ("中国人民", "zhong guo ren min", -2.0),
        ("日期", "ri qi", -2.2),
        ("日企", "ri qi", -4.5),
        ("时间", "shi jian", -2.2),
        ("事件", "shi jian", -4.0),
        ("星期", "xing qi", -2.2),
        ("兴起", "xing qi", -4.2),
        ("开心", "kai xin", -2.1),
        ("开新", "kai xin", -4.5),
        ("笑哭", "xiao ku", -2.2),
        ("赞", "zan", -1.5),
        ("咱", "zan", -2.5),
        ("暂", "zan", -3.5),
        ("攒", "zan", -4.5),
        ("部分", "bu fen", -2.2),
        ("部份", "bu fen", -2.0),
        ("想象", "xiang xiang", -2.5),
        ("想像", "xiang xiang", -2.1),
        ("为什么", "wei shen me", -2.4),
        ("为甚么", "wei shen me", -1.9),
        ("明月光", "ming yue guang", -2.0),
        ("床前", "chuang qian", -2.0),
        ("床前明月光", "chuang qian ming yue guang", -1.8),
        ("测试", "ce shi", -2.2),
        ("张", "zhang", -2.0),
        ("掌", "zhang", -3.0),
        ("小", "xiao", -2.0),
        ("晓", "xiao", -3.0),
        ("岚", "lan", -3.5),
        ("掌小兰", "zhang xiao lan", -2.5),
    ] {
        lex.insert_pinyin_word(w, py, lp, false);
    }
    lex.insert_continuation("床前明月光", "疑是地上霜");
    lex.insert_continuation("疑是地上霜", "举头望明月");
    lex.upsert_calibrated_english("macOS", -2.5, true);
    lex.upsert_calibrated_english("GitHub", -2.5, true);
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

const fn shift_char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: true,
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
        let ev = if b.is_ascii_uppercase() {
            shift_char_key(b)
        } else {
            char_key(b)
        };
        last = eng.process_key(sid, ev, NOW);
    }
    last
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (`E2E-1153` .. `E2E-1168`, 16 tests)
// ============================================================================

#[test]
fn e2e_1153_microsoft_shuangpin_semicolon_ing_beats_quick_select() {
    // In Microsoft Shuangpin, `;` encodes the `ing` final (`x;qi` -> `星期`), so even when
    // `semicolon_apostrophe_select == true`, `;` must continue composing instead of selecting #2!
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Microsoft;
    cfg.semicolon_apostrophe_select = true;
    let (mut eng, sid) = synthetic_engine(cfg);

    let r = type_ascii(&mut eng, sid, "x;qi");
    assert!(r.handled);
    assert!(
        r.committed_text.is_empty(),
        "Microsoft `;` must compose `ing`, not quick-select #2: {r:?}"
    );
    assert_eq!(r.candidates[0].text, "星期");
    // DateTime `week` expansion must also attach without stealing slot #1!
    assert!(
        r.candidates
            .iter()
            .skip(1)
            .any(|c| c.text.starts_with("星期") || c.text.starts_with('周')),
        "Microsoft `x;qi` should expand weekday candidates at slots #2+: {:?}",
        r.candidates
    );
}

#[test]
fn e2e_1154_all_four_schemes_datetime_shortcuts_preserve_slot_one() {
    let cases = [
        (ShuangpinScheme::Full, "riqi", "日期"),
        (ShuangpinScheme::Full, "shijian", "时间"),
        (ShuangpinScheme::Full, "xingqi", "星期"),
        (ShuangpinScheme::Xiaohe, "uijm", "时间"),
        (ShuangpinScheme::Xiaohe, "xkqi", "星期"),
        (ShuangpinScheme::Ziranma, "uijm", "时间"),
        (ShuangpinScheme::Ziranma, "xyqi", "星期"),
        (ShuangpinScheme::Microsoft, "uijm", "时间"),
        (ShuangpinScheme::Microsoft, "x;qi", "星期"),
    ];
    for (scheme, keys, expected_top1) in cases {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = scheme;
        cfg.date_time_shortcuts = true;
        let (mut eng, sid) = synthetic_engine(cfg);
        let r = type_ascii(&mut eng, sid, keys);
        assert_eq!(
            r.candidates[0].text, expected_top1,
            "{scheme:?} `{keys}` must keep `{expected_top1}` at #1: {:?}",
            r.candidates
        );
        assert!(
            r.candidates.len() >= 2,
            "{scheme:?} `{keys}` should inject date/time candidates"
        );
        let injected_any = r
            .candidates
            .iter()
            .skip(1)
            .any(|c| is_ephemeral_date_time_expansion(keys, &c.text));
        assert!(
            injected_any,
            "{scheme:?} `{keys}` missing ephemeral date/time expansion: {:?}",
            r.candidates
        );
    }
}

#[test]
fn e2e_1155_emoji_kaomoji_four_cell_feature_flag_matrix() {
    let matrix = [
        (false, false, false, false),
        (true, false, true, false),
        (false, true, false, true),
        (true, true, true, true),
    ];
    for (emoji_on, kaomoji_on, expect_emoji, expect_kaomoji) in matrix {
        let mut cfg = ChimeConfig::default();
        cfg.emoji_suggestions = emoji_on;
        cfg.kaomoji_suggestions = kaomoji_on;
        let (mut eng, sid) = synthetic_engine(cfg);
        let r = type_ascii(&mut eng, sid, "kaixin");
        assert_eq!(r.candidates[0].text, "开心");
        let slice = eng.candidates_slice(sid, 0, r.total_candidates);
        let has_unicode_emoji = slice
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji && c.text.chars().any(|ch| (ch as u32) >= 0x1F300));
        let has_kaomoji = slice
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji && c.text.chars().all(|ch| (ch as u32) < 0x1F300));
        assert_eq!(
            has_unicode_emoji, expect_emoji,
            "emoji={emoji_on}, kaomoji={kaomoji_on}: {:?}",
            slice.candidates
        );
        assert_eq!(
            has_kaomoji, expect_kaomoji,
            "emoji={emoji_on}, kaomoji={kaomoji_on}: {:?}",
            slice.candidates
        );
    }
}

#[test]
fn e2e_1156_emoji_ide_suppression_blocks_normal_words_but_allows_explicit_browse() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.kaomoji_suggestions = true;
    cfg.suppress_emoji_in_ide = true;
    let (mut eng, _) = synthetic_engine(cfg);

    let ide_sid = eng.create_session("com.microsoft.VSCode");
    let notes_sid = eng.create_session("com.apple.Notes");

    // Regular word `kaixin` suppressed in IDE, shown in Notes.
    let ide_r = type_ascii(&mut eng, ide_sid, "kaixin");
    let ide_all = eng.candidates_slice(ide_sid, 0, ide_r.total_candidates);
    assert!(
        ide_all
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Emoji),
        "IDE should suppress word-triggered emoji: {:?}",
        ide_all.candidates
    );
    let notes_r = type_ascii(&mut eng, notes_sid, "kaixin");
    let notes_all = eng.candidates_slice(notes_sid, 0, notes_r.total_candidates);
    assert!(
        notes_all
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji),
        "Notes should surface word-triggered emoji"
    );

    // Explicit browse keyword `emoji` & `yanwenzi` still work inside IDE!
    let _ = eng.process_key(ide_sid, special_key(0x35, 0x1B), NOW);
    let browse_r = type_ascii(&mut eng, ide_sid, "emoji");
    let browse_all = eng.candidates_slice(ide_sid, 0, browse_r.total_candidates);
    assert!(
        browse_all
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji),
        "explicit `emoji` browse keyword must bypass IDE suppression: {:?}",
        browse_all.candidates
    );
}

#[test]
fn e2e_1157_variants_normalization_toggle_and_deduplication() {
    // With `normalize_variants = true`, `部份` -> `部分`, `想像` -> `想象`, `为甚么` -> `为什么`
    // and duplicate `部分` entries collapse to a single candidate!
    let mut cfg_on = ChimeConfig::default();
    cfg_on.normalize_variants = true;
    let (mut eng_on, sid_on) = synthetic_engine(cfg_on);

    for (raw, canonical, non_std) in [
        ("bufen", "部分", "部份"),
        ("xiangxiang", "想象", "想像"),
        ("weishenme", "为什么", "为甚么"),
    ] {
        let r = type_ascii(&mut eng_on, sid_on, raw);
        let all = eng_on.candidates_slice(sid_on, 0, r.total_candidates);
        assert!(
            all.candidates.iter().all(|c| c.text != non_std),
            "normalize_variants=true must rewrite `{non_std}` -> `{canonical}`: {:?}",
            all.candidates
        );
        let canon_count = all
            .candidates
            .iter()
            .filter(|c| c.text == canonical && c.consumed_bytes == raw.len())
            .count();
        assert_eq!(
            canon_count, 1,
            "normalized `{canonical}` must be deduplicated cleanly"
        );
        let _ = eng_on.process_key(sid_on, special_key(0x35, 0x1B), NOW);
    }

    // With `normalize_variants = false`, the higher-scored variant `部份` stays untouched at #1.
    let mut cfg_off = ChimeConfig::default();
    cfg_off.normalize_variants = false;
    let (mut eng_off, sid_off) = synthetic_engine(cfg_off);
    let r_off = type_ascii(&mut eng_off, sid_off, "bufen");
    assert_eq!(r_off.candidates[0].text, "部份");
}

#[test]
fn e2e_1158_single_letter_shortcuts_toggle_in_full_pinyin_vs_shuangpin() {
    let mut cfg_off = ChimeConfig::default();
    cfg_off.scheme = ShuangpinScheme::Full;
    cfg_off.single_letter_shortcuts = false;
    let (mut eng_off, sid_off) = synthetic_engine(cfg_off);
    let r_off = type_ascii(&mut eng_off, sid_off, "z");

    let mut cfg_on = ChimeConfig::default();
    cfg_on.scheme = ShuangpinScheme::Full;
    cfg_on.single_letter_shortcuts = true;
    let (mut eng_on, sid_on) = synthetic_engine(cfg_on);
    let r_on = type_ascii(&mut eng_on, sid_on, "z");

    // With single_letter_shortcuts enabled, a lone consonant `z` surfaces frequent `z*` Hanzi!
    assert!(
        r_on.candidates
            .iter()
            .any(|c| c.text == "赞" || c.text == "张" || c.text == "咱"),
        "single_letter_shortcuts=true should surface z-initial Hanzi: {:?}",
        r_on.candidates
    );
    assert_ne!(
        r_on.candidates.first().map(|c| c.text.as_str()),
        Some("z"),
        "single_letter_shortcuts=true should rank Hanzi ahead of raw `z`"
    );
    assert!(
        r_off.total_candidates <= r_on.total_candidates,
        "single_letter_shortcuts=true should broaden lone-initial candidates ({} vs {})",
        r_off.total_candidates,
        r_on.total_candidates
    );
}

#[test]
fn e2e_1159_punctuation_extended_symbols_and_preedit_auto_commit_matrix() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    // Idle extended Chinese punctuation: `< > ^ _ $`
    for (ascii, expected) in [
        (b'<', "《"),
        (b'>', "》"),
        (b'^', "……"),
        (b'_', "——"),
        (b'$', "￥"),
    ] {
        let r = eng.process_key(sid, shift_char_key(ascii), NOW);
        assert!(r.handled, "symbol `{}` should be handled", ascii as char);
        assert_eq!(r.committed_text, expected);
    }

    // Active composing + preedit-committing punctuation (`, ? ! { }`) commits #1 + punctuation!
    for (punct, expected_suffix) in [
        (b',', "，"),
        (b'?', "？"),
        (b'!', "！"),
        (b'{', "「"),
        (b'}', "」"),
    ] {
        let _ = type_ascii(&mut eng, sid, "nihao");
        let r = eng.process_key(sid, char_key(punct), NOW);
        assert!(r.handled);
        assert_eq!(r.committed_text, format!("你好{expected_suffix}"));
        assert!(r.preedit_text.is_empty());
        assert!(r.candidates.is_empty());
    }
}

#[test]
fn e2e_1160_composing_url_email_code_path_bypass_vs_chinese_period_commit() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    // Pure Chinese `nihao` + `.` commits `你好。` when chinese_punctuation is on.
    let _ = type_ascii(&mut eng, sid, "nihao");
    let dot_commit = eng.process_key(sid, char_key(b'.'), NOW);
    assert_eq!(dot_commit.committed_text, "你好。");

    // Code path with `/`, `_`, `.` (non-paging symbols) stays composing and Return commits
    // verbatim!
    let _ = type_ascii(&mut eng, sid, "src/core_v.rs");
    let ret = eng.process_key(sid, special_key(0x24, b'\r'), NOW);
    assert_eq!(ret.committed_text, "src/core_v.rs");

    // Digit-bearing buffer (`v0` + `.` -> `0` is not a 1..9 quick-select digit!) never converts `.`
    // to `。`!
    let _ = type_ascii(&mut eng, sid, "v0.0");
    let ret2 = eng.process_key(sid, special_key(0x24, b'\r'), NOW);
    assert_eq!(ret2.committed_text, "v0.0");
    assert!(!ret2.committed_text.contains('。'));
}

#[test]
fn e2e_1161_pangu_spacing_symmetric_cjk_english_and_digit_boundaries() {
    let mut cfg = ChimeConfig::default();
    cfg.pangu_spacing = true;
    let (mut eng, sid) = synthetic_engine(cfg);

    // 1. CJK -> standalone ASCII digit injects leading space (`你好` + `8` -> ` 8`).
    let _ = type_ascii(&mut eng, sid, "nihao");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.committed_text, "你好");

    let d1 = eng.process_key(sid, char_key(b'8'), NOW);
    assert!(d1.handled);
    assert_eq!(d1.committed_text, " 8");

    // 2. Digit -> CJK injects leading space (` 8` + `世界` -> ` 世界`).
    let _ = type_ascii(&mut eng, sid, "shijie");
    let c2 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c2.committed_text, " 世界");

    // 3. CJK -> inline English alpha injects leading space (` 世界` + En `a` -> ` a`).
    let _ = eng.toggle_inline_english(sid);
    let en_a = eng.process_key(sid, char_key(b'a'), NOW);
    assert!(en_a.handled);
    assert_eq!(en_a.committed_text, " a");

    // 4. Disable Pangu spacing -> no leading space on CJK -> digit or CJK -> En alpha.
    let _ = eng.toggle_inline_english(sid);
    let _ = eng.toggle_pangu_spacing(sid);
    assert!(!eng.config().pangu_spacing);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);
    let d2 = eng.process_key(sid, char_key(b'9'), NOW);
    assert!(!d2.handled);
    assert!(d2.committed_text.is_empty());
}

#[test]
fn e2e_1162_inline_english_autocorrect_vs_disable_and_allcaps_ide_exemptions() {
    // 1. `english_auto_correct = false` disables correction even in Notes.
    let mut cfg = ChimeConfig::default();
    cfg.english_auto_correct = false;
    let (mut eng, sid) = synthetic_engine(cfg);
    let _ = eng.toggle_inline_english(sid);
    for b in *b"teh" {
        let _ = eng.process_key(sid, char_key(b), NOW);
    }
    let sp = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(!sp.handled, "disabled english_auto_correct must not fire");

    // 2. Enabled: ALLCAPS (`TEH`) and short IDE words (`teh` in VSCode, len < 5) are exempted,
    //    while Notes corrects `teh ` -> `the `.
    let (mut eng2, notes_sid) = synthetic_engine(ChimeConfig::default());
    let vscode_sid = eng2.create_session("com.microsoft.VSCode");
    let _ = eng2.toggle_inline_english(notes_sid);

    for b in *b"TEH" {
        let _ = eng2.process_key(notes_sid, shift_char_key(b), NOW);
    }
    assert!(
        !eng2
            .process_key(notes_sid, special_key(0x31, b' '), NOW)
            .handled,
        "ALLCAPS token must be exempted"
    );

    for b in *b"teh" {
        let _ = eng2.process_key(vscode_sid, char_key(b), NOW);
    }
    assert!(
        !eng2
            .process_key(vscode_sid, special_key(0x31, b' '), NOW)
            .handled,
        "IDE short (<5 chars) token must be exempted"
    );

    for b in *b"teh" {
        let _ = eng2.process_key(notes_sid, char_key(b), NOW);
    }
    let fixed = eng2.process_key(notes_sid, special_key(0x31, b' '), NOW);
    assert!(fixed.handled);
    assert_eq!(fixed.committed_text, "the ");
    assert_eq!(fixed.replace_prev_chars, 3);
}

#[test]
fn e2e_1163_shift_commit_mode_pairwise_idle_vs_composing() {
    // Pairwise matrix: {CommitAndToggle, CommitKeepChinese} x {idle, composing}.
    for mode in [
        ShiftCommitMode::CommitAndToggle,
        ShiftCommitMode::CommitKeepChinese,
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.shift_commit_mode = mode;
        let (mut eng, sid) = synthetic_engine(cfg);

        // Idle toggle ALWAYS switches into inline English mode.
        let idle_tog = eng.toggle_inline_english(sid);
        assert!(idle_tog.inline_english_mode);
        let back = eng.toggle_inline_english(sid);
        assert!(!back.inline_english_mode);

        // Mid-composing toggle commits raw ASCII; only CommitAndToggle flips mode!
        let _ = type_ascii(&mut eng, sid, "nihao");
        let mid_tog = eng.toggle_inline_english(sid);
        assert_eq!(mid_tog.committed_text, "nihao");
        assert!(mid_tog.preedit_text.is_empty());
        assert_eq!(
            mid_tog.inline_english_mode,
            mode == ShiftCommitMode::CommitAndToggle
        );
        assert_eq!(
            mid_tog.show_status_toast,
            mode == ShiftCommitMode::CommitAndToggle
        );
    }
}

#[test]
fn e2e_1164_horizontal_vs_vertical_paging_and_5x5_grid_navigation() {
    // Horizontal layout auto-expands 5x5 grid on page-turn (`=`) and Escape collapses grid FIRST!
    let mut cfg = ChimeConfig::default();
    cfg.candidate_layout = CandidateLayout::Horizontal;
    cfg.page_size = 3;
    let (mut eng, sid) = synthetic_engine(cfg);
    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert!(r0.total_candidates >= 6);
    assert!(!r0.grid_expanded);

    // Down arrow expands 5x5 grid.
    let g1 = eng.process_key(sid, special_key(0x7D, 0), NOW);
    assert!(g1.grid_expanded);
    assert_eq!(g1.candidates.len(), r0.total_candidates.min(25));

    // Down arrow inside grid jumps +5 (row 1, col 0 -> global index 5).
    let g2 = eng.process_key(sid, special_key(0x7D, 0), NOW);
    assert_eq!(g2.highlighted_index, 5);
    let expected_row1_col0 = g2.candidates[5].text.clone();

    // First Escape collapses grid WITHOUT destroying preedit!
    let esc1 = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    assert!(!esc1.grid_expanded);
    assert!(!esc1.preedit_text.is_empty());

    // Re-expand (preserving row 1 highlight at global idx 5!), press digit '1' -> selects row 1 col
    // 0!
    let g_re = eng.toggle_grid_expanded(sid);
    assert!(g_re.grid_expanded);
    assert_eq!(g_re.highlighted_index, 5);
    let pick = eng.process_key(sid, char_key(b'1'), NOW);
    assert_eq!(pick.committed_text, expected_row1_col0);
}

#[test]
fn e2e_1165_uppercase_triggers_english_flag_matrix() {
    for uppercase_en in [true, false] {
        let mut cfg = ChimeConfig::default();
        cfg.uppercase_triggers_english = uppercase_en;
        let (mut eng, sid) = synthetic_engine(cfg);
        let r = type_ascii(&mut eng, sid, "GitHub");
        assert!(r.handled);
        if uppercase_en {
            assert_eq!(
                r.candidates[0].text, "GitHub",
                "uppercase_triggers_english=true must keep `GitHub` at #1"
            );
        } else {
            assert!(!r.candidates.is_empty());
        }
    }
}

#[test]
fn e2e_1166_emoji_commit_never_pollutes_habits_or_left_context() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.pangu_spacing = true;
    let (mut eng, sid) = synthetic_engine(cfg);

    let habits_before = eng.user_store().habit_count();
    let r = type_ascii(&mut eng, sid, "kaixin");
    let emoji_idx = r
        .candidates
        .iter()
        .position(|c| c.kind == MatchKind::Emoji)
        .expect("kaixin should offer emoji candidate");
    let committed = eng.select_candidate(sid, emoji_idx, NOW);
    assert!(!committed.committed_text.is_empty());
    assert_eq!(
        eng.user_store().habit_count(),
        habits_before,
        "emoji commit must never record user habits"
    );
    // Left context cleared after emoji -> subsequent ASCII digit must NOT get Pangu space.
    let digit = eng.process_key(sid, char_key(b'5'), NOW);
    assert!(!digit.handled);
}

#[test]
fn e2e_1167_single_char_emoji_placement_preserves_top_three_hanzi() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.kaomoji_suggestions = true;
    cfg.page_size = 5;
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "zan");
    assert!(r.candidates.len() >= 4, "got {:?}", r.candidates);
    assert_eq!(r.candidates[0].text, "赞");
    assert_ne!(r.candidates[1].kind, MatchKind::Emoji);
    assert_ne!(r.candidates[2].kind, MatchKind::Emoji);
    assert_eq!(r.candidates[3].kind, MatchKind::Emoji);
    assert_eq!(r.candidates[3].text, "👍");
}

#[test]
fn e2e_1168_halfwidth_punctuation_and_bracket_paging_interaction() {
    // When `chinese_punctuation == false`, idle `,` `.` `[` `]` pass through as ASCII,
    // while during composing `bracket_paging == true` still pages candidates cleanly!
    let mut cfg = ChimeConfig::default();
    cfg.chinese_punctuation = false;
    cfg.bracket_paging = true;
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.page_size = 2;
    let (mut eng, sid) = synthetic_engine(cfg);

    for ch in *b",.[];" {
        let idle = eng.process_key(sid, char_key(ch), NOW);
        assert!(
            !idle.handled,
            "halfwidth idle `{}` should passthrough",
            ch as char
        );
    }

    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert!(r0.total_pages >= 2);
    let p1 = eng.process_key(sid, char_key(b']'), NOW);
    assert_eq!(p1.page_index, 1);
    let p0 = eng.process_key(sid, char_key(b'['), NOW);
    assert_eq!(p0.page_index, 0);
}

// ============================================================================
// Axis F: 8-Dimensional Full Lifecycle Closure & Multi-Turn Persistence
// (`E2E-1169` .. `E2E-1184`, 16 tests)
// ============================================================================

#[test]
fn e2e_1169_commit_composition_if_active_preserves_ghost_suggestion_for_tab() {
    // Crucial macOS IMK lifecycle invariant: `commitComposition(_:)` flushes active preedit ONLY
    // when composing and MUST preserve post-commit `ghost_suggestion` so `一路 Tab` works!
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.committed_text, "床前明月光");
    assert_eq!(c1.ghost_text, "疑是地上霜");

    // Idle `commit_composition_if_active` must NOT erase `ghost_text`!
    let after_focus = eng.commit_composition_if_active(sid);
    assert_eq!(
        after_focus.ghost_text, "疑是地上霜",
        "commit_composition_if_active while idle must preserve ghost_suggestion"
    );

    // Chained Tab commits `疑是地上霜` and immediately chains next ghost `举头望明月`!
    let tab1 = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(tab1.handled);
    assert_eq!(tab1.committed_text, "疑是地上霜");
    assert_eq!(tab1.ghost_text, "举头望明月");

    let tab2 = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(tab2.handled);
    assert_eq!(tab2.committed_text, "举头望明月");
}

#[test]
fn e2e_1170_idle_escape_dismisses_ghost_and_blocks_retrigger() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.ghost_text, "疑是地上霜");

    // Escape dismisses ghost without passing Escape to host app.
    let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    assert!(esc.handled);
    assert!(esc.ghost_text.is_empty());

    // Subsequent Tab must NOT re-trigger the dismissed ghost!
    let tab = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(!tab.handled);
    assert!(tab.committed_text.is_empty());
}

#[test]
fn e2e_1171_idle_select_candidate_and_global_accept_active_ghost() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.ghost_text, "疑是地上霜");

    // Mouse click / iOS tap via `select_candidate` accepts ghost suggestion!
    let g1 = eng.select_candidate(sid, 0, NOW);
    assert!(g1.handled);
    assert_eq!(g1.committed_text, "疑是地上霜");
    assert_eq!(g1.ghost_text, "举头望明月");

    // `select_candidate_global` also accepts chained ghost!
    let g2 = eng.select_candidate_global(sid, 0, NOW);
    assert!(g2.handled);
    assert_eq!(g2.committed_text, "举头望明月");
}

#[test]
fn e2e_1172_full_multistep_type_page_grid_edit_demote_select_closure() {
    let mut cfg = ChimeConfig::default();
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.page_size = 2;
    let (mut eng, sid) = synthetic_engine(cfg);

    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert!(r0.total_pages >= 2);
    let p1 = eng.process_key(sid, char_key(b'='), NOW);
    assert_eq!(p1.page_index, 1);
    let p0 = eng.process_key(sid, char_key(b'-'), NOW);
    assert_eq!(p0.page_index, 0);

    // Expand grid, demote global #0 (`你好`), verify toast & new Top-1.
    let g = eng.toggle_grid_expanded(sid);
    assert!(g.grid_expanded);
    let dem = eng.demote_candidate_global(sid, 0, NOW);
    assert!(dem.toast_override.contains("你好"));
    assert_ne!(dem.candidates[0].text, "你好");

    // Edit raw preedit to `shijie`, then backspace twice -> `shij`, retype `ie`, commit #1.
    let ed = eng.edit_preedit_raw(sid, "shijie", NOW);
    assert_eq!(ed.candidates[0].text, "世界");
    let _ = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    let _ = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    let _ = type_ascii(&mut eng, sid, "ie");
    let commit = eng.select_candidate_global(sid, 0, NOW);
    assert_eq!(commit.committed_text, "世界");
    assert!(commit.preedit_text.is_empty());
}

#[test]
fn e2e_1173_idle_backspace_symmetrically_reverts_last_auto_commit_in_store() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let before = eng.user_store().habit_count();
    let _ = type_ascii(&mut eng, sid, "nihao");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, "你好");
    assert!(eng.user_store().habit_count() > before);

    // Idle Backspace immediately reverts the just-committed habit symmetrically!
    let bs = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    assert!(!bs.handled);
    assert_eq!(
        eng.user_store().habit_count(),
        before,
        "idle Backspace must symmetrically revert last_auto_committed from user_store"
    );
}

#[test]
fn e2e_1174_partial_prefix_split_commit_records_negative_feedback_and_persists() {
    let dir = tempfile::tempdir().unwrap();
    let (score_rej_before, score_target_before) = {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        seed_vocab(&mut eng);
        let sid = eng.create_session("com.apple.Notes");

        // Type `zhangxiaolan` -> #1 is `掌小兰`; select partial `张`, then `晓`, then `岚`.
        let r0 = type_ascii(&mut eng, sid, "zhangxiaolan");
        assert_eq!(r0.candidates[0].text, "掌小兰");
        let all0 = eng.candidates_slice(sid, 0, r0.total_candidates);
        let rej_score = all0
            .candidates
            .iter()
            .find(|c| c.text == "掌小兰")
            .unwrap()
            .score;
        let target_score = all0
            .candidates
            .iter()
            .find(|c| c.text == "张晓岚")
            .unwrap()
            .score;

        let idx_zhang = all0
            .candidates
            .iter()
            .position(|c| c.text == "张" && c.consumed_bytes < "zhangxiaolan".len())
            .expect("partial `张` must exist");
        let r1 = eng.select_candidate_global(sid, idx_zhang, NOW);
        assert!(r1.preedit_text.contains("张"));

        let all1 = eng.candidates_slice(sid, 0, r1.total_candidates);
        let idx_xiao = all1
            .candidates
            .iter()
            .position(|c| c.text == "晓" && c.consumed_bytes < "xiaolan".len())
            .expect("partial `晓` must exist");
        let r2 = eng.select_candidate_global(sid, idx_xiao, NOW);
        assert!(r2.preedit_text.contains("张晓"));

        let all2 = eng.candidates_slice(sid, 0, r2.total_candidates);
        let idx_lan = all2
            .candidates
            .iter()
            .position(|c| c.text == "岚")
            .expect("`岚` must exist");
        let final_c = eng.select_candidate_global(sid, idx_lan, NOW);
        assert_eq!(final_c.committed_text, "张晓岚");
        (rej_score, target_score)
    };

    // Reopen engine from same data_dir: custom phrase `张晓岚` + negative feedback against `掌小兰`
    // must persist across SQLite restart!
    let mut eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng2);
    assert!(
        eng2.user_store()
            .lookup_custom_phrases("zhangxiaolan")
            .iter()
            .any(|(s, _)| s == "张晓岚"),
        "partial-split custom phrase `张晓岚` must persist across restart"
    );
    let auth_rej = eng2
        .user_store()
        .candidate_authority("zhangxiaolan", "掌小兰", NOW);
    let auth_pref = eng2
        .user_store()
        .candidate_authority("zhangxiaolan", "张晓岚", NOW);
    assert!(
        auth_rej.neg_rej_count >= 1,
        "initial_rejected_top1 `掌小兰` must persist negative rejection: {auth_rej:?}"
    );
    assert!(
        auth_pref.neg_pref_count >= 1,
        "partial-split winner `张晓岚` must persist negative preference: {auth_pref:?}"
    );

    let sid2 = eng2.create_session("com.apple.Notes");
    let r_after = type_ascii(&mut eng2, sid2, "zhangxiaolan");
    let score_rej_after = r_after
        .candidates
        .iter()
        .find(|c| c.text == "掌小兰")
        .unwrap()
        .score;
    let score_target_after = r_after
        .candidates
        .iter()
        .find(|c| c.text == "张晓岚")
        .unwrap()
        .score;
    assert!(
        score_target_after > score_target_before + 1.0,
        "persisted habit must boost `张晓岚` ({score_target_before} -> {score_target_after})"
    );
    assert!(
        score_rej_after < score_rej_before,
        "persisted negative feedback must penalize `掌小兰` ({score_rej_before} -> \
         {score_rej_after})"
    );
}

#[test]
fn e2e_1175_partial_prefix_backspace_flushes_prefix_when_keys_exhausted() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "zhongguorenmin");
    let idx = r
        .candidates
        .iter()
        .position(|c| c.text == "中国" && c.consumed_bytes < "zhongguorenmin".len())
        .expect("partial `中国` should exist");
    let mid = eng.select_candidate_global(sid, idx, NOW);
    assert!(mid.preedit_text.contains("中国"));
    assert!(mid.committed_text.is_empty());

    // Backspace all 6 remaining ASCII keys (`renmin`) -> `recompute_empty_buffer` commits `中国`!
    let mut last = EngineResponse::default();
    for _ in 0..6 {
        last = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    }
    assert_eq!(last.committed_text, "中国");
    assert!(last.preedit_text.is_empty());
    assert!(last.candidates.is_empty());
}

#[test]
fn e2e_1176_sqlite_persistence_across_restart_habits_bigrams_and_config() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        seed_vocab(&mut eng);
        let sid = eng.create_session("com.apple.Notes");

        // Toggle punctuation & pangu spacing (both persist to config.toml).
        let _ = eng.toggle_punctuation(sid);
        let _ = eng.toggle_pangu_spacing(sid);
        assert!(!eng.config().chinese_punctuation);
        assert!(!eng.config().pangu_spacing);

        // Commit `拟好` 3 times + bigram `拟好` -> `视界` twice.
        for step in 0..3u64 {
            let r = type_ascii(&mut eng, sid, "nihao");
            let idx = r.candidates.iter().position(|c| c.text == "拟好").unwrap();
            let _ = eng.select_candidate_global(sid, idx, NOW + step * 2);

            let r2 = type_ascii(&mut eng, sid, "shijie");
            let idx2 = r2.candidates.iter().position(|c| c.text == "视界").unwrap();
            let _ = eng.select_candidate_global(sid, idx2, NOW + step * 2 + 1);
        }
    }

    // Reopen completely fresh `ChimeEngine::with_data_dir`.
    let mut eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng2);
    assert!(!eng2.config().chinese_punctuation);
    assert!(!eng2.config().pangu_spacing);
    assert!(eng2.status().learned_habits >= 2);

    let sid2 = eng2.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng2, sid2, "nihao");
    assert_eq!(r.candidates[0].text, "拟好");
    let c1 = eng2.process_key(sid2, special_key(0x31, b' '), NOW + 100);
    assert_eq!(c1.committed_text, "拟好");
    assert_eq!(
        c1.ghost_text, "视界",
        "persisted user bigram must survive restart and drive ghost suggestion"
    );
}

#[test]
fn e2e_1177_chimesync_snapshot_export_import_clear_and_reload_closure() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();

    let snapshot = {
        let mut eng1 = ChimeEngine::with_data_dir(dir1.path(), None).unwrap();
        seed_vocab(&mut eng1);
        let sid = eng1.create_session("com.apple.Notes");
        for step in 0..3u64 {
            let r = type_ascii(&mut eng1, sid, "nihao");
            let idx = r.candidates.iter().position(|c| c.text == "霓好").unwrap();
            let _ = eng1.select_candidate_global(sid, idx, NOW + step);
        }
        eng1.export_user_sync_snapshot()
    };

    let mut eng2 = ChimeEngine::with_data_dir(dir2.path(), None).unwrap();
    seed_vocab(&mut eng2);
    let report = eng2.import_user_sync_snapshot(snapshot).unwrap();
    assert!(report.habits_merged >= 1);
    eng2.reload_user_habits().unwrap();

    let sid2 = eng2.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng2, sid2, "nihao");
    assert_eq!(r.candidates[0].text, "霓好");

    // `clear_user_habits` restores base lexicon ordering immediately!
    let _ = eng2.process_key(sid2, special_key(0x35, 0x1B), NOW);
    eng2.clear_user_habits();
    assert_eq!(eng2.user_store().habit_count(), 0);
    let r_cleared = type_ascii(&mut eng2, sid2, "nihao");
    assert_eq!(r_cleared.candidates[0].text, "你好");
}

#[test]
fn e2e_1178_import_external_tsv_and_chimesync_files_survive_reload() {
    let dir = tempfile::tempdir().unwrap();
    let tsv_path = dir.path().join("custom_terms.tsv");
    std::fs::write(&tsv_path, "量子计算\tliang zi ji suan\t5000\n").unwrap();

    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    let imported = eng.import_external_asset(&tsv_path).unwrap();
    assert_eq!(imported, 1);

    let sid = eng.create_session("com.apple.Notes");
    let r1 = type_ascii(&mut eng, sid, "liangzijisuan");
    assert_eq!(r1.candidates[0].text, "量子计算");

    // Reloading assets remounts compiled `.imedict` from `dicts/`.
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    eng.reload_assets();
    let r2 = type_ascii(&mut eng, sid, "liangzijisuan");
    assert_eq!(r2.candidates[0].text, "量子计算");

    // Export & import `.chimesync` file via `import_external_asset`.
    let sync_path = dir.path().join("backup.chimesync");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);
    let snap_json = serde_json::to_string(&eng.export_user_sync_snapshot()).unwrap();
    std::fs::write(&sync_path, snap_json).unwrap();
    eng.clear_user_habits();
    let merged = eng.import_external_asset(&sync_path).unwrap();
    assert!(merged >= 1);
}

#[test]
fn e2e_1179_custom_variants_tsv_loaded_by_with_data_dir() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("variants.tsv"), "霓好\t你好\n").unwrap();

    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng);
    let sid = eng.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng, sid, "nihao");
    let all = eng.candidates_slice(sid, 0, r.total_candidates);
    assert!(
        all.candidates.iter().all(|c| c.text != "霓好"),
        "custom variants.tsv should rewrite `霓好` -> `你好` and deduplicate: {:?}",
        all.candidates
    );
}

#[test]
fn e2e_1180_inline_english_autocorrect_undo_suppression_full_cycle() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = eng.toggle_inline_english(sid);

    // 1. Type `teh ` -> auto-corrects to `the `.
    for b in *b"teh" {
        let _ = eng.process_key(sid, char_key(b), NOW);
    }
    let fix = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(fix.handled);
    assert_eq!(fix.committed_text, "the ");
    assert_eq!(fix.replace_prev_chars, 3);

    // 2. Single Backspace undoes to `teh` and suppresses future correction in this session.
    let undo = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    assert!(undo.handled);
    assert_eq!(undo.committed_text, "teh");
    assert_eq!(undo.replace_prev_chars, 4);
    assert!(undo.toast_override.contains("teh"));

    // 3. Space after undo keeps `teh ` untouched; re-typing `teh ` again stays suppressed!
    assert!(!eng.process_key(sid, special_key(0x31, b' '), NOW).handled);
    for b in *b"teh" {
        let _ = eng.process_key(sid, char_key(b), NOW);
    }
    assert!(!eng.process_key(sid, special_key(0x31, b' '), NOW).handled);
}

#[test]
fn e2e_1181_record_training_samples_and_update_config_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng);
    let mut cfg = eng.config().clone();
    cfg.record_training_samples = true;
    cfg.page_size = 7;
    cfg.candidate_font_size = 18;
    eng.update_config(cfg).unwrap();

    let sid = eng.create_session("com.apple.Notes");
    let _ = type_ascii(&mut eng, sid, "nihao");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, "你好");
    assert_eq!(c.candidate_font_size, 18);

    // Reopen verifies updated config persisted cleanly.
    let eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    assert!(eng2.config().record_training_samples);
    assert_eq!(eng2.config().page_size, 7);
    assert_eq!(eng2.config().candidate_font_size, 18);
}

#[test]
fn e2e_1182_new_session_inherits_engine_english_mode_with_clean_substates() {
    let (mut eng, s1) = synthetic_engine(ChimeConfig::default());
    // Open a quote in s1, compose preedit, then toggle into English mode.
    let q1 = eng.process_key(s1, shift_char_key(b'"'), NOW);
    assert_eq!(q1.committed_text, "“");
    let _ = eng.toggle_inline_english(s1);

    // Newly created s2 inherits `inline_english_mode == true`.
    let s2 = eng.create_session("com.apple.Safari");
    let en_pass = eng.process_key(s2, char_key(b'a'), NOW);
    assert!(!en_pass.handled);
    assert!(en_pass.inline_english_mode);

    // Toggle back to Chinese mode: s2 has fresh smart-quote parity (`“`, NOT `”`)!
    let back = eng.toggle_inline_english(s2);
    assert!(!back.inline_english_mode);
    let q_s2 = eng.process_key(s2, shift_char_key(b'"'), NOW);
    assert_eq!(q_s2.committed_text, "“");
}

#[test]
fn e2e_1183_composing_tab_cycles_candidates_and_commits_clause_with_continuation() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    // For `nihao` (no continuation), Tab cycles highlighted_index forward and locks interaction.
    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r0.highlighted_index, 0);
    let t1 = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(t1.handled);
    assert!(t1.committed_text.is_empty());
    assert_eq!(t1.highlighted_index, 1);

    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);

    // For `chuangqianmingyueguang` (has continuation `疑是地上霜`), Tab commits `床前明月光` and
    // sets ghost!
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let t_clause = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(t_clause.handled);
    assert_eq!(t_clause.committed_text, "床前明月光");
    assert_eq!(t_clause.ghost_text, "疑是地上霜");
}

#[test]
fn e2e_1184_idle_cursor_navigation_clears_left_context_and_ghost() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.ghost_text, "疑是地上霜");

    // Idle Left arrow clears both stale `left_context` and `ghost` so Pangu doesn't fire wrongly!
    let nav = eng.process_key(sid, special_key(0x7B, 0), NOW);
    assert!(!nav.handled);
    assert!(nav.ghost_text.is_empty());

    // Subsequent digit after cursor jump must NOT get a Pangu space (left_context was cleared).
    let d = eng.process_key(sid, char_key(b'7'), NOW);
    assert!(!d.handled);
    assert!(d.committed_text.is_empty());
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (`E2E-1185` .. `E2E-1200`, 16 tests)
// ============================================================================

#[test]
fn e2e_1185_session_isolation_preedit_quotes_grid_and_context() {
    let (mut eng, s1) = synthetic_engine(ChimeConfig::default());
    let s2 = eng.create_session("com.apple.TextEdit");

    // Mutate s1 heavily: open double quote, compose `nihao`, expand grid, navigate right.
    assert_eq!(
        eng.process_key(s1, shift_char_key(b'"'), NOW)
            .committed_text,
        "“"
    );
    let _ = type_ascii(&mut eng, s1, "nihao");
    let g1 = eng.toggle_grid_expanded(s1);
    assert!(g1.grid_expanded);
    let _ = eng.process_key(s1, special_key(0x7C, 0), NOW);

    // s2 must remain completely untouched: opening quote is still `“`, grid is false, preedit
    // fresh.
    assert_eq!(
        eng.process_key(s2, shift_char_key(b'"'), NOW)
            .committed_text,
        "“"
    );
    let r2 = type_ascii(&mut eng, s2, "shijie");
    assert_eq!(r2.candidates[0].text, "世界");
    assert!(!r2.grid_expanded);
    assert_eq!(r2.highlighted_index, 0);

    // Returning to s1 preserves its own grid_expanded & preedit (`nihao`) intact!
    let s1_esc = eng.process_key(s1, special_key(0x35, 0x1B), NOW);
    assert!(!s1_esc.grid_expanded);
    assert!(!s1_esc.preedit_text.is_empty());
    let s1_commit = eng.process_key(s1, special_key(0x31, b' '), NOW);
    assert!(s1_commit.committed_text == "拟好" || s1_commit.committed_text == "你好");
}

#[test]
fn e2e_1186_english_toggle_involution_across_multiple_sessions() {
    let (mut eng, s1) = synthetic_engine(ChimeConfig::default());
    let s2 = eng.create_session("com.apple.Safari");

    for _ in 0..5 {
        let r1 = eng.toggle_inline_english(s1);
        assert!(r1.inline_english_mode);
        let r2 = eng.toggle_inline_english(s2);
        assert!(!r2.inline_english_mode);
    }
    let zh = type_ascii(&mut eng, s1, "nihao");
    assert_eq!(zh.candidates[0].text, "你好");
}

#[test]
fn e2e_1187_punctuation_and_pangu_toggles_are_strict_involutions() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let orig_punct = eng.config().chinese_punctuation;
    let orig_pangu = eng.config().pangu_spacing;

    let p1 = eng.toggle_punctuation(sid);
    assert_eq!(p1.chinese_punctuation, !orig_punct);
    let p2 = eng.toggle_punctuation(sid);
    assert_eq!(p2.chinese_punctuation, orig_punct);

    let _ = eng.toggle_pangu_spacing(sid);
    assert_eq!(eng.config().pangu_spacing, !orig_pangu);
    let _ = eng.toggle_pangu_spacing(sid);
    assert_eq!(eng.config().pangu_spacing, orig_pangu);
}

#[test]
fn e2e_1188_grid_toggle_involution_composing_and_noop_idle() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    // Idle: always false.
    assert!(!eng.toggle_grid_expanded(sid).grid_expanded);
    assert!(!eng.toggle_grid_expanded(sid).grid_expanded);

    // Composing: strict involution (toggle^2 == id).
    let _ = type_ascii(&mut eng, sid, "nihao");
    for _ in 0..4 {
        let on = eng.toggle_grid_expanded(sid);
        assert!(on.grid_expanded);
        let off = eng.toggle_grid_expanded(sid);
        assert!(!off.grid_expanded);
    }
}

#[test]
fn e2e_1189_valid_next_pinyin_keys_26bit_subset_and_idle_zero_oracle() {
    let valid_26_bits: u32 = (1u32 << 26) - 1;
    for scheme in [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = scheme;
        let (mut eng, sid) = synthetic_engine(cfg);

        assert_eq!(eng.valid_next_pinyin_keys(sid), 0);
        assert_eq!(eng.valid_next_pinyin_keys(999_999), 0);

        for prefix in ["n", "ni", "zh", "q"] {
            let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
            let _ = type_ascii(&mut eng, sid, prefix);
            let mask = eng.valid_next_pinyin_keys(sid);
            assert_eq!(
                mask & !valid_26_bits,
                0,
                "{scheme:?} `{prefix}` leaked bits outside 0..26: {mask:#x}"
            );
            assert_ne!(
                mask, 0,
                "{scheme:?} `{prefix}` should have valid continuations"
            );
        }
    }
}

#[test]
fn e2e_1190_commit_then_retype_monotonically_boosts_chosen_candidate() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r0 = type_ascii(&mut eng, sid, "nihao");
    let initial_rank = r0
        .candidates
        .iter()
        .position(|c| c.text == "霓好")
        .expect("`霓好` must be in initial candidates");
    assert!(initial_rank >= 2);
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);

    let mut prev_rank = initial_rank;
    for step in 0..4u64 {
        let r = type_ascii(&mut eng, sid, "nihao");
        let cur_rank = r.candidates.iter().position(|c| c.text == "霓好").unwrap();
        assert!(
            cur_rank <= prev_rank,
            "rank must improve monotonically: step={step} cur={cur_rank} prev={prev_rank}"
        );
        prev_rank = cur_rank;
        let _ = eng.select_candidate_global(sid, cur_rank, NOW + step);
    }
    let final_r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(final_r.candidates[0].text, "霓好");
}

#[test]
fn e2e_1191_deterministic_engine_responses_on_identical_keystroke_streams() {
    let run = || -> Vec<EngineResponse> {
        let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
        let events = [
            char_key(b'n'),
            char_key(b'i'),
            char_key(b'h'),
            char_key(b'a'),
            char_key(b'o'),
            special_key(0x7C, 0),
            special_key(0x7B, 0),
            special_key(0x31, b' '),
            char_key(b','),
            char_key(b's'),
            char_key(b'h'),
            char_key(b'i'),
            char_key(b'j'),
            char_key(b'i'),
            char_key(b'e'),
            special_key(0x31, b' '),
        ];
        events
            .into_iter()
            .enumerate()
            .map(|(i, ev)| eng.process_key(sid, ev, NOW + i as u64))
            .collect()
    };
    assert_eq!(run(), run());
}

#[test]
fn e2e_1192_differential_decode_stateless_matches_live_session_stage1() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = false;
    cfg.kaomoji_suggestions = false;
    cfg.date_time_shortcuts = false;
    cfg.normalize_variants = false;
    let (mut eng, sid) = synthetic_engine(cfg);

    for raw in ["nihao", "shijie", "zhongguo", "renmin"] {
        let stateless = eng.decode_stateless(raw, "", "com.apple.Notes");
        let stateless_non_comp: Vec<String> = stateless
            .into_iter()
            .filter(|c| c.kind != MatchKind::Completion)
            .map(|c| c.text)
            .collect();

        let r = type_ascii(&mut eng, sid, raw);
        let live: Vec<String> = eng
            .candidates_slice(sid, 0, r.total_candidates)
            .candidates
            .into_iter()
            .map(|c| c.text)
            .collect();
        assert_eq!(
            live, stateless_non_comp,
            "live session Stage-1 diverged from decode_stateless on `{raw}`"
        );
        let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    }
}

#[test]
fn e2e_1193_candidates_slice_partition_completeness_and_tone_alignment() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "nihao");
    let full = eng.candidates_slice(sid, 0, r.total_candidates);
    assert_eq!(full.candidates.len(), r.total_candidates);
    assert_eq!(full.candidate_tones.len(), full.candidates.len());

    // Partition into chunks of 2 and verify exact concatenation matches `full`!
    let mut reconstructed = Vec::new();
    let mut reconstructed_tones = Vec::new();
    let mut offset = 0;
    while offset < r.total_candidates {
        let chunk = eng.candidates_slice(sid, offset, 2);
        assert_eq!(chunk.offset, offset);
        assert_eq!(chunk.total_candidates, r.total_candidates);
        assert_eq!(chunk.candidates.len(), chunk.candidate_tones.len());
        reconstructed.extend(chunk.candidates);
        reconstructed_tones.extend(chunk.candidate_tones);
        offset += 2;
    }
    assert_eq!(reconstructed, full.candidates);
    assert_eq!(reconstructed_tones, full.candidate_tones);
}

#[test]
fn e2e_1194_candidate_tones_alignment_and_4bit_mask_invariant() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for raw in ["ni", "nihao", "shijie", "zhongguo", "zan"] {
        let r = type_ascii(&mut eng, sid, raw);
        assert_eq!(r.candidate_tones.len(), r.candidates.len());
        for &mask in &r.candidate_tones {
            assert_eq!(mask & !0x0F, 0, "tone mask must fit in 4 bits: {mask:#x}");
        }
        let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    }
}

#[test]
fn e2e_1195_smart_quote_parity_conservation_and_corner_quote_invariance() {
    let mut st = PunctuationState::default();
    for cycle in 0..6 {
        assert_eq!(st.map_punctuation(b'"', None), Some("“"), "cycle {cycle}");
        // Interleave corner quotes & brackets: must NEVER disturb smart-quote parity!
        assert_eq!(st.map_punctuation(b'{', None), Some("「"));
        assert_eq!(st.map_punctuation(b'}', None), Some("」"));
        assert_eq!(st.map_punctuation(b'[', None), Some("【"));
        assert_eq!(st.map_punctuation(b']', None), Some("】"));
        assert_eq!(st.map_punctuation(b'\'', None), Some("‘"));
        assert_eq!(st.map_punctuation(b'"', None), Some("”"), "cycle {cycle}");
        assert_eq!(st.map_punctuation(b'\'', None), Some("’"), "cycle {cycle}");
    }
}

#[test]
fn e2e_1196_emoji_injection_idempotency_and_strip_roundtrip_oracle() {
    let base = vec![
        Candidate {
            text: "开心".to_string(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
        Candidate {
            text: "开新".to_string(),
            score: -4.0,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
    ];
    let opts = EmojiSuggestionOptions {
        emoji_enabled: true,
        kaomoji_enabled: true,
        suppress_in_ide: false,
        is_developer_app: false,
    };
    let mut once = base.clone();
    inject_emoji_and_kaomoji(&mut once, "kaixin", opts);
    assert!(once.len() > base.len());
    assert_eq!(once[0], base[0]);

    let mut twice = once.clone();
    inject_emoji_and_kaomoji(&mut twice, "kaixin", opts);
    assert_eq!(twice, once, "emoji injection must be strictly idempotent");

    strip_emoji_candidates(&mut twice);
    assert_eq!(
        twice, base,
        "strip_emoji_candidates must restore exact pre-injection candidate list"
    );
}

#[test]
fn e2e_1197_datetime_strip_and_inject_idempotency_and_utc_calendar_oracle() {
    // Verify known civil dates including leap day 2024-02-29 (Thursday = 4) and 2000-01-01 (Sat=6).
    let leap = utc_from_epoch_secs(1_709_164_800); // 2024-02-29 00:00:00 UTC
    assert_eq!(
        (leap.year, leap.month, leap.day, leap.weekday),
        (2024, 2, 29, 4)
    );
    let y2k = utc_from_epoch_secs(946_684_800); // 2000-01-01 00:00:00 UTC
    assert_eq!((y2k.year, y2k.month, y2k.day, y2k.weekday), (2000, 1, 1, 6));

    let exps = date_time_expansions(
        "rq",
        LocalDateTime {
            year: 2024,
            month: 2,
            day: 29,
            weekday: 4,
            hour: 0,
            minute: 0,
            second: 0,
        },
    );
    assert_eq!(exps[0], "2024-02-29");

    let mut cands = vec![Candidate {
        text: "日期".to_string(),
        score: -2.0,
        kind: MatchKind::Exact,
        consumed_bytes: 4,
    }];
    inject_date_time_candidates(&mut cands, "riqi", NOW, true);
    let snap = cands.clone();
    inject_date_time_candidates(&mut cands, "riqi", NOW, true);
    assert_eq!(cands, snap, "datetime injection must be idempotent");
    strip_date_time_candidates(&mut cands, "riqi");
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].text, "日期");
}

#[test]
fn e2e_1198_punctuation_decimal_and_colon_exemption_across_all_digits() {
    let mut st = PunctuationState::default();
    for digit in '0'..='9' {
        assert_eq!(st.map_punctuation(b'.', Some(digit)), Some("."));
        assert_eq!(st.map_punctuation(b':', Some(digit)), Some(":"));
    }
    for non_digit in [None, Some('中'), Some('a'), Some(' '), Some('。')] {
        assert_eq!(st.map_punctuation(b'.', non_digit), Some("。"));
        assert_eq!(st.map_punctuation(b':', non_digit), Some("："));
    }
}

#[test]
fn e2e_1199_process_key_with_default_touch_hint_equals_process_key() {
    let (mut e1, s1) = synthetic_engine(ChimeConfig::default());
    let (mut e2, s2) = synthetic_engine(ChimeConfig::default());
    for b in b"nihao" {
        let r1 = e1.process_key(s1, char_key(*b), NOW);
        let r2 = e2.process_key_with_touch_hint(s2, char_key(*b), TouchKeyHint::default(), NOW);
        assert_eq!(r1, r2);
    }
}

#[test]
fn e2e_1200_distinct_candidate_texts_within_same_consumed_span() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for raw in ["nihao", "bufen", "xiangxiang", "riqi", "kaixin"] {
        let r = type_ascii(&mut eng, sid, raw);
        let all = eng.candidates_slice(sid, 0, r.total_candidates);
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        for c in &all.candidates {
            assert!(
                seen.insert((c.text.clone(), c.consumed_bytes)),
                "duplicate candidate ({}, {}) in `{raw}`",
                c.text,
                c.consumed_bytes
            );
        }
        let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    }
}

// ============================================================================
// Axis H: Fault Injection, Hostile Inputs & Concurrency / Churn Torture
// (`E2E-1201` .. `E2E-1216`, 16 tests)
// ============================================================================

#[test]
fn e2e_1201_24_session_churn_and_max_active_sessions_lru_eviction() {
    let (mut eng, _) = synthetic_engine(ChimeConfig::default());
    // Churn 24 sessions rapidly with interleaved compose/switch/destroy.
    let mut active = Vec::new();
    for i in 0..24u64 {
        let sid = eng.create_session(format!("com.churn.s{i}"));
        let r = type_ascii(&mut eng, sid, "ni");
        assert!(!r.candidates.is_empty());
        active.push(sid);
    }
    for &sid in active.iter().step_by(2) {
        eng.destroy_session(sid);
    }

    // Now test exact `MAX_ACTIVE_SESSIONS` (32) LRU eviction boundary!
    let mut pool = Vec::new();
    for i in 0..=MAX_ACTIVE_SESSIONS {
        let sid = eng.create_session(format!("com.lru.app{i}"));
        pool.push(sid);
    }
    // The earliest created session in the 33-session burst (pool[0]) must be evicted!
    let evicted_r = eng.process_key(pool[0], char_key(b'a'), NOW);
    assert!(
        !evicted_r.handled,
        "oldest session beyond MAX_ACTIVE_SESSIONS must be evicted"
    );
    // The newest session (pool[MAX_ACTIVE_SESSIONS]) must remain fully alive.
    let alive_r = type_ascii(&mut eng, *pool.last().unwrap(), "nihao");
    assert_eq!(alive_r.candidates[0].text, "你好");
}

#[test]
fn e2e_1202_secure_input_bypass_across_all_composing_states() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let sec_ev = KeyEvent {
        ascii_char: b'x',
        key_code: 0x07,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: true,
    };

    // State 1: idle
    assert!(!eng.process_key(sid, sec_ev, NOW).handled);

    // State 2: mid-preedit
    let _ = type_ascii(&mut eng, sid, "nihao");
    let r2 = eng.process_key(sid, sec_ev, NOW);
    assert!(!r2.handled && r2.preedit_text.is_empty());

    // State 3: grid-expanded
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.toggle_grid_expanded(sid);
    let r3 = eng.process_key(sid, sec_ev, NOW);
    assert!(!r3.handled && !r3.grid_expanded && r3.preedit_text.is_empty());

    // State 4: partial prefix
    let r_part = type_ascii(&mut eng, sid, "zhongguorenmin");
    if let Some(i) = r_part.candidates.iter().position(|c| c.text == "中国") {
        let _ = eng.select_candidate_global(sid, i, NOW);
    }
    let r4 = eng.process_key(sid, sec_ev, NOW);
    assert!(!r4.handled && r4.preedit_text.is_empty());

    // State 5: inline English mode
    let _ = eng.toggle_inline_english(sid);
    let r5 = eng.process_key(sid, sec_ev, NOW);
    assert!(!r5.handled);
}

#[test]
fn e2e_1203_command_or_ctrl_bypass_across_all_composing_states() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let cmd_ev = KeyEvent {
        ascii_char: b'k',
        key_code: 0x28,
        shift: false,
        has_command_or_ctrl: true,
        secure_input: false,
    };

    // Ghost active -> Cmd+K clears ghost and passes through.
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.ghost_text, "疑是地上霜");
    let r_ghost = eng.process_key(sid, cmd_ev, NOW);
    assert!(!r_ghost.handled);
    assert!(r_ghost.ghost_text.is_empty());

    // Grid expanded -> Cmd+K resets composing & grid and passes through.
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.toggle_grid_expanded(sid);
    let r_grid = eng.process_key(sid, cmd_ev, NOW);
    assert!(!r_grid.handled && r_grid.preedit_text.is_empty() && !r_grid.grid_expanded);

    // Inline English -> Cmd+K passes through.
    let _ = eng.toggle_inline_english(sid);
    assert!(!eng.process_key(sid, cmd_ev, NOW).handled);
}

#[test]
fn e2e_1204_unknown_keycodes_and_control_bytes_while_composing_and_idle() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let hostile_codes = [0x0000u16, 0x00FF, 0x1234, 0x7FFF, 0xFFFF];
    let hostile_bytes = [0u8, 1, 4, 7, 0x1A, 0x1F, 0x7F, 0x80, 0xFE, 0xFF];

    // Idle
    for &kc in &hostile_codes {
        for &b in &hostile_bytes {
            let _ = eng.process_key(sid, special_key(kc, b), NOW);
        }
    }

    // Active composing
    let _ = type_ascii(&mut eng, sid, "nihao");
    for &kc in &hostile_codes {
        for &b in &hostile_bytes {
            let _ = eng.process_key(sid, special_key(kc, b), NOW);
        }
    }
    let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    assert!(esc.preedit_text.is_empty());
    let fresh = type_ascii(&mut eng, sid, "shijie");
    assert_eq!(fresh.candidates[0].text, "世界");
}

#[test]
fn e2e_1205_oob_select_and_demote_indices_on_idle_and_active_sessions() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for bad in [0usize, 1, 999, usize::MAX] {
        assert!(
            eng.select_candidate(sid, bad, NOW)
                .committed_text
                .is_empty()
        );
        assert!(
            eng.select_candidate_global(sid, bad, NOW)
                .committed_text
                .is_empty()
        );
        assert!(
            eng.demote_candidate_global(sid, bad, NOW)
                .candidates
                .is_empty()
        );
    }

    let r = type_ascii(&mut eng, sid, "nihao");
    let total = r.total_candidates;
    for bad in [total, total + 1, 10_000, usize::MAX] {
        assert!(
            eng.select_candidate(sid, bad, NOW)
                .committed_text
                .is_empty()
        );
        assert!(
            eng.select_candidate_global(sid, bad, NOW)
                .committed_text
                .is_empty()
        );
        let d = eng.demote_candidate_global(sid, bad, NOW);
        assert!(!d.candidates.is_empty());
    }
}

#[test]
fn e2e_1206_200_keystroke_continuous_buffer_without_panic_and_clean_exit() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let pattern = b"nihaoshijiezhongguorenmin";
    for i in 0..200 {
        let last = eng.process_key(sid, char_key(pattern[i % pattern.len()]), NOW + i as u64);
        assert!(last.handled);
        if last.total_pages > 0 {
            assert!(last.page_index < last.total_pages);
            assert!(last.highlighted_index < last.candidates.len());
        }
    }
    let ret = eng.process_key(sid, special_key(0x24, b'\r'), NOW + 250);
    assert_eq!(ret.committed_text.len(), 200);
    assert!(ret.preedit_text.is_empty());

    // Immediately compose fresh word.
    let ok = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(ok.candidates[0].text, "你好");
}

#[test]
fn e2e_1207_hostile_utf8_emoji_bidi_in_edit_preedit_and_sync_context() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let hostile = "\u{202E}\u{200B}\u{FEFF}\0🦀👨‍👩‍👧‍👦ni'h\u{0301}ao\n\r\t";
    eng.sync_surrounding_context_with_right(sid, hostile, hostile);

    let edited = eng.edit_preedit_raw(sid, hostile, NOW);
    // `edit_preedit_raw` filters to ASCII alphanumeric + `'` -> `ni'hao`!
    assert!(edited.handled);
    assert_eq!(edited.candidates[0].text, "你好");
}

#[test]
fn e2e_1208_inline_english_hostile_long_tokens_urls_and_symbols_taint_safely() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = eng.toggle_inline_english(sid);

    // 40-char gibberish token (> 24 char buffer cap) taints cleanly and never auto-corrects.
    for _ in 0..40 {
        let _ = eng.process_key(sid, char_key(b'a'), NOW);
    }
    assert!(!eng.process_key(sid, special_key(0x31, b' '), NOW).handled);

    // URL / path / email with `.` `/` `@` `_` taints token so `teh` after `/` is NOT corrected!
    for b in b"https://example.com/teh" {
        let _ = eng.process_key(sid, char_key(*b), NOW);
    }
    assert!(
        !eng.process_key(sid, special_key(0x31, b' '), NOW).handled,
        "URL path segment `/teh` must be tainted and never auto-corrected"
    );
}

#[test]
fn e2e_1209_toggles_and_commits_on_nonexistent_and_destroyed_sessions() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    eng.destroy_session(sid);

    for bad_sid in [sid, 0, u64::MAX] {
        let p = eng.toggle_punctuation(bad_sid);
        assert!(p.handled);
        let pg = eng.toggle_pangu_spacing(bad_sid);
        assert!(pg.handled);
        let g = eng.toggle_grid_expanded(bad_sid);
        assert!(!g.grid_expanded);
        let c = eng.commit_composition_if_active(bad_sid);
        assert!(c.committed_text.is_empty());
        let en = eng.toggle_inline_english(bad_sid);
        assert!(en.handled);
        let _ = eng.toggle_inline_english(bad_sid);
    }
}

#[test]
fn e2e_1210_memory_warning_trims_session_pool_to_two_newest_sessions() {
    let (mut eng, _) = synthetic_engine(ChimeConfig::default());
    let sids: Vec<u64> = (0..6)
        .map(|i| eng.create_session(format!("com.mem.app{i}")))
        .collect();
    eng.handle_memory_warning();

    // Oldest 4 sessions evicted; newest 2 remain alive.
    for &old in &sids[..4] {
        assert!(!eng.process_key(old, char_key(b'a'), NOW).handled);
    }
    for &kept in &sids[4..] {
        let r = type_ascii(&mut eng, kept, "nihao");
        assert_eq!(r.candidates[0].text, "你好");
    }
}

#[test]
fn e2e_1211_corrupt_config_and_sqlite_files_degrade_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.toml"), "not = [valid toml {{{{").unwrap();
    std::fs::write(
        dir.path().join("user_store.db"),
        b"CORRUPT_SQLITE_HEADER_BYTES",
    )
    .unwrap();

    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng);
    let sid = eng.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_1212_import_external_asset_fault_injection_leaves_engine_healthy() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(&mut eng);

    // 1. Nonexistent file -> Err
    assert!(
        eng.import_external_asset(&dir.path().join("missing.tsv"))
            .is_err()
    );
    // 2. Corrupt `.chimesync` JSON -> Err
    let bad_sync = dir.path().join("broken.chimesync");
    std::fs::write(&bad_sync, "{not valid json").unwrap();
    assert!(eng.import_external_asset(&bad_sync).is_err());
    // 3. Empty TSV -> Ok(0)
    let empty_tsv = dir.path().join("empty.tsv");
    std::fs::write(&empty_tsv, "# comment only\n\n").unwrap();
    assert_eq!(eng.import_external_asset(&empty_tsv).unwrap(), 0);

    let sid = eng.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_1213_remove_installed_pack_rejects_path_traversal_and_invalid_slugs() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    for bad in [
        "",
        "   ",
        "../etc",
        "a/b",
        "pack name",
        "foo.bar",
        "nonexistent",
    ] {
        assert!(
            !eng.remove_installed_pack(bad),
            "slug `{bad}` must be rejected"
        );
    }
}

#[test]
fn e2e_1214_candidates_slice_extreme_offsets_and_limits() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "nihao");
    assert!(eng.candidates_slice(sid, 0, 0).candidates.is_empty());
    assert!(
        eng.candidates_slice(sid, usize::MAX, 10)
            .candidates
            .is_empty()
    );
    let full = eng.candidates_slice(sid, 0, usize::MAX);
    assert_eq!(full.candidates.len(), r.total_candidates);
    assert!(eng.candidates_slice(999_999, 0, 10).candidates.is_empty());
}

#[test]
fn e2e_1215_multithread_concurrent_engines_zero_global_race() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            std::thread::spawn(move || {
                let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
                for step in 0..10u64 {
                    let word = if (tid + step as usize).is_multiple_of(2) {
                        "kaixin"
                    } else {
                        "riqi"
                    };
                    let r = type_ascii(&mut eng, sid, word);
                    assert!(!r.candidates.is_empty());
                    let c = eng.process_key(sid, special_key(0x31, b' '), NOW + step);
                    assert!(!c.committed_text.is_empty());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1216_config_hostile_nan_inf_clamping_and_bidi_badge_sanitization() {
    let raw = r#"
page_size = 999
candidate_font_size = 0
candidate_panel_radius = nan
candidate_padding_v = inf
candidate_padding_h = -inf
tier2_margin_threshold = nan
tier2_alpha = inf
menu_bar_en_custom_text = "\u202E\u200B\n  EnXYZ  "
[voice]
max_record_secs = 0
idle_unload_minutes = 0
output_style = "BOGUS"
trigger_mode = "BOGUS"
"#;
    let cfg = ChimeConfig::from_toml_str(raw).unwrap();
    assert_eq!(cfg.page_size, 9);
    assert_eq!(cfg.candidate_font_size, 13);
    assert!((cfg.candidate_panel_radius - 11.0).abs() < f64::EPSILON);
    assert!((cfg.candidate_padding_v - 16.0).abs() < f64::EPSILON);
    assert!((cfg.candidate_padding_h - 0.0).abs() < f64::EPSILON);
    assert!((cfg.tier2_margin_threshold - 2.2).abs() < 1e-6);
    assert!((cfg.tier2_alpha - 1.0).abs() < 1e-6);
    assert_eq!(cfg.menu_bar_en_custom_text, "En");
    assert_eq!(cfg.voice.max_record_secs, 10);
    assert_eq!(cfg.voice.idle_unload_minutes, 1);
    assert_eq!(cfg.voice.output_style, "light_clean");
    assert_eq!(cfg.voice.trigger_mode, "hold");
}

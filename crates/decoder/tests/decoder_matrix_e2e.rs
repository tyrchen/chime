//! Batch 3A D02 orthogonal E2E matrix suite: 4-axis exhaustive coverage for `chime-decoder`
//! (Axis E pairwise `DecodeContext`/linguistics/`pinyin_keys` matrix, Axis F stateful incremental
//! cache & multi-pass rerank lifecycle, Axis G differential/algebraic/metamorphic oracles, Axis H
//! fault injection, adversarial Unicode & concurrency torture) (`clade:VP-55`,
//! `E2E-1089`..`E2E-1152`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty,
    clippy::similar_names
)]

use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Instant,
};

use chime_decoder::{
    Candidate, DecodeContext, IncrementalDecodeCache, LatticeDecoder, MatchKind, NeuralReranker,
    apply_anti_jitter_freeze_window, apply_unmarked_pronoun_symmetry,
    promote_top_completion_into_bar, valid_next_pinyin_keys,
};
use chime_lexicon::{
    CompiledDictBuilder, HabitMemoryPort, Lexicon, PersonalCandidateAuthority,
    PersonalRerankerWeights, UserStore, VariantNormalizer,
};
use chime_phonetics::{
    FuzzyConfig, ShuangpinScheme, TouchKeyAlt, TouchKeyHint, expand_shuangpin_initial,
    expand_shuangpin_pair, lookup_syllable, unicode_chars_for_syllable,
};
use smallvec::smallvec;

const NOW: u64 = 1_760_000_000;

fn matrix_lexicon() -> Lexicon {
    let mut lex = Lexicon::with_builtin_seed();
    for (w, py, lp, tech) in [
        ("你好", "ni hao", -2.0, false),
        ("拟好", "ni hao", -3.4, false),
        ("世界", "shi jie", -2.2, false),
        ("中国", "zhong guo", -2.0, false),
        ("人民", "ren min", -2.2, false),
        ("测试", "ce shi", -2.3, false),
        ("人工智能", "ren gong zhi neng", -2.1, true),
        ("算法", "suan fa", -2.4, true),
        ("我", "wo", -1.5, false),
        ("用", "yong", -2.0, false),
        ("试", "shi", -2.4, false),
        ("是", "shi", -1.4, false),
        ("了", "le", -1.5, false),
        ("一下", "yi xia", -2.2, false),
        ("很", "hen", -1.8, false),
        ("踏实", "ta shi", -2.8, false),
        ("他是", "ta shi", -2.6, false),
        ("忙", "mang", -2.4, false),
        ("不", "bu", -1.6, false),
        ("看", "kan", -1.9, false),
        ("一", "yi", -1.5, false),
        ("三", "san", -1.9, false),
        ("碗", "wan", -2.8, false),
        ("开发", "kai fa", -2.3, true),
        ("的", "de", -1.2, false),
        ("代码", "dai ma", -2.6, true),
        ("带马", "dai ma", -2.5, false),
        ("玉桂", "yu gui", -2.6, false),
        ("贵", "gui", -2.2, false),
        ("桂", "gui", -3.4, false),
        ("他", "ta", -1.8, false),
        ("她", "ta", -2.1, false),
        ("它", "ta", -2.4, false),
        ("他们", "ta men", -2.0, false),
        ("她们", "ta men", -2.4, false),
        ("它们", "ta men", -2.7, false),
        ("她妈妈", "ta ma ma", -2.4, false),
        ("可以", "ke yi", -2.0, false),
        ("不是", "bu shi", -2.0, false),
        ("如果", "ru guo", -2.1, false),
        ("现在", "xian zai", -2.1, false),
        ("中国人", "zhong guo ren", -2.2, false),
        ("新年快乐", "xin nian kuai le", -2.3, false),
        ("新年", "xin nian", -2.4, false),
        ("快乐", "kuai le", -2.3, false),
        ("春暖花开", "chun nuan hua kai", -2.4, false),
        ("春暖", "chun nuan", -2.6, false),
        ("花开", "hua kai", -2.5, false),
        ("人民网", "ren min wang", -2.4, false),
        ("太忙", "tai mang", -2.4, false),
        ("太郎", "tai lang", -3.8, false),
        (
            "天生我材必有用",
            "tian sheng wo cai bi you yong",
            -2.3,
            false,
        ),
        (
            "千金散尽还复来",
            "qian jin san jin huan fu lai",
            -2.4,
            false,
        ),
        ("语义错误", "yu yi cuo wu", -4.8, true),
        ("羽衣催舞", "yu yi cui wu", -1.8, false),
        ("部分", "bu fen", -2.4, false),
        ("部份", "bu fen", -2.2, false),
        ("玉", "yu", -2.5, false),
        ("请", "qing", -2.0, false),
        ("京", "jing", -2.2, false),
        ("大", "da", -1.8, false),
        ("地", "di", -2.0, false),
        ("好", "hao", -1.7, false),
        ("明", "ming", -2.2, false),
        ("时", "shi", -2.1, false),
        ("事", "shi", -2.0, false),
        ("市", "shi", -2.2, false),
        ("科技", "ke ji", -2.3, true),
        ("创新", "chuang xin", -2.3, true),
        ("发展", "fa zhan", -2.2, false),
    ] {
        lex.insert_pinyin_word(w, py, lp, tech);
    }
    lex.upsert_calibrated_english("macOS", -2.2, true);
    lex.upsert_calibrated_english("GitHub", -2.2, true);
    lex.upsert_calibrated_english("Kubernetes", -2.3, true);
    lex.upsert_calibrated_english("PostgreSQL", -2.4, true);
    lex.upsert_calibrated_english("GUI", -2.0, true);
    lex.upsert_calibrated_english("hello", -2.6, false);
    lex.insert_bigram_boost("开发", "代码", 3.2);
    lex.insert_continuation("天生我材必有用", "千金散尽还复来");
    lex
}

fn default_ctx<'a>() -> DecodeContext<'a> {
    DecodeContext {
        left_context: "",
        app_bundle_id: "com.apple.Notes",
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        uppercase_triggers_english: true,
        english_auto_correct: true,
        now_epoch_secs: NOW,
        touch_hints: &[],
        single_initial: false,
    }
}

#[derive(Debug)]
struct ScriptedReranker {
    final_scores: Vec<f32>,
    open_prefix_scores: Vec<f32>,
    contextual_open_scores: Vec<f32>,
    supports_final: bool,
    final_calls: Arc<AtomicUsize>,
    prefix_calls: Arc<AtomicUsize>,
    contextual_calls: Arc<AtomicUsize>,
    target_boost_text: Option<(String, f32)>,
}

impl ScriptedReranker {
    fn new(supports_final: bool) -> Self {
        Self {
            final_scores: Vec::new(),
            open_prefix_scores: Vec::new(),
            contextual_open_scores: Vec::new(),
            supports_final,
            final_calls: Arc::new(AtomicUsize::new(0)),
            prefix_calls: Arc::new(AtomicUsize::new(0)),
            contextual_calls: Arc::new(AtomicUsize::new(0)),
            target_boost_text: None,
        }
    }
}

impl NeuralReranker for ScriptedReranker {
    fn score_batch(&self, _left: &str, _app: &str, candidates: &[Candidate]) -> Vec<f32> {
        self.final_calls.fetch_add(1, Ordering::SeqCst);
        if let Some((ref target, boost)) = self.target_boost_text {
            return candidates
                .iter()
                .map(|c| if c.text.contains(target) { boost } else { 0.0 })
                .collect();
        }
        self.final_scores.clone()
    }

    fn score_open_prefix_batch(
        &self,
        _left: &str,
        _app: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.prefix_calls.fetch_add(1, Ordering::SeqCst);
        if let Some((ref target, boost)) = self.target_boost_text {
            return candidates
                .iter()
                .map(|c| if c.text.contains(target) { boost } else { 0.0 })
                .collect();
        }
        self.open_prefix_scores.clone()
    }

    fn score_contextual_open_batch(
        &self,
        _left: &str,
        _app: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.contextual_calls.fetch_add(1, Ordering::SeqCst);
        if let Some((ref target, boost)) = self.target_boost_text {
            return candidates
                .iter()
                .map(|c| if c.text == *target { boost } else { 0.0 })
                .collect();
        }
        self.contextual_open_scores.clone()
    }

    fn supports_final_rerank(&self) -> bool {
        self.supports_final
    }
}

struct HostileHabitPort {
    score_val: f32,
    bigram_val: f32,
    custom: Vec<(String, f32)>,
    reranker: PersonalRerankerWeights,
}

impl HabitMemoryPort for HostileHabitPort {
    fn record_commit(&mut self, _: &str, _: &str, _: &str, _: u64) {}
    fn revert_commit_for_app(&mut self, _: &str, _: &str, _: &str) {}
    fn record_negative_feedback(&mut self, _: &str, _: &str, _: &str) {}
    fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)] {
        if reading == "nihao" {
            &self.custom
        } else {
            &[]
        }
    }
    fn candidate_authority(&self, _: &str, _: &str, _: u64) -> PersonalCandidateAuthority {
        PersonalCandidateAuthority::default()
    }
    fn score_boost(&self, _: &str, _: &str, _: &str, _: u64) -> f32 {
        self.score_val
    }
    fn app_affinity_count(&self, _: &str, _: &str) -> u32 {
        0
    }
    fn bigram_boost(&self, _: &str, _: &str) -> f32 {
        self.bigram_val
    }
    fn personal_reranker(&self) -> &PersonalRerankerWeights {
        &self.reranker
    }
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1089 .. E2E-1104, 16 tests)
// ============================================================================

#[test]
fn e2e_1089_pangu_spacing_on_vs_off_cjk_english_boundary_matrix() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx_on = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        pangu_spacing: true,
        ..default_ctx()
    };
    let ctx_off = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        pangu_spacing: false,
        ..default_ctx()
    };

    let c_on = dec.decode("woyongmacos", &lex, &store, &ctx_on);
    let c_off = dec.decode("woyongmacos", &lex, &store, &ctx_off);
    assert!(
        c_on.iter().any(|c| c.text == "我用 macOS"),
        "pangu ON should insert half-width space: {c_on:?}"
    );
    assert!(
        c_off.iter().any(|c| c.text == "我用macOS"),
        "pangu OFF should omit half-width space: {c_off:?}"
    );
}

#[test]
fn e2e_1090_uppercase_triggers_english_on_vs_off_matrix() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx_on = DecodeContext {
        uppercase_triggers_english: true,
        ..default_ctx()
    };
    let ctx_off = DecodeContext {
        uppercase_triggers_english: false,
        ..default_ctx()
    };

    let upper_on = dec.decode("Nihao", &lex, &store, &ctx_on);
    assert_eq!(upper_on[0].text, "Nihao");
    assert_eq!(upper_on[0].kind, MatchKind::CodeSwitch);
    assert!(
        !upper_on.iter().any(|c| c.text == "你好"),
        "uppercase_triggers_english=true should bypass Pinyin lattice"
    );

    let upper_off = dec.decode("Nihao", &lex, &store, &ctx_off);
    assert!(
        upper_off.iter().any(|c| c.text == "你好"),
        "uppercase_triggers_english=false should decode TitleCase as Pinyin: {upper_off:?}"
    );
}

#[test]
fn e2e_1091_english_auto_correct_on_vs_off_standalone_and_mixed() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx_on = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        english_auto_correct: true,
        ..default_ctx()
    };
    let ctx_off = DecodeContext {
        app_bundle_id: "com.microsoft.VSCode",
        english_auto_correct: false,
        ..default_ctx()
    };

    // Capitalized typo `Kubernets` triggers direct English auto-correct when enabled.
    let cap_on = dec.decode("Kubernets", &lex, &store, &ctx_on);
    let cap_off = dec.decode("Kubernets", &lex, &store, &ctx_off);
    assert!(
        cap_on
            .iter()
            .any(|c| c.text == "Kubernetes" && c.kind == MatchKind::TypoCorrected),
        "expected English auto-correct `Kubernets` -> `Kubernetes`, got {cap_on:?}"
    );
    assert!(
        !cap_off.iter().any(|c| c.text == "Kubernetes"),
        "english_auto_correct=false must suppress correction: {cap_off:?}"
    );

    // Lowercase typo `kubernets` inside lattice path.
    let low_on = dec.decode("kubernets", &lex, &store, &ctx_on);
    let low_off = dec.decode("kubernets", &lex, &store, &ctx_off);
    assert!(
        low_on.iter().any(|c| c.text == "Kubernetes"),
        "lowercase English auto-correct failed: {low_on:?}"
    );
    assert!(
        !low_off.iter().any(|c| c.text == "Kubernetes"),
        "lowercase auto-correct leaked when disabled: {low_off:?}"
    );
}

#[test]
fn e2e_1092_single_initial_flag_on_vs_off_and_habit_isolation() {
    let lex = matrix_lexicon();
    let mut store = UserStore::new();
    // Flood app-level commits for `"大"` under `"da"`, while committing `"地"` explicitly under
    // `"d"`.
    for i in 0..8u64 {
        store.record_commit("da", "大", "com.apple.Notes", NOW + i);
    }
    for i in 0..3u64 {
        store.record_commit("d", "地", "com.apple.Notes", NOW + 20 + i);
    }
    let dec = LatticeDecoder::new();

    let ctx_on = DecodeContext {
        single_initial: true,
        ..default_ctx()
    };
    let ctx_off = DecodeContext {
        single_initial: false,
        ..default_ctx()
    };

    let on_cands = dec.decode("d", &lex, &store, &ctx_on);
    assert!(
        on_cands
            .iter()
            .any(|c| c.text == "地" && c.kind == MatchKind::Abbreviation),
        "single_initial=true should surface `Abbreviation` candidates: {on_cands:?}"
    );
    let pos_di = on_cands.iter().position(|c| c.text == "地").unwrap();
    let pos_da = on_cands.iter().position(|c| c.text == "大").unwrap();
    assert!(
        pos_di < pos_da,
        "lone initial `d` habit for `地` must outrank unrelated `da` app saturation: {on_cands:?}"
    );

    let off_cands = dec.decode("d", &lex, &store, &ctx_off);
    assert!(
        !off_cands.iter().any(|c| c.kind == MatchKind::Abbreviation),
        "single_initial=false must not emit Abbreviation candidates for lone consonant: \
         {off_cands:?}"
    );
    assert!(
        !off_cands.iter().any(|c| c.text == "地"),
        "custom phrase index must not replay lone-initial commits when single_initial=false"
    );
}

#[test]
fn e2e_1093_shuangpin_omission_abbreviations_across_all_three_schemes() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Trailing omitted final: Xiaohe `nih` (`ni` + `h*`) -> `你好`; Ziranma `nih` -> `你好`;
    // Microsoft `nih` -> `你好`.
    for scheme in [
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        let ctx = DecodeContext {
            scheme,
            ..default_ctx()
        };
        let cands = dec.decode("nih", &lex, &store, &ctx);
        assert!(
            cands.iter().any(|c| c.text == "你好"),
            "{scheme:?} trailing omission `nih` failed to recover `你好`: {cands:?}"
        );
    }

    // Microsoft `;` (`ing`) must bypass `HardRawCode` and decode `q;` -> `请`, `j;` -> `京`.
    let ms_ctx = DecodeContext {
        scheme: ShuangpinScheme::Microsoft,
        ..default_ctx()
    };
    let q_semi = dec.decode("q;", &lex, &store, &ms_ctx);
    assert!(
        q_semi.iter().any(|c| c.text == "请"),
        "Microsoft `q;` must decode `请`, got {q_semi:?}"
    );
}

#[test]
fn e2e_1094_closed_grammar_prosodic_clitic_and_reduplication_frames() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // `A不A` reduplication (`忙不忙`), `X一X` (`看一看`), numeral+classifier (`三碗`).
    assert_eq!(
        dec.decode("mangbumang", &lex, &store, &default_ctx())[0].text,
        "忙不忙"
    );
    assert_eq!(
        dec.decode("kanyikan", &lex, &store, &default_ctx())[0].text,
        "看一看"
    );
    assert_eq!(
        dec.decode("sanwan", &lex, &store, &default_ctx())[0].text,
        "三碗"
    );

    // `*是了` syntactic penalty makes `我试了一下` beat `我是了一下`.
    let shi_le = dec.decode("woshileyixia", &lex, &store, &default_ctx());
    let pos_try = shi_le.iter().position(|c| c.text == "我试了一下").unwrap();
    if let Some(pos_cop) = shi_le.iter().position(|c| c.text == "我是了一下") {
        assert!(
            pos_try < pos_cop,
            "`我试了一下` must outrank `*我是了一下`: {shi_le:?}"
        );
    }

    // `*很他是` syntactic penalty makes `很踏实` beat `很他是`.
    let hen_ta = dec.decode("hentashi", &lex, &store, &default_ctx());
    assert_eq!(hen_ta[0].text, "很踏实");
}

#[test]
fn e2e_1095_transparent_particle_skip_bigram_collocation() {
    // Chinese bigrams are queried from compiled dict layers (`CompiledDict`), so mount a compiled
    // layer carrying `("开发", "代码") -> +3.2`.
    let raw_lex = matrix_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&raw_lex).build_bytes();
    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(chime_lexicon::CompiledDict::from_bytes(bytes).unwrap());
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Without context, `带马` (-2.5) slightly outranks `代码` (-2.6).
    let cold = dec.decode("daima", &lex, &store, &default_ctx());
    assert_eq!(cold[0].text, "带马");

    // With transparent particle `"的"` between `"开发"` and `"daima"`, skip-bigram `("开发",
    // "代码")` promotes `"代码"` to #1!
    let ctx_skip = DecodeContext {
        left_context: "开发的",
        ..default_ctx()
    };
    let with_skip = dec.decode("daima", &lex, &store, &ctx_skip);
    assert_eq!(
        with_skip[0].text, "代码",
        "skip-bigram over transparent `的` must promote `代码`: {with_skip:?}"
    );
}

#[test]
fn e2e_1096_cross_boundary_compound_single_syllable_cohesion() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Without left context, `贵` (-2.2) outranks `桂` (-3.4).
    let no_ctx = dec.decode("gui", &lex, &store, &default_ctx());
    let s_gui_cold = no_ctx.iter().find(|c| c.text == "桂").unwrap().score;

    // With `left_context = "玉"`, compound `玉桂` in lexicon injects cross-boundary cohesion onto
    // `桂`!
    let with_yu = dec.decode(
        "gui",
        &lex,
        &store,
        &DecodeContext {
            left_context: "玉",
            ..default_ctx()
        },
    );
    let s_gui_ctx = with_yu.iter().find(|c| c.text == "桂").unwrap().score;
    assert!(
        s_gui_ctx > s_gui_cold + 1.0,
        "cross-boundary compound `玉桂` should boost `桂` ({s_gui_cold} -> {s_gui_ctx})"
    );
    assert_eq!(with_yu[0].text, "桂");
}

#[test]
fn e2e_1097_feminine_antecedent_vs_unmarked_pronoun_symmetry() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Unmarked context -> masculine `他们` leads.
    let unmarked = dec.decode("tamen", &lex, &store, &default_ctx());
    assert_eq!(unmarked[0].text, "他们");

    // Explicit feminine antecedent `"妈妈说"` -> promotes `她们` to #1!
    let fem_ctx = DecodeContext {
        left_context: "妈妈说",
        ..default_ctx()
    };
    let fem = dec.decode("tamen", &lex, &store, &fem_ctx);
    assert_eq!(
        fem[0].text, "她们",
        "feminine antecedent must promote `她们`: {fem:?}"
    );

    // Mixed antecedents where most recent is feminine (`哥哥和姐姐`) -> `她们` leads.
    let recent_fem = dec.decode(
        "tamen",
        &lex,
        &store,
        &DecodeContext {
            left_context: "哥哥和姐姐",
            ..default_ctx()
        },
    );
    assert_eq!(recent_fem[0].text, "她们");

    // Inherent feminine predicate (`她妈妈`) must NOT be overridden into `他妈妈`.
    let mom = dec.decode("tamama", &lex, &store, &default_ctx());
    assert_eq!(mom[0].text, "她妈妈");
}

#[test]
fn e2e_1098_mixed_jianpin_plus_quanpin_and_skeleton_interaction() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for (query, expected) in [
        ("kyi", "可以"),
        ("bshi", "不是"),
        ("rguo", "如果"),
        ("xianz", "现在"),
        ("zgr", "中国人"),
    ] {
        let cands = dec.decode(query, &lex, &store, &default_ctx());
        assert!(
            cands.iter().any(|c| c.text == expected),
            "mixed Jianpin/skeleton `{query}` must recall `{expected}`: {cands:?}"
        );
    }
}

#[test]
fn e2e_1099_geminate_boundary_consonant_elision_recovery() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Shared `n` between `xin`+`nian` -> `xiniankuaile` recovers `新年快乐`.
    let xn = dec.decode("xiniankuaile", &lex, &store, &default_ctx());
    assert!(
        xn.iter().any(|c| c.text == "新年快乐"),
        "geminate elision `xiniankuaile` should recover `新年快乐`: {xn:?}"
    );
    // Shared `n` between `chun`+`nuan` -> `chunuanhuakai` recovers `春暖花开`.
    let cn = dec.decode("chunuanhuakai", &lex, &store, &default_ctx());
    assert!(
        cn.iter().any(|c| c.text == "春暖花开"),
        "geminate elision `chunuanhuakai` should recover `春暖花开`: {cn:?}"
    );
}

#[test]
fn e2e_1100_soft_nasal_fuzzy_channel_fallback_when_fuzzy_off() {
    let mut lex = Lexicon::new();
    // Exact `ren ming` has very poor prior (-8.5), while nasal-shifted `ren min` is strong (-1.8).
    lex.insert_pinyin_word("任铭", "ren ming", -8.5, false);
    lex.insert_pinyin_word("人民", "ren min", -1.8, false);
    // Exact `ke ji` is strong (-2.0) and must NOT be hijacked.
    lex.insert_pinyin_word("科技", "ke ji", -2.0, true);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx_off = default_ctx(); // in_ing = false, en_eng = false

    let rescued = dec.decode("renming", &lex, &store, &ctx_off);
    assert!(
        rescued
            .iter()
            .any(|c| c.text == "人民" && c.kind == MatchKind::TypoCorrected),
        "soft nasal fallback should rescue `renming` -> `人民`: {rescued:?}"
    );
    let exact = dec.decode("keji", &lex, &store, &ctx_off);
    assert_eq!(exact[0].text, "科技");
    assert_eq!(exact[0].kind, MatchKind::Exact);
}

#[test]
fn e2e_1101_touch_hints_full_pinyin_and_shuangpin_pairwise_matrix() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // Full Pinyin: `nohao` with `o->i (0.20)` recovers `你好`.
    let full_hints = [
        TouchKeyHint::default(),
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.20
            }],
        },
        TouchKeyHint::default(),
        TouchKeyHint::default(),
        TouchKeyHint::default(),
    ];
    let c_full = dec.decode(
        "nohao",
        &lex,
        &store,
        &DecodeContext {
            touch_hints: &full_hints,
            ..default_ctx()
        },
    );
    assert!(
        c_full.iter().any(|c| c.text == "你好"),
        "Full Pinyin 2D touch hint should recover `你好`: {c_full:?}"
    );

    // Xiaohe Shuangpin: `nohc` with `o->i (0.20)` recovers `你好`.
    let sp_hints = [
        TouchKeyHint::default(),
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.20
            }],
        },
        TouchKeyHint::default(),
        TouchKeyHint::default(),
    ];
    let c_sp = dec.decode(
        "nohc",
        &lex,
        &store,
        &DecodeContext {
            scheme: ShuangpinScheme::Xiaohe,
            touch_hints: &sp_hints,
            ..default_ctx()
        },
    );
    assert!(
        c_sp.iter().any(|c| c.text == "你好"),
        "Xiaohe 2D touch hint should recover `你好`: {c_sp:?}"
    );

    // Exact-syllable protection: `taimang` with `m->l (0.25)` must NOT hijack `太忙` to `太郎`.
    let protect_hints = [
        TouchKeyHint::default(),
        TouchKeyHint::default(),
        TouchKeyHint::default(),
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'l',
                cost: 0.25
            }],
        },
        TouchKeyHint::default(),
        TouchKeyHint::default(),
        TouchKeyHint::default(),
    ];
    let c_prot = dec.decode(
        "taimang",
        &lex,
        &store,
        &DecodeContext {
            touch_hints: &protect_hints,
            ..default_ctx()
        },
    );
    assert_eq!(c_prot[0].text, "太忙");
}

#[test]
fn e2e_1102_poetry_4syl_completion_and_couplet_next_clause_continuation() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // 4-syllable prefix surfaces `MatchKind::Completion` for Tab without usurping Slot #0.
    let prefix_cands = dec.decode("tianshengwocai", &lex, &store, &default_ctx());
    assert!(
        prefix_cands
            .iter()
            .any(|c| c.text == "天生我材必有用" && c.kind == MatchKind::Completion),
        "expected poetry completion candidate: {prefix_cands:?}"
    );

    // Left-context couplet continuation promotes next verse `"千金散尽还复来"`.
    let cont_cands = dec.decode(
        "qianjinsanjin",
        &lex,
        &store,
        &DecodeContext {
            left_context: "天生我材必有用，",
            ..default_ctx()
        },
    );
    assert_eq!(
        cont_cands[0].text, "千金散尽还复来",
        "couplet continuation must rank #1: {cont_cands:?}"
    );

    // Anti-repeat penalty penalizes repeating an already-committed 5+ char verse in left_context.
    let cold_score = dec
        .decode("tianshengwocaibiyouyong", &lex, &store, &default_ctx())
        .iter()
        .find(|c| c.text == "天生我材必有用")
        .unwrap()
        .score;
    let repeat_score = dec
        .decode(
            "tianshengwocaibiyouyong",
            &lex,
            &store,
            &DecodeContext {
                left_context: "天生我材必有用，",
                ..default_ctx()
            },
        )
        .iter()
        .find(|c| c.text == "天生我材必有用")
        .unwrap()
        .score;
    assert!(
        repeat_score < cold_score - 4.0,
        "anti-repeat penalty failed: cold={cold_score}, repeat={repeat_score}"
    );
}

#[test]
fn e2e_1103_pinyin_keys_continuation_bitmask_all_schemes_and_apostrophes() {
    let bit = |ch: u8| 1_u32 << (ch - b'a');

    // Full Pinyin progressive narrowing: `z` -> `zh` -> `zhu` -> `zhua` -> `zhuan` -> `zhuang`.
    let m_z = valid_next_pinyin_keys("z", ShuangpinScheme::Full);
    let m_zh = valid_next_pinyin_keys("zh", ShuangpinScheme::Full);
    let m_zhua = valid_next_pinyin_keys("zhua", ShuangpinScheme::Full);
    assert_ne!(m_z & bit(b'h'), 0);
    assert_eq!(m_zh & bit(b'h'), 0); // `zhh` invalid
    assert_ne!(m_zhua & bit(b'n'), 0);
    assert_ne!(m_zhua & bit(b'i'), 0);

    // Apostrophe forces start-of-syllable mask (`i`, `u`, `v` cleared).
    let after_ap = valid_next_pinyin_keys("xi'", ShuangpinScheme::Full);
    assert_eq!(after_ap & (bit(b'i') | bit(b'u') | bit(b'v')), 0);
    assert_ne!(after_ap & bit(b'a'), 0);
    assert_ne!(after_ap & bit(b'z'), 0);

    // Microsoft `;` completes `q;` -> even length -> next key is an initial!
    let ms_q_semi = valid_next_pinyin_keys("q;", ShuangpinScheme::Microsoft);
    assert_ne!(ms_q_semi & bit(b'n'), 0);
    assert_ne!(ms_q_semi & bit(b'v'), 0);
    // `;` in non-Microsoft schemes returns 0 (non-Pinyin).
    assert_eq!(valid_next_pinyin_keys("q;", ShuangpinScheme::Xiaohe), 0);
    assert_eq!(valid_next_pinyin_keys("q;", ShuangpinScheme::Full), 0);

    // Uppercase and digits always return 0 across all schemes.
    for scheme in [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        assert_eq!(valid_next_pinyin_keys("Ni", scheme), 0);
        assert_eq!(valid_next_pinyin_keys("ni1", scheme), 0);
    }
}

#[test]
fn e2e_1104_dev_app_vs_notes_app_tech_term_and_variant_interaction() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let notes = dec.decode("kubernetes", &lex, &store, &default_ctx());
    let vscode = dec.decode(
        "kubernetes",
        &lex,
        &store,
        &DecodeContext {
            app_bundle_id: "com.microsoft.VSCode",
            ..default_ctx()
        },
    );
    let s_notes = notes.iter().find(|c| c.text == "Kubernetes").unwrap().score;
    let s_vscode = vscode
        .iter()
        .find(|c| c.text == "Kubernetes")
        .unwrap()
        .score;
    assert!(
        s_vscode > s_notes + 0.5,
        "developer app should boost tech term score: notes={s_notes}, vscode={s_vscode}"
    );

    // Uppercase acronym `GUI` must NOT hijack lowercase canonical Pinyin `yugui` (`玉桂`).
    let yugui = dec.decode(
        "yugui",
        &lex,
        &store,
        &DecodeContext {
            app_bundle_id: "com.microsoft.VSCode",
            ..default_ctx()
        },
    );
    assert_eq!(yugui[0].text, "玉桂");
    assert!(!yugui.iter().any(|c| c.text.contains("GUI")));

    // Variant normalizer collapses `部份` -> `部分`.
    let norm = VariantNormalizer::with_builtin_rules();
    let bufen = dec.decode("bufen", &lex, &store, &default_ctx());
    assert!(bufen.iter().any(|c| norm.normalize(&c.text) == "部分"));
}

// ============================================================================
// Axis F: Stateful Incremental Lifecycle, Prefix-Typing, Edit & Recovery Closure
// (E2E-1105 .. E2E-1120, 16 tests)
// ============================================================================

#[test]
fn e2e_1105_incremental_cache_long_sentence_reuse_until_advances() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();
    let sentence = "zhongguorenminrengongzhinengsuanfa"; // 34 bytes
    let mut cache = IncrementalDecodeCache::default();
    let mut max_reuse = 0usize;

    for end in 1..=sentence.len() {
        let prefix = &sentence[..end];
        let inc = dec.decode_incremental(prefix, &lex, &store, &ctx, &mut cache);
        let cold = dec.decode(prefix, &lex, &store, &ctx);
        assert_eq!(inc.len(), cold.len(), "parity len mismatch at `{prefix}`");
        for (a, b) in inc.iter().zip(&cold) {
            assert_eq!(a.text, b.text, "text mismatch at `{prefix}`");
            assert!(
                (a.score - b.score).abs() < 1e-4,
                "score mismatch at `{prefix}`"
            );
        }
        max_reuse = max_reuse.max(cache.last_reuse_until());
    }
    assert!(
        max_reuse >= 10,
        "expected long-sentence incremental reuse_until >= 10, got {max_reuse}"
    );
}

#[test]
fn e2e_1106_incremental_cache_mid_syllable_stays_hot_across_long_sentence() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();
    let mut cache = IncrementalDecodeCache::default();

    // Warm on 22-byte canonical prefix (`zhongguorenminshijie` = 20 bytes + `ce` = 22 bytes).
    let _ = dec.decode_incremental("zhongguorenminshijiece", &lex, &store, &ctx, &mut cache);
    // Append unfinished mid-syllable `'s'` -> `"zhongguorenminshijieces"` (23 bytes, non-exact tail
    // `s`, yet `is_mid_syllable_canonical_long` keeps `effectively_canonical == true`!).
    let inc_mid = dec.decode_incremental("zhongguorenminshijieces", &lex, &store, &ctx, &mut cache);
    assert!(
        cache.last_reuse_until() > 0,
        "mid-syllable keystroke on long canonical sentence must keep incremental cache hot"
    );
    let cold_mid = dec.decode("zhongguorenminshijieces", &lex, &store, &ctx);
    assert_eq!(inc_mid[0].text, cold_mid[0].text);
}

#[test]
fn e2e_1107_incremental_cache_backspace_and_reappend_recovery() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();
    let mut cache = IncrementalDecodeCache::default();

    let _ = dec.decode_incremental(
        "zhongguorenminrengongzhineng",
        &lex,
        &store,
        &ctx,
        &mut cache,
    );
    let _ = dec.decode_incremental(
        "zhongguorenminrengongzhinengsuan",
        &lex,
        &store,
        &ctx,
        &mut cache,
    );
    assert!(cache.last_reuse_until() > 0);

    // Backspace 8 chars -> cache must fully recompute (`reuse_until == 0`) with zero stale edges.
    let after_bs =
        dec.decode_incremental("zhongguorenminrengongzhi", &lex, &store, &ctx, &mut cache);
    assert_eq!(cache.last_reuse_until(), 0);
    let cold_bs = dec.decode("zhongguorenminrengongzhi", &lex, &store, &ctx);
    assert_eq!(after_bs[0].text, cold_bs[0].text);

    // Re-append different suffix (`nengceshi`).
    let reapp = dec.decode_incremental(
        "zhongguorenminrengongzhinengceshi",
        &lex,
        &store,
        &ctx,
        &mut cache,
    );
    let cold_reapp = dec.decode("zhongguorenminrengongzhinengceshi", &lex, &store, &ctx);
    assert_eq!(reapp[0].text, cold_reapp[0].text);
    assert_eq!(reapp[0].text, "中国人民人工智能测试");
}

#[test]
fn e2e_1108_incremental_cache_mid_buffer_edit_invalidation() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();
    let mut cache = IncrementalDecodeCache::default();

    let _ = dec.decode_incremental("zhongguorenminrengongzhi", &lex, &store, &ctx, &mut cache);
    // Longer string, but edited in the middle (`shijie` replaced `renmin`).
    let edited = "zhongguoshijierengongzhineng";
    let inc = dec.decode_incremental(edited, &lex, &store, &ctx, &mut cache);
    assert_eq!(cache.last_reuse_until(), 0);
    let cold = dec.decode(edited, &lex, &store, &ctx);
    assert_eq!(inc[0].text, cold[0].text);
    assert_eq!(inc[0].text, "中国世界人工智能");
}

#[test]
fn e2e_1109_incremental_cache_invalidation_on_fuzzy_config_change() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();

    let base = "zhongguorenminrengongzhi";
    let _ = dec.decode_incremental(base, &lex, &store, &default_ctx(), &mut cache);

    let fuzzy_ctx = DecodeContext {
        fuzzy: FuzzyConfig::classic(),
        ..default_ctx()
    };
    let extended = "zhongguorenminrengongzhineng";
    let inc = dec.decode_incremental(extended, &lex, &store, &fuzzy_ctx, &mut cache);
    assert_eq!(
        cache.last_reuse_until(),
        0,
        "changing FuzzyConfig must invalidate incremental cache reuse"
    );
    let cold = dec.decode(extended, &lex, &store, &fuzzy_ctx);
    assert_eq!(inc[0].text, cold[0].text);
}

#[test]
fn e2e_1110_incremental_cache_invalidation_on_scheme_and_context_change() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let base = "zhongguorenminrengongzhi";
    let next = "zhongguorenminrengongzhineng";

    let mutations: [(&str, DecodeContext<'_>); 5] = [
        (
            "left_context",
            DecodeContext {
                left_context: "今天",
                ..default_ctx()
            },
        ),
        (
            "app_bundle_id",
            DecodeContext {
                app_bundle_id: "com.microsoft.VSCode",
                ..default_ctx()
            },
        ),
        (
            "pangu_spacing",
            DecodeContext {
                pangu_spacing: false,
                ..default_ctx()
            },
        ),
        (
            "english_auto_correct",
            DecodeContext {
                english_auto_correct: false,
                ..default_ctx()
            },
        ),
        (
            "scheme",
            DecodeContext {
                scheme: ShuangpinScheme::Xiaohe,
                ..default_ctx()
            },
        ),
    ];

    for (label, mutated_ctx) in mutations {
        let mut cache = IncrementalDecodeCache::default();
        let _ = dec.decode_incremental(base, &lex, &store, &default_ctx(), &mut cache);
        let inc = dec.decode_incremental(next, &lex, &store, &mutated_ctx, &mut cache);
        assert_eq!(
            cache.last_reuse_until(),
            0,
            "mutation of `{label}` must invalidate incremental cache reuse"
        );
        let cold = dec.decode(next, &lex, &store, &mutated_ctx);
        assert_eq!(
            inc[0].text, cold[0].text,
            "parity failed after `{label}` mutation"
        );
    }
}

#[test]
fn e2e_1111_incremental_cache_invalidation_on_touch_hints_prefix_mutation() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();

    let base = "zhongguorenminrengongzhi";
    let next = "zhongguorenminrengongzhineng";
    let hints_a = vec![TouchKeyHint::default(); base.len()];
    let _ = dec.decode_incremental(
        base,
        &lex,
        &store,
        &DecodeContext {
            touch_hints: &hints_a,
            ..default_ctx()
        },
        &mut cache,
    );

    // Mutate an earlier position (`idx = 2`) in `touch_hints` while extending input!
    let mut hints_b = vec![TouchKeyHint::default(); next.len()];
    hints_b[2] = TouchKeyHint {
        neighbors: smallvec![TouchKeyAlt {
            key: b'a',
            cost: 0.30
        }],
    };
    let inc = dec.decode_incremental(
        next,
        &lex,
        &store,
        &DecodeContext {
            touch_hints: &hints_b,
            ..default_ctx()
        },
        &mut cache,
    );
    assert_eq!(
        cache.last_reuse_until(),
        0,
        "mutating earlier touch_hints must invalidate prefix fingerprint"
    );
    let cold = dec.decode(
        next,
        &lex,
        &store,
        &DecodeContext {
            touch_hints: &hints_b,
            ..default_ctx()
        },
    );
    assert_eq!(inc[0].text, cold[0].text);
}

#[test]
fn e2e_1112_incremental_cache_cleared_on_hard_code_switch_and_empty() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();

    let _ = dec.decode_incremental(
        "zhongguorenminrengongzhi",
        &lex,
        &store,
        &default_ctx(),
        &mut cache,
    );
    let _ = dec.decode_incremental(
        "zhongguorenminrengongzhineng",
        &lex,
        &store,
        &default_ctx(),
        &mut cache,
    );
    assert!(cache.last_reuse_until() > 0);

    // HardRawCode clears cache.
    let cs = dec.decode_incremental("useEffect", &lex, &store, &default_ctx(), &mut cache);
    assert_eq!(cs[0].text, "useEffect");
    assert_eq!(cache.last_reuse_until(), 0);

    // Empty input clears cache and returns empty.
    assert!(
        dec.decode_incremental("", &lex, &store, &default_ctx(), &mut cache)
            .is_empty()
    );
    assert_eq!(cache.last_reuse_until(), 0);

    // Subsequent Pinyin decodes cleanly from cold state.
    let resumed = dec.decode_incremental("nihao", &lex, &store, &default_ctx(), &mut cache);
    assert_eq!(resumed[0].text, "你好");
}

#[test]
fn e2e_1113_habit_commit_and_symmetric_revert_commit_lifecycle() {
    let lex = matrix_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();

    assert_eq!(dec.decode("nihao", &lex, &store, &ctx)[0].text, "你好");
    for i in 0..6u64 {
        store.record_commit("nihao", "拟好", "com.apple.Notes", NOW + i);
    }
    assert_eq!(
        dec.decode("nihao", &lex, &store, &ctx)[0].text,
        "拟好",
        "repeated commits must promote `拟好`"
    );

    // Symmetrically revert every commit -> must restore `"你好"` with zero ghost boost.
    for _ in 0..6 {
        store.revert_commit_for_app("nihao", "拟好", "com.apple.Notes");
    }
    assert_eq!(
        dec.decode("nihao", &lex, &store, &ctx)[0].text,
        "你好",
        "symmetric revert_commit_for_app must restore baseline ranking"
    );
}

#[test]
fn e2e_1114_multi_pass_external_rerank_sync_vs_async_prefix_only_mode() {
    let lex = matrix_lexicon();
    let store = UserStore::new();

    // Prefix-only adapter (`supports_final_rerank = false`): incremental cache stays hot and
    // `score_batch` is NOT invoked during decode.
    let rr_async = ScriptedReranker::new(false);
    let final_calls_async = Arc::clone(&rr_async.final_calls);
    let dec_async = LatticeDecoder::new().with_reranker(Box::new(rr_async));

    let mut cache_async = IncrementalDecodeCache::default();
    let _ = dec_async.decode_incremental(
        "zhongguorenminrengongzhi",
        &lex,
        &store,
        &default_ctx(),
        &mut cache_async,
    );
    let _ = dec_async.decode_incremental(
        "zhongguorenminrengongzhineng",
        &lex,
        &store,
        &default_ctx(),
        &mut cache_async,
    );
    assert_eq!(final_calls_async.load(Ordering::SeqCst), 0);
    assert!(
        cache_async.last_reuse_until() > 0,
        "prefix-only reranker must preserve incremental cache reuse"
    );

    // Synchronous final reranker (`supports_final_rerank = true`): disables incremental cache reuse
    // and invokes `score_batch` when >=2 full candidates lie within the reranking score margin.
    let mut rr_sync = ScriptedReranker::new(true);
    rr_sync.final_scores = vec![0.0; 22];
    let final_calls_sync = Arc::clone(&rr_sync.final_calls);
    let dec_sync = LatticeDecoder::new().with_reranker(Box::new(rr_sync));

    let mut cache_sync = IncrementalDecodeCache::default();
    let _ = dec_sync.decode_incremental(
        "nihaozhongguorenminrengongzhi",
        &lex,
        &store,
        &default_ctx(),
        &mut cache_sync,
    );
    let _ = dec_sync.decode_incremental(
        "nihaozhongguorenminrengongzhineng",
        &lex,
        &store,
        &default_ctx(),
        &mut cache_sync,
    );
    assert!(final_calls_sync.load(Ordering::SeqCst) >= 1);
    assert_eq!(cache_sync.last_reuse_until(), 0);
}

#[test]
fn e2e_1115_multi_pass_checkpoint_open_prefix_reranker_steering() {
    let lex = matrix_lexicon();
    let store = UserStore::new();

    // Long >= 26-byte sentence triggers open-prefix neural checkpoints.
    let mut rr = ScriptedReranker::new(false);
    rr.target_boost_text = Some(("拟好".to_string(), 6.0));
    let prefix_calls = Arc::clone(&rr.prefix_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    let cands = dec.decode(
        "nihaozhongguorenminshijieceshi",
        &lex,
        &store,
        &default_ctx(),
    );
    assert!(
        prefix_calls.load(Ordering::SeqCst) >= 1,
        "expected >=1 open-prefix checkpoint call on 30-byte sentence"
    );
    assert!(cands.iter().all(|c| c.score.is_finite()));
    assert!(
        cands[0].text.starts_with("拟好"),
        "open-prefix checkpoint steering should guide beam toward `拟好...`, got {:?}",
        cands[0]
    );
}

#[test]
fn e2e_1116_contextual_single_syllable_open_batch_rerank_lifecycle() {
    let lex = matrix_lexicon();
    let store = UserStore::new();

    let mut rr = ScriptedReranker::new(false);
    rr.target_boost_text = Some(("市".to_string(), 8.0));
    let contextual_calls = Arc::clone(&rr.contextual_calls);
    let final_calls = Arc::clone(&rr.final_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    let cands = dec.decode(
        "shi",
        &lex,
        &store,
        &DecodeContext {
            left_context: "北京",
            ..default_ctx()
        },
    );
    assert_eq!(contextual_calls.load(Ordering::SeqCst), 1);
    assert_eq!(final_calls.load(Ordering::SeqCst), 0);
    assert_eq!(cands[0].text, "市");
}

#[test]
fn e2e_1117_oov_fragmented_contextual_single_char_step_rerank_lifecycle() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("桂", "gui", -4.5, false);
    lex.insert_pinyin_word("贵", "gui", -3.8, false);
    lex.insert_pinyin_word("归", "gui", -3.9, false);
    lex.insert_pinyin_word("沟", "gou", -4.2, false);
    lex.insert_pinyin_word("狗", "gou", -4.0, false);

    let store = UserStore::new();
    let mut rr = ScriptedReranker::new(false);
    rr.target_boost_text = Some(("桂".to_string(), 5.0));
    let contextual_calls = Arc::clone(&rr.contextual_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    let cands = dec.decode(
        "guigou",
        &lex,
        &store,
        &DecodeContext {
            left_context: "玉",
            ..default_ctx()
        },
    );
    assert!(
        contextual_calls.load(Ordering::SeqCst) >= 1,
        "OOV fragmented query with left_context must trigger contextual single-char open rerank"
    );
    let pos_gui = cands.iter().position(|c| c.text == "桂").unwrap();
    let pos_precious = cands.iter().position(|c| c.text == "贵").unwrap();
    assert!(
        pos_gui < pos_precious,
        "expected `桂` promoted ahead of `贵`: {cands:?}"
    );
}

#[test]
fn e2e_1118_cursor_jump_multi_segment_split_selection_with_context_accumulation() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let full = "zhongguorenminshijieceshi";
    let mut rem = full;
    let mut committed = String::new();
    let mut total_consumed = 0usize;

    for expected_seg in ["中国", "人民", "世界", "测试"] {
        let ctx = DecodeContext {
            left_context: &committed,
            ..default_ctx()
        };
        let cands = dec.decode(rem, &lex, &store, &ctx);
        let picked = cands
            .iter()
            .find(|c| c.text == expected_seg)
            .unwrap_or_else(|| panic!("segment `{expected_seg}` missing for `{rem}`: {cands:?}"));
        committed.push_str(&picked.text);
        total_consumed += picked.consumed_bytes;
        rem = &rem[picked.consumed_bytes..];
    }
    assert!(rem.is_empty());
    assert_eq!(total_consumed, full.len());
    assert_eq!(committed, "中国人民世界测试");
}

#[test]
fn e2e_1119_shuangpin_cache_never_falsely_reuses_prefix_across_append() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let sp_ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        ..default_ctx()
    };
    let stream = "vsgorfmbnihcvsgouijp"; // 20 bytes in Xiaohe
    let mut cache = IncrementalDecodeCache::default();

    for len in 1..=stream.len() {
        let prefix = &stream[..len];
        let inc = dec.decode_incremental(prefix, &lex, &store, &sp_ctx, &mut cache);
        assert_eq!(
            cache.last_reuse_until(),
            0,
            "Shuangpin must never reuse prefix lattice across append"
        );
        let cold = dec.decode(prefix, &lex, &store, &sp_ctx);
        assert_eq!(inc.len(), cold.len());
        if !inc.is_empty() {
            assert_eq!(inc[0].text, cold[0].text);
        }
    }
}

#[test]
fn e2e_1120_anti_jitter_freeze_window_progressive_elapsed_lifecycle() {
    let mk = |t: &str, s: f32| Candidate {
        text: t.to_string(),
        score: s,
        consumed_bytes: 4,
        kind: MatchKind::Exact,
    };
    let displayed = vec![
        mk("一", -1.0),
        mk("二", -1.5),
        mk("三", -2.0),
        mk("四", -2.5),
        mk("五", -3.0),
        mk("六", -3.5),
        mk("七", -4.0),
    ];
    let reranked = vec![
        mk("七", -0.5),
        mk("六", -0.8),
        mk("五", -1.0),
        mk("四", -1.2),
        mk("三", -1.4),
        mk("二", -1.6),
        mk("一", -1.8),
    ];

    // At elapsed <= 60ms, reranked order takes full effect.
    for elapsed in [0u64, 30, 60] {
        let out = apply_anti_jitter_freeze_window(&displayed, reranked.clone(), elapsed, 60);
        assert_eq!(
            out[0].text, "七",
            "unfrozen at {elapsed}ms must accept rerank"
        );
    }

    // At elapsed > 60ms, slots 0..5 stay strictly frozen while off-page slots 5..6 update to `七`,
    // `六`.
    for elapsed in [61u64, 120, 500] {
        let out = apply_anti_jitter_freeze_window(&displayed, reranked.clone(), elapsed, 60);
        let texts: Vec<&str> = out.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            texts,
            vec!["一", "二", "三", "四", "五", "七", "六"],
            "frozen at {elapsed}ms must freeze slots 0..5 and reorder off-page tail"
        );
    }
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1121 .. E2E-1136, 16 tests)
// ============================================================================

#[test]
fn e2e_1121_differential_mmap_imedict_file_vs_in_memory_lexicon_parity() {
    let lex_mem = matrix_lexicon();
    let dir = std::env::temp_dir().join(format!(
        "chime_dec_matrix_1121_{}_{:?}",
        std::process::id(),
        thread::current().id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("matrix.imedict");
    CompiledDictBuilder::from_lexicon(&lex_mem)
        .write_to_file(&path)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&path).unwrap();

    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let queries = [
        ("nihao", default_ctx()),
        ("zhongguorenmin", default_ctx()),
        ("rengongzhineng", default_ctx()),
        ("rgzn", default_ctx()),
        ("kubernetes", default_ctx()),
        ("shi", default_ctx()),
        (
            "nihc",
            DecodeContext {
                scheme: ShuangpinScheme::Xiaohe,
                ..default_ctx()
            },
        ),
        (
            "zisi",
            DecodeContext {
                scheme: ShuangpinScheme::Xiaohe,
                fuzzy: FuzzyConfig::classic(),
                ..default_ctx()
            },
        ),
    ];
    for (raw, ctx) in queries {
        let a = dec.decode(raw, &lex_mem, &store, &ctx);
        let b = dec.decode(raw, &lex_mmap, &store, &ctx);
        assert_eq!(
            a[0].text, b[0].text,
            "mmap `.imedict` vs in-memory top-1 diverged on `{raw}`"
        );
        assert!((a[0].score - b[0].score).abs() < 1e-3);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e2e_1122_differential_cold_vs_incremental_exact_parity_long_30_byte_sentences() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();

    let sentences = [
        "zhongguorenminrengongzhineng",
        "nihaoshijiezhongguorenminceshi",
        "kejichuangxinfazhanrengongzhineng",
        "xinniankuailechunnuanhuakaiceshi",
        "woyongmacoskaifadaimaceshishijie",
    ];
    for sentence in sentences {
        let mut cache = IncrementalDecodeCache::default();
        let mut hit_reuse = false;
        for end in 1..=sentence.len() {
            let prefix = &sentence[..end];
            let inc = dec.decode_incremental(prefix, &lex, &store, &ctx, &mut cache);
            if cache.last_reuse_until() > 0 {
                hit_reuse = true;
            }
            let cold = dec.decode(prefix, &lex, &store, &ctx);
            assert_eq!(inc.len(), cold.len(), "len mismatch at `{prefix}`");
            for (a, b) in inc.iter().zip(&cold) {
                assert_eq!(a.text, b.text);
                assert_eq!(a.kind, b.kind);
                assert_eq!(a.consumed_bytes, b.consumed_bytes);
                assert!((a.score - b.score).abs() < 1e-4);
            }
        }
        assert!(hit_reuse, "expected cache reuse on `{sentence}`");
    }
}

#[test]
fn e2e_1123_bit_exact_determinism_across_schemes_and_fuzzy_modes() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for (scheme, raw) in [
        (ShuangpinScheme::Full, "zhongguorenminrengongzhineng"),
        (ShuangpinScheme::Xiaohe, "nihcvsgouijp"),
        (ShuangpinScheme::Ziranma, "nihkvsgouix"),
        (ShuangpinScheme::Microsoft, "nihkvsgouiq;"),
    ] {
        for fuzzy in [FuzzyConfig::default(), FuzzyConfig::classic()] {
            let ctx = DecodeContext {
                scheme,
                fuzzy,
                ..default_ctx()
            };
            let golden = dec.decode(raw, &lex, &store, &ctx);
            for _ in 0..20 {
                let cur = dec.decode(raw, &lex, &store, &ctx);
                assert_eq!(golden.len(), cur.len());
                for (a, b) in golden.iter().zip(&cur) {
                    assert_eq!(a.text, b.text);
                    assert_eq!(a.score.to_bits(), b.score.to_bits());
                    assert_eq!(a.kind, b.kind);
                    assert_eq!(a.consumed_bytes, b.consumed_bytes);
                }
            }
        }
    }
}

#[test]
fn e2e_1124_score_monotonicity_under_repeated_habit_commits() {
    let lex = matrix_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();

    let mut scores = Vec::new();
    for step in 0..=8u64 {
        let cands = dec.decode("nihao", &lex, &store, &ctx);
        let s = cands.iter().find(|c| c.text == "拟好").unwrap().score;
        scores.push(s);
        store.record_commit("nihao", "拟好", "com.apple.Notes", NOW + step);
    }
    for w in scores.windows(2) {
        assert!(
            w[1] >= w[0] - 1e-5,
            "habit commit score regressed: {scores:?}"
        );
    }
    assert!(
        scores.last().unwrap() > scores.first().unwrap(),
        "repeated habit commits must strictly raise score: {scores:?}"
    );
}

#[test]
fn e2e_1125_score_monotonicity_under_lexicon_prior_scaling() {
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();

    let mut prev_score = f32::NEG_INFINITY;
    for lp in [-6.0_f32, -4.5, -3.0, -1.5] {
        let mut lex = Lexicon::new();
        lex.insert_pinyin_word("测试甲", "ce shi jia", lp, false);
        lex.insert_pinyin_word("测试乙", "ce shi jia", -3.5, false);
        let cands = dec.decode("ceshijia", &lex, &store, &ctx);
        let s = cands.iter().find(|c| c.text == "测试甲").unwrap().score;
        assert!(
            s > prev_score,
            "prior increase failed monotonicity: {prev_score} -> {s}"
        );
        prev_score = s;
    }
}

#[test]
fn e2e_1126_zero_duplicate_surfaces_invariant_across_all_modes() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let cases = [
        ("shi", default_ctx()),
        ("nihao", default_ctx()),
        ("zhongguorenmin", default_ctx()),
        ("tianshengwocai", default_ctx()),
        ("zgr", default_ctx()),
        ("kyi", default_ctx()),
        ("kubernetes", default_ctx()),
        ("woyongmacos", default_ctx()),
        ("xi'an", default_ctx()),
        (
            "nihc",
            DecodeContext {
                scheme: ShuangpinScheme::Xiaohe,
                fuzzy: FuzzyConfig::classic(),
                ..default_ctx()
            },
        ),
        (
            "q;j;",
            DecodeContext {
                scheme: ShuangpinScheme::Microsoft,
                fuzzy: FuzzyConfig::classic(),
                ..default_ctx()
            },
        ),
        (
            "d",
            DecodeContext {
                single_initial: true,
                ..default_ctx()
            },
        ),
    ];
    for (raw, ctx) in cases {
        let cands = dec.decode(raw, &lex, &store, &ctx);
        let mut seen = HashSet::new();
        for c in &cands {
            assert!(
                seen.insert(c.text.as_str()),
                "duplicate surface `{}` on `{raw}` ({:?})",
                c.text,
                ctx.scheme
            );
        }
    }
}

#[test]
fn e2e_1127_finite_scores_and_bounded_consumed_bytes_universal_invariant() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for raw in [
        "a",
        "ni",
        "nihao",
        "zhongguorenminshijie",
        "tianshengwocai",
        "woyongmacos",
        "Kubernets",
        "useEffect",
        "xi'an",
        "qxzw",
        "12345",
        "🦀",
    ] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        assert!(!cands.is_empty());
        for c in &cands {
            assert!(c.score.is_finite(), "non-finite score on `{raw}`: {c:?}");
            assert!(
                c.consumed_bytes >= 1 && c.consumed_bytes <= raw.len(),
                "invalid consumed_bytes on `{raw}`: {c:?}"
            );
            assert!(!c.text.is_empty());
        }
    }
}

#[test]
fn e2e_1128_raw_input_fallback_always_present_metamorphic() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for raw in [
        "nihao",
        "zhongguorenmin",
        "qxzw",
        "zzzzzz",
        "a'b'c",
        "hello_world",
        "!!!",
        "ni",
    ] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        assert!(
            cands
                .iter()
                .any(|c| c.text == raw && c.consumed_bytes == raw.len()),
            "raw input fallback missing for `{raw}`"
        );
    }
}

#[test]
fn e2e_1129_slot1_completion_exactness_invariant() {
    let mut lex = matrix_lexicon();
    // Insert a high-prior 6-syllable verse whose 4-syllable prefix also has an exact match.
    lex.insert_pinyin_word("中国人民", "zhong guo ren min", -3.0, false);
    lex.insert_pinyin_word("中国人民万岁", "zhong guo ren min wan sui", -1.0, false);
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let cands = dec.decode("zhongguorenmin", &lex, &store, &default_ctx());
    assert_ne!(
        cands[0].kind,
        MatchKind::Completion,
        "untyped Completion must never usurp Slot #0 when plausible Exact exists: {cands:?}"
    );
    assert_eq!(cands[0].text, "中国人民");
}

#[test]
fn e2e_1130_valid_next_pinyin_keys_differential_oracle_shuangpin() {
    for scheme in [
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        // Odd length (1 byte): must match exact set of `second in a..=z` yielding valid pair.
        for first in b'a'..=b'z' {
            let s = [first];
            let got = valid_next_pinyin_keys(std::str::from_utf8(&s).unwrap(), scheme);
            let mut expected = 0u32;
            for second in b'a'..=b'z' {
                if !expand_shuangpin_pair(scheme, first, second).is_empty() {
                    expected |= 1u32 << (second - b'a');
                }
            }
            assert_eq!(
                got, expected,
                "{scheme:?} odd-key mask mismatch for `{}`",
                first as char
            );
        }

        // Even length (2 bytes): must match exact set of `first in a..=z` with non-empty initial
        // expansion.
        let mut expected_even = 0u32;
        for first in b'a'..=b'z' {
            if !expand_shuangpin_initial(scheme, first).is_empty() {
                expected_even |= 1u32 << (first - b'a');
            }
        }
        assert_eq!(valid_next_pinyin_keys("ni", scheme), expected_even);
    }
}

#[test]
fn e2e_1131_valid_next_pinyin_keys_full_pinyin_start_mask_oracle() {
    // Full Pinyin start mask has all 26 letters except `i`, `u`, `v` -> 23 bits set.
    let expected_start = 0x03FF_FFFF_u32
        & !(1u32 << (b'i' - b'a'))
        & !(1u32 << (b'u' - b'a'))
        & !(1u32 << (b'v' - b'a'));
    assert_eq!(expected_start.count_ones(), 23);

    for after_ap in ["xi'", "zhong'", "a'", "ni'hao'"] {
        assert_eq!(
            valid_next_pinyin_keys(after_ap, ShuangpinScheme::Full),
            expected_start,
            "apostrophe boundary `{after_ap}` must yield exact 23-bit start mask"
        );
    }
    // After non-extensible non-splittable syllable `wo`, mask must also equal exact start mask.
    assert_eq!(
        valid_next_pinyin_keys("wo", ShuangpinScheme::Full),
        expected_start
    );
    // After `zhuang`, `zhuan` + `g` allows `'u'` (`zhuan'gu`) in addition to the 23 start letters!
    let zhuang_mask = valid_next_pinyin_keys("zhuang", ShuangpinScheme::Full);
    assert_eq!(zhuang_mask & expected_start, expected_start);
    assert_ne!(zhuang_mask & (1u32 << (b'u' - b'a')), 0);
}

#[test]
fn e2e_1132_anti_jitter_freeze_window_algebraic_invariants() {
    let mk = |t: &str, s: f32| Candidate {
        text: t.to_string(),
        score: s,
        consumed_bytes: 2,
        kind: MatchKind::Exact,
    };
    let disp = vec![
        mk("甲", -1.0),
        mk("乙", -2.0),
        mk("丙", -3.0),
        mk("丁", -4.0),
        mk("戊", -5.0),
        mk("己", -6.0),
    ];
    let reranked = vec![
        mk("庚", -0.5),
        mk("丙", -0.8),
        mk("辛", -1.1),
        mk("甲", -1.4),
    ];

    // Identity when elapsed <= freeze.
    let id = apply_anti_jitter_freeze_window(&disp, reranked.clone(), 60, 60);
    assert_eq!(id, reranked);

    // When frozen: prefix == disp[..5], zero duplicates, set == disp[..5] ∪ reranked.
    let frozen = apply_anti_jitter_freeze_window(&disp, reranked.clone(), 100, 60);
    assert_eq!(&frozen[..5], &disp[..5]);
    let mut seen = HashSet::new();
    for c in &frozen {
        assert!(seen.insert(c.text.as_str()), "duplicate in frozen output");
    }
    let expected_set: HashSet<&str> = disp[..5]
        .iter()
        .chain(reranked.iter())
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(seen, expected_set);
}

#[test]
fn e2e_1133_promote_top_completion_into_bar_algebraic_invariants() {
    let mk = |t: &str, k: MatchKind| Candidate {
        text: t.to_string(),
        score: -1.0,
        consumed_bytes: 4,
        kind: k,
    };
    let orig = vec![
        mk("首", MatchKind::Exact),
        mk("次", MatchKind::Exact),
        mk("三", MatchKind::Exact),
        mk("补全A", MatchKind::Completion),
        mk("补全B", MatchKind::Completion),
    ];
    let mut v = orig.clone();
    promote_top_completion_into_bar(&mut v);

    // Slot 0 untouched, first completion promoted to index 1, multiset preserved.
    assert_eq!(v[0].text, "首");
    assert_eq!(v[1].text, "补全A");
    assert_eq!(v.len(), orig.len());
    let set_orig: HashSet<&str> = orig.iter().map(|c| c.text.as_str()).collect();
    let set_after: HashSet<&str> = v.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(set_orig, set_after);

    // Idempotent on second call.
    let snap = v.clone();
    promote_top_completion_into_bar(&mut v);
    assert_eq!(v, snap);
}

#[test]
fn e2e_1134_unmarked_pronoun_symmetry_order_and_margin_invariant() {
    let mut cands = vec![
        Candidate {
            text: "她".into(),
            score: -1.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "它".into(),
            score: -1.05,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "她妈妈".into(),
            score: -0.9,
            consumed_bytes: 6,
            kind: MatchKind::Exact,
        },
    ];
    apply_unmarked_pronoun_symmetry(&mut cands, 2);

    // Synthesizes missing `他` twin ahead of `她` (>= 0.15 margin) and `它` (>= 0.30 margin).
    let s_ta_m = cands.iter().find(|c| c.text == "他").unwrap().score;
    let s_ta_f = cands.iter().find(|c| c.text == "她").unwrap().score;
    let s_ta_n = cands.iter().find(|c| c.text == "它").unwrap().score;
    assert!(s_ta_m >= s_ta_f + 0.15 - 1e-5);
    assert!(s_ta_m >= s_ta_n + 0.30 - 1e-5);

    // Inherent feminine predicate (`她妈妈`) must NOT synthesize `他妈妈`.
    let mut mom = vec![Candidate {
        text: "她妈妈".into(),
        score: -1.0,
        consumed_bytes: 6,
        kind: MatchKind::Exact,
    }];
    apply_unmarked_pronoun_symmetry(&mut mom, 6);
    assert!(!mom.iter().any(|c| c.text == "他妈妈"));
}

#[test]
fn e2e_1135_single_syllable_exhaustive_unicode_tier3_superset_oracle() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("马", "ma", -1.5, false);
    lex.insert_pinyin_word("吗", "ma", -1.8, false);
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let cands = dec.decode("ma", &lex, &store, &default_ctx());
    let ma_id = lookup_syllable("ma").unwrap();
    let all_unicode = unicode_chars_for_syllable(ma_id);
    assert!(!all_unicode.is_empty());

    // Lexicon characters `马`, `吗` lead ahead of Tier-3 Unicode fallback characters.
    let pos_ma = cands.iter().position(|c| c.text == "马").unwrap();
    assert!(pos_ma <= 1);

    let cand_set: HashSet<&str> = cands.iter().map(|c| c.text.as_str()).collect();
    for &ch in all_unicode {
        let s = ch.to_string();
        assert!(
            cand_set.contains(s.as_str()),
            "Tier-3 single-syllable fallback missing Unicode char `{ch}` for `ma`"
        );
    }
}

#[test]
fn e2e_1136_canonical_exact_dominates_typo_in_frame0_invariant() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let cands = dec.decode("yuyicuowu", &lex, &store, &default_ctx());
    assert_eq!(cands[0].kind, MatchKind::Exact);
    assert_eq!(cands[0].text, "语义错误");
    if let Some(typo_pos) = cands.iter().position(|c| c.text == "羽衣催舞") {
        assert!(
            typo_pos > 0,
            "typo candidate must not steal Slot #0 from canonical Exact"
        );
    }
}

// ============================================================================
// Axis H: Fault Injection, Adversarial Unicode/Boundaries & Concurrency Torture
// (E2E-1137 .. E2E-1152, 16 tests)
// ============================================================================

#[test]
fn e2e_1137_non_finite_reranker_score_batch_all_ieee754_edge_values() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let mut rr = ScriptedReranker::new(true);
    rr.final_scores = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-40_f32,
        -0.0_f32,
        f32::MAX,
    ];
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));
    let cands = dec.decode("nihao", &lex, &store, &default_ctx());
    assert!(!cands.is_empty());
    assert!(
        cands.iter().all(|c| c.score.is_finite()),
        "IEEE-754 edge reranker scores poisoned candidates: {cands:?}"
    );
}

#[test]
fn e2e_1138_non_finite_reranker_open_prefix_checkpoint_torture() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let mut rr = ScriptedReranker::new(false);
    rr.open_prefix_scores = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.5,
        -2.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.5,
        -0.5,
        f32::NAN,
        1.0,
    ];
    let prefix_calls = Arc::clone(&rr.prefix_calls);
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    // 30-byte sentence triggers mid-sentence open-prefix neural checkpoints!
    let cands = dec.decode(
        "nihaozhongguorenminshijieceshi",
        &lex,
        &store,
        &default_ctx(),
    );
    assert!(prefix_calls.load(Ordering::SeqCst) >= 1);
    assert!(!cands.is_empty());
    assert!(
        cands.iter().all(|c| c.score.is_finite()),
        "non-finite open-prefix checkpoint deltas poisoned candidate scores: {cands:?}"
    );
}

#[test]
fn e2e_1139_non_finite_reranker_contextual_open_batch_oov_and_single_syl() {
    let mut lex = matrix_lexicon();
    lex.insert_pinyin_word("归", "gui", -3.9, false);
    lex.insert_pinyin_word("沟", "gou", -4.2, false);
    lex.insert_pinyin_word("狗", "gou", -4.0, false);

    let store = UserStore::new();
    let mut rr = ScriptedReranker::new(false);
    rr.contextual_open_scores = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.75,
        -0.5,
        f32::NAN,
    ];
    let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

    // (a) Contextual single-syllable rerank
    let c_single = dec.decode(
        "shi",
        &lex,
        &store,
        &DecodeContext {
            left_context: "北京",
            ..default_ctx()
        },
    );
    assert!(!c_single.is_empty());
    assert!(
        c_single.iter().all(|c| c.score.is_finite()),
        "non-finite contextual single-syl rerank poisoned scores: {c_single:?}"
    );

    // (b) OOV fragmented query contextual single-char rerank
    let mut oov_lex = Lexicon::new();
    oov_lex.insert_pinyin_word("桂", "gui", -4.5, false);
    oov_lex.insert_pinyin_word("贵", "gui", -3.8, false);
    oov_lex.insert_pinyin_word("沟", "gou", -4.2, false);
    let c_oov = dec.decode(
        "guigou",
        &oov_lex,
        &store,
        &DecodeContext {
            left_context: "玉",
            ..default_ctx()
        },
    );
    assert!(!c_oov.is_empty());
    assert!(
        c_oov.iter().all(|c| c.score.is_finite()),
        "non-finite contextual OOV rerank poisoned scores: {c_oov:?}"
    );
}

#[test]
fn e2e_1140_adversarial_reranker_wrong_batch_lengths_empty_short_oversized() {
    let lex = matrix_lexicon();
    let store = UserStore::new();

    for len in [0usize, 1, 100] {
        let mut rr = ScriptedReranker::new(true);
        rr.final_scores = vec![0.25; len];
        rr.open_prefix_scores = vec![-0.1; len];
        rr.contextual_open_scores = vec![0.5; len];
        let dec = LatticeDecoder::new().with_reranker(Box::new(rr));

        for raw in ["shi", "nihao", "nihaozhongguorenminshijieceshi"] {
            let cands = dec.decode(
                raw,
                &lex,
                &store,
                &DecodeContext {
                    left_context: "今天",
                    ..default_ctx()
                },
            );
            assert!(!cands.is_empty());
            assert!(cands.iter().all(|c| c.score.is_finite()));
        }
    }
}

#[test]
fn e2e_1141_adversarial_touch_hints_nan_inf_neg_and_length_mismatch() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let hostile_hint = TouchKeyHint {
        neighbors: smallvec![
            TouchKeyAlt {
                key: b'i',
                cost: f32::NAN
            },
            TouchKeyAlt {
                key: b'a',
                cost: f32::INFINITY
            },
            TouchKeyAlt {
                key: 0xFF,
                cost: -5.0
            },
        ],
    };
    let exact_len = vec![hostile_hint.clone(); 5];
    let short_len = vec![hostile_hint.clone(); 2];
    let long_len = vec![hostile_hint; 12];

    for scheme in [ShuangpinScheme::Full, ShuangpinScheme::Xiaohe] {
        for hints in [&exact_len[..], &short_len[..], &long_len[..]] {
            let cands = dec.decode(
                "nohao",
                &lex,
                &store,
                &DecodeContext {
                    scheme,
                    touch_hints: hints,
                    ..default_ctx()
                },
            );
            assert!(!cands.is_empty());
            assert!(cands.iter().all(|c| c.score.is_finite()));
        }
    }
}

#[test]
fn e2e_1142_degenerate_empty_and_extreme_logprob_lexicon_torture() {
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // (a) Completely empty lexicon
    let empty = Lexicon::new();
    let c_empty = dec.decode("zhongguorenmin", &empty, &store, &default_ctx());
    assert!(c_empty.iter().any(|c| c.text == "zhongguorenmin"));
    assert!(c_empty.iter().all(|c| c.score.is_finite()));

    // (b) Huge 1,200-homophone single syllable + extreme log_probs
    let mut huge = Lexicon::new();
    for i in 0..1200u32 {
        let surf = format!("词{i}");
        let lp = if i == 0 {
            0.0
        } else if i == 1 {
            -1e6
        } else {
            -2.0 - (i as f32) * 0.01
        };
        huge.insert_pinyin_word(&surf, "yi", lp, false);
    }
    let t0 = Instant::now();
    let c_huge = dec.decode("yi", &huge, &store, &default_ctx());
    assert!(t0.elapsed().as_millis() < 250);
    assert!(!c_huge.is_empty());
    assert!(c_huge.iter().all(|c| c.score.is_finite()));
    let mut seen = HashSet::new();
    for c in &c_huge {
        assert!(seen.insert(c.text.as_str()));
    }
}

#[test]
fn e2e_1143_adversarial_160_byte_pathological_ambiguous_inputs() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let inputs = [
        "a".repeat(160),
        "xianan".repeat(26),
        format!("{}ni", "zhongguorenmin".repeat(11)),
        "'".repeat(160),
        "z".repeat(160),
    ];
    for raw in &inputs {
        for fuzzy in [FuzzyConfig::default(), FuzzyConfig::classic()] {
            let t0 = Instant::now();
            let cands = dec.decode(
                raw,
                &lex,
                &store,
                &DecodeContext {
                    fuzzy,
                    ..default_ctx()
                },
            );
            assert!(
                t0.elapsed().as_millis() < 400,
                "160-byte decode too slow: {:?}",
                t0.elapsed()
            );
            assert!(!cands.is_empty());
            assert!(
                cands
                    .iter()
                    .all(|c| c.score.is_finite() && c.consumed_bytes <= raw.len())
            );
        }
    }
}

#[test]
fn e2e_1144_adversarial_unicode_control_bidi_and_nul_in_raw_and_context() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let hostile = [
        "\u{FEFF}nihao",
        "ni\0hao",
        "\u{202E}zhongguo\u{200B}",
        "𠀀𠀁𠀂",
        "👨‍👩‍👧‍👦🦀",
        "\x01\x02\x07\x1B",
    ];
    for s in hostile {
        let cands = dec.decode(
            s,
            &lex,
            &store,
            &DecodeContext {
                left_context: s,
                app_bundle_id: s,
                ..default_ctx()
            },
        );
        assert!(cands.iter().all(|c| c.score.is_finite()));
        assert!(cands.iter().all(|c| c.consumed_bytes <= s.len()));
    }
}

#[test]
fn e2e_1145_concurrent_6_thread_decode_shared_arc_mmap_lexicon_torture() {
    let lex_mem = matrix_lexicon();
    let dir = std::env::temp_dir().join(format!(
        "chime_dec_matrix_1145_{}_{:?}",
        std::process::id(),
        thread::current().id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("shared.imedict");
    CompiledDictBuilder::from_lexicon(&lex_mem)
        .write_to_file(&path)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&path).unwrap();
    let lex = Arc::new(lex_mmap);
    let dec = Arc::new(LatticeDecoder::new());

    let workload: Vec<(&'static str, ShuangpinScheme, bool)> = vec![
        ("nihao", ShuangpinScheme::Full, false),
        ("zhongguorenminrengongzhineng", ShuangpinScheme::Full, false),
        ("woyongmacos", ShuangpinScheme::Full, false),
        ("kubernetes", ShuangpinScheme::Full, false),
        ("nihcvsgouijp", ShuangpinScheme::Xiaohe, true),
        ("nihkvd", ShuangpinScheme::Ziranma, true),
        ("q;j;", ShuangpinScheme::Microsoft, true),
        ("shi", ShuangpinScheme::Full, false),
    ];

    let golden_store = UserStore::new();
    let golden: Vec<Vec<(String, u32)>> = workload
        .iter()
        .map(|&(raw, scheme, fz)| {
            let ctx = DecodeContext {
                scheme,
                fuzzy: if fz {
                    FuzzyConfig::classic()
                } else {
                    FuzzyConfig::default()
                },
                ..default_ctx()
            };
            dec.decode(raw, &lex, &golden_store, &ctx)
                .into_iter()
                .map(|c| (c.text, c.score.to_bits()))
                .collect()
        })
        .collect();
    let golden = Arc::new(golden);
    let workload = Arc::new(workload);

    let handles: Vec<_> = (0..6)
        .map(|_| {
            let lex = Arc::clone(&lex);
            let dec = Arc::clone(&dec);
            let golden = Arc::clone(&golden);
            let workload = Arc::clone(&workload);
            thread::spawn(move || {
                let store = UserStore::new();
                for _ in 0..5 {
                    for (idx, &(raw, scheme, fz)) in workload.iter().enumerate() {
                        let ctx = DecodeContext {
                            scheme,
                            fuzzy: if fz {
                                FuzzyConfig::classic()
                            } else {
                                FuzzyConfig::default()
                            },
                            ..default_ctx()
                        };
                        let got: Vec<(String, u32)> = dec
                            .decode(raw, &lex, &store, &ctx)
                            .into_iter()
                            .map(|c| (c.text, c.score.to_bits()))
                            .collect();
                        assert_eq!(got, golden[idx], "concurrent mismatch on `{raw}`");
                        let _ = valid_next_pinyin_keys(raw, scheme);
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("decoder worker thread panicked");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e2e_1146_concurrent_6_thread_incremental_caches_and_reranker_torture() {
    let lex = Arc::new(matrix_lexicon());
    let mut rr = ScriptedReranker::new(false);
    rr.target_boost_text = Some(("中国".to_string(), 0.5));
    let dec = Arc::new(LatticeDecoder::new().with_reranker(Box::new(rr)));

    let handles: Vec<_> = (0..6)
        .map(|tid| {
            let lex = Arc::clone(&lex);
            let dec = Arc::clone(&dec);
            thread::spawn(move || {
                let store = UserStore::new();
                let mut cache = IncrementalDecodeCache::default();
                let sentence = if tid % 2 == 0 {
                    "zhongguorenminrengongzhineng"
                } else {
                    "nihaoshijiezhongguorenminceshi"
                };
                for end in 1..=sentence.len() {
                    let prefix = &sentence[..end];
                    let inc =
                        dec.decode_incremental(prefix, &lex, &store, &default_ctx(), &mut cache);
                    let cold = dec.decode(prefix, &lex, &store, &default_ctx());
                    assert_eq!(inc.len(), cold.len());
                    assert_eq!(inc[0].text, cold[0].text);
                }
                cache.clear();
                assert_eq!(cache.last_reuse_until(), 0);
            })
        })
        .collect();

    for h in handles {
        h.join().expect("incremental worker panicked");
    }
}

#[test]
fn e2e_1147_adversarial_anti_jitter_boundary_sizes_and_u64_max_timers() {
    let mk_list = |n: usize, prefix: &str| -> Vec<Candidate> {
        (0..n)
            .map(|i| Candidate {
                text: format!("{prefix}{i}"),
                score: -(i as f32),
                consumed_bytes: 2,
                kind: MatchKind::Exact,
            })
            .collect()
    };

    for disp_n in [0usize, 1, 2, 5, 6, 50] {
        for rer_n in [0usize, 1, 5, 50] {
            for (elapsed, freeze) in [(0, 0), (0, u64::MAX), (u64::MAX, 0), (u64::MAX, u64::MAX)] {
                let disp = mk_list(disp_n, "D");
                let rer = mk_list(rer_n, "R");
                let out = apply_anti_jitter_freeze_window(&disp, rer.clone(), elapsed, freeze);
                if elapsed > freeze && !disp.is_empty() && !rer.is_empty() {
                    let k = disp_n.min(5);
                    assert_eq!(&out[..k], &disp[..k]);
                } else {
                    assert_eq!(out, rer);
                }
            }
        }
    }
}

#[test]
fn e2e_1148_adversarial_pronoun_symmetry_and_completion_bar_boundaries() {
    let mut empty: Vec<Candidate> = Vec::new();
    apply_unmarked_pronoun_symmetry(&mut empty, 0);
    apply_unmarked_pronoun_symmetry(&mut empty, usize::MAX);
    promote_top_completion_into_bar(&mut empty);
    assert!(empty.is_empty());

    let mut all_comp = vec![
        Candidate {
            text: "补1".into(),
            score: 1e20,
            consumed_bytes: 4,
            kind: MatchKind::Completion,
        },
        Candidate {
            text: "补2".into(),
            score: -1e20,
            consumed_bytes: 4,
            kind: MatchKind::Completion,
        },
    ];
    promote_top_completion_into_bar(&mut all_comp);
    assert_eq!(all_comp[0].text, "补1");

    let mut multi_fem = vec![Candidate {
        text: "她和她".into(),
        score: -2.0,
        consumed_bytes: 6,
        kind: MatchKind::Exact,
    }];
    apply_unmarked_pronoun_symmetry(&mut multi_fem, 6);
    assert!(multi_fem.iter().any(|c| c.text == "他和他"));
}

#[test]
fn e2e_1149_adversarial_microsoft_semicolon_combinations_and_apostrophes() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for raw in [";", ";;;", "q;;;", ";q;", "q;'j;", "Q;", "q;123"] {
        for scheme in [
            ShuangpinScheme::Microsoft,
            ShuangpinScheme::Xiaohe,
            ShuangpinScheme::Ziranma,
            ShuangpinScheme::Full,
        ] {
            let ctx = DecodeContext {
                scheme,
                ..default_ctx()
            };
            let cands = dec.decode(raw, &lex, &store, &ctx);
            assert!(cands.iter().all(|c| c.score.is_finite()));
            assert!(cands.iter().all(|c| c.consumed_bytes <= raw.len()));
            let mask = valid_next_pinyin_keys(raw, scheme);
            assert_eq!(mask & !0x03FF_FFFF, 0);
        }
    }
}

#[test]
fn e2e_1150_adversarial_negative_feedback_and_huge_timestamps_no_overflow() {
    let lex = matrix_lexicon();
    let mut store = UserStore::new();
    for i in 0..200u64 {
        store.record_commit(
            "nihao",
            "拟好",
            "com.apple.Notes",
            NOW.saturating_add(i * 1000),
        );
        store.record_negative_feedback("nihao", "拟好", "你好");
    }
    let dec = LatticeDecoder::new();

    for now_ts in [0u64, NOW - 10_000, NOW, u64::MAX / 2, u64::MAX] {
        let ctx = DecodeContext {
            now_epoch_secs: now_ts,
            ..default_ctx()
        };
        let cands = dec.decode("nihao", &lex, &store, &ctx);
        assert!(!cands.is_empty());
        assert!(
            cands.iter().all(|c| c.score.is_finite()),
            "timestamp {now_ts} caused non-finite score: {cands:?}"
        );
    }
}

#[test]
fn e2e_1151_adversarial_code_switch_mixed_case_and_long_english_oov() {
    let lex = matrix_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let tokens = [
        "Supercalifragilisticexpialidocious".to_string(),
        "x".repeat(120),
        "aB".repeat(50),
        "plasma".to_string(),
        "https://example.com/path?q=1&b=2".to_string(),
    ];
    for tok in &tokens {
        let t0 = Instant::now();
        let cands = dec.decode(tok, &lex, &store, &default_ctx());
        assert!(t0.elapsed().as_millis() < 200);
        assert!(!cands.is_empty());
        assert!(cands.iter().any(|c| c.text == *tok));
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_1152_adversarial_custom_habit_port_fault_injection() {
    let lex = matrix_lexicon();
    let dec = LatticeDecoder::new();

    let custom_100: Vec<(String, f32)> = (0..100)
        .map(|i| {
            (
                format!("自定义{i}"),
                if i == 0 { f32::NAN } else { i as f32 },
            )
        })
        .collect();

    for (score_val, bigram_val) in [
        (f32::MAX, f32::MAX),
        (-f32::MAX, -f32::MAX),
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::NEG_INFINITY),
    ] {
        let port = HostileHabitPort {
            score_val,
            bigram_val,
            custom: custom_100.clone(),
            reranker: PersonalRerankerWeights::default(),
        };
        let cands = dec.decode("nihao", &lex, &port, &default_ctx());
        assert!(!cands.is_empty());
        assert!(
            cands.iter().all(|c| c.score.is_finite()),
            "hostile HabitMemoryPort ({score_val}, {bigram_val}) poisoned scores: {:?}",
            cands.iter().find(|c| !c.score.is_finite())
        );
    }
}

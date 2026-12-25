use chime_lexicon::CompiledDict;

use super::*;

#[test]
fn retrieves_lifetime_personal_entities_for_exact_and_near_homophones() {
    let index = PhoneticMemoryIndex::from_terms([
        "瘦金体",
        "上下文",
        "基座",
        "异体字",
        "苹方",
        "北宋徽宗",
        "无关专名",
    ]);

    let draft = "哪怕离现在的圣下门很远，就像受精体，北宋徽宗皇帝的那个受精体，还有机作字体。";
    let hits = index.retrieve_for_draft(draft, 6);
    assert!(
        hits.contains(&"瘦金体".to_string()),
        "expected 瘦金体 in {hits:?}"
    );
    assert!(
        hits.contains(&"基座".to_string()),
        "expected 基座 in {hits:?}"
    );
    assert!(
        hits.contains(&"上下文".to_string()),
        "expected 上下文 in {hits:?}"
    );
    assert!(
        !hits.contains(&"无关专名".to_string()),
        "unrelated term should not match: {hits:?}"
    );
    // Live flight-recorder #83: unrelated 3-char phrase `先等我` (`xian den wo`) must NOT
    // falsely match `天生我` (`tian sen wo`) since `x<->t` and `d<->s` are non-confusable!
    let idx83 = PhoneticMemoryIndex::from_terms(["先等我", "上下文"]);
    assert!(
        idx83.retrieve_for_draft("天生我材必有用。", 6).is_empty(),
        "先等我 must not match 天生我"
    );
    assert!(
        !hits.contains(&"北宋徽宗".to_string()),
        "already exact surface in draft should not waste a hit slot: {hits:?}"
    );
}

#[test]
fn skips_non_matching_biology_context_when_unrelated() {
    let index = PhoneticMemoryIndex::from_terms(["瘦金体", "上下文"]);
    let hits = index.retrieve_for_draft("今天天气真不错，我们去公园散步吧。", 6);
    assert!(hits.is_empty(), "expected no hits, got {hits:?}");
}

#[test]
#[allow(clippy::expect_used)]
fn pack_dict_rag_recovers_mao_poem_and_xiehouyu_via_zero_copy_mmap() {
    use chime_lexicon::{CompiledDictBuilder, Lexicon};

    let dir = tempfile::tempdir().expect("tempdir");
    let dict_path = dir.path().join("pack.imedict");
    let mut lex = Lexicon::new();
    assert!(lex.insert_pinyin_word(
        "我失骄杨君失柳",
        "wo shi jiao yang jun shi liu",
        -2.45,
        false
    ));
    lex.insert_continuation("我失骄杨君失柳", "杨柳轻飏直上重霄九");
    assert!(lex.insert_pinyin_word("和尚打伞", "he shang da san", -2.85, false));
    lex.insert_continuation("和尚打伞", "——无法无天");
    assert!(lex.insert_pinyin_word(
        "问君能有几多愁",
        "wen jun neng you ji duo chou",
        -2.45,
        false
    ));
    lex.insert_continuation("问君能有几多愁", "？恰似一江春水向东流");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&dict_path)
        .expect("write pack dict");

    let rag = PackDictRag::from_paths(&[&dict_path]);
    assert!(!rag.is_empty());

    let hits = rag.retrieve_for_draft("我是焦杨，军是柳，杨柳青杨，直上重霄。", 4);
    assert_eq!(
        hits,
        vec![
            "我失骄杨君失柳".to_string(),
            "杨柳轻飏直上重霄九".to_string()
        ],
        "expected full poem couplet recovery, got {hits:?}"
    );

    let xhits = rag.retrieve_for_draft("这人简直是和尚打散，胡法无天。", 4);
    assert_eq!(
        xhits,
        vec!["和尚打伞".to_string(), "无法无天".to_string()],
        "expected xiehouyu recovery, got {xhits:?}"
    );

    let clean = rag.retrieve_for_draft("今天下午三点在三号会议室开产品评审会。", 4);
    assert!(clean.is_empty(), "expected no hits on prose, got {clean:?}");

    // Exact phonetic repair directly restores both lines of Mao's poem + xiehouyu cleanly.
    assert_eq!(
        rag.apply_exact_phonetic_repairs("我是焦杨，军是柳，杨柳青杨，直上重霄。"),
        "我失骄杨君失柳，杨柳轻飏直上重霄九。"
    );
    assert_eq!(
        rag.apply_exact_phonetic_repairs("这人简直是和尚打散，胡法无天。"),
        "这人简直是和尚打伞，无法无天。"
    );
    assert_eq!(
        rag.apply_exact_phonetic_repairs("今天下午三点在三号会议室开产品评审会。"),
        "今天下午三点在三号会议室开产品评审会。"
    );
    // Live flight-recorder #96: keyboard Tab continuation `？恰似一江春水向东流` must NEVER
    // inject leading `？` into `rag_terms` or produce double punctuation `，？`!
    let li_yu_hits = rag.retrieve_for_draft("问君能有几多愁，恰似一江春水向东流。", 4);
    assert!(
        li_yu_hits.is_empty(),
        "exact-match couplet must not leak `？`-prefixed rag_terms: {li_yu_hits:?}"
    );
    assert_eq!(
        rag.apply_exact_phonetic_repairs("问君能有几多愁，恰似一江春水向东流。"),
        "问君能有几多愁？恰似一江春水向东流。"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn unified_bilingual_phonetic_rag_matches_cross_lingual_and_rejects_distractors() {
    let idx = PhoneticMemoryIndex::from_terms([
        "4-bit",
        "8-bit",
        "Hydrogen",
        "Fn",
        "worktree",
        "Gemini",
        "瘦金体",
    ]);
    // Cross-lingual Mandarin digit + consonant skeleton (`四比特` -> `4-bit`, `八比特` ->
    // `8-bit`) works automatically without any word-specific rules!
    let h_4bit = idx.retrieve_for_draft("通过四比特进行 training 可以吗？", 6);
    assert_eq!(h_4bit, vec!["4-bit".to_string()]);

    let h_8bit = idx.retrieve_for_draft("用八比特量化音频编码器。", 6);
    assert_eq!(h_8bit, vec!["8-bit".to_string()]);

    // Flight-recorder #131/#132: `4-bit` and `Fn` MUST NOT fire on `三点八` or `Flash`, while
    // `Gemini` (lexical) and `Hydrogen` (Metaphone skeleton `hdrjn` <-> `Hydrgen` / `Hyperion`)
    // match cleanly without false positives!
    let h_gem = idx.retrieve_for_draft(
        "呃，Gemini 4，Hyperion和，呃，三点八，Flash，的价格差别多少。",
        6,
    );
    assert!(h_gem.contains(&"Gemini".to_string()), "got {h_gem:?}");
    assert!(h_gem.contains(&"Hydrogen".to_string()), "got {h_gem:?}");
    assert!(!h_gem.contains(&"4-bit".to_string()), "got {h_gem:?}");
    assert!(!h_gem.contains(&"Fn".to_string()), "got {h_gem:?}");

    let h_hyd = idx.retrieve_for_draft("我说的是 Gemini 4 Hydrgen 和 3.8 Flash。", 6);
    assert!(h_hyd.contains(&"Hydrogen".to_string()), "got {h_hyd:?}");
    assert!(!h_hyd.contains(&"4-bit".to_string()), "got {h_hyd:?}");

    // Short key code (`F1 -> Fn`) and spaced compound (`work tree -> worktree`) both work.
    assert_eq!(
        idx.retrieve_for_draft("不对，不是F1，是Fn。", 6),
        vec!["Fn".to_string()]
    );
    assert_eq!(
        idx.retrieve_for_draft("这个 work tree 是不是可以删掉了？", 6),
        vec!["worktree".to_string()]
    );

    // Flight-recorder #135: voicing-folded Damerau-Levenshtein recovers `postmortem` from
    // `postmodern` (`bstmtrn` <-> `bstmrtm`, dist 2) while rejecting unrelated words.
    let pm_idx = PhoneticMemoryIndex::from_terms(["postmortem", "Hydrogen", "4-bit"]);
    assert_eq!(
        pm_idx.retrieve_for_draft("而写一个 postmodern。", 4),
        vec!["postmortem".to_string()]
    );
    assert_eq!(
        pm_idx.retrieve_for_draft("Hardware problem today.", 4),
        Vec::<String>::new()
    );

    // Flight-recorder #142: 2-char Mandarin medial-glide near-phonetic retrieval recovers
    // `颜楷` from `圆凯` (`yuan kai` <-> `yan kai`) while rejecting coda drops (`手机` !->
    // `瘦金`) and unrelated initial mismatches (`打开` !-> `颜楷`).
    let font_idx = PhoneticMemoryIndex::from_terms(["颜楷", "瘦金", "汉隶"]);
    let font_hits = font_idx.retrieve_for_draft("另外这个受精圆凯兰亭行凯。", 4);
    assert!(font_hits.contains(&"瘦金".to_string()), "got {font_hits:?}");
    assert!(font_hits.contains(&"颜楷".to_string()), "got {font_hits:?}");
    assert!(
        font_idx
            .retrieve_for_draft("打开我的手机看看。", 4)
            .is_empty(),
        "must reject coda-drop (`手机` !-> `瘦金`) and onset mismatch (`打开` !-> `颜楷`)"
    );

    // Flight-recorder #264 / #321: clause-bounded cross-lingual Mandarin consonant-skeleton
    // recall (`第八个` `tbk` -> `debug` `tbk`, `克莱德` `klt` -> `Clade` `klt`) and vowel-rich
    // exact-skeleton recall (`Laria` / `Learia` -> `Lyria`), without bridging punctuation or
    // firing on ordinary prose!
    let dev_idx = PhoneticMemoryIndex::from_terms(["debug", "Clade", "Lyria", "commit"]);
    assert_eq!(
        dev_idx.retrieve_for_draft("你查看一下第八个，看看是怎么回事儿。", 4),
        vec!["debug".to_string()]
    );
    assert_eq!(
        dev_idx.retrieve_for_draft("把这个文档写到克莱德里面。", 4),
        vec!["Clade".to_string()]
    );
    assert_eq!(
        dev_idx.retrieve_for_draft("目前使用 Laria 3.5 去生成音乐。", 4),
        vec!["Lyria".to_string()]
    );
    assert_eq!(
        dev_idx.retrieve_for_draft("目前使用 Learia 3.5 去生成音乐。", 4),
        vec!["Lyria".to_string()]
    );
    assert!(
        dev_idx
            .retrieve_for_draft("今天天气真不错，我们去公园散步吧。", 4)
            .is_empty(),
        "ordinary prose must not falsely recall English dev terms"
    );
    assert!(
        dev_idx
            .retrieve_for_draft("等一下，吧，个头很大。", 4)
            .is_empty(),
        "cross-lingual window must never bridge across punctuation (`等，吧，个` !-> `debug`)"
    );

    // Flight-recorder #404 / #405: pure-acoustic Pass 1 emits `a一百` instead of `A100`;
    // Pass 2 Phonetic RAG must recall ONLY `A100` (zero leak from unrelated screen terms
    // `G5, GPU, agents, agents.md, clade, session`) and never fire on English article `a`.
    let gpu_idx = PhoneticMemoryIndex::from_terms([
        "A100",
        "G5",
        "GPU",
        "agents",
        "agents.md",
        "clade",
        "session",
        "M4",
    ]);
    assert_eq!(
        gpu_idx.retrieve_for_draft("a一百如果开始训练，那还用得着这个吗？", 6),
        vec!["A100".to_string()]
    );
    assert_eq!(
        gpu_idx.retrieve_for_draft("g五和m四芯片性能对比", 6),
        vec!["G5".to_string(), "M4".to_string()]
    );
    assert!(
        gpu_idx
            .retrieve_for_draft("this is a test sentence", 6)
            .is_empty(),
        "bare English article `a` must never falsely trigger `A100`"
    );
    // Flight-recorder #424: common Chinese function-word span `可能把` (`klb`) must never
    // falsely recall `Colab` (`klb`).
    let colab_idx = PhoneticMemoryIndex::from_terms(["Colab", "Collab", "ML"]);
    assert_eq!(
        colab_idx.retrieve_for_draft("第二句我可能把ML说成L M。", 6),
        vec!["ML".to_string()]
    );

    // Flight-recorder #689: 1-dropped-syllable subsequence match & deterministic repair
    // (`地性原理` -> `第一性原理`).
    let principle_idx = PhoneticMemoryIndex::from_terms(["第一性原理", "中文字体"]);
    assert_eq!(
        principle_idx.retrieve_for_draft("从地性原理来重新设计", 4),
        vec!["第一性原理".to_string()]
    );
    assert_eq!(
        principle_idx.apply_dropped_syllable_entity_repairs("从地性原理来重新设计"),
        "从第一性原理来重新设计"
    );
    // Flight-recorder #762: ordinary 3-char slice `种问题` in `这种问题` must NEVER be
    // corrupted into 4-char `中文字体`!
    assert_eq!(
        principle_idx.apply_dropped_syllable_entity_repairs("像这种问题的话该怎么处理呢？"),
        "像这种问题的话该怎么处理呢？"
    );

    // Flight-recorder #754 / #760: `识别的` (`si|b|t`) must NOT recall `4-bit`, and ordinary
    // English words (`at`, `let's`, `p.m.`, `protocol`) must NOT recall 2-letter acronyms.
    let strict_idx = PhoneticMemoryIndex::from_terms(["4-bit", "AI", "PR", "LE", "ML", "PM", "PT"]);
    assert_eq!(
        strict_idx.retrieve_for_draft("识别的时候总是cannap。", 6),
        Vec::<String>::new()
    );
    assert_eq!(
        strict_idx.retrieve_for_draft("let's have a meeting tomorrow afternoon at 4 p.m.", 6),
        Vec::<String>::new()
    );
    assert_eq!(
        strict_idx.retrieve_for_draft("另外我想challenge一下现在的这个protocol", 6),
        Vec::<String>::new()
    );

    // Flight-recorder #734 / #736 / #752 / #773 / #784 / #785: deterministic Pass 2 English
    // OOV & multi-word split entity repair (`C NAPS`/`Z Maps`/`Cinaps` -> `Synapse`,
    // `To B F M`/`To be FM` -> `ToBFM`, `Ligang`/`Ligan` -> `ligand`, `Phlour` -> `Fluor`,
    // `Cilera`/`Celia` -> `Cilia`).
    let tech_idx =
        PhoneticMemoryIndex::from_terms(["Synapse", "Capsid", "Fluor", "Cilia", "ligand", "ToBFM"]);
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("Cinaps还有什么需要去做的事情呢？", None),
        "Synapse还有什么需要去做的事情呢？"
    );
    assert_eq!(
        tech_idx
            .apply_english_oov_entity_repairs("我现在自己的C NAPS和CILA，它的处理怎么样？", None),
        "我现在自己的Synapse和Cilia，它的处理怎么样？"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("Z Maps还是没有被正确的处理。", None),
        "Synapse还是没有被正确的处理。"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("我说To be FM，你看To B F M怎么样？", None),
        "我说ToBFM，你看ToBFM怎么样？"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("我们想做到Cnaps里面去。", None),
        "我们想做到Synapse里面去。"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("西利亚现在是个什么样的状态？", None),
        "Cilia现在是个什么样的状态？"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("在Ligang的下面", None),
        "在ligand的下面"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("在Ligan的下面", None),
        "在ligand的下面"
    );
    assert_eq!(
        tech_idx.apply_english_oov_entity_repairs("另外，Phlour应用还没有注册到Cilera里面。", None),
        "另外，Fluor应用还没有注册到Cilia里面。"
    );
}

#[test]
fn rfc119_preserves_canonical_casing_and_blocks_h100_hijack() {
    // Flight-recorder #2750 / #2532: lowercase terminal/path terms (`mailflow`, `chime`)
    // MUST NEVER downgrade already capitalized entities (`Mailflow`, `Chime`).
    let lower_only = PhoneticMemoryIndex::from_terms(["mailflow", "chime"]);
    assert_eq!(
        lower_only.apply_english_oov_entity_repairs("我们看一下Mailflow和Chime的状态。", None),
        "我们看一下Mailflow和Chime的状态。"
    );

    // When both lowercase and canonical capitalized forms appear, canonical casing wins
    // regardless of insertion order.
    let merged = PhoneticMemoryIndex::from_terms(["mailflow", "Mailflow", "pytorch", "PyTorch"]);
    assert_eq!(
        merged.apply_english_oov_entity_repairs("帮我看看mailflow和pytorch。", None),
        "帮我看看Mailflow和PyTorch。"
    );

    // Flight-recorder #2536 / #2746: `H100` in memory must NOT match `HiQ五.5` or `Hiku五点五`,
    // while still matching genuine `H100` / `H800` / `H一百`.
    let gpu_idx = PhoneticMemoryIndex::from_terms(["H100", "A100", "Haiku"]);
    let hiq_hits = gpu_idx.retrieve_for_draft("使用LLM的地方，它可以使用HiQ五.5。", 6);
    assert!(
        !hiq_hits.iter().any(|t| t == "H100"),
        "H100 must not hijack HiQ五.5: {hiq_hits:?}"
    );
    let h100_hits = gpu_idx.retrieve_for_draft("这台机器是H一百的显卡", 6);
    assert!(
        h100_hits.iter().any(|t| t == "H100"),
        "H一百 should still recall H100: {h100_hits:?}"
    );
}

#[test]
#[allow(clippy::expect_used)]
fn rfc119_pack_dict_rag_indexes_bilingual_tech_pack_entries() {
    let mut lex = chime_lexicon::Lexicon::new();
    lex.insert_english_term("PyTorch", -2.90, true);
    lex.insert_english_term("Haiku", -2.95, true);
    lex.insert_english_term("GitHub", -2.85, true);
    lex.insert_english_term("vLLM", -3.00, true);
    lex.insert_english_term("favicon", -3.10, true);
    assert!(lex.insert_pinyin_word("零拷贝", "ling kao bei", -3.10, true));

    let mut en_base = chime_lexicon::Lexicon::new();
    en_base.insert_english_term("social", -5.5, false);
    en_base.insert_english_term("github", -6.0, true);

    let dir = tempfile::tempdir().expect("tempdir");
    let pack_path = dir.path().join("tech.imedict");
    let en_path = dir.path().join("core.imedict");
    chime_lexicon::CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .expect("write tech pack");
    chime_lexicon::CompiledDictBuilder::from_lexicon(&en_base)
        .write_to_file(&en_path)
        .expect("write en base");

    let rag = PackDictRag::from_paths(&[&pack_path]);
    let en_dict = CompiledDict::open_mmap(&en_path).expect("open en base");

    // Top hotword seeds expose tech terms for Pass-1 HotwordBiasTrie.
    assert!(rag.hotword_seed_terms().iter().any(|t| t == "PyTorch"));
    assert!(rag.hotword_seed_terms().iter().any(|t| t == "Haiku"));

    // Bilingual RAG retrieves English & short CJK tech slips.
    let hits = rag.retrieve_for_draft("我用PITOTCH和Hiku测试了零靠背和gitup。", 8);
    assert!(hits.iter().any(|t| t == "PyTorch"), "hits={hits:?}");
    assert!(hits.iter().any(|t| t == "Haiku"), "hits={hits:?}");
    assert!(hits.iter().any(|t| t == "零拷贝"), "hits={hits:?}");
    assert!(hits.iter().any(|t| t == "GitHub"), "hits={hits:?}");

    // Strict OOV repair fixes `PITOTCH -> PyTorch`, `gitup -> GitHub`, `Hiku -> Haiku`
    // without touching common English word `social`.
    let fixed = rag.apply_domain_oov_repairs(
        "PITOTCH和Hiku在gitup上做一个很轻的social应用。",
        Some(&en_dict),
    );
    assert!(fixed.contains("PyTorch"), "fixed={fixed}");
    assert!(fixed.contains("Haiku"), "fixed={fixed}");
    assert!(fixed.contains("GitHub"), "fixed={fixed}");
    assert!(fixed.contains("social"), "fixed={fixed}");

    // Flight-recorder #2885 regressions:
    // 1. `"Rust AI"` must NEVER lose `"AI"` via acronym-ending split collapse.
    let rust_idx = PhoneticMemoryIndex::from_terms(["Rust", "ToBFM"]);
    assert_eq!(
        rust_idx.apply_english_oov_entity_repairs("语音说出Rust AI工具名和To be FM。", None),
        "语音说出Rust AI工具名和ToBFM。"
    );
    // 2. 4-letter niche pack entry `Pdoc` must NEVER hijack 5-letter ASR slip `Pitoc`.
    let mut pdoc_lex = chime_lexicon::Lexicon::new();
    pdoc_lex.insert_english_term("Pdoc", -3.20, true);
    let pdoc_path = dir.path().join("pdoc.imedict");
    chime_lexicon::CompiledDictBuilder::from_lexicon(&pdoc_lex)
        .write_to_file(&pdoc_path)
        .expect("write pdoc pack");
    let pdoc_rag = PackDictRag::from_paths(&[&pdoc_path]);
    assert_eq!(
        pdoc_rag.apply_domain_oov_repairs("比如说Pitoc和Qwen", Some(&en_dict)),
        "比如说Pitoc和Qwen"
    );
}

#[test]
#[allow(clippy::expect_used)]
fn rfc121_personal_confusion_graph_enforces_two_tier_safety() {
    let mut en_base = chime_lexicon::Lexicon::new();
    en_base.insert_english_term("time", -4.2, false);
    let dir = tempfile::tempdir().expect("tempdir");
    let en_path = dir.path().join("en.imedict");
    chime_lexicon::CompiledDictBuilder::from_lexicon(&en_base)
        .write_to_file(&en_path)
        .expect("write en");
    let en_dict = CompiledDict::open_mmap(&en_path).expect("open en");

    let parsed = parse_confusions_control_line(
        "哭得=>CUDA=>2 | F C=>RFC=>2 | Get Up=>GitHub=>2 | Pitoc=>PyTorch=>2 | Time=>Chime=>3 | \
         LAI=>CLI=>1",
    );
    let graph = PersonalConfusionGraph::from_entries(parsed);

    // Tier-1 soft RAG & hotword seeding triggers at `confirm_count >= 1` (including `Time` &
    // `LAI`).
    let ctx = graph.retrieve_ctx_for_draft("用Time和LAI测试Get Up和哭得", 8);
    assert!(ctx.iter().any(|t| t == "Chime"), "ctx={ctx:?}");
    assert!(ctx.iter().any(|t| t == "CLI"), "ctx={ctx:?}");
    assert!(ctx.iter().any(|t| t == "GitHub"), "ctx={ctx:?}");
    assert!(ctx.iter().any(|t| t == "CUDA"), "ctx={ctx:?}");

    // Tier-2 deterministic direct repair fixes `confirm >= 2` OOV/multi-token/CJK slips
    // while NEVER blindly overwriting common English `Time` or `confirm == 1` `LAI`.
    let repaired = graph.apply_direct_repairs(
        "启动这个F C，在Get Up上用Pitoc跑哭得，看看next time和LAI。",
        Some(&en_dict),
    );
    assert_eq!(
        repaired,
        "启动这个RFC，在GitHub上用PyTorch跑CUDA，看看next time和LAI。"
    );

    // Template rule `face <n> => phase <n>` generalizes across English/Arabic/CJK numerals
    // (`face one`, `Face Two`, `Face六到Face八`) while strictly preserving `Hugging Face` and
    // `Face ID`.
    let tpl_graph = PersonalConfusionGraph::from_entries(parse_confusions_control_line(
        "face <n>=>phase <n>=>2",
    ));
    let tpl_fixed = tpl_graph.apply_direct_repairs(
        "先做face one和Face Two，再从Face六到Face八都做，模型放Hugging Face，App加Face ID。",
        Some(&en_dict),
    );
    assert_eq!(
        tpl_fixed,
        "先做phase 1和phase 2，再从phase 6到phase 8都做，模型放Hugging Face，App加Face ID。"
    );

    // Same-session live phrase recall (`phase 1` in live memory) rescues `face one`/`Face Two`
    // immediately without touching `Hugging Face` or `Face ID`.
    let sess_idx = PhoneticMemoryIndex::from_terms(["phase 1", "phase 2"]);
    assert_eq!(
        sess_idx.apply_english_oov_entity_repairs(
            "启动face one和Face Two，权重放到Hugging Face，需要Face ID。",
            Some(&en_dict),
        ),
        "启动phase 1和phase 2，权重放到Hugging Face，需要Face ID。"
    );
}

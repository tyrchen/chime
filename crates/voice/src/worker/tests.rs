use std::{
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

use chime_lexicon::CompiledDict;

use super::{
    deliver::{
        DeliveryPipeline, PrepolishState, dir_supports_unified_polish, format_only_keep_text,
        is_partial_replace_prefix, is_safe_replace_prev, parse_replace_output,
        repair_doubled_letter_english_typos, resolve_prepolished_prefix,
        should_skip_pass2_high_confidence, split_completed_sentences, stitch_polished_segments,
    },
    preview::{
        STREAM_PREVIEW_INTERVAL, STREAM_PREVIEW_INTERVAL_LONG, STREAM_PREVIEW_INTERVAL_MEDIUM,
        STREAM_PREVIEW_INTERVAL_VERY_LONG, effective_min_new_samples, effective_preview_interval,
        ends_with_terminal_sentence_punct, preview_gpu_cooldown, should_trigger_streaming_preview,
        trailing_silence_samples_from_tail,
    },
    prompt_cache::{WorkerPromptCache, parse_prompt_payload, split_bias_and_memory},
    utterance::ActiveUtterance,
    *,
};
use crate::{
    VoiceOutputStyle,
    mel::SAMPLE_RATE,
    postprocess::strip_residual_en_hesitations,
    worker_guards::{
        DeliverAction, has_appended_prev_leak, is_valid_rewrite_action, parse_deliver_output,
        should_allow_noop,
    },
};

#[test]
fn effective_prompt_formats_prev_and_bias_cleanly() {
    let mut cache = WorkerPromptCache::default();
    let utt = ActiveUtterance::new(
        1,
        "基座, Fn",
        "一直摁住F1的。",
        true,
        VoiceOutputStyle::WrittenPolish,
        60,
        &mut cache,
    );
    assert_eq!(
        utt.effective_prompt(true),
        "mode: written\nprev: 一直摁住F1的。\n基座, Fn"
    );
    assert_eq!(
        DeliveryPipeline::NativeWritten.pass1_postprocess_style(),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        DeliveryPipeline::LegacyRule(VoiceOutputStyle::LightClean).pass1_postprocess_style(),
        VoiceOutputStyle::LightClean
    );
    assert!(utt.allows_replace(true));
    assert!(!utt.allows_replace(false));

    // Second utterance with identical prompt reuses cached Arc<PhoneticMemoryIndex> &
    // Arc<PackDictRag>!
    let utt2 = ActiveUtterance::new(
        2,
        "基座, Fn",
        "",
        true,
        VoiceOutputStyle::WrittenPolish,
        60,
        &mut cache,
    );
    assert!(Arc::ptr_eq(&utt.phonetic_memory, &utt2.phonetic_memory));
    assert!(Arc::ptr_eq(&utt.pack_rag, &utt2.pack_rag));
}

#[test]
fn parse_replace_output_respects_safety_guard() {
    assert_eq!(
        parse_replace_output("[REPLACE]基座字体。", true),
        (true, "基座字体。")
    );
    assert_eq!(parse_replace_output("[REPLACE]", true), (true, ""));
    // Safety invariant: when `allow_replace == false`, never emit `replace_prev = true`!
    assert_eq!(
        parse_replace_output("[REPLACE]基座字体。", false),
        (false, "基座字体。")
    );
    assert_eq!(
        parse_replace_output("正常续说下一句。", true),
        (false, "正常续说下一句。")
    );
    assert!(is_partial_replace_prefix("[REP"));
    assert!(!is_partial_replace_prefix("[REPLACE]"));
    assert!(!is_partial_replace_prefix("正常"));
}

#[test]
fn parse_deliver_output_handles_mece_three_actions_and_safety_guard() {
    assert_eq!(
        parse_deliver_output("[APPEND]假设我们不想去吃饭，那该怎么办？", true),
        DeliverAction::Append("假设我们不想去吃饭，那该怎么办？")
    );
    assert_eq!(
        parse_deliver_output("[REWRITE]今天先看架构。明天下午四点测发版。", true),
        DeliverAction::Rewrite("今天先看架构。明天下午四点测发版。")
    );
    assert_eq!(
        parse_deliver_output("[REWRITE]", true),
        DeliverAction::Rewrite("")
    );
    assert_eq!(
        parse_deliver_output("[REWRITE]基座字体。", false),
        DeliverAction::Append("基座字体。")
    );
    assert_eq!(parse_deliver_output("[NOOP]", true), DeliverAction::Noop);
    // Live flight-recorder #74: BPE-truncated `[APP]` before `app的话...` must never leak.
    assert_eq!(
        parse_deliver_output("[APP]app的话有一个问题就是", true),
        DeliverAction::Append("app的话有一个问题就是")
    );
    assert_eq!(
        parse_deliver_output("[REW]改成这个版本。", true),
        DeliverAction::Rewrite("改成这个版本。")
    );
    assert_eq!(
        parse_deliver_output("[REW]改成这个版本。", false),
        DeliverAction::Append("改成这个版本。")
    );
    assert_eq!(parse_deliver_output("[NOOP", true), DeliverAction::Noop);
    // Ordinary bracketed text unrelated to protocol prefixes must remain untouched.
    assert_eq!(
        parse_deliver_output("[TODO]后面再优化。", true),
        DeliverAction::Append("[TODO]后面再优化。")
    );
    // Pass 2 `terms:` comes strictly from unified `PhoneticMemoryIndex` RAG hits — zero
    // unfiltered bypasses for either CJK or ASCII terms.
    assert_eq!(
        build_deliver_system_prompt_with_rag(&["Fn".to_string()], "机作字体。"),
        "mode: deliver\nterms: Fn\nprev: 机作字体。"
    );
    assert_eq!(
        build_deliver_system_prompt_with_rag(
            &[
                "瘦金体".to_string(),
                "上下文".to_string(),
                "Gemini".to_string()
            ],
            ""
        ),
        "mode: deliver\nterms: 瘦金体, 上下文, Gemini"
    );
    assert_eq!(
        build_deliver_system_prompt_with_rag(&[], "机作字体。"),
        "mode: deliver\nprev: 机作字体。"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn noop_anti_swallow_guard_and_residual_hygiene_work() {
    // Only empty / pure hesitation grunts permit `[NOOP]`; semantic cancel phrases are NEVER
    // swallowed because flight-recorder audit (N=763) showed 0/15 true positives and 15/15
    // false swallows on normal sentences.
    assert!(should_allow_noop(""));
    assert!(should_allow_noop("呃，嗯。"));
    assert!(should_allow_noop("um, uh..."));
    assert!(!should_allow_noop("呃……算了没事"));
    assert!(!should_allow_noop("不用写了"));
    assert!(!should_allow_noop("还是先不做了。"));
    assert!(!should_allow_noop("那这些可以都删掉了。"));
    assert!(!should_allow_noop("No."));
    // Flight-recorder #176-#178: short substantive words (`大样`, `好的`, `ok`) MUST NEVER be
    // swallowed as `[NOOP]`.
    assert!(!should_allow_noop("大样。"));
    assert!(!should_allow_noop("好的。"));
    assert!(!should_allow_noop("ok"));
    // Substantive sentences must NEVER be silently swallowed by a stray `[NOOP]`.
    assert!(!should_allow_noop(
        "能讲一下现在过去几个小时里面输入法的整体改进吗？"
    ));
    assert!(!should_allow_noop("我觉得这个方案整体非常合理。"));
    // Flight-recorder #750: CJK-adjacent English hesitation (`然后um, ...`) is stripped
    // cleanly.
    assert_eq!(
        strip_residual_en_hesitations("然后um, ranging service"),
        "然后 ranging service"
    );
    assert_eq!(
        strip_residual_en_hesitations("medium, summary, aluminum"),
        "medium, summary, aluminum"
    );
    // Flight-recorder #135: Pass 2 stutter deduplication (`A，A，A -> A`) keeps 100% of unique
    // substantive content and must NEVER be falsely rejected as append truncation!
    assert!(!is_severe_append_truncation(
        "而写一个 postmodern，postmodern，postmodern。",
        "而写一个 postmodern。"
    ));

    // Live flight-recorder regression guards (#4, #5, #6, #8, #9):
    // 1. Anti-truncation guard catches Pass 2 dropping 80% of #8 and 60% of #5.
    assert!(is_severe_append_truncation(
        "你也看一下飞行记录仪，呃，就是我后面说的这句话，呃，他是被吞掉了，呃，那个，\
         但是最后的这句，呃，然后我又重说了一遍。",
        "你也看一下飞行记录仪。"
    ));
    assert!(is_severe_append_truncation(
        "呃，是，整错了，呃，中间有这个虽然质量很高，但是，呃，就这个但是，\
         后面的这个逗句号是错的。",
        "中间有这个虽然质量很高但是。"
    ));
    assert!(!is_severe_append_truncation(
        "呃，我觉得这个方案整体非常合理。",
        "我觉得这个方案整体非常合理。"
    ));
    // Whole-sentence deletion guard (#15): Pass 2 dropped leading question
    // `你觉得这个方向如何？` before `呃，好好点评一下……` despite 64% overall char retention and
    // zero contradiction cue!
    assert!(is_severe_append_truncation(
        "你觉得这个方向如何？呃，好好点评一下，就是目前打算做的事情。",
        "好好点评一下，就是目前打算做的事情。"
    ));
    // Genuine explicit contradiction restart MUST still be permitted.
    assert!(!is_severe_append_truncation(
        "明天下午三点开会。不对，改成明天下午四点半开会。",
        "明天下午四点半开会。"
    ));
    // Self-correction tail swallow guard (#29): Pass 2 kept the pre-correction clause
    // `吞数字，那接下来我会。` and prematurely hit EOS, swallowing
    // `不对，我不知道它会不会吞文字。`!
    assert!(is_severe_append_truncation(
        "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
         我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
        "我现在在测试Wave \
         9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会去吞数字，那接下来我会。"
    ));
    // Proper in-place self-correction preserving the corrected tail `文字` MUST pass.
    assert!(!is_severe_append_truncation(
        "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
         我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
        "我现在在测试Wave 9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会吞文字。"
    ));
    // Premature-EOS trailing-clause swallow guard (#52): Pass 2 kept 88% of the sentence
    // (`...让 GPU 能够。`) yet silently swallowed `去干那些，有高价值的事情。` after `, 呃,`.
    assert!(is_severe_append_truncation(
        "还是那句话，如果说你有一个想法要在 GPU \
         上去，去做，呃，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，然后，\
         关键是要从里面能够学习到，呃，这条路是否通，是否可以 double \
         down，还是，呃，要换一条路，呃，就，总之不要让 GPU 现着，让 GPU \
         能够，呃，去干那些，有高价值的事情。",
        "还是那句话，如果说你有一个想法要在 GPU \
         上去，去做，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，\
         关键是要从里面能够学习到，这条路是否通，是否可以 double down，还是要换一条路，总之不要让 \
         GPU 现着，让 GPU 能够。"
    ));
    // Mode-K character / bilingual gloss elision at the end MUST remain permitted!
    assert!(!is_severe_append_truncation(
        "我认可现在的这个风格骨架，按照你的说法来做，骨头的骨架子的架。",
        "我认可现在的这个风格骨架，按照你的说法来做。"
    ));
    assert!(!is_severe_append_truncation(
        "先把这个Walk Tree合到Maing下面，然后开一个新的Walk Tree，Work，工作的那个Work。",
        "先把这个worktree合到main下面，然后开一个新的worktree。"
    ));
    // Live flight-recorder #73: Wave 10 natively elided the entire standalone Mode-K gloss
    // sentence `骨架的，呃，那两个字是骨头的骨和架构的架。`; Rule 1 & Rule 4 must NOT revert
    // it!
    assert!(!is_severe_append_truncation(
        "但是如果你看这个骨架的话，它已经没有那种神韵了。骨架的，呃，\
         那两个字是骨头的骨和架构的架。",
        "但是如果你看这个骨架的话，它已经没有那种神韵了。"
    ));

    // 2. Anti-false-`[REWRITE]` guard rejects #9 (`body == prev`) & #6 (comment about `prev`),
    //    while allowing genuine homophone/slot rewrites (`F1 -> Fn`).
    assert!(!is_valid_rewrite_action(
        "你也看一下飞行记录仪。",
        "这几句都有严重的被吞掉的情况。",
        "你也看一下飞行记录仪。"
    ));
    assert!(!is_valid_rewrite_action(
        "中间有这个虽然质量很高但是。",
        "但是后面的这个句号是错的。",
        "但是后面的这个句号是错的。"
    ));
    assert!(is_valid_rewrite_action(
        "因为我们在说话的时候是一直摁住F1的。",
        "不对，是Fn。",
        "因为我们在说话的时候是一直摁住Fn的。"
    ));
    // Prompt-echo `[REWRITE]` hallucination guard (#64): only `越好` (2/9 = 22%) came from
    // `prev ∪ draft`, while `瘦金体/似乎/全跑` were fabricated from unrelated `terms:`.
    assert!(!is_valid_rewrite_action(
        "详细越好。",
        "越详细越好。",
        "瘦金体。似乎。全跑。越好。"
    ));
    // Short unprompted `[REWRITE]` hallucination guard (#185): `prev="大样。"`,
    // `draft="小样。"` fabricated `这` and dropped `小` without any repair cue.
    assert!(!is_valid_rewrite_action("大样。", "小样。", "这样。"));
    // Explicit short `[REWRITE]` (`prev="大样。"`, `draft="不对，是小样。"`, `body="小样。"`)
    // passes.
    assert!(is_valid_rewrite_action(
        "大样。",
        "不对，是小样。",
        "小样。"
    ));

    // 2b. `[APPEND]` `prev_commit`-leak boundary guard (#139, #143, #144): Pass 2 chose
    // `[APPEND]` yet echoed `prev_commit` verbatim or mis-tagged a rewrite as `[APPEND]`.
    assert!(has_appended_prev_leak(
        "另外，出字体的话，之前已经讲过了要出一万两千字的那个版本。\
         我觉得至少要先做到这个九千多字的可能还不够。",
        "要出氢键体先出受精体然后掩开。",
        "要出瘦金体先出瘦金体然后掩开。之前已经讲过了要出一万两千字的那个版本。\
         我觉得至少要先做到这个九千多字的可能还不够。"
    ));
    assert!(has_appended_prev_leak(
        "现在GPU都有哪些工作在做。\
         另外这个瘦金圆凯兰亭行凯东坡正文颜真卿楷汉隶碑刻这些都给我一个链接我好安装。",
        "楷体字。",
        "现在GPU都有哪些工作在做。\
         另外这个瘦金圆凯兰亭行凯东坡正文颜真卿楷体字碑刻这些都给我一个链接我好安装。"
    ));
    // Short-utterance `prev` leak (Invariant 2).
    assert!(has_appended_prev_leak(
        "明天上午九点。",
        "十点。",
        "明天上午十点。"
    ));
    // Legitimate user repetition of `prev_commit` in `draft` is grounded and MUST pass.
    assert!(!has_appended_prev_leak(
        "今天下午三点开会讨论架构设计，不要迟到。",
        "今天下午三点开会讨论架构设计，记得带方案。",
        "今天下午三点开会讨论架构设计，记得带方案。"
    ));
    // Short shared proper noun from `prev_commit` repaired in `draft` MUST pass.
    assert!(!has_appended_prev_leak(
        "我们来测试Antigravity语音输入法的效果。",
        "刚才那个anti gravity识别对了。",
        "刚才那个Antigravity识别对了。"
    ));

    // 3. Doubled-character 4-bit hallucination guard (#4: `大相径径` -> `大相径庭`).
    assert_eq!(
        repair_doubled_char_hallucination(
            "跟原有的形态已经大相径庭了。",
            "跟原有的形态已经大相径径了。"
        ),
        "跟原有的形态已经大相径庭了。"
    );

    // 4. Stage C impossible adjacent CJK punctuation collapse (`，？` -> `？`, `，。` -> `。`).
    assert_eq!(
        collapse_impossible_double_punctuation(
            "问君能有几多愁，？恰似一江春水向东流，。你说真的？！对……——好的。"
        ),
        "问君能有几多愁？恰似一江春水向东流。你说真的？！对……——好的。"
    );

    // 5. Rolling chunk mid-phrase stitch period hygiene (#32, #20, #4).
    assert_eq!(
        strip_rolling_chunk_mid_phrase_period("我其实并不。"),
        "我其实并不"
    );
    assert_eq!(
        strip_rolling_chunk_mid_phrase_period("然后再根据一款。"),
        "然后再根据一款"
    );
    assert_eq!(
        strip_rolling_chunk_mid_phrase_period("我是真的要说一个中文表达的。"),
        "我是真的要说一个中文表达的"
    );
    assert_eq!(
        strip_rolling_chunk_mid_phrase_period("虽然质量很高，但是。"),
        "虽然质量很高，但是，"
    );
    assert_eq!(
        strip_rolling_chunk_mid_phrase_period("这是一个完整的句子。"),
        "这是一个完整的句子。"
    );

    // `split_bias_and_memory` isolates lifetime `memory:`, `debug_dir:` and `pack_dicts:` from
    // Pass 1 prompt.
    let (pass1, mem, dbg_dir, pack_rag) = split_bias_and_memory(
        "基座, Fn\nmemory: 瘦金体, 上下文, 异体字\ndebug_dir: /tmp/chime-debug",
    );
    assert_eq!(pass1, "基座, Fn");
    assert_eq!(dbg_dir.as_deref(), Some(Path::new("/tmp/chime-debug")));
    assert!(pack_rag.is_empty());
    let hits = mem.retrieve_for_draft("北宋徽宗皇帝的受精体离现在的圣下门很远。", 6);
    assert!(hits.contains(&"瘦金体".to_string()), "hits={hits:?}");
    assert!(hits.contains(&"上下文".to_string()), "hits={hits:?}");

    // Flight-recorder #252: a stray 1-char draft without any repair/delete cue MUST NEVER
    // delete half of `prev` via a pure-truncation `[REWRITE]`, whereas legitimate short
    // entity swaps and explicit delete commands remain allowed.
    assert!(!is_valid_rewrite_action(
        "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
        "看",
        "把前面的那句说错的给回退。"
    ));
    assert!(is_valid_rewrite_action(
        "我用的是大样。",
        "小样",
        "我用的是小样。"
    ));
    assert!(is_valid_rewrite_action(
        "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
        "删掉前半句",
        "把前面的那句说错的给回退。"
    ));
}

#[test]
#[allow(clippy::expect_used)]
fn doubled_letter_english_typo_repair_fixes_improove_without_touching_valid_words() {
    use chime_lexicon::{CompiledDictBuilder, Lexicon};
    let mut lex = Lexicon::new();
    lex.insert_english_term("improve", -5.2, false);
    lex.insert_english_term("commit", -5.8, false);
    lex.insert_english_term("screen", -5.9, false);
    lex.insert_english_term("bellow", -8.5, false);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("en.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .expect("build dict");
    let dict = CompiledDict::open_mmap(&path).expect("open mmap");

    assert_eq!(
        repair_doubled_letter_english_typos("然后可以去improove的。", &dict, &[]),
        "然后可以去improve的。"
    );
    // Valid English words (`commit`, `screen`, `bellow`) and unknown proper nouns
    // (`clickhouse`) MUST remain 100% untouched.
    assert_eq!(
        repair_doubled_letter_english_typos("check commit screen bellow clickhouse", &dict, &[]),
        "check commit screen bellow clickhouse"
    );
}

#[test]
fn adaptive_preview_interval_scales_with_audio_length() {
    assert_eq!(
        effective_preview_interval(SAMPLE_RATE * 2),
        STREAM_PREVIEW_INTERVAL
    );
    assert_eq!(
        effective_preview_interval(SAMPLE_RATE * 6),
        STREAM_PREVIEW_INTERVAL
    );
    assert_eq!(
        effective_preview_interval(SAMPLE_RATE * 8),
        STREAM_PREVIEW_INTERVAL_MEDIUM
    );
    assert_eq!(
        effective_preview_interval(SAMPLE_RATE * 15),
        STREAM_PREVIEW_INTERVAL_LONG
    );
    assert_eq!(
        effective_preview_interval(SAMPLE_RATE * 24),
        STREAM_PREVIEW_INTERVAL_VERY_LONG
    );
    assert!(
        effective_min_new_samples(SAMPLE_RATE * 15) > effective_min_new_samples(SAMPLE_RATE * 2)
    );
    // Short utterances (< 8s) keep a fixed 35ms floor even when GPU is contended.
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 5, Duration::from_millis(240)),
        Duration::from_millis(35)
    );
    // Long utterances (>= 8s) cap GPU duty cycle cleanly.
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 10, Duration::from_millis(20)),
        Duration::from_millis(60)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 10, Duration::from_millis(240)),
        Duration::from_millis(240)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 10, Duration::from_millis(900)),
        Duration::from_millis(480)
    );
}

#[test]
fn issue101_streaming_preview_parks_during_trailing_silence_and_wakes_on_new_speech() {
    // 1. Active speech triggers preview without parking.
    let (run, settled) = should_trigger_streaming_preview(SAMPLE_RATE * 2, 0, 0, 0, None, true);
    assert!(run);
    assert_eq!(settled, None);

    // 2. Speech stops (`0.30 s` trailing silence): runs ONE final settling preview and parks.
    let speech_end = SAMPLE_RATE * 2;
    let sil = (SAMPLE_RATE * 30) / 100;
    let (run_settle, settled_end) =
        should_trigger_streaming_preview(speech_end + sil, sil, speech_end, speech_end, None, true);
    assert!(run_settle);
    assert_eq!(settled_end, Some(speech_end));

    // 3. Holding hotkey during continued silence (`2.0 s` silence): 0% GPU (skipped!).
    let long_sil = SAMPLE_RATE * 2;
    let (run_silent, _) = should_trigger_streaming_preview(
        speech_end + long_sil,
        long_sil,
        speech_end + sil,
        speech_end,
        settled_end,
        true,
    );
    assert!(
        !run_silent,
        "continued trailing silence must not re-run GPU preview"
    );

    // 4. User resumes speaking after the pause: immediately wakes previews back up!
    let resumed_len = speech_end + long_sil + SAMPLE_RATE / 2;
    let (run_wake, wake_settled) = should_trigger_streaming_preview(
        resumed_len,
        0,
        speech_end + sil,
        speech_end,
        settled_end,
        true,
    );
    assert!(
        run_wake,
        "resumed speech after silence must wake streaming preview"
    );
    assert_eq!(wake_settled, None);
}

#[test]
fn issue101_prepolish_failed_sentences_are_not_retried_in_loop() {
    let mut st = PrepolishState::default();
    let sent = "这是一句后台润色失败的测试句子。".to_string();
    assert!(st.inflight.insert(sent.clone()));
    st.failed.insert(sent.clone());
    st.inflight.remove(&sent);
    assert!(st.failed.contains(&sent));
    assert!(!st.cache.contains_key(&sent));
}

#[test]
fn dir_supports_unified_polish_reads_lora_capability_without_loading_weights() -> std::io::Result<()>
{
    let dir = tempfile::tempdir()?;
    assert!(!dir_supports_unified_polish(dir.path()));

    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"stub")?;
    std::fs::write(
        dir.path().join("rewrite_lora_config.json"),
        r#"{"rank": 16, "alpha": 32, "supports_unified_polish": false}"#,
    )?;
    assert!(!dir_supports_unified_polish(dir.path()));

    std::fs::write(
        dir.path().join("rewrite_lora_config.json"),
        r#"{"rank": 16, "alpha": 32, "supports_unified_polish": true}"#,
    )?;
    assert!(dir_supports_unified_polish(dir.path()));
    // Single neural decision authority invariant: when `TwoPassDeliver` is selected (whether
    // via `supports_unified_polish` or `edit_tagger`), `uses_native_written()` MUST be true so
    // downstream legacy `BI-12L` text homophone swapping is strictly bypassed.
    assert!(DeliveryPipeline::TwoPassDeliver.uses_native_written());
    Ok(())
}

#[test]
fn pause_roll_sentence_boundary_and_silence_tracker_behave_cleanly() {
    assert!(ends_with_terminal_sentence_punct("这块儿需要好好想一想。"));
    assert!(ends_with_terminal_sentence_punct("对吧？"));
    assert!(ends_with_terminal_sentence_punct("Done!"));
    assert!(ends_with_terminal_sentence_punct("Let's ship it."));
    assert!(!ends_with_terminal_sentence_punct("我觉得可以发0.32"));
    assert!(!ends_with_terminal_sentence_punct("如果用户长时间的停顿，"));
    assert!(!ends_with_terminal_sentence_punct("让这个过程"));

    let mut pcm: Vec<f32> = Vec::new();
    // Simulate continuous speech delivered in tiny 32 ms CoreAudio callbacks (512 samples):
    // trailing silence MUST remain 0 while speaking continuously!
    let speech_cb: Vec<f32> = (0u16..512)
        .map(|i| 0.05 * (f32::from(i) * 0.2).sin())
        .collect();
    for _ in 0..40 {
        pcm.extend_from_slice(&speech_cb);
        assert_eq!(trailing_silence_samples_from_tail(&pcm), 0);
    }
    // Short 0.6 s pause must NOT trigger pause-roll.
    pcm.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 60) / 100));
    assert!(trailing_silence_samples_from_tail(&pcm) < PAUSE_ROLL_SILENCE_SAMPLES);
    // Genuine 1.8 s long pause crosses PAUSE_ROLL_SILENCE_SAMPLES cleanly.
    pcm.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 120) / 100));
    assert!(trailing_silence_samples_from_tail(&pcm) >= PAUSE_ROLL_SILENCE_SAMPLES);

    // Low-gain continuous speech (`amp = 0.0018` over `0.00003` floor, simulating macOS
    // VoiceProcessing ducking) must NOT be misclassified as trailing silence!
    let mut ducked: Vec<f32> = Vec::with_capacity(SAMPLE_RATE * 4);
    for i in 0..SAMPLE_RATE / 2 {
        #[allow(clippy::cast_precision_loss)]
        ducked.push(0.00003 * (i as f32 * 0.1).sin());
    }
    for i in 0..SAMPLE_RATE * 2 {
        #[allow(clippy::cast_precision_loss)]
        ducked.push(0.0018 * (i as f32 * 0.17).sin());
    }
    assert_eq!(
        trailing_silence_samples_from_tail(&ducked),
        0,
        "continuous low-gain speech must report 0 trailing silence"
    );
    // After a real 1.8 s pause on the same low floor, trailing silence crosses pause-roll.
    for i in 0..(SAMPLE_RATE * 180) / 100 {
        #[allow(clippy::cast_precision_loss)]
        ducked.push(0.00003 * (i as f32 * 0.1).sin());
    }
    assert!(trailing_silence_samples_from_tail(&ducked) >= PAUSE_ROLL_SILENCE_SAMPLES);
}

#[test]
fn parse_prompt_payload_extracts_history_without_leaking_to_pass1() {
    let raw = "Rust, Clippy\nmemory: Chime, Qwen3\nhistory: 第一轮对话。\\n第二轮对话。";
    let parsed = parse_prompt_payload(raw);
    assert_eq!(parsed.pass1_prompt, "Rust, Clippy");
    assert!(!parsed.pass1_prompt.contains("第一轮对话"));
    assert_eq!(
        parsed.history_context.as_deref(),
        Some("第一轮对话。\n第二轮对话。")
    );
}

#[test]
fn split_completed_sentences_and_stitch_handle_decimals_quotes_and_ascii() {
    let (done, tail) = split_completed_sentences(
        "我们刚刚发布了v0.32.1版本。然后准备做v0.33“历史上下文”！接着验证一下",
    );
    assert_eq!(
        done,
        vec![
            "我们刚刚发布了v0.32.1版本。",
            "然后准备做v0.33“历史上下文”！"
        ]
    );
    assert_eq!(tail, "接着验证一下");

    let (en_done, en_tail) =
        split_completed_sentences("Ship v0.32.1 now. Check latency! Still talking");
    assert_eq!(en_done, vec!["Ship v0.32.1 now.", "Check latency!"]);
    assert_eq!(en_tail, "Still talking");

    assert_eq!(
        stitch_polished_segments("第一句。", "第二句。"),
        "第一句。第二句。"
    );
    assert_eq!(
        stitch_polished_segments("First sentence.", "Second sentence."),
        "First sentence. Second sentence."
    );
}

#[test]
fn resolve_prepolished_prefix_reuses_cache_joins_inflight_and_protects_short_prev_repairs() {
    let state = Arc::new((Mutex::new(PrepolishState::default()), Condvar::new()));
    let s1 = "第一句已经说完了，而且长度足够触发后台预润色。";
    let s2 = "第二句也在后台刚刚开始处理中，马上就要完成了。";
    let s3 = "最后这一句刚刚说完。";
    let long_draft = format!("{s1}{s2}{s3}");

    if let Ok(mut st) = state.0.lock() {
        st.cache
            .insert(s1.to_string(), "第一句已润色。".to_string());
        st.inflight.insert(s2.to_string());
    }

    // Short utterance with `has_prev_commit == true` must NOT consume prepolish cache so
    // cross-turn `REPLACE:` can inspect `prev_commit`.
    let short_draft = "不对，改一下。好的。";
    let (short_pre, short_rem) =
        resolve_prepolished_prefix(&state, short_draft, true, Duration::from_millis(20));
    assert!(short_pre.is_none());
    assert_eq!(short_rem, short_draft);

    // Spawn a thread that finishes `s2` after 25 ms and wakes the `Condvar`.
    let bg = Arc::clone(&state);
    let s2_owned = s2.to_string();
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(25));
        if let Ok(mut st) = bg.0.lock() {
            st.cache
                .insert(s2_owned.clone(), "第二句已润色。".to_string());
            st.inflight.remove(&s2_owned);
            bg.1.notify_all();
        }
    });

    // Even with `has_prev_commit == true`, a long multi-sentence paragraph (>= 36 chars)
    // reuses `s1` from cache, waits cleanly for in-flight `s2`, and leaves only `s3` for fn_up!
    let (pre, rem) =
        resolve_prepolished_prefix(&state, &long_draft, true, Duration::from_millis(300));
    assert!(handle.join().is_ok());
    assert_eq!(pre.as_deref(), Some("第一句已润色。第二句已润色。"));
    assert_eq!(rem, s3);
}

#[test]
fn rfc64_p2_replace_prev_and_high_conf_guards_are_conservative() {
    // Valid targeted time correction passes alignment + edit distance check
    assert!(is_safe_replace_prev(
        "明天下午三点我们把发版脚本测一下。",
        "不对，改成四点吧。",
        "明天下午四点我们把发版脚本测一下。"
    ));
    // Wild unrelated hallucination overwriting prev_commit is rejected!
    assert!(!is_safe_replace_prev(
        "明天下午三点我们把发版脚本测一下。",
        "四点吧。",
        "请帮我把数据库迁移到全新的云集群里去吧。"
    ));

    let high = crate::model::TranscriptConfidence::from_logprobs(vec![-0.05, -0.08, -0.10, -0.04]);
    let low = crate::model::TranscriptConfidence::from_logprobs(vec![-0.05, -1.40, -0.10, -0.04]);
    // High confidence clean sentence skips 1.7B Pass-2
    assert!(should_skip_pass2_high_confidence(
        "今天天气不错，我们下午一起去公园散步。",
        Some(&high),
        &[],
        None,
        false,
    ));
    // `BI-12L` surprisal anomaly NEVER skips Pass-2 even at high Pass-1 acoustic confidence
    assert!(!should_skip_pass2_high_confidence(
        "现在到Canva上肢后再导到这个像素格里。",
        Some(&high),
        &[],
        None,
        true,
    ));
    // Low min-logprob token does NOT skip Pass-2
    assert!(!should_skip_pass2_high_confidence(
        "今天天气不错，我们下午一起去公园散步。",
        Some(&low),
        &[],
        None,
        false,
    ));
    // Any self-repair or filler cue NEVER skips Pass-2 even at high acoustic confidence
    assert!(!should_skip_pass2_high_confidence(
        "不对，改成下午四点开会吧。",
        Some(&high),
        &[],
        None,
        false,
    ));
    // Active RAG hit NEVER skips Pass-2
    assert!(!should_skip_pass2_high_confidence(
        "今天跑一遍代码测试。",
        Some(&high),
        &["cargo test".to_string()],
        None,
        false,
    ));
    // Short utterance with prev_commit NEVER skips Pass-2
    assert!(!should_skip_pass2_high_confidence(
        "四点吧。",
        Some(&high),
        &[],
        Some("明天下午三点开会。"),
        false,
    ));
    // Format-only keep preserves content verbatim (never overturns an explicit `Keep`)
    assert_eq!(
        format_only_keep_text("  嗯，我们今天先看架构设计。  "),
        "嗯，我们今天先看架构设计。"
    );
    // Live flight-recorder #3064 & #3068: `Keep` applies lossless Class-A structured ITN
    // (both operators/units and canonical multi-digit cardinals) while leaving single-digit
    // prose (`两个人`) untouched.
    assert_eq!(
        format_only_keep_text("零下五度长八厘米宽三毫米千分之五满三百减五十。"),
        "-5度长8厘米宽3毫米5‰满300减50。"
    );
    assert_eq!(
        format_only_keep_text(
            "今天我进店消费了一千元乘以两个人，相当于花费了两千元，但是满减三百。"
        ),
        "今天我进店消费了1000元乘以两个人，相当于花费了2000元，但是满减300。"
    );
}

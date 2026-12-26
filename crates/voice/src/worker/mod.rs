//! Isolated `Chime --voice-worker` subprocess main loop.
//!
//! Runs MLX `Qwen3-ASR-0.6B` completely out-of-process from the IMK daemon so:
//! - Idle exit (default 120s) returns 100% of Metal unified memory to macOS.
//! - Any Metal/OOM fault can never crash keyboard typing.
//! - Consecutive dictations within the warm window reuse resident weights with ~0 ms load time.

mod deliver;
mod preview;
mod prompt_cache;
mod telemetry;
#[cfg(test)]
mod tests;
mod utterance;

use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use self::{
    deliver::{
        DeliveryPipeline, LmRescueChannel, collect_protect_terms, discover_edit_tagger_dir,
        execute_deliver_pass2, has_unified_polish_backend, is_partial_replace_prefix,
        parse_replace_output, request_host_lm_rescue, retrieve_pass2_rag_hits,
    },
    preview::{
        FIRST_PREVIEW_MIN_SAMPLES, IDLE_SILENCE_RING_SAMPLES, MAX_ACTIVE_WINDOW_SAMPLES,
        PAUSE_ROLL_MIN_AUDIO_SAMPLES, PAUSE_ROLL_MIN_CHARS, PAUSE_ROLL_SILENCE_SAMPLES,
        ROLL_MAX_SAMPLES, ROLL_MIN_SAMPLES, effective_min_new_samples, effective_preview_interval,
    },
    prompt_cache::WorkerPromptCache,
    telemetry::{
        plan_debug_wav_path, record_pass2_decision, snapshot_pass2_decisions, spawn_save_debug_wav,
    },
    utterance::ActiveUtterance,
};
pub use self::{
    deliver::{
        dir_supports_unified_polish, finalize_voice_deterministic,
        repair_doubled_letter_english_typos, split_completed_sentences, stitch_polished_segments,
    },
    preview::{
        ends_with_terminal_sentence_punct, preview_gpu_cooldown, should_trigger_streaming_preview,
        trailing_silence_samples_from_tail,
    },
    prompt_cache::{ParsedPromptPayload, parse_prompt_payload},
};
use crate::{
    VoiceError, VoiceOutputStyle,
    edit_tagger::BidirEditTagger,
    mel::{SAMPLE_RATE, compress_long_silences, find_low_energy_split, has_speech_energy},
    model::{PreviewCancel, Qwen3AsrEngine},
    phonetic_rag::PhoneticMemoryIndex,
    postprocess::{
        clean_transcript_with_style, collapse_impossible_double_punctuation,
        strip_rolling_chunk_mid_phrase_period,
    },
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, VoiceLmRescueRpcResponse, WorkerMsg,
        read_host_frame, write_json_frame,
    },
    vad::{CausalMelVad, discover_vad_model_path},
    worker_guards::{
        APPEND_PREFIX, DeliverAction, build_deliver_system_prompt_with_rag,
        is_severe_append_truncation, parse_deliver_output, repair_doubled_char_hallucination,
        should_allow_noop,
    },
};

/// Default idle warm-residency timeout (`120` seconds) before the worker exits to reclaim RAM.
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;

/// Runs Pass 2 Chime Deliver Mode (self-correction, filler removal, punctuation & ITN polish) on
/// a single Pass 1 draft for in-process mobile/embedded callers (`chime_voice_inprocess_flush`).
#[must_use]
pub fn deliver_single_utterance(
    eng: &Qwen3AsrEngine,
    raw_draft: &str,
    system_prompt: &str,
    style: VoiceOutputStyle,
) -> String {
    let draft = raw_draft.trim();
    if draft.is_empty() {
        return String::new();
    }
    if style == VoiceOutputStyle::Raw || !eng.supports_deliver_mode() {
        return clean_transcript_with_style(draft, style);
    }
    let bias_terms: Vec<&str> = system_prompt
        .lines()
        .flat_map(|line| {
            let body = line
                .trim()
                .strip_prefix("terms:")
                .or_else(|| line.trim().strip_prefix("bias:"))
                .unwrap_or(line.trim());
            body.split([',', '，', ';', '；'])
        })
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    let rag_hits = if bias_terms.is_empty() {
        Vec::new()
    } else {
        PhoneticMemoryIndex::from_terms(bias_terms).retrieve_for_draft(draft, 8)
    };
    let deliv_sys = build_deliver_system_prompt_with_rag(&rag_hits, "");
    let max_tokens = (draft.chars().count() * 2 + 48).clamp(96, 512);
    let deliv_raw = eng
        .deliver_text(&deliv_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    match parse_deliver_output(&deliv_raw, false) {
        DeliverAction::Append(body) | DeliverAction::Rewrite(body) => {
            let safe_body = if is_severe_append_truncation(draft, body) {
                clean_transcript_with_style(draft, VoiceOutputStyle::LightClean)
            } else {
                repair_doubled_char_hallucination(draft, body)
            };
            collapse_impossible_double_punctuation(&safe_body).into_owned()
        }
        DeliverAction::Noop if should_allow_noop(draft) => String::new(),
        DeliverAction::Noop => {
            let cleaned = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
            collapse_impossible_double_punctuation(&cleaned).into_owned()
        }
    }
}

/// Entry point invoked by `Chime --voice-worker`. Reads frames from `stdin`, writes replies to
/// `stdout`, and exits cleanly on `Shutdown`, EOF, or `idle_timeout` (`None` = stay resident).
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal I/O errors.
#[allow(clippy::too_many_lines)]
pub fn run_stdio_worker(idle_timeout: Option<Duration>) -> Result<(), VoiceError> {
    let (tx, rx) = mpsc::channel::<Result<InboundHostFrame, VoiceError>>();
    let (lm_tx, lm_rx) = mpsc::channel::<(u64, u64, VoiceLmRescueRpcResponse)>();
    let control_gen = Arc::new(AtomicU64::new(0));
    let control_gen_reader = Arc::clone(&control_gen);
    let _reader = thread::Builder::new()
        .name("chime-voice-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                let frame = read_host_frame(&mut stdin);
                if let Ok(InboundHostFrame::Control(HostMsg::LmRescueResponse {
                    session_id,
                    request_id,
                    rescued_draft,
                    max_span_nll,
                    anomalous_spans,
                    intra_entities,
                    edits,
                    elapsed_ms,
                })) = frame
                {
                    let _ = lm_tx.send((
                        session_id,
                        request_id,
                        VoiceLmRescueRpcResponse {
                            rescued_draft,
                            max_span_nll,
                            anomalous_spans,
                            intra_entities,
                            edits,
                            elapsed_ms,
                        },
                    ));
                    continue;
                }
                let stop = matches!(&frame, Ok(InboundHostFrame::Eof) | Err(_));
                let aborts_preview = matches!(
                    &frame,
                    Ok(InboundHostFrame::Control(
                        HostMsg::Init { .. } | HostMsg::Flush | HostMsg::Cancel | HostMsg::Shutdown
                    ) | InboundHostFrame::Eof)
                );
                let sent = tx.send(frame).is_ok();
                if aborts_preview {
                    control_gen_reader.fetch_add(1, Ordering::Release);
                }
                if !sent || stop {
                    break;
                }
            }
        });

    // Note: the voice worker is an isolated ephemeral child process that auto-exits after 120s
    // idle (reclaiming 100% of unified memory), so we intentionally do NOT impose a tight MLX
    // buffer-cache cap here that would cause mid-utterance Metal reallocation spikes.

    let mut stdout = io::stdout().lock();
    let mut lm_req_seq = 0u64;
    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Qwen3AsrEngine> = None;
    let mut edit_tagger: Option<BidirEditTagger> = None;
    let mut neural_vad: Option<CausalMelVad> = None;
    let mut prompt_cache = WorkerPromptCache::default();
    let mut current: Option<ActiveUtterance> = None;
    let mut pending_frame: Option<InboundHostFrame> = None;
    let mut current_idle_timeout = idle_timeout;

    loop {
        let frame = if let Some(queued) = pending_frame.take() {
            queued
        } else {
            let frame_res = if current.is_some() {
                match rx.recv_timeout(Duration::from_secs(30)) {
                    Ok(f) => f,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else if let Some(timeout) = current_idle_timeout {
                match rx.recv_timeout(timeout) {
                    Ok(f) => f,
                    Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                        // Idle timeout elapsed: exit cleanly so OS reclaims 100% of Metal memory.
                        break;
                    }
                }
            } else {
                match rx.recv() {
                    Ok(f) => f,
                    Err(mpsc::RecvError) => break,
                }
            };

            match frame_res {
                Ok(f) => f,
                Err(e) => {
                    let _ = write_json_frame(
                        &mut stdout,
                        &WorkerMsg::Error {
                            session_id: current.as_ref().map_or(0, |u| u.session_id),
                            message: e.to_string(),
                        },
                    );
                    break;
                }
            }
        };

        match frame {
            InboundHostFrame::Eof | InboundHostFrame::Control(HostMsg::Shutdown) => break,
            InboundHostFrame::Control(HostMsg::LmRescueResponse { .. }) => {}
            InboundHostFrame::Control(HostMsg::Cancel) => {
                current = None;
            }
            InboundHostFrame::Control(HostMsg::SetIdleTimeout { idle_timeout_secs }) => {
                current_idle_timeout =
                    (idle_timeout_secs > 0).then(|| Duration::from_secs(idle_timeout_secs));
            }
            InboundHostFrame::Control(HostMsg::Init {
                session_id,
                model_dir,
                system_prompt,
                live_preview,
                max_record_secs,
                output_style,
                prev_commit,
            }) => {
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    let _ = write_json_frame(&mut stdout, &WorkerMsg::Loading { session_id });
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
                            edit_tagger = discover_edit_tagger_dir(&dir_path)
                                .and_then(|d| BidirEditTagger::load_from_dir(&d).ok());
                            neural_vad = discover_vad_model_path(&dir_path)
                                .and_then(|p| CausalMelVad::load_from_file(&p).ok());
                            engine = Some(loaded);
                            loaded_dir = Some(dir_path);
                        }
                        Err(e) => {
                            write_json_frame(
                                &mut stdout,
                                &WorkerMsg::Error {
                                    session_id,
                                    message: e.to_string(),
                                },
                            )?;
                            current = None;
                            continue;
                        }
                    }
                }
                let has_pass2_neural = edit_tagger.is_some() || has_unified_polish_backend();
                let native_written = engine.as_ref().is_some_and(|e| {
                    DeliveryPipeline::resolve(e, has_pass2_neural, output_style)
                        .uses_native_written()
                });
                current = Some(ActiveUtterance::new(
                    session_id,
                    &system_prompt,
                    &prev_commit,
                    live_preview,
                    output_style,
                    max_record_secs,
                    &mut prompt_cache,
                ));
                write_json_frame(
                    &mut stdout,
                    &WorkerMsg::Ready {
                        session_id,
                        native_written,
                    },
                )?;
                if needs_load && let Some(eng) = engine.as_ref() {
                    // Pre-compile Metal shaders immediately after Ready while the user is still
                    // speaking their first ~250 ms syllable.
                    eng.warmup();
                }
            }
            InboundHostFrame::Pcm(mut samples) => {
                // Capture `control_gen` BEFORE draining `rx`: if any `Init`/`Flush`/`Cancel`
                // arrived prior to this snapshot, it is guaranteed to be observed in
                // `rx.try_recv()` below; if one arrives afterward, `PreviewCancel::is_cancelled()`
                // aborts the preview mid-decode.
                let snap_gen = control_gen.load(Ordering::Acquire);
                // Drain any additional queued PCM chunks so preview always reflects the freshest
                // audio without falling behind on long dictations; stash any trailing control frame
                // into `pending_frame` so it is ALWAYS dispatched cleanly on the next iteration!
                while let Ok(Ok(next)) = rx.try_recv() {
                    match next {
                        InboundHostFrame::Pcm(more) => samples.extend_from_slice(&more),
                        InboundHostFrame::Control(c) => {
                            pending_frame = Some(InboundHostFrame::Control(c));
                            break;
                        }
                        InboundHostFrame::Eof => return Ok(()),
                    }
                }

                if let (Some(eng), Some(utt)) = (engine.as_ref(), current.as_mut()) {
                    let room = utt.max_samples.saturating_sub(utt.total_samples);
                    let take = room.min(samples.len());
                    let accepted_pcm = &samples[..take];
                    utt.active_pcm.extend_from_slice(accepted_pcm);
                    utt.total_samples += take;
                    utt.trailing_silence_samples =
                        trailing_silence_samples_from_tail(&utt.active_pcm);

                    // Zero-bloat long-pause guard: when the active buffer contains ONLY idle
                    // silence (e.g. while thinking after a pause-commit or before speaking), ring-
                    // trim dead air down to `0.40 s` so long pauses never accumulate audio or slow
                    // subsequent recognition.
                    if utt.last_emitted.is_empty()
                        && utt.trailing_silence_samples >= utt.active_pcm.len()
                        && utt.active_pcm.len() > IDLE_SILENCE_RING_SAMPLES * 2
                        && !has_speech_energy(&utt.active_pcm)
                    {
                        let excess = utt.active_pcm.len() - IDLE_SILENCE_RING_SAMPLES;
                        utt.active_pcm.drain(..excess);
                        utt.trailing_silence_samples = utt.active_pcm.len();
                        utt.last_preview_samples = 0;
                        utt.last_preview_speech_end = 0;
                        utt.silence_settled_speech_end = None;
                        utt.next_preview_not_before = Instant::now();
                        utt.vad_cache.reset();
                    }

                    // Incrementally advance neural VAD while audio arrives so `fn_up` trimming
                    // reuses cached STFT+GRU frames (`< 0.1 ms` instead of `~25 ms` cold scan).
                    if pending_frame.is_none()
                        && let Some(ref vad) = neural_vad
                    {
                        vad.advance_stream(&utt.active_pcm, &mut utt.vad_cache);
                    }

                    // Pause-triggered O(1) semantic checkpoint rolling: when the user has spoken a
                    // complete sentence (`>= 6 s`, ends cleanly on terminal punctuation) and pauses
                    // naturally for `>= 0.95 s`, polish and commit that sentence immediately during
                    // the pause and reset `active_pcm` + `stream_cache` so long multi-sentence
                    // dictations stay O(1) in latency and memory instead of slowing down over time!
                    let keep_tail = SAMPLE_RATE / 5;
                    let pause_speech_end = utt
                        .active_pcm
                        .len()
                        .saturating_sub(utt.trailing_silence_samples.saturating_sub(keep_tail));
                    let should_pause_roll = pending_frame.is_none()
                        && utt.active_pcm.len() >= PAUSE_ROLL_MIN_AUDIO_SAMPLES
                        && utt.trailing_silence_samples >= PAUSE_ROLL_SILENCE_SAMPLES
                        && utt.trailing_silence_samples < utt.active_pcm.len()
                        && pause_speech_end >= utt.active_pcm.len() / 2
                        && !utt.last_emitted_replace
                        && utt.last_emitted.chars().count() >= PAUSE_ROLL_MIN_CHARS
                        && ends_with_terminal_sentence_punct(&utt.last_emitted);
                    let should_hard_roll = utt.active_pcm.len() >= MAX_ACTIVE_WINDOW_SAMPLES;

                    if should_pause_roll || should_hard_roll {
                        let (split, is_pause_boundary) = if should_pause_roll {
                            // Keep a natural 200 ms acoustic tail and discard trailing dead
                            // silence.
                            (pause_speech_end.max(SAMPLE_RATE), true)
                        } else {
                            (
                                find_low_energy_split(
                                    &utt.active_pcm,
                                    ROLL_MIN_SAMPLES,
                                    ROLL_MAX_SAMPLES,
                                ),
                                false,
                            )
                        };
                        let head = &utt.active_pcm[..split];
                        let has_pass2_neural =
                            edit_tagger.is_some() || has_unified_polish_backend();
                        let pipeline =
                            DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
                        let eff_prompt = if pipeline == DeliveryPipeline::TwoPassDeliver
                            && utt.uses_empty_pass1_prompt_for_trie()
                        {
                            String::new()
                        } else {
                            pipeline.pass1_prompt(utt)
                        };
                        if has_speech_energy(head)
                            && let Ok(seg_text) = eng.transcribe_streaming(
                                head,
                                &eff_prompt,
                                256,
                                &mut utt.stream_cache,
                                true,
                            )
                        {
                            let cleaned = match pipeline {
                                DeliveryPipeline::TwoPassDeliver => {
                                    let draft = seg_text.trim();
                                    if draft.is_empty() {
                                        String::new()
                                    } else {
                                        let protect_terms = collect_protect_terms(
                                            &retrieve_pass2_rag_hits(utt, draft),
                                            &utt.system_prompt,
                                            &[],
                                        );
                                        let mut lm_chan = LmRescueChannel {
                                            rx: &lm_rx,
                                            next_req_id: &mut lm_req_seq,
                                        };
                                        let lm_rescue = request_host_lm_rescue(
                                            &mut stdout,
                                            &mut lm_chan,
                                            utt,
                                            draft,
                                            &protect_terms,
                                        );
                                        let effective_draft = lm_rescue
                                            .as_ref()
                                            .map_or(draft, |r| r.rescued_draft.as_str());
                                        let lm_changed = effective_draft != draft;
                                        execute_deliver_pass2(
                                            eng,
                                            edit_tagger.as_ref(),
                                            utt,
                                            effective_draft,
                                            false,
                                            true,
                                            256,
                                            utt.stream_cache.last_confidence(),
                                            lm_rescue.as_ref(),
                                            lm_changed,
                                        )
                                        .text
                                    }
                                }
                                DeliveryPipeline::NativeWritten
                                | DeliveryPipeline::LegacyRule(_) => {
                                    let (_, seg_body) = parse_replace_output(&seg_text, false);
                                    clean_transcript_with_style(
                                        seg_body,
                                        pipeline.pass1_postprocess_style(),
                                    )
                                }
                            };
                            let cleaned = if is_pause_boundary {
                                cleaned
                            } else {
                                strip_rolling_chunk_mid_phrase_period(&cleaned)
                            };
                            if !cleaned.is_empty() {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::CommitSegment {
                                        session_id: utt.session_id,
                                        text: cleaned,
                                    },
                                )?;
                            }
                        }
                        // A multi-segment long dictation is never an in-place short repair of the
                        // prior utterance.
                        utt.prev_commit.clear();
                        if is_pause_boundary {
                            utt.active_pcm.clear();
                            utt.trailing_silence_samples = 0;
                        } else {
                            utt.active_pcm.drain(..split);
                            utt.trailing_silence_samples =
                                utt.trailing_silence_samples.min(utt.active_pcm.len());
                        }
                        utt.last_preview_samples = 0;
                        utt.last_preview_speech_end = 0;
                        utt.silence_settled_speech_end = None;
                        utt.next_preview_not_before = Instant::now();
                        utt.last_emitted.clear();
                        utt.last_emitted_replace = false;
                        utt.prev_preview_completed.clear();
                        if let Ok(mut st) = utt.prepolish.0.lock() {
                            st.cache.clear();
                            st.inflight.clear();
                            st.failed.clear();
                            utt.prepolish.1.notify_all();
                        }
                        utt.stream_cache.reset();
                        utt.vad_cache.reset();
                    }

                    // Emit incremental streaming preview when live_preview is enabled, no control
                    // frame (`Init`/`Flush`/`Cancel`) arrived yet, and new speech (or one final
                    // trailing-silence settling pass) is present (GitHub #101).
                    let min_required_samples = if utt.last_preview_samples == 0 {
                        FIRST_PREVIEW_MIN_SAMPLES
                    } else {
                        utt.last_preview_samples + effective_min_new_samples(utt.active_pcm.len())
                    };
                    let preview_interval = effective_preview_interval(utt.active_pcm.len());
                    let now_tick = Instant::now();
                    let ready_for_preview = pending_frame.is_none()
                        && utt.live_preview
                        && utt.active_pcm.len() >= min_required_samples
                        && now_tick >= utt.next_preview_not_before;
                    let (run_preview, next_settled_end) = if ready_for_preview {
                        let any_speech =
                            utt.last_preview_samples > 0 || has_speech_energy(&utt.active_pcm);
                        should_trigger_streaming_preview(
                            utt.active_pcm.len(),
                            utt.trailing_silence_samples,
                            utt.last_preview_samples,
                            utt.last_preview_speech_end,
                            utt.silence_settled_speech_end,
                            any_speech,
                        )
                    } else {
                        (false, None)
                    };
                    if run_preview {
                        let cur_speech_end = utt
                            .active_pcm
                            .len()
                            .saturating_sub(utt.trailing_silence_samples);
                        utt.last_preview_samples = utt.active_pcm.len();
                        utt.last_preview_speech_end = cur_speech_end;
                        utt.silence_settled_speech_end = next_settled_end;
                        let approx_secs = utt.active_pcm.len().div_ceil(SAMPLE_RATE);
                        let preview_budget = (approx_secs * 10 + 12).clamp(24, 160);
                        let has_pass2_neural =
                            edit_tagger.is_some() || has_unified_polish_backend();
                        let pipeline =
                            DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
                        // For two-pass `mode: deliver` models (Wave 5+), Pass 1 streaming preview
                        // matches Final's `system_prompt` (`""` whenever `HotwordBiasTrie` is
                        // active) so `StreamCache` audio windows and `PreviewVerifyDrafter` drafts
                        // stay 100% warm across `fn_up`.
                        let eff_prompt = if pipeline == DeliveryPipeline::TwoPassDeliver
                            && utt.uses_empty_pass1_prompt_for_trie()
                        {
                            String::new()
                        } else {
                            pipeline.pass1_prompt(utt)
                        };
                        let eff_style = pipeline.pass1_postprocess_style();
                        let allow_replace =
                            pipeline == DeliveryPipeline::NativeWritten && utt.allows_replace(true);
                        let preview_hotwords = if pipeline == DeliveryPipeline::TwoPassDeliver
                            && utt.uses_empty_pass1_prompt_for_trie()
                        {
                            utt.collect_hotword_terms()
                        } else {
                            Vec::new()
                        };
                        let preview_started_at = Instant::now();
                        let cancel = PreviewCancel::new(&control_gen, snap_gen);
                        let preview_res = eng.transcribe_streaming_with_hotwords(
                            &utt.active_pcm,
                            &eff_prompt,
                            &preview_hotwords,
                            preview_budget,
                            &mut utt.stream_cache,
                            false,
                            Some(cancel),
                        );
                        // Pace the next preview by BOTH the adaptive utterance interval AND a
                        // `<= 50%` GPU duty-cycle cooldown so long-speech previews never pin Metal
                        // continuously while `PreviewCancel` still preempts instantaneously on
                        // `Fn` key-up `Flush` (GitHub #101).
                        let finished_at = Instant::now();
                        let cooldown = preview_gpu_cooldown(
                            utt.active_pcm.len(),
                            finished_at.saturating_duration_since(preview_started_at),
                        );
                        utt.next_preview_not_before =
                            (preview_started_at + preview_interval).max(finished_at + cooldown);
                        match preview_res {
                            Ok(None) => {
                                // Aborted cleanly because `Flush`/`Cancel` arrived mid-preview;
                                // immediately fall through to process the control frame with zero
                                // stale-decode stall.
                            }
                            Ok(Some(tail)) => {
                                if is_partial_replace_prefix(&tail) {
                                    // Wait for full `[REPLACE]` token before flashing raw brackets.
                                } else {
                                    let (replace_prev, body) =
                                        parse_replace_output(&tail, allow_replace);
                                    let raw_combined = utt.join_with_prefix(body);
                                    let combined =
                                        clean_transcript_with_style(&raw_combined, eff_style);
                                    if combined != utt.last_emitted
                                        || replace_prev != utt.last_emitted_replace
                                    {
                                        utt.last_emitted.clone_from(&combined);
                                        utt.last_emitted_replace = replace_prev;
                                        if !replace_prev {
                                            utt.maybe_dispatch_background_prepolish(&raw_combined);
                                        }
                                        write_json_frame(
                                            &mut stdout,
                                            &WorkerMsg::Partial {
                                                session_id: utt.session_id,
                                                text: combined,
                                                replace_prev,
                                            },
                                        )?;
                                    } else if !replace_prev && !raw_combined.is_empty() {
                                        // Even when the tail hasn't changed, a second identical
                                        // preview freezes leading completed sentences under
                                        // `LocalAgreement-2` so background pre-polish can start.
                                        utt.maybe_dispatch_background_prepolish(&raw_combined);
                                    }
                                }
                            }
                            Err(e) => {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::Error {
                                        session_id: utt.session_id,
                                        message: e.to_string(),
                                    },
                                )?;
                            }
                        }
                    }
                }
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                let mut lm_chan = LmRescueChannel {
                    rx: &lm_rx,
                    next_req_id: &mut lm_req_seq,
                };
                finish_utterance(
                    engine.as_ref(),
                    edit_tagger.as_ref(),
                    neural_vad.as_ref(),
                    current.take(),
                    &mut stdout,
                    &mut lm_chan,
                )?;
            }
        }
    }

    Ok(())
}

fn finish_utterance<W: io::Write>(
    engine: Option<&Qwen3AsrEngine>,
    edit_tagger: Option<&BidirEditTagger>,
    neural_vad: Option<&CausalMelVad>,
    utt: Option<ActiveUtterance>,
    stdout: &mut W,
    lm_chan: &mut LmRescueChannel<'_>,
) -> Result<(), VoiceError> {
    let Some(mut utt) = utt else {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                session_id: 0,
                text: String::new(),
                replace_prev: false,
                noop: false,
                debug: None,
            },
        )?;
        return Ok(());
    };
    let Some(eng) = engine else {
        write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: "voice model is not loaded".into(),
            },
        )?;
        return Ok(());
    };

    let planned_wav = utt
        .debug_dir
        .clone()
        .and_then(|dir| plan_debug_wav_path(&dir, utt.active_pcm.len()).map(|(p, s)| (dir, p, s)));
    let wav_path = planned_wav.as_ref().map(|(_, _, s)| s.clone());

    let res = finish_utterance_inner(
        eng,
        edit_tagger,
        neural_vad,
        &mut utt,
        wav_path,
        stdout,
        lm_chan,
    );

    if let Some((dir, path, _)) = planned_wav {
        spawn_save_debug_wav(dir, path, utt.active_pcm);
    }
    res
}

fn finish_utterance_inner<W: io::Write>(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    neural_vad: Option<&CausalMelVad>,
    utt: &mut ActiveUtterance,
    wav_path: Option<String>,
    stdout: &mut W,
    lm_chan: &mut LmRescueChannel<'_>,
) -> Result<(), VoiceError> {
    let audio_ms = (utt.total_samples as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);

    if utt.active_pcm.is_empty() || !has_speech_energy(&utt.active_pcm) {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                session_id: utt.session_id,
                text: clean_transcript_with_style(&utt.committed_prefix, utt.output_style),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace {
                    audio_ms,
                    wav_path,
                    model_version: eng.model_version().to_string(),
                    ..VoiceDebugTrace::default()
                }),
            },
        )?;
        return Ok(());
    }

    // Neural CausalMelVad dead-air trimming (preferred when the 80 KB VAD model is installed):
    // - Utterances >= 8.0 s preserve sample 0 so cached 8.0 s AuT windows stay 100% valid while
    //   still stripping trailing dead air (> 250 ms, 180 ms safety margin).
    // - Utterances < 8.0 s have zero cached full windows, so leading + trailing dead air and
    //   internal > 900 ms pauses are trimmed cleanly while retaining `prev_out_ids` for lossless
    //   speculative verification.
    let mut vad_stats: Option<crate::vad::VadTrimStats> = None;
    let mut final_pcm = if let Some(vad) = neural_vad {
        let preserve_leading = utt.active_pcm.len() >= SAMPLE_RATE * 8;
        let (trimmed, stats) =
            vad.trim_and_compress_pcm_cached(&utt.active_pcm, preserve_leading, &mut utt.vad_cache);
        vad_stats = Some(stats);
        if stats.applied && has_speech_energy(&trimmed) {
            if !preserve_leading && (stats.saved_leading_ms > 0 || stats.saved_internal_ms > 0) {
                utt.stream_cache.reset_audio_keep_draft();
            }
            trimmed
        } else if wav_path.is_some() {
            utt.active_pcm.clone()
        } else {
            std::mem::take(&mut utt.active_pcm)
        }
    } else if utt.active_pcm.len() > SAMPLE_RATE * 6 {
        let compressed = compress_long_silences(&utt.active_pcm);
        if compressed.len() + SAMPLE_RATE * 4 <= utt.active_pcm.len()
            && has_speech_energy(&compressed)
        {
            utt.stream_cache.reset_audio_keep_draft();
            compressed
        } else if wav_path.is_some() {
            utt.active_pcm.clone()
        } else {
            std::mem::take(&mut utt.active_pcm)
        }
    } else if wav_path.is_some() {
        utt.active_pcm.clone()
    } else {
        std::mem::take(&mut utt.active_pcm)
    };
    // Use VAD `tail_eou_prob` (`clade:RFC-64` M3.4): when neural VAD already confirms clean
    // end-of-utterance (`>= 0.70`), pad only 80 ms; otherwise pad 200 ms for clean punctuation.
    let pad_samples = if vad_stats.is_some_and(|s| s.applied && s.tail_eou_prob >= 0.70) {
        (SAMPLE_RATE * 2) / 25 // 80 ms
    } else {
        SAMPLE_RATE / 5 // 200 ms
    };
    final_pcm.resize(final_pcm.len() + pad_samples, 0.0);

    let has_pass2_neural = edit_tagger.is_some() || has_unified_polish_backend();
    let pipeline = DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
    let allow_replace = utt.allows_replace(pipeline.uses_native_written());

    match pipeline {
        DeliveryPipeline::TwoPassDeliver => finish_two_pass_deliver(
            eng,
            edit_tagger,
            utt,
            &final_pcm,
            vad_stats,
            allow_replace,
            audio_ms,
            wav_path,
            stdout,
            lm_chan,
        ),
        DeliveryPipeline::NativeWritten | DeliveryPipeline::LegacyRule(_) => finish_single_pass(
            eng,
            utt,
            pipeline,
            &final_pcm,
            allow_replace,
            audio_ms,
            wav_path,
            stdout,
            lm_chan,
        ),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn finish_two_pass_deliver<W: io::Write>(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    utt: &mut ActiveUtterance,
    final_pcm: &[f32],
    vad_stats: Option<crate::vad::VadTrimStats>,
    allow_replace: bool,
    audio_ms: u64,
    wav_path: Option<String>,
    stdout: &mut W,
    lm_chan: &mut LmRescueChannel<'_>,
) -> Result<(), VoiceError> {
    let eff_prompt = DeliveryPipeline::TwoPassDeliver.pass1_prompt(utt);
    // Collect all personal memory terms (~450) + live screen terms for decoding-time bounded
    // hotword prefix trie logit biasing (`clade:RFC-64` M3.2), matching streaming preview's exact
    // cached `HotwordBiasTrie` so `PreviewVerifyDrafter` achieves ~100% acceptance on `fn_up`.
    let trie_enabled = crate::hotword_trie::HotwordTrieConfig::default().enabled;
    let hotword_terms = utt.collect_hotword_terms();
    let pass1_prompt = if trie_enabled && !hotword_terms.is_empty() {
        ""
    } else {
        eff_prompt.as_str()
    };
    let t_p1 = Instant::now();
    let pass1_res = eng
        .transcribe_streaming_with_hotwords(
            final_pcm,
            pass1_prompt,
            &hotword_terms,
            384,
            &mut utt.stream_cache,
            true,
            None,
        )
        .map(Option::unwrap_or_default);
    let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
    let pass1_conf = utt.stream_cache.last_confidence().cloned();
    match pass1_res {
        Ok(raw_tail) => {
            let draft = utt.join_with_prefix(&raw_tail);
            if draft.trim().is_empty() {
                write_json_frame(
                    stdout,
                    &WorkerMsg::Final {
                        session_id: utt.session_id,
                        text: String::new(),
                        replace_prev: false,
                        noop: false,
                        debug: Some(VoiceDebugTrace {
                            pass1_ms,
                            audio_ms,
                            wav_path,
                            model_version: eng.model_version().to_string(),
                            ..VoiceDebugTrace::default()
                        }),
                    },
                )?;
                return Ok(());
            }
            // Pre-apply deterministic `confirm_count >= 2` personal confusion repairs (`0.02 ms`,
            // e.g. `face 一/二/6/8 -> phase 1/2/6/8`) BEFORE Pass-2 so Cursor-Guided Speculative
            // PLD inside `Qwen3-1.7B` accepts already-repaired spans in one parallel pass instead
            // of suffering 4+ autoregressive rollbacks (~400-550 ms saved on multi-edit sentences).
            let pre_repaired_draft = utt
                .personal_confusions
                .apply_direct_repairs(&draft, utt.en_dict.as_deref());
            let protect_terms = collect_protect_terms(
                &retrieve_pass2_rag_hits(utt, &pre_repaired_draft),
                &utt.system_prompt,
                &[],
            );
            let lm_rescue =
                request_host_lm_rescue(stdout, lm_chan, utt, &pre_repaired_draft, &protect_terms);
            let rescued_draft = lm_rescue
                .as_ref()
                .map_or(pre_repaired_draft.as_str(), |r| r.rescued_draft.as_str());
            let lm_rescued_changed = rescued_draft != pre_repaired_draft;

            let p2 = execute_deliver_pass2(
                eng,
                edit_tagger,
                utt,
                rescued_draft,
                allow_replace,
                true,
                384,
                pass1_conf.as_ref(),
                lm_rescue.as_ref(),
                lm_rescued_changed,
            );
            let scaffold_changed = !p2.post_guard_text.is_empty() && p2.post_guard_text != p2.text;
            let pass2_decision = record_pass2_decision(p2.guard_reason, p2.replace_prev, p2.noop);
            let pass2_counters = snapshot_pass2_decisions();
            let stage_trace = serde_json::json!({
                "guard_reason": p2.guard_reason,
                "pass2_decision": pass2_decision,
                "pass2_counters": pass2_counters,
                "pass1_conf": pass1_conf.as_ref().map(|c| serde_json::json!({
                    "mean_lp": c.mean_logprob,
                    "min_lp": c.min_logprob,
                    "tokens": c.token_count,
                })),
                "bi12l_rescue": lm_rescue.as_ref().map(|r| serde_json::json!({
                    "elapsed_ms": r.elapsed_ms,
                    "max_nll": r.max_span_nll,
                    "anomalous_spans": r.anomalous_spans,
                    "edits": r.edits,
                    "intra_ctx_terms": r.intra_entities,
                })),
                "hotword_trie_terms": hotword_terms.len(),
                "post_guard": p2.post_guard_text,
                "post_scaffold": p2.text,
                "scaffold_changed": scaffold_changed,
                "vad": vad_stats.map(|s| serde_json::json!({
                    "orig_ms": s.orig_ms,
                    "trimmed_ms": s.trimmed_ms,
                    "saved_leading_ms": s.saved_leading_ms,
                    "saved_trailing_ms": s.saved_trailing_ms,
                    "saved_internal_ms": s.saved_internal_ms,
                    "tail_eou": s.tail_eou_prob,
                    "infer_us": s.vad_infer_us,
                    "applied": s.applied,
                })),
            })
            .to_string();
            write_json_frame(
                stdout,
                &WorkerMsg::Final {
                    session_id: utt.session_id,
                    text: p2.text,
                    replace_prev: p2.replace_prev,
                    noop: p2.noop,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: draft,
                        rag_terms: p2.rag_hits,
                        pass2_raw: p2.pass2_raw,
                        noop_guarded: p2.noop_guarded,
                        pass1_ms,
                        pass2_ms: p2.pass2_ms,
                        audio_ms,
                        wav_path,
                        model_version: eng.model_version().to_string(),
                        stage_trace,
                    }),
                },
            )
        }
        Err(e) => write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: e.to_string(),
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_single_pass<W: io::Write>(
    eng: &Qwen3AsrEngine,
    utt: &mut ActiveUtterance,
    pipeline: DeliveryPipeline,
    final_pcm: &[f32],
    allow_replace: bool,
    audio_ms: u64,
    wav_path: Option<String>,
    stdout: &mut W,
    lm_chan: &mut LmRescueChannel<'_>,
) -> Result<(), VoiceError> {
    let eff_prompt = pipeline.pass1_prompt(utt);
    let t_p1 = Instant::now();
    let decode_res = if pipeline == DeliveryPipeline::NativeWritten {
        eng.transcribe(final_pcm, &eff_prompt, 384)
    } else {
        eng.transcribe_streaming(final_pcm, &eff_prompt, 384, &mut utt.stream_cache, true)
    };
    let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
    match decode_res {
        Ok(tail) => {
            let (replace_prev, body) = parse_replace_output(&tail, allow_replace);
            let combined_raw = clean_transcript_with_style(
                &utt.join_with_prefix(body),
                pipeline.pass1_postprocess_style(),
            );
            let protect_terms = collect_protect_terms(
                &retrieve_pass2_rag_hits(utt, &combined_raw),
                &utt.system_prompt,
                &[],
            );
            let lm_rescue =
                request_host_lm_rescue(stdout, lm_chan, utt, &combined_raw, &protect_terms);
            let combined = lm_rescue
                .as_ref()
                .map_or_else(|| combined_raw.clone(), |r| r.rescued_draft.clone());
            let stage_trace = lm_rescue.as_ref().map_or_default(|r| {
                serde_json::json!({
                    "guard_reason": "single_pass",
                    "bi12l_rescue": {
                        "elapsed_ms": r.elapsed_ms,
                        "max_nll": r.max_span_nll,
                        "anomalous_spans": r.anomalous_spans,
                        "edits": r.edits,
                        "intra_ctx_terms": r.intra_entities,
                    },
                })
                .to_string()
            });
            write_json_frame(
                stdout,
                &WorkerMsg::Final {
                    session_id: utt.session_id,
                    text: combined,
                    replace_prev,
                    noop: false,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: tail,
                        pass1_ms,
                        audio_ms,
                        wav_path,
                        model_version: eng.model_version().to_string(),
                        stage_trace,
                        ..VoiceDebugTrace::default()
                    }),
                },
            )
        }
        Err(e) => write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: e.to_string(),
            },
        ),
    }
}

//! Real-model checks for contextual homophones after learning a different word.
//!
//! Run with CHIME_BUNDLE_RESOURCES_DIR pointing to a bundle's Contents/Resources:
//! cargo test -p chime-core --release --test learned_context_quality -- --ignored --nocapture

#![cfg(feature = "neural-mlx")]

use std::{
    error::Error,
    path::PathBuf,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use chime_core::{ChimeEngine, EngineResponse, KeyEvent};

struct Case {
    id: &'static str,
    reading: &'static str,
    learned: &'static str,
    context: &'static str,
    expected: &'static str,
    cross_app: bool,
}

fn key(ascii_char: u8) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code: if ascii_char == b' ' { 0x31 } else { 0 },
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

fn type_reading(engine: &mut ChimeEngine, sid: u64, reading: &str, now: u64) -> EngineResponse {
    let mut response = EngineResponse::default();
    for byte in reading.bytes() {
        response = engine.process_key(sid, key(byte), now);
    }
    response
}

fn settle(engine: &mut ChimeEngine, sid: u64) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    loop {
        engine.poll_async_rerank(sid);
        if start.elapsed() >= Duration::from_millis(750)
            && !engine.has_pending_async_work(sid)
            && !engine.is_route_a_pending(sid)
        {
            return Ok(());
        }
        if start.elapsed() >= Duration::from_secs(5) {
            return Err("model result did not settle within five seconds".into());
        }
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
#[ignore = "requires real dictionary and neural weights through CHIME_BUNDLE_RESOURCES_DIR"]
fn learned_words_allow_contextually_appropriate_homophones() -> Result<(), Box<dyn Error>> {
    let resources = PathBuf::from(std::env::var("CHIME_BUNDLE_RESOURCES_DIR")?);
    let cases = [
        Case {
            id: "question_after_style",
            reading: "wenti",
            learned: "文体",
            context: "请回答这个",
            expected: "问题",
            cross_app: false,
        },
        Case {
            id: "salt_after_experiment",
            reading: "shiyan",
            learned: "实验",
            context: "做菜时少放一些",
            expected: "食盐",
            cross_app: false,
        },
        Case {
            id: "situation_after_form",
            reading: "xingshi",
            learned: "形式",
            context: "当前的国际",
            expected: "形势",
            cross_app: false,
        },
        Case {
            id: "rights_after_power",
            reading: "quanli",
            learned: "权力",
            context: "公民依法享有的",
            expected: "权利",
            cross_app: false,
        },
        Case {
            id: "power_after_rights",
            reading: "quanli",
            learned: "权利",
            context: "监督政府行使",
            expected: "权力",
            cross_app: false,
        },
        Case {
            id: "question_in_another_app",
            reading: "wenti",
            learned: "文体",
            context: "请回答这个",
            expected: "问题",
            cross_app: true,
        },
        Case {
            id: "meaning_after_objection",
            reading: "yiyi",
            learned: "异议",
            context: "这件事情很有",
            expected: "意义",
            cross_app: false,
        },
        Case {
            id: "objection_after_meaning",
            reading: "yiyi",
            learned: "意义",
            context: "我对这个决定提出",
            expected: "异议",
            cross_app: false,
        },
        Case {
            id: "learned_name_control",
            reading: "zhangwei",
            learned: "张玮",
            context: "",
            expected: "张玮",
            cross_app: false,
        },
    ];
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let mut failures = Vec::new();
    for case in cases {
        let support = tempfile::tempdir()?;
        let mut engine = ChimeEngine::with_data_dir(support.path(), Some(&resources))?;
        if !engine.status().neural_loaded {
            return Err("neural model failed to load".into());
        }
        let training_sid = engine.create_session("test.context.training");
        type_reading(&mut engine, training_sid, case.reading, now);
        settle(&mut engine, training_sid)?;
        let candidates = engine.candidates_slice(training_sid, 0, 1000).candidates;
        let index = candidates
            .iter()
            .position(|candidate| {
                candidate.text == case.learned && candidate.consumed_bytes == case.reading.len()
            })
            .ok_or_else(|| format!("{} training word missing", case.id))?;
        let selected = engine.select_candidate_global(training_sid, index, now);
        if selected.committed_text != case.learned {
            return Err(format!("{} could not commit training word", case.id).into());
        }
        engine.reset_session(training_sid);
        let sid = if case.cross_app {
            engine.create_session("test.context.chat")
        } else {
            training_sid
        };
        engine.sync_surrounding_context(sid, case.context);
        let initial = type_reading(&mut engine, sid, case.reading, now + 1);
        let initial_top = initial
            .candidates
            .first()
            .map_or("", |candidate| candidate.text.as_str());
        settle(&mut engine, sid)?;
        let final_candidates = engine.candidates_slice(sid, 0, 10).candidates;
        let final_top = final_candidates
            .first()
            .map_or("", |candidate| candidate.text.as_str());
        let committed = engine.process_key(sid, key(b' '), now + 1).committed_text;
        println!(
            "{}",
            serde_json::json!({
                "case": case.id, "reading": case.reading, "learned": case.learned,
                "context": case.context, "expected": case.expected,
                "initial": initial_top, "final": final_top, "committed": committed,
                "candidates": final_candidates.iter().map(|candidate| &candidate.text).collect::<Vec<_>>()
            })
        );
        if final_top != case.expected || committed != case.expected {
            failures.push(case.id);
        }
    }
    assert!(
        failures.is_empty(),
        "contextual quality failures: {failures:?}"
    );
    Ok(())
}

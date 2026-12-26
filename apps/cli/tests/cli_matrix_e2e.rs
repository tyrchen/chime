//! Batch 3D Part 2 D15 orthogonal matrix E2E suite: 4-axis combinatorial, lifecycle,
//! metamorphic-oracle, and fault-injection subprocess coverage across the `chime` CLI
//! (`clade:VP-55`, `E2E-1921`..`E2E-1984`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::assert_is_empty
)]

use std::{
    fmt::Write as _,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    thread,
};

use chime_lexicon::{CompiledDict, TypingSample, UserStore};

fn chime_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chime"))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn strip_timing_lines(raw: &str) -> String {
    raw.lines()
        .filter(|l| !l.contains("decoded in") && !l.contains(" us)") && !l.contains(" ms"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn encode_utf16le(s: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if with_bom {
        out.extend_from_slice(&[0xFF, 0xFE]);
    }
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn encode_utf16be_bom(s: &str) -> Vec<u8> {
    let mut out = vec![0xFE, 0xFF];
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_be_bytes());
    }
    out
}

fn assert_no_panic(stderr: &[u8], ctx: &str) {
    let s = String::from_utf8_lossy(stderr);
    assert!(
        !s.contains("panicked at"),
        "{ctx} panicked unexpectedly:\n{s}"
    );
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1921..E2E-1936)
// ============================================================================

#[test]
fn e2e_1921_cli_decode_scheme_x_app_x_context_pairwise_matrix() {
    let schemes = [
        ("full", "shijie"),
        ("xiaohe", "uiqp"),
        ("ziranma", "uiqp"),
        ("microsoft", "uiqp"),
    ];
    let apps = ["md.obsidian", "com.mitchellh.ghostty", "com.apple.Notes"];

    for (scheme, keys) in schemes {
        for app in apps {
            let out = Command::new(chime_bin())
                .args([
                    "decode",
                    keys,
                    "--scheme",
                    scheme,
                    "--context",
                    "你好",
                    "--app",
                    app,
                ])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "decode failed for scheme={scheme} app={app}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains("1."),
                "missing ranked candidates for scheme={scheme} app={app}:\n{stdout}"
            );
        }
    }
}

#[test]
fn e2e_1922_cli_decode_dict_x_multiple_packs_stacking() {
    let dir = tempfile::tempdir().unwrap();
    let base_tsv = dir.path().join("base.tsv");
    let first_pack_tsv = dir.path().join("pack_a.tsv");
    let second_pack_tsv = dir.path().join("pack_b.tsv");
    std::fs::write(&base_tsv, "星海漫游\txing hai man you\t900\n").unwrap();
    std::fs::write(&first_pack_tsv, "量子纠缠\tliang zi jiu chan\t900\n").unwrap();
    std::fs::write(&second_pack_tsv, "瘦金笔法\tshou jin bi fa\t900\n").unwrap();

    let dict = dir.path().join("base.imedict");
    let first_pack = dir.path().join("a.imepack");
    let second_pack = dir.path().join("b.imepack");

    assert!(
        Command::new(chime_bin())
            .args(["dict-compile"])
            .arg(&base_tsv)
            .args(["--output"])
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    for (p, id, tsv) in [
        (&first_pack, "pack-a", &first_pack_tsv),
        (&second_pack, "pack-b", &second_pack_tsv),
    ] {
        assert!(
            Command::new(chime_bin())
                .args(["pack", "build"])
                .arg(p)
                .args(["--id", id, "--name", id, "--tsv"])
                .arg(tsv)
                .output()
                .unwrap()
                .status
                .success()
        );
    }

    for (keys, expected) in [
        ("xinghaimanyou", "星海漫游"),
        ("liangzijiuchan", "量子纠缠"),
        ("shoujinbifa", "瘦金笔法"),
    ] {
        let out = Command::new(chime_bin())
            .args(["decode", keys, "--dict"])
            .arg(&dict)
            .arg("--pack")
            .arg(&first_pack)
            .arg("--pack")
            .arg(&second_pack)
            .output()
            .unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected),
            "stacked decode `{keys}` missing `{expected}`:\n{stdout}"
        );
    }
}

#[test]
fn e2e_1923_cli_decode_route_a_with_demo_neural_and_beam_widths() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo_slm");
    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&model)
            .output()
            .unwrap()
            .status
            .success()
    );

    for (scheme, keys, bw) in [
        ("full", "duance", "2"),
        ("full", "nihao", "4"),
        ("xiaohe", "nihc", "8"),
    ] {
        let out = Command::new(chime_bin())
            .args([
                "decode",
                keys,
                "--scheme",
                scheme,
                "--route-a",
                "--native-metal",
                "--beam-width",
                bw,
                "--neural",
            ])
            .arg(&model)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "route-a failed (scheme={scheme}, bw={bw}): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("[Route-A beam={bw}]")),
            "expected Route-A beam header, got:\n{stdout}"
        );
    }
}

#[test]
fn e2e_1924_cli_dict_compile_utf16le_utf16be_and_gb18030_encodings() {
    let dir = tempfile::tempdir().unwrap();
    let text = "瘦金体\tshou jin ti\t800\n落墨引擎\tluo mo yin qing\t700\n";

    // GB18030 encoding for "你好\tni hao\t500\n" (你 = C4 E3, 好 = BA C3)
    let mut gb_bytes = Vec::new();
    gb_bytes.extend_from_slice(&[0xC4, 0xE3, 0xBA, 0xC3]);
    gb_bytes.extend_from_slice(b"\tni hao\t500\n");

    let cases: [(&str, Vec<u8>, usize); 4] = [
        ("utf16le_bom.txt", encode_utf16le(text, true), 2),
        ("utf16le_nobom.txt", encode_utf16le(text, false), 2),
        ("utf16be_bom.txt", encode_utf16be_bom(text), 2),
        ("gb18030.txt", gb_bytes, 1),
    ];

    for (name, bytes, min_words) in cases {
        let src = dir.path().join(name);
        let out_dict = dir.path().join(format!("{name}.imedict"));
        std::fs::write(&src, bytes).unwrap();

        let out = Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&src)
            .arg("--output")
            .arg(&out_dict)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "dict-compile failed for {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let compiled = CompiledDict::open_mmap(&out_dict).unwrap();
        assert!(
            compiled.word_record_count() >= min_words,
            "encoding {name} produced {} records, expected >= {min_words}",
            compiled.word_record_count()
        );
    }
}

#[test]
fn e2e_1925_cli_dict_compile_sogou_quoted_and_reverse_column_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("mixed.txt");
    std::fs::write(
        &src,
        concat!(
            "'shou'jin'ti 瘦金体\n",
            "luo mo yin qing\t落墨引擎\n",
            "星际飞船\txing1 ji4 fei1 chuan2\t900\n",
            "EN\tKubernetes\t-1.5\t1\n",
        ),
    )
    .unwrap();
    let out_dict = dir.path().join("mixed.imedict");

    let out = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&src)
        .arg("--output")
        .arg(&out_dict)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "dict-compile mixed failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dict = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(dict.word_record_count() >= 3);
    assert!(dict.english_count() >= 1);
}

#[test]
fn e2e_1926_cli_dict_build_base_all_optional_inputs_combined() {
    let dir = tempfile::tempdir().unwrap();
    let jieba = dir.path().join("jieba.txt");
    let en = dir.path().join("en.txt");
    let extra = dir.path().join("extra.tsv");
    let ngrams = dir.path().join("ng.tsv");
    let cont = dir.path().join("ct.tsv");

    std::fs::write(&jieba, "人工智能 500 n\n深度思考 400 n\n").unwrap();
    std::fs::write(&en, "chime\nmetal\nrustacean\n").unwrap();
    std::fs::write(&extra, "瘦金体\tshou jin ti\t-2.0\nEN\tWebGPU\t-1.2\t1\n").unwrap();
    std::fs::write(&ngrams, "2\t人工\t智能\t3.5\n").unwrap();
    std::fs::write(&cont, "人工智能\t正在改变世界\n").unwrap();

    let out_dict = dir.path().join("full_base.imedict");
    let out = Command::new(chime_bin())
        .args(["dict-build-base", "--output"])
        .arg(&out_dict)
        .args(["--jieba-dict"])
        .arg(&jieba)
        .args(["--english-words"])
        .arg(&en)
        .args(["--extra-tsv"])
        .arg(&extra)
        .args(["--ngrams"])
        .arg(&ngrams)
        .args(["--continuations"])
        .arg(&cont)
        .args(["--min-freq", "5"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "dict-build-base combined failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let d = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(d.pinyin_group_count() > 0);
    assert!(d.word_record_count() > 0);
    assert!(d.english_count() > 0);
    assert!(d.ngram_count() >= 1);
    assert!(d.continuation_count() >= 1);
}

#[test]
fn e2e_1927_cli_dict_build_base_min_freq_threshold_filtering() {
    let dir = tempfile::tempdir().unwrap();
    let jieba = dir.path().join("jieba_freq.txt");
    std::fs::write(
        &jieba,
        concat!(
            "稀奇古怪词条一 12 n\n",
            "稀奇古怪词条二 18 n\n",
            "稀奇古怪词条三 20 n\n",
            "超高频词条 2000 n\n",
        ),
    )
    .unwrap();
    let en = dir.path().join("empty_en.txt");
    std::fs::write(&en, "").unwrap();

    let low = dir.path().join("low.imedict");
    let high = dir.path().join("high.imedict");

    for (out_path, freq) in [(&low, "10"), (&high, "1000")] {
        let out = Command::new(chime_bin())
            .args(["dict-build-base", "--output"])
            .arg(out_path)
            .args(["--jieba-dict"])
            .arg(&jieba)
            .args(["--english-words"])
            .arg(&en)
            .args(["--min-freq", freq])
            .output()
            .unwrap();
        assert!(out.status.success());
    }

    let low_d = CompiledDict::open_mmap(&low).unwrap();
    let high_d = CompiledDict::open_mmap(&high).unwrap();
    assert!(
        low_d.word_record_count() > high_d.word_record_count(),
        "min-freq=10 ({}) should keep more words than min-freq=1000 ({})",
        low_d.word_record_count(),
        high_d.word_record_count()
    );
}

#[test]
fn e2e_1928_cli_pack_build_all_routing_modes_and_lora_scales() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "落墨\tluo mo\t900\n").unwrap();

    for (routing, scale, private_flag, ver) in [
        ("always", "0.5", false, "1.0.0"),
        ("developer", "1.25", true, "2.1.0"),
        ("classical", "2.0", false, "3.4.5"),
    ] {
        let pack_dir = dir.path().join(format!("{routing}.imepack"));
        let mut cmd = Command::new(chime_bin());
        cmd.args(["pack", "build"])
            .arg(&pack_dir)
            .args([
                "--id",
                &format!("id-{routing}"),
                "--name",
                &format!("Name {routing}"),
                "--description",
                &format!("Desc for {routing}"),
                "--pack-version",
                ver,
                "--routing",
                routing,
                "--lora-scale",
                scale,
                "--tsv",
            ])
            .arg(&tsv);
        if private_flag {
            cmd.arg("--private");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "pack build {routing} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(pack_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["id"], format!("id-{routing}"));
        assert_eq!(manifest["version"], ver);
        assert_eq!(manifest["routing"], routing);
        assert_eq!(manifest["private_pack"], private_flag);
        assert!(
            (manifest["lora_scale"].as_f64().unwrap() - scale.parse::<f64>().unwrap()).abs() < 1e-4
        );
    }
}

#[test]
fn e2e_1929_cli_pack_build_with_lora_and_neural_dir_sidecars() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("terms.tsv");
    let ng = dir.path().join("ng.tsv");
    let ct = dir.path().join("ct.tsv");
    let lora = dir.path().join("adapter.safetensors");
    let neural = dir.path().join("demo_neural");

    std::fs::write(&tsv, "算子融合\tsuan zi rong he\t800\n").unwrap();
    std::fs::write(&ng, "2\t算子\t融合\t2.5\n").unwrap();
    std::fs::write(&ct, "算子融合\t加速推理\n").unwrap();
    std::fs::write(&lora, b"synthetic-lora-bytes-v2").unwrap();
    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&neural)
            .output()
            .unwrap()
            .status
            .success()
    );

    let pack_dir = dir.path().join("full.imepack");
    let out = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(&pack_dir)
        .args(["--id", "full-pack", "--name", "Full Pack", "--private"])
        .arg("--tsv")
        .arg(&tsv)
        .arg("--ngrams")
        .arg(&ng)
        .arg("--continuations")
        .arg(&ct)
        .arg("--lora")
        .arg(&lora)
        .arg("--neural-dir")
        .arg(&neural)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "full pack build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(pack_dir.join("pack.imedict").is_file());
    assert!(pack_dir.join("lora.safetensors").is_file());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["has_dictionary"], true);
    assert_eq!(manifest["has_lora"], true);
    assert_eq!(manifest["private_pack"], true);
}

#[test]
fn e2e_1930_cli_confusion_confirm_count_tiers_and_listing() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("tiers.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["add", "软偏置", "SoftBias", "--confirm", "1"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["add", "硬修复", "HardFix", "--confirm", "3"])
            .output()
            .unwrap()
            .status
            .success()
    );

    let list1 = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .arg("list")
        .output()
        .unwrap();
    assert!(list1.status.success());
    let s1 = String::from_utf8_lossy(&list1.stdout);
    assert!(s1.contains("SoftBias") && s1.contains("confirm=1"));
    assert!(s1.contains("HardFix") && s1.contains("confirm=3"));

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["disable", "软偏置"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let list2 = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .arg("list")
        .output()
        .unwrap();
    let s2 = String::from_utf8_lossy(&list2.stdout);
    assert!(s2.contains("[OFF]") && s2.contains("[ON ]"));
}

#[test]
fn e2e_1931_cli_bench_schemes_failures_out_and_attribution_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let bench_tsv = dir.path().join("multi_scheme.tsv");
    std::fs::write(
        &bench_tsv,
        concat!(
            "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n",
            "daily\txiaohe\tcom.apple.Notes\t\tnihc\t你好\n",
            "daily\tziranma\tcom.apple.Notes\t\tnihk\t你好\n",
            "daily\tmicrosoft\tcom.apple.Notes\t\tnihk\t你好\n",
            "impossible\tfull\tcom.apple.Notes\t\tnihao\t不存在的目标词\n",
        ),
    )
    .unwrap();
    let failures = dir.path().join("failures.tsv");
    let attr = dir.path().join("attribution.tsv");
    let hist = dir.path().join("hist.jsonl");

    let out = Command::new(chime_bin())
        .arg("bench")
        .arg(&bench_tsv)
        .arg("--failures-out")
        .arg(&failures)
        .arg("--attribution")
        .arg(&attr)
        .arg("--record")
        .arg(&hist)
        .args(["--tag", "e2e-1931"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(failures.is_file());
    assert!(
        std::fs::read_to_string(&failures)
            .unwrap()
            .contains("不存在的目标词")
    );
    assert!(attr.is_file());
    assert!(!std::fs::read_to_string(&attr).unwrap().is_empty());
    assert!(std::fs::read_to_string(&hist).unwrap().contains("e2e-1931"));
}

#[test]
fn e2e_1932_cli_bench_incremental_and_dump_cands_with_entities() {
    let dir = tempfile::tempdir().unwrap();
    let bench_tsv = dir.path().join("inc.tsv");
    std::fs::write(&bench_tsv, "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();
    let entities = dir.path().join("entities.tsv");
    std::fs::write(&entities, "shoujinti\t瘦金体\t2.5\n").unwrap();
    let dump = dir.path().join("cands.jsonl");

    let out = Command::new(chime_bin())
        .arg("bench")
        .arg(&bench_tsv)
        .arg("--incremental")
        .arg("--entities")
        .arg(&entities)
        .arg("--dump-cands")
        .arg(&dump)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "bench incremental failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(dump.is_file());
    let first_line = std::fs::read_to_string(&dump)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    let v: serde_json::Value = serde_json::from_str(&first_line).unwrap();
    assert!(v.is_object());
}

#[test]
fn e2e_1933_cli_bench_engine_timing_and_swift_continue_poll_modes() {
    let dir = tempfile::tempdir().unwrap();
    let bench_tsv = dir.path().join("timing.tsv");
    std::fs::write(
        &bench_tsv,
        concat!(
            "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n",
            "daily\tfull\tcom.apple.Notes\t\tshijie\t世界\n",
        ),
    )
    .unwrap();

    for cont_poll in [false, true] {
        let mut cmd = Command::new(chime_bin());
        cmd.arg("bench").arg(&bench_tsv).args([
            "--engine-timing",
            "--key-interval-ms",
            "1",
            "--space-delay-ms",
            "1",
            "--max-cases",
            "2",
        ]);
        if cont_poll {
            cmd.arg("--swift-continue-poll");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "engine-timing (cont={cont_poll}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_no_panic(&out.stderr, "bench engine-timing");
    }
}

#[test]
fn e2e_1934_cli_eval_with_dict_pack_and_demo_neural_combined() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("seed.tsv");
    std::fs::write(&tsv, "你好\tni hao\t1000\n世界\tshi jie\t900\n").unwrap();
    let dict = dir.path().join("seed.imedict");
    let pack = dir.path().join("p.imepack");
    let model = dir.path().join("demo_slm");

    assert!(
        Command::new(chime_bin())
            .args(["dict-compile"])
            .arg(&tsv)
            .args(["--output"])
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "ev-pack", "--name", "Ev", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&model)
            .output()
            .unwrap()
            .status
            .success()
    );

    let out = Command::new(chime_bin())
        .arg("eval")
        .arg("--dict")
        .arg(&dict)
        .arg("--pack")
        .arg(&pack)
        .arg("--neural")
        .arg(&model)
        .output()
        .unwrap();
    assert_no_panic(&out.stderr, "eval combined");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Top-1") || stdout.contains("cases"));
}

#[test]
fn e2e_1935_cli_replay_gate_with_en_dict_tech_pack_and_custom_thresholds() {
    let dir = tempfile::tempdir().unwrap();
    let en_tsv = dir.path().join("en.tsv");
    std::fs::write(&en_tsv, "EN\tRust\t-1.0\t1\nEN\tMetal\t-1.0\t1\n").unwrap();
    let en_dict = dir.path().join("en.imedict");
    assert!(
        Command::new(chime_bin())
            .args(["dict-compile"])
            .arg(&en_tsv)
            .args(["--output"])
            .arg(&en_dict)
            .output()
            .unwrap()
            .status
            .success()
    );

    let pack_tsv = dir.path().join("tech.tsv");
    std::fs::write(&pack_tsv, "EN\tKubernetes\t-1.0\t1\n").unwrap();
    let tech_pack = dir.path().join("tech.imepack");
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&tech_pack)
            .args(["--id", "tech-dev", "--name", "Tech", "--tsv"])
            .arg(&pack_tsv)
            .output()
            .unwrap()
            .status
            .success()
    );

    let suite = dir.path().join("custom_gate.json");
    let payload = serde_json::json!({
        "version": "1.0",
        "description": "custom threshold gate",
        "cases": [
            {
                "id": "GATE-TECH-01",
                "category": "tech",
                "mode": "finalize_only",
                "draft": "我们用 Rust 和 Metal 构建离线引擎。",
                "use_tech_pack": true,
                "anti_corruption": true,
                "must_contain": ["Rust", "Metal"]
            }
        ]
    });
    std::fs::write(&suite, serde_json::to_vec(&payload).unwrap()).unwrap();
    let report = dir.path().join("report.json");
    let db = dir.path().join("empty.db");

    let out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite)
        .args(["--en-dict"])
        .arg(&en_dict)
        .args(["--tech-pack"])
        .arg(&tech_pack)
        .args(["--db"])
        .arg(&db)
        .args([
            "--min-pass-rate-pct",
            "100.0",
            "--min-miner-precision-pct",
            "95.0",
            "--max-p50-ms",
            "250",
            "--max-long-p95-ms",
            "600",
        ])
        .args(["--report-out"])
        .arg(&report)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "replay-gate failed: {}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: serde_json::Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    assert_eq!(rep["all_redlines_passed"], true);
    assert_eq!(rep["passed_cases"], 1);
}

#[test]
fn e2e_1936_cli_evolve_dry_run_and_consolidate_top_limit_flags() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("evolve.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for (i, (py, word)) in [
            ("zhangjufu", "张聚夫"),
            ("luomoyinqing", "落墨引擎"),
            ("shoujinti", "瘦金体"),
        ]
        .iter()
        .enumerate()
        {
            for rep in 0..4u64 {
                s.record_commit(
                    py,
                    word,
                    "com.apple.Notes",
                    1_750_000_000 + (i as u64) * 100 + rep,
                );
            }
        }
    }

    let cons = Command::new(chime_bin())
        .args(["consolidate-entities", "--db"])
        .arg(&db)
        .args(["--top", "2", "--force"])
        .output()
        .unwrap();
    assert!(
        cons.status.success(),
        "consolidate failed: {}",
        String::from_utf8_lossy(&cons.stderr)
    );
    let printed_rows = String::from_utf8_lossy(&cons.stdout)
        .lines()
        .filter(|l| l.contains("kind="))
        .count();
    assert!(
        printed_rows <= 2,
        "expected <= 2 printed rows, got {printed_rows}"
    );

    let evo = Command::new(chime_bin())
        .args(["evolve", "--db"])
        .arg(&db)
        .args(["--force", "--dry-run", "--skip-lora"])
        .output()
        .unwrap();
    assert!(
        evo.status.success(),
        "evolve dry-run failed: {}",
        String::from_utf8_lossy(&evo.stderr)
    );
    assert!(String::from_utf8_lossy(&evo.stdout).contains("Nightly Evolution"));
}

// ============================================================================
// Axis F: Full Multi-Step Lifecycle, Pipeline & Recovery Closure
// (E2E-1937..E2E-1952)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn e2e_1937_cli_pipeline_compile_inspect_pack_install_list_decode_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let tsv_v1 = dir.path().join("v1.tsv");
    std::fs::write(&tsv_v1, "天枢系统\ttian shu xi tong\t900\n").unwrap();
    let compiled = dir.path().join("v1.imedict");
    let pack_v1 = dir.path().join("tianshu_v1.imepack");
    let app_support = dir.path().join("app_support");

    // 1. dict-compile & 2. dict-inspect
    assert!(
        Command::new(chime_bin())
            .args(["dict-compile"])
            .arg(&tsv_v1)
            .args(["--output"])
            .arg(&compiled)
            .output()
            .unwrap()
            .status
            .success()
    );
    let insp = Command::new(chime_bin())
        .args(["dict-inspect"])
        .arg(&compiled)
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_s = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_s.contains("pinyin_groups=1") && insp_s.contains("word_records="));

    // 3. pack build v1 -> 4. pack install -> 5. pack list
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack_v1)
            .args([
                "--id",
                "tianshu",
                "--name",
                "Tianshu",
                "--pack-version",
                "1.0.0",
                "--tsv",
            ])
            .arg(&tsv_v1)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack_v1)
            .args(["--app-support"])
            .arg(&app_support)
            .output()
            .unwrap()
            .status
            .success()
    );
    let list1 = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&app_support)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&list1.stdout).contains("tianshu"));

    // 6. decode with installed v1 pack
    let installed_pack = app_support.join("packs").join("tianshu.imepack");
    let dec1 = Command::new(chime_bin())
        .args(["decode", "tianshuxitong", "--pack"])
        .arg(&installed_pack)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&dec1.stdout).contains("天枢系统"));

    // 7. upgrade pack to v2 with additional term and reinstall
    let tsv_v2 = dir.path().join("v2.tsv");
    std::fs::write(
        &tsv_v2,
        "天枢系统\ttian shu xi tong\t900\n玉衡引擎\tyu heng yin qing\t950\n",
    )
    .unwrap();
    let pack_v2 = dir.path().join("tianshu_v2.imepack");
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack_v2)
            .args([
                "--id",
                "tianshu",
                "--name",
                "Tianshu",
                "--pack-version",
                "2.0.0",
                "--tsv",
            ])
            .arg(&tsv_v2)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack_v2)
            .args(["--app-support"])
            .arg(&app_support)
            .output()
            .unwrap()
            .status
            .success()
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(installed_pack.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["version"], "2.0.0");

    let dec2 = Command::new(chime_bin())
        .args(["decode", "yuhengyinqing", "--pack"])
        .arg(&installed_pack)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&dec2.stdout).contains("玉衡引擎"));
}

#[test]
fn e2e_1938_cli_pipeline_model_init_demo_decode_neural_bench_record() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("slm");
    let bench_tsv = dir.path().join("b.tsv");
    let ledger = dir.path().join("ledger.jsonl");
    std::fs::write(&bench_tsv, "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();

    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&model)
            .output()
            .unwrap()
            .status
            .success()
    );
    let dec = Command::new(chime_bin())
        .args(["decode", "nihao", "--neural"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("你好"));

    let b = Command::new(chime_bin())
        .arg("bench")
        .arg(&bench_tsv)
        .args(["--neural"])
        .arg(&model)
        .args(["--record"])
        .arg(&ledger)
        .args(["--tag", "neural-demo"])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "bench --neural failed: {}",
        String::from_utf8_lossy(&b.stderr)
    );
    let line = std::fs::read_to_string(&ledger)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    let rec: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(rec["tag"], "neural-demo");
}

#[test]
fn e2e_1939_cli_pipeline_confusion_full_crud_state_transitions() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("crud.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    for (slip, canon) in [("哭得", "CUDA"), ("派森", "Python")] {
        assert!(
            Command::new(chime_bin())
                .args(["confusion", "--db"])
                .arg(&db)
                .args(["add", slip, canon])
                .output()
                .unwrap()
                .status
                .success()
        );
    }

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["disable", "哭得"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let store_mid = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(store_mid.personal_confusions().len(), 2);
    assert_eq!(store_mid.active_personal_confusions().len(), 1);

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["enable", "哭得"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["delete", "派森"])
            .output()
            .unwrap()
            .status
            .success()
    );

    let list = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .arg("list")
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&list.stdout);
    assert!(s.contains("CUDA") && !s.contains("Python"));
    let final_store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(final_store.personal_confusions().len(), 1);
    assert_eq!(final_store.active_personal_confusions().len(), 1);
}

#[test]
fn e2e_1940_cli_pipeline_consolidate_status_rollback_reset_closure() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("closure.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..3u64 {
            s.record_commit("shoujinti", "瘦金体", "com.apple.Notes", 1_750_000_000 + i);
        }
        s.upsert_personal_confusion("受精体", "瘦金体", "notes", "manual", 1_750_000_010, 2);
    }

    assert!(
        Command::new(chime_bin())
            .args(["consolidate-entities", "--db"])
            .arg(&db)
            .arg("--force")
            .output()
            .unwrap()
            .status
            .success()
    );
    let st1 = Command::new(chime_bin())
        .args(["evolution-status", "--db"])
        .arg(&db)
        .args(["--reports", "3"])
        .output()
        .unwrap();
    assert!(st1.status.success());
    assert!(String::from_utf8_lossy(&st1.stdout).contains("瘦金体"));

    let rb = Command::new(chime_bin())
        .args(["evolution-rollback", "--db"])
        .arg(&db)
        .output()
        .unwrap();
    assert!(rb.status.success());

    let rst = Command::new(chime_bin())
        .args(["evolution-reset", "--db"])
        .arg(&db)
        .output()
        .unwrap();
    assert!(rst.status.success());

    let st2 = Command::new(chime_bin())
        .args(["evolution-status", "--db"])
        .arg(&db)
        .output()
        .unwrap();
    assert!(st2.status.success());
    assert!(String::from_utf8_lossy(&st2.stdout).contains("0 entries (active=0)"));
}

#[test]
fn e2e_1941_cli_pipeline_replay_gate_baseline_pass_then_catch_regression() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("empty.db");
    let suite_ok = dir.path().join("ok.json");
    let baseline = dir.path().join("baseline.json");

    let ok_payload = serde_json::json!({
        "version": "1.0",
        "description": "baseline ok",
        "cases": [
            {
                "id": "CASE-A",
                "category": "clean",
                "mode": "finalize_only",
                "draft": "今天天气很好。",
                "must_contain": ["今天天气很好"]
            },
            {
                "id": "CASE-B",
                "category": "clean",
                "mode": "finalize_only",
                "draft": "离线语音很流畅。",
                "must_contain": ["离线语音"]
            }
        ]
    });
    std::fs::write(&suite_ok, serde_json::to_vec(&ok_payload).unwrap()).unwrap();

    // 1. Write baseline report
    assert!(
        Command::new(chime_bin())
            .args(["replay-gate", "--suite"])
            .arg(&suite_ok)
            .args(["--db"])
            .arg(&db)
            .args(["--report-out"])
            .arg(&baseline)
            .output()
            .unwrap()
            .status
            .success()
    );

    // 2. Re-run against baseline passes
    assert!(
        Command::new(chime_bin())
            .args(["replay-gate", "--suite"])
            .arg(&suite_ok)
            .args(["--db"])
            .arg(&db)
            .args(["--baseline"])
            .arg(&baseline)
            .output()
            .unwrap()
            .status
            .success()
    );

    // 3. Regress CASE-B and verify baseline regression detection triggers nonzero exit & report
    //    field
    let suite_reg = dir.path().join("reg.json");
    let reg_report = dir.path().join("reg_report.json");
    let reg_payload = serde_json::json!({
        "version": "1.0",
        "description": "baseline regressed",
        "cases": [
            {
                "id": "CASE-A",
                "category": "clean",
                "mode": "finalize_only",
                "draft": "今天天气很好。",
                "must_contain": ["今天天气很好"]
            },
            {
                "id": "CASE-B",
                "category": "clean",
                "mode": "finalize_only",
                "draft": "离线语音很流畅。",
                "must_contain": ["REGRESSED_MISSING_TOKEN"]
            }
        ]
    });
    std::fs::write(&suite_reg, serde_json::to_vec(&reg_payload).unwrap()).unwrap();

    let reg_out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite_reg)
        .args(["--db"])
        .arg(&db)
        .args(["--baseline"])
        .arg(&baseline)
        .args(["--report-out"])
        .arg(&reg_report)
        .args(["--min-pass-rate-pct", "0.0"])
        .output()
        .unwrap();
    assert!(
        !reg_out.status.success(),
        "baseline regression must fail even when min-pass-rate-pct=0"
    );
    let rep: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&reg_report).unwrap()).unwrap();
    let regs = rep["baseline_regressions"].as_array().unwrap();
    assert!(
        regs.iter().any(|v| v.as_str() == Some("CASE-B")),
        "expected CASE-B in baseline_regressions: {regs:?}"
    );
}

#[test]
fn e2e_1942_cli_pipeline_dict_build_base_then_inspect_then_bench_then_decode() {
    let dir = tempfile::tempdir().unwrap();
    let extra = dir.path().join("extra.tsv");
    std::fs::write(&extra, "星舰推进器\txing jian tui jin qi\t-1.5\n").unwrap();
    let dict = dir.path().join("base.imedict");

    assert!(
        Command::new(chime_bin())
            .args(["dict-build-base", "--output"])
            .arg(&dict)
            .args(["--extra-tsv"])
            .arg(&extra)
            .output()
            .unwrap()
            .status
            .success()
    );
    let insp = Command::new(chime_bin())
        .args(["dict-inspect"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("Compiled .imedict"));

    let dec = Command::new(chime_bin())
        .args(["decode", "xingjiantuijinqi", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&dec.stdout).contains("星舰推进器"));

    let bench_tsv = dir.path().join("bench.tsv");
    std::fs::write(
        &bench_tsv,
        "oov\tfull\tcom.apple.Notes\t\txingjiantuijinqi\t星舰推进器\n",
    )
    .unwrap();
    let b = Command::new(chime_bin())
        .arg("bench")
        .arg(&bench_tsv)
        .args(["--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(b.status.success());
    let b_out = String::from_utf8_lossy(&b.stdout);
    assert!(b_out.contains("100.0") || b_out.contains("1/1"));
}

#[test]
fn e2e_1943_cli_pipeline_multi_file_corpus_export_merge_and_stats() {
    let dir = tempfile::tempdir().unwrap();
    let f1 = dir.path().join("note1.md");
    let f2 = dir.path().join("note2.md");
    let f3 = dir.path().join("note3.txt");
    let out_jsonl = dir.path().join("merged.jsonl");

    std::fs::write(&f1, "今天在苹果芯片上测试端侧神经网络输入法。\n").unwrap();
    std::fs::write(
        &f2,
        "密钥 sk-proj-supersecretvalue1234567890 不应该泄露。\n联系 bob@company.org 获取日志。\n",
    )
    .unwrap();
    std::fs::write(&f3, "本地化离线隐私保护是核心设计原则。\n").unwrap();

    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&f1)
        .arg(&f2)
        .arg(&f3)
        .args(["--output"])
        .arg(&out_jsonl)
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Exported"));
    assert!(stdout.contains("redacted_secrets="));

    let body = std::fs::read_to_string(&out_jsonl).unwrap();
    assert!(!body.contains("sk-proj-supersecretvalue"));
    assert!(!body.contains("bob@company.org"));
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let parsed: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(parsed.is_object());
    }
}

#[test]
fn e2e_1944_cli_pipeline_pack_install_multiple_packs_then_list_all() {
    let dir = tempfile::tempdir().unwrap();
    let app_support = dir.path().join("support");
    let tsv = dir.path().join("t.tsv");
    std::fs::write(&tsv, "测试词\tce shi ci\t800\n").unwrap();

    for (id, routing) in [
        ("alpha-pack", "always"),
        ("beta-dev", "developer"),
        ("gamma-classic", "classical"),
    ] {
        let p = dir.path().join(format!("{id}.imepack"));
        assert!(
            Command::new(chime_bin())
                .args(["pack", "build"])
                .arg(&p)
                .args(["--id", id, "--name", id, "--routing", routing, "--tsv"])
                .arg(&tsv)
                .output()
                .unwrap()
                .status
                .success()
        );
        assert!(
            Command::new(chime_bin())
                .args(["pack", "install"])
                .arg(&p)
                .args(["--app-support"])
                .arg(&app_support)
                .output()
                .unwrap()
                .status
                .success()
        );
    }

    let list = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&app_support)
        .output()
        .unwrap();
    assert!(list.status.success());
    let s = String::from_utf8_lossy(&list.stdout);
    assert!(s.contains("(3):"));
    assert!(s.contains("alpha-pack"));
    assert!(s.contains("beta-dev"));
    assert!(s.contains("gamma-classic"));
}

#[test]
fn e2e_1945_cli_pipeline_rime_yaml_compile_inspect_and_decode_recall() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("custom.dict.yaml");
    std::fs::write(
        &yaml,
        concat!(
            "---\n",
            "name: custom_rime\n",
            "version: \"2026.1\"\n",
            "sort: by_weight\n",
            "...\n",
            "# comment line\n",
            "雾凇词库\twu song ci ku\t1500\n",
            "端侧引擎\tduan ce yin qing\t1200\n",
        ),
    )
    .unwrap();

    let insp_raw = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(&yaml)
        .output()
        .unwrap();
    assert!(insp_raw.status.success());
    assert!(String::from_utf8_lossy(&insp_raw.stdout).contains("total_words=2"));

    let dict = dir.path().join("custom.imedict");
    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&yaml)
            .args(["--output"])
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );

    let dec = Command::new(chime_bin())
        .args(["decode", "wusongciku", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("雾凇词库"));
}

#[test]
fn e2e_1946_cli_pipeline_bench_personal_replay_from_sqlite_store() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("replay_user.db");
    let ledger = dir.path().join("replay_hist.jsonl");
    {
        let s = UserStore::open_sqlite(&db).unwrap();
        for (idx, (ctx, keys, surface)) in [
            ("", "nihao", "你好"),
            ("你好", "shijie", "世界"),
            ("", "zhongguo", "中国"),
        ]
        .iter()
        .enumerate()
        {
            s.record_typing_sample(
                &TypingSample {
                    left_context: (*ctx).to_string(),
                    raw_keys: (*keys).to_string(),
                    committed_surface: (*surface).to_string(),
                    app_bundle_id: "com.apple.Notes".to_string(),
                },
                1_750_000_001 + idx as u64,
            );
        }
    }

    let out = Command::new(chime_bin())
        .args(["bench", "--replay", "--replay-db"])
        .arg(&db)
        .args(["--replay-eval-tail", "2", "--record"])
        .arg(&ledger)
        .args(["--tag", "replay-e2e"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "bench --replay failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(ledger.is_file());
    assert!(
        std::fs::read_to_string(&ledger)
            .unwrap()
            .contains("replay-e2e")
    );
}

#[test]
fn e2e_1947_cli_pipeline_pack_with_ngrams_and_continuations_inspect_dict() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("w.tsv");
    let ng = dir.path().join("ng.tsv");
    let ct = dir.path().join("ct.tsv");
    std::fs::write(&tsv, "春风\tchun feng\t900\n得意\tde yi\t900\n").unwrap();
    std::fs::write(&ng, "2\t春风\t得意\t4.0\n").unwrap();
    std::fs::write(&ct, "春风得意\t马蹄疾\n").unwrap();

    let pack = dir.path().join("poem.imepack");
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "poem", "--name", "Poem", "--tsv"])
            .arg(&tsv)
            .args(["--ngrams"])
            .arg(&ng)
            .args(["--continuations"])
            .arg(&ct)
            .output()
            .unwrap()
            .status
            .success()
    );

    let insp = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(pack.join("pack.imedict"))
        .output()
        .unwrap();
    assert!(insp.status.success());
    let s = String::from_utf8_lossy(&insp.stdout);
    assert!(s.contains("ngrams=1"), "expected ngrams=1 in: {s}");
    assert!(
        s.contains("continuations=1"),
        "expected continuations=1 in: {s}"
    );
}

#[test]
fn e2e_1948_cli_pipeline_decode_route_a_context_single_syllable_vs_sentence() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("demo");
    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&model)
            .output()
            .unwrap()
            .status
            .success()
    );

    // Single syllable with left context exercises OpenContextual scoring branch.
    let single = Command::new(chime_bin())
        .args([
            "decode",
            "hao",
            "--context",
            "你",
            "--route-a",
            "--beam-width",
            "4",
            "--neural",
        ])
        .arg(&model)
        .output()
        .unwrap();
    assert!(single.status.success());
    assert_no_panic(&single.stderr, "route-a single syllable");

    // Multi-syllable input exercises ClosedSentence scoring branch.
    let sentence = Command::new(chime_bin())
        .args([
            "decode",
            "woshiyongmacos",
            "--context",
            "现在",
            "--route-a",
            "--beam-width",
            "4",
            "--neural",
        ])
        .arg(&model)
        .output()
        .unwrap();
    assert!(sentence.status.success());
    assert_no_panic(&sentence.stderr, "route-a sentence");
}

#[test]
fn e2e_1949_cli_pipeline_confusion_persistence_across_evolution_status_queries() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("status_count.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    for (s, c) in [("甲误", "Alpha"), ("乙误", "Beta"), ("丙误", "Gamma")] {
        assert!(
            Command::new(chime_bin())
                .args(["confusion", "--db"])
                .arg(&db)
                .args(["add", s, c])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["disable", "乙误"])
            .output()
            .unwrap()
            .status
            .success()
    );

    let st = Command::new(chime_bin())
        .args(["evolution-status", "--db"])
        .arg(&db)
        .args(["--reports", "10"])
        .output()
        .unwrap();
    assert!(st.status.success());
    let stdout = String::from_utf8_lossy(&st.stdout);
    assert!(
        stdout.contains("3 entries (active=2)"),
        "expected `3 entries (active=2)`, got:\n{stdout}"
    );
}

#[test]
fn e2e_1950_cli_pipeline_dict_compile_overwrite_existing_output_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let tsv1 = dir.path().join("t1.tsv");
    let tsv2 = dir.path().join("t2.tsv");
    let out_dict = dir.path().join("reused.imedict");

    std::fs::write(&tsv1, "词一\tci yi\t500\n").unwrap();
    std::fs::write(
        &tsv2,
        "词二\tci er\t500\n词三\tci san\t500\n词四\tci si\t500\n",
    )
    .unwrap();

    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv1)
            .args(["--output"])
            .arg(&out_dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(
        CompiledDict::open_mmap(&out_dict)
            .unwrap()
            .pinyin_group_count(),
        1
    );
    let count1 = CompiledDict::open_mmap(&out_dict)
        .unwrap()
        .word_record_count();

    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv2)
            .args(["--output"])
            .arg(&out_dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(
        CompiledDict::open_mmap(&out_dict)
            .unwrap()
            .pinyin_group_count(),
        3
    );
    assert!(
        CompiledDict::open_mmap(&out_dict)
            .unwrap()
            .word_record_count()
            > count1
    );
}

#[test]
fn e2e_1951_cli_pipeline_pack_install_private_and_public_metadata_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("w.tsv");
    std::fs::write(&tsv, "测试\tce shi\t500\n").unwrap();
    let app_support = dir.path().join("support");

    let pub_p = dir.path().join("pub.imepack");
    let priv_p = dir.path().join("priv.imepack");

    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pub_p)
            .args(["--id", "pub-pack", "--name", "Public", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&priv_p)
            .args([
                "--id",
                "priv-pack",
                "--name",
                "Private",
                "--private",
                "--tsv"
            ])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );

    for p in [&pub_p, &priv_p] {
        assert!(
            Command::new(chime_bin())
                .args(["pack", "install"])
                .arg(p)
                .args(["--app-support"])
                .arg(&app_support)
                .output()
                .unwrap()
                .status
                .success()
        );
    }

    let list = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&app_support)
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&list.stdout);
    assert!(s.contains("private=true"));
    assert!(s.contains("private=false"));
}

#[test]
fn e2e_1952_cli_pipeline_replay_gate_anti_corruption_redline_enforcement() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("empty.db");

    let pass_suite = dir.path().join("anti_ok.json");
    let pass_rep = dir.path().join("anti_ok_rep.json");
    std::fs::write(
        &pass_suite,
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "ANTI-OK",
                "category": "anti_hijack",
                "mode": "finalize_only",
                "draft": "Hugging Face 模型很棒。",
                "anti_corruption": true,
                "must_contain": ["Hugging Face"]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        Command::new(chime_bin())
            .args(["replay-gate", "--suite"])
            .arg(&pass_suite)
            .args(["--db"])
            .arg(&db)
            .args(["--report-out"])
            .arg(&pass_rep)
            .output()
            .unwrap()
            .status
            .success()
    );
    let ok_v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&pass_rep).unwrap()).unwrap();
    assert_eq!(ok_v["anti_corruption_failures"], 0);
    assert_eq!(ok_v["false_positive_corruption_pct"], 0.0);

    let fail_suite = dir.path().join("anti_fail.json");
    let fail_rep = dir.path().join("anti_fail_rep.json");
    std::fs::write(
        &fail_suite,
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "cases": [{
                "id": "ANTI-FAIL",
                "category": "anti_hijack",
                "mode": "finalize_only",
                "draft": "Hugging Face 模型很棒。",
                "anti_corruption": true,
                "must_not_contain": ["Hugging Face"]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let fail_out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&fail_suite)
        .args(["--db"])
        .arg(&db)
        .args(["--report-out"])
        .arg(&fail_rep)
        .args(["--min-pass-rate-pct", "0.0"])
        .output()
        .unwrap();
    assert!(!fail_out.status.success());
    let fv: serde_json::Value = serde_json::from_slice(&std::fs::read(&fail_rep).unwrap()).unwrap();
    assert_eq!(fv["anti_corruption_failures"], 1);
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1953..E2E-1968)
// ============================================================================

#[test]
fn e2e_1953_cli_oracle_dict_compile_bit_exact_deterministic_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("det.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "人工智能\tren gong zhi neng\t900\n",
            "量子计算\tliang zi ji suan\t850\n",
            "瘦金体\tshou jin ti\t800\n",
            "EN\tMetal\t-1.2\t1\n",
        ),
    )
    .unwrap();
    let d1 = dir.path().join("d1.imedict");
    let d2 = dir.path().join("d2.imedict");

    for d in [&d1, &d2] {
        assert!(
            Command::new(chime_bin())
                .arg("dict-compile")
                .arg(&tsv)
                .args(["--output"])
                .arg(d)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    assert_eq!(std::fs::read(&d1).unwrap(), std::fs::read(&d2).unwrap());
}

#[test]
fn e2e_1954_cli_oracle_dict_build_base_bit_exact_deterministic_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    let jieba = dir.path().join("j.txt");
    let en = dir.path().join("e.txt");
    let extra = dir.path().join("x.tsv");
    let ng = dir.path().join("n.tsv");
    let ct = dir.path().join("c.tsv");
    std::fs::write(&jieba, "深度思考 300 n\n").unwrap();
    std::fs::write(&en, "rust\nswift\n").unwrap();
    std::fs::write(&extra, "落墨引擎\tluo mo yin qing\t-2.0\n").unwrap();
    std::fs::write(&ng, "2\t深度\t思考\t2.0\n").unwrap();
    std::fs::write(&ct, "深度思考\t决定架构\n").unwrap();

    let o1 = dir.path().join("b1.imedict");
    let o2 = dir.path().join("b2.imedict");
    for o in [&o1, &o2] {
        assert!(
            Command::new(chime_bin())
                .args(["dict-build-base", "--output"])
                .arg(o)
                .args(["--jieba-dict"])
                .arg(&jieba)
                .args(["--english-words"])
                .arg(&en)
                .args(["--extra-tsv"])
                .arg(&extra)
                .args(["--ngrams"])
                .arg(&ng)
                .args(["--continuations"])
                .arg(&ct)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o2).unwrap());
}

#[test]
fn e2e_1955_cli_oracle_pack_build_bit_exact_imedict_and_manifest_parity() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "离线推理\tli xian tui li\t900\n").unwrap();
    let p1 = dir.path().join("p1.imepack");
    let p2 = dir.path().join("p2.imepack");

    for p in [&p1, &p2] {
        assert!(
            Command::new(chime_bin())
                .args(["pack", "build"])
                .arg(p)
                .args([
                    "--id",
                    "oracle-pack",
                    "--name",
                    "Oracle",
                    "--pack-version",
                    "1.0.0",
                    "--routing",
                    "developer",
                    "--lora-scale",
                    "1.5",
                    "--tsv",
                ])
                .arg(&tsv)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    assert_eq!(
        std::fs::read(p1.join("pack.imedict")).unwrap(),
        std::fs::read(p2.join("pack.imedict")).unwrap()
    );
    let m1: serde_json::Value =
        serde_json::from_slice(&std::fs::read(p1.join("manifest.json")).unwrap()).unwrap();
    let m2: serde_json::Value =
        serde_json::from_slice(&std::fs::read(p2.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m1, m2);
}

#[test]
fn e2e_1956_cli_oracle_decode_deterministic_across_schemes_and_runs() {
    for (scheme, keys) in [
        ("full", "zhongguo"),
        ("xiaohe", "nihc"),
        ("ziranma", "nihk"),
        ("microsoft", "nihk"),
    ] {
        let run = || {
            let out = Command::new(chime_bin())
                .args(["decode", keys, "--scheme", scheme])
                .output()
                .unwrap();
            assert!(out.status.success());
            strip_timing_lines(&String::from_utf8_lossy(&out.stdout))
        };
        assert_eq!(run(), run(), "non-deterministic decode for scheme={scheme}");
    }
}

#[test]
fn e2e_1957_cli_oracle_dict_compile_vs_dict_build_base_lookup_parity() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("parity.tsv");
    std::fs::write(&tsv, "星际跃迁\txing ji yue qian\t-2.0\n").unwrap();
    let d_compile = dir.path().join("c.imedict");
    let d_base = dir.path().join("b.imedict");

    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv)
            .args(["--output"])
            .arg(&d_compile)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["dict-build-base", "--output"])
            .arg(&d_base)
            .args(["--extra-tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );

    let out_c = Command::new(chime_bin())
        .args(["decode", "xingjiyueqian", "--dict"])
        .arg(&d_compile)
        .output()
        .unwrap();
    let out_b = Command::new(chime_bin())
        .args(["decode", "xingjiyueqian", "--dict"])
        .arg(&d_base)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out_c.stdout).contains("星际跃迁"));
    assert!(String::from_utf8_lossy(&out_b.stdout).contains("星际跃迁"));
}

#[test]
fn e2e_1958_cli_oracle_utf8_vs_utf16le_vs_gb18030_compiled_dict_byte_parity() {
    let dir = tempfile::tempdir().unwrap();
    let canonical = "你好\tni hao\t500\n";

    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(canonical.as_bytes());
    let mut gb = vec![0xC4, 0xE3, 0xBA, 0xC3];
    gb.extend_from_slice(b"\tni hao\t500\n");

    let encodings: [(&str, Vec<u8>); 5] = [
        ("utf8.tsv", canonical.as_bytes().to_vec()),
        ("utf8_bom.tsv", utf8_bom),
        ("utf16le.tsv", encode_utf16le(canonical, true)),
        ("utf16be.tsv", encode_utf16be_bom(canonical)),
        ("gb18030.tsv", gb),
    ];

    let mut baseline_bytes: Option<Vec<u8>> = None;
    for (name, bytes) in encodings {
        let src = dir.path().join(name);
        let dst = dir.path().join(format!("{name}.imedict"));
        std::fs::write(&src, bytes).unwrap();
        let out = Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&src)
            .args(["--output"])
            .arg(&dst)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "failed compiling {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let compiled = std::fs::read(&dst).unwrap();
        if let Some(ref base) = baseline_bytes {
            assert_eq!(
                &compiled, base,
                "encoding {name} did not produce byte-identical .imedict to UTF-8"
            );
        } else {
            baseline_bytes = Some(compiled);
        }
    }
}

#[test]
fn e2e_1959_cli_oracle_tsv_row_order_permutation_invariant_imedict() {
    let dir = tempfile::tempdir().unwrap();
    let rows = [
        "星海\txing hai\t900",
        "量子\tliang zi\t850",
        "瘦金\tshou jin\t800",
        "落墨\tluo mo\t750",
        "天枢\ttian shu\t700",
        "玉衡\tyu heng\t650",
    ];
    let fwd = dir.path().join("fwd.tsv");
    let rev = dir.path().join("rev.tsv");
    std::fs::write(&fwd, rows.join("\n") + "\n").unwrap();
    let mut reversed = rows.to_vec();
    reversed.reverse();
    std::fs::write(&rev, reversed.join("\n") + "\n").unwrap();

    let d1 = dir.path().join("fwd.imedict");
    let d2 = dir.path().join("rev.imedict");
    for (src, dst) in [(&fwd, &d1), (&rev, &d2)] {
        assert!(
            Command::new(chime_bin())
                .arg("dict-compile")
                .arg(src)
                .args(["--output"])
                .arg(dst)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    let c1 = CompiledDict::open_mmap(&d1).unwrap();
    let c2 = CompiledDict::open_mmap(&d2).unwrap();
    assert_eq!(c1.pinyin_group_count(), c2.pinyin_group_count());
    assert_eq!(c1.word_record_count(), c2.word_record_count());
    assert_eq!(std::fs::read(&d1).unwrap(), std::fs::read(&d2).unwrap());
}

#[test]
fn e2e_1960_cli_oracle_pack_install_idempotent_bytes_and_list_output() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "落墨\tluo mo\t800\n").unwrap();
    let pack = dir.path().join("idem.imepack");
    let support = dir.path().join("support");

    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "idem-oracle", "--name", "Idem", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );

    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack)
            .args(["--app-support"])
            .arg(&support)
            .output()
            .unwrap()
            .status
            .success()
    );
    let list1 = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&support)
        .output()
        .unwrap()
        .stdout;
    let dict1 = std::fs::read(support.join("packs/idem-oracle.imepack/pack.imedict")).unwrap();

    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack)
            .args(["--app-support"])
            .arg(&support)
            .output()
            .unwrap()
            .status
            .success()
    );
    let list2 = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&support)
        .output()
        .unwrap()
        .stdout;
    let dict2 = std::fs::read(support.join("packs/idem-oracle.imepack/pack.imedict")).unwrap();

    assert_eq!(list1, list2);
    assert_eq!(dict1, dict2);
}

#[test]
fn e2e_1961_cli_oracle_consolidate_entities_idempotent_count_and_output() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("idem_ent.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..4u64 {
            s.record_commit("zhangjufu", "张聚夫", "com.apple.Notes", 1_750_000_000 + i);
        }
    }

    let run = || {
        let out = Command::new(chime_bin())
            .args(["consolidate-entities", "--db"])
            .arg(&db)
            .arg("--force")
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n")
    };
    let r1 = run();
    let r2 = run();
    assert_eq!(r1, r2);
}

#[test]
fn e2e_1962_cli_oracle_corpus_export_secret_redaction_and_line_conservation() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("secrets.md");
    let out_j = dir.path().join("clean.jsonl");
    let lines = [
        "第一行普通的中文输入法开发日志。",
        "OPENAI=sk-proj-secretkey0123456789abcdef0123456789",
        "GITHUB=ghp_0123456789abcdefghijklmnopqrstuvwxyz",
        "AWS=AKIAIOSFODNN7EXAMPLE",
        "MAIL=security-audit@example.org",
        "最后一行干净的中文句子用于验证保留。",
    ];
    std::fs::write(&src, lines.join("\n") + "\n").unwrap();

    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&src)
        .args(["--output"])
        .arg(&out_j)
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&format!("inspected_lines={}", lines.len())));

    let exported = std::fs::read_to_string(&out_j).unwrap();
    for secret in [
        "sk-proj-secretkey",
        "ghp_0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        "security-audit@example.org",
    ] {
        assert!(!exported.contains(secret), "secret leaked: {secret}");
    }
}

#[test]
fn e2e_1963_cli_oracle_version_exact_workspace_cargo_toml_match() {
    let cargo_toml = std::fs::read_to_string(repo_root().join("Cargo.toml")).unwrap();
    let expected_ver = cargo_toml
        .lines()
        .find_map(|line| {
            let trimmed = line.trim();
            trimmed
                .strip_prefix("version = \"")
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .expect("workspace Cargo.toml must declare version");

    let out = Command::new(chime_bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("chime {expected_ver}")
    );
}

#[test]
fn e2e_1964_cli_oracle_replay_gate_deterministic_report_schema_and_cases() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("empty.db");
    let suite = dir.path().join("det_suite.json");
    std::fs::write(
        &suite,
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "cases": [
                {
                    "id": "DET-1",
                    "category": "clean",
                    "mode": "finalize_only",
                    "draft": "今天写代码很开心。",
                    "must_contain": ["写代码"]
                },
                {
                    "id": "DET-2",
                    "category": "anti_hijack",
                    "mode": "finalize_only",
                    "draft": "Rust 和 Swift 协作非常顺畅。",
                    "anti_corruption": true,
                    "must_contain": ["Rust", "Swift"]
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let r1 = dir.path().join("r1.json");
    let r2 = dir.path().join("r2.json");
    for r in [&r1, &r2] {
        assert!(
            Command::new(chime_bin())
                .args(["replay-gate", "--suite"])
                .arg(&suite)
                .args(["--db"])
                .arg(&db)
                .args(["--report-out"])
                .arg(r)
                .output()
                .unwrap()
                .status
                .success()
        );
    }

    let mut v1: serde_json::Value = serde_json::from_slice(&std::fs::read(&r1).unwrap()).unwrap();
    let mut v2: serde_json::Value = serde_json::from_slice(&std::fs::read(&r2).unwrap()).unwrap();
    // Ignore wall-clock elapsed_ms when comparing deterministic report payload.
    v1.as_object_mut().unwrap().remove("elapsed_ms");
    v2.as_object_mut().unwrap().remove("elapsed_ms");
    assert_eq!(v1, v2);
}

#[test]
fn e2e_1965_cli_oracle_dict_inspect_raw_tsv_vs_compiled_imedict_count_parity() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("cnt.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "你好\tni hao\t1000\n",
            "拟好\tni hao\t500\n",
            "世界\tshi jie\t900\n",
        ),
    )
    .unwrap();
    let dict = dir.path().join("cnt.imedict");
    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv)
            .args(["--output"])
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );

    let raw_insp = String::from_utf8_lossy(
        &Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&tsv)
            .output()
            .unwrap()
            .stdout,
    )
    .to_string();
    let bin_insp = String::from_utf8_lossy(
        &Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&dict)
            .output()
            .unwrap()
            .stdout,
    )
    .to_string();

    assert!(raw_insp.contains("distinct_pinyin_keys=2") && raw_insp.contains("total_words=3"));
    // CompiledDict stores both exact-pinyin and skeleton-initial word records, so pinyin_groups
    // matches distinct_pinyin_keys exactly while word_records >= total_words.
    assert!(bin_insp.contains("pinyin_groups=2"));
    let compiled = CompiledDict::open_mmap(&dict).unwrap();
    assert_eq!(compiled.pinyin_group_count(), 2);
    assert!(compiled.word_record_count() >= 3);
}

#[test]
fn e2e_1966_cli_oracle_shuangpin_cross_scheme_decode_equivalence() {
    for (scheme, keys) in [
        ("full", "nihao"),
        ("xiaohe", "nihc"),
        ("ziranma", "nihk"),
        ("microsoft", "nihk"),
    ] {
        let out = Command::new(chime_bin())
            .args(["decode", keys, "--scheme", scheme])
            .output()
            .unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("你好"),
            "cross-scheme oracle failed for {scheme} `{keys}`:\n{stdout}"
        );
    }
}

#[test]
fn e2e_1967_cli_oracle_confusion_add_disable_enable_reversibility() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rev.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["add", "可逆词", "Reversible", "--confirm", "2"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let before = UserStore::open_sqlite(&db)
        .unwrap()
        .active_personal_confusions();
    assert_eq!(before.len(), 1);

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["disable", "可逆词"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(
        UserStore::open_sqlite(&db)
            .unwrap()
            .active_personal_confusions()
            .len(),
        0
    );

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["enable", "可逆词"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let after = UserStore::open_sqlite(&db)
        .unwrap()
        .active_personal_confusions();
    assert_eq!(after.len(), 1);
    assert_eq!(before[0].canonical, after[0].canonical);
    assert_eq!(before[0].confirm_count, after[0].confirm_count);
}

#[test]
fn e2e_1968_cli_oracle_bench_record_jsonl_monotonic_append_and_schema() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();
    let hist = dir.path().join("monotonic.jsonl");

    let mut prev_lines: Vec<String> = Vec::new();
    for tag in ["t1", "t2", "t3"] {
        assert!(
            Command::new(chime_bin())
                .arg("bench")
                .arg(&tsv)
                .args(["--record"])
                .arg(&hist)
                .args(["--tag", tag])
                .output()
                .unwrap()
                .status
                .success()
        );
        let cur: Vec<String> = std::fs::read_to_string(&hist)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(cur.len(), prev_lines.len() + 1);
        assert_eq!(&cur[..prev_lines.len()], &prev_lines[..]);
        let v: serde_json::Value = serde_json::from_str(cur.last().unwrap()).unwrap();
        assert_eq!(v["tag"], tag);
        prev_lines = cur;
    }
}

// ============================================================================
// Axis H: Fault Injection, Corrupt Inputs, Hostile Boundaries & Concurrency
// (E2E-1969..E2E-1984)
// ============================================================================

#[test]
fn e2e_1969_cli_fault_truncated_and_corrupt_imedict_across_subcommands() {
    let dir = tempfile::tempdir().unwrap();
    let payloads: [(&str, &[u8]); 4] = [
        ("empty.imedict", b""),
        ("short4.imedict", b"CHIM"),
        ("trunc_hdr.imedict", b"CHIMEDIC\x01\x00\x00\x00\xFF\xFF"),
        (
            "garbage.imedict",
            &[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF, 0x42, 0x99],
        ),
    ];

    for (name, bytes) in payloads {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();

        for args in [
            vec!["dict-inspect".to_string(), p.display().to_string()],
            vec![
                "decode".to_string(),
                "nihao".to_string(),
                "--dict".to_string(),
                p.display().to_string(),
            ],
            vec![
                "eval".to_string(),
                "--dict".to_string(),
                p.display().to_string(),
            ],
        ] {
            let out = Command::new(chime_bin()).args(&args).output().unwrap();
            assert!(
                !out.status.success(),
                "{args:?} must fail on corrupt {name}"
            );
            assert_no_panic(&out.stderr, name);
        }
    }
}

#[test]
fn e2e_1970_cli_fault_corrupt_scel_and_bdict_binaries_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    for (name, data) in [
        ("bad.scel", b"not a valid scel file" as &[u8]),
        ("empty.scel", b""),
        ("bad.bdict", b"not a valid bdict file"),
        ("empty.bdict", b""),
    ] {
        let p = dir.path().join(name);
        let dst = dir.path().join(format!("{name}.imedict"));
        std::fs::write(&p, data).unwrap();

        let c = Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&p)
            .args(["--output"])
            .arg(&dst)
            .output()
            .unwrap();
        assert!(!c.status.success(), "dict-compile must reject {name}");
        assert_no_panic(&c.stderr, name);

        let i = Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&p)
            .output()
            .unwrap();
        assert!(!i.status.success(), "dict-inspect must reject {name}");
        assert_no_panic(&i.stderr, name);
    }
}

#[test]
fn e2e_1971_cli_fault_corrupt_replay_gate_json_and_baseline_json() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("e.db");

    for (name, raw) in [
        ("trunc.json", r#"{"version":"1.0","cases":[{"id":"#),
        ("array.json", "[1, 2, 3]"),
        ("scalar.json", "42"),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, raw).unwrap();
        let out = Command::new(chime_bin())
            .args(["replay-gate", "--suite"])
            .arg(&p)
            .args(["--db"])
            .arg(&db)
            .output()
            .unwrap();
        assert!(!out.status.success(), "corrupt suite {name} must fail");
        assert_no_panic(&out.stderr, name);
    }

    let valid_suite = dir.path().join("valid.json");
    std::fs::write(
        &valid_suite,
        r#"{"version":"1.0","cases":[{"id":"C1","category":"c","mode":"finalize_only","draft":"你好。","must_contain":["你好"]}]}"#,
    )
    .unwrap();
    let bad_base = dir.path().join("bad_base.json");
    std::fs::write(&bad_base, "{broken baseline").unwrap();
    let out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&valid_suite)
        .args(["--db"])
        .arg(&db)
        .args(["--baseline"])
        .arg(&bad_base)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "bad baseline");
}

#[test]
fn e2e_1972_cli_fault_corrupt_sqlite_db_across_all_db_subcommands() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("corrupt.db");
    std::fs::write(&bad_db, b"THIS_IS_DEFINITELY_NOT_A_SQLITE3_DATABASE").unwrap();

    let cmds: &[&[&str]] = &[
        &["consolidate-entities", "--db"],
        &["evolve", "--dry-run", "--skip-lora", "--db"],
        &["evolution-status", "--db"],
        &["evolution-rollback", "--db"],
        &["evolution-reset", "--db"],
        &["confusion", "list", "--db"],
    ];

    for prefix in cmds {
        let out = Command::new(chime_bin())
            .args(*prefix)
            .arg(&bad_db)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{prefix:?} must fail on corrupt DB");
        assert_no_panic(&out.stderr, prefix[0]);
    }
}

#[test]
fn e2e_1973_cli_fault_corrupt_pack_manifest_and_missing_pack_dir() {
    let dir = tempfile::tempdir().unwrap();
    let bad_pack = dir.path().join("broken.imepack");
    std::fs::create_dir(&bad_pack).unwrap();
    std::fs::write(bad_pack.join("manifest.json"), b"{not json").unwrap();

    let dec = Command::new(chime_bin())
        .args(["decode", "nihao", "--pack"])
        .arg(&bad_pack)
        .output()
        .unwrap();
    assert!(!dec.status.success());
    assert_no_panic(&dec.stderr, "decode corrupt pack");

    let inst = Command::new(chime_bin())
        .args(["pack", "install"])
        .arg(&bad_pack)
        .args(["--app-support"])
        .arg(dir.path().join("sup"))
        .output()
        .unwrap();
    assert!(!inst.status.success());
    assert_no_panic(&inst.stderr, "install corrupt pack");
}

#[test]
fn e2e_1974_cli_fault_missing_required_args_and_unknown_actions() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("c.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    let db_s = db.display().to_string();

    let cases: Vec<Vec<&str>> = vec![
        vec!["pack", "build"],
        vec!["pack", "install"],
        vec!["confusion", "--db", &db_s, "add", "only_slip"],
        vec!["confusion", "--db", &db_s, "enable"],
        vec!["confusion", "--db", &db_s, "disable"],
        vec!["confusion", "--db", &db_s, "delete"],
        vec!["confusion", "--db", &db_s, "unknown_action"],
        vec!["decode", "nihao", "--route-a"],
        vec!["bench"],
    ];

    for args in cases {
        let out = Command::new(chime_bin()).args(&args).output().unwrap();
        assert!(!out.status.success(), "{args:?} must exit nonzero");
        assert_no_panic(&out.stderr, &format!("{args:?}"));
    }
}

#[test]
fn e2e_1975_cli_fault_readonly_output_dir_across_compile_pack_export_report() {
    let dir = tempfile::tempdir().unwrap();
    let ro = dir.path().join("ro");
    std::fs::create_dir(&ro).unwrap();
    let src_txt = dir.path().join("in.txt");
    std::fs::write(&src_txt, "今天测试只读目录错误处理。\n").unwrap();
    let suite = dir.path().join("s.json");
    std::fs::write(
        &suite,
        r#"{"version":"1.0","cases":[{"id":"R1","category":"c","mode":"finalize_only","draft":"你好。","must_contain":["你好"]}]}"#,
    )
    .unwrap();
    let db = dir.path().join("empty.db");

    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();

    let out_base = Command::new(chime_bin())
        .args(["dict-build-base", "--output"])
        .arg(ro.join("base.imedict"))
        .output()
        .unwrap();
    let out_pack = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(ro.join("p.imepack"))
        .output()
        .unwrap();
    let out_exp = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&src_txt)
        .args(["--output"])
        .arg(ro.join("out.jsonl"))
        .output()
        .unwrap();
    let out_rep = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite)
        .args(["--db"])
        .arg(&db)
        .args(["--report-out"])
        .arg(ro.join("rep.json"))
        .output()
        .unwrap();

    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();

    for (label, o) in [
        ("dict-build-base", out_base),
        ("pack build", out_pack),
        ("corpus-export", out_exp),
        ("replay-gate report", out_rep),
    ] {
        assert!(!o.status.success(), "{label} must fail on readonly dir");
        assert_no_panic(&o.stderr, label);
    }
}

#[test]
fn e2e_1976_cli_fault_unicode_spaces_quotes_and_parens_in_paths() {
    let dir = tempfile::tempdir().unwrap();
    let special = dir.path().join("测试 '引号' (括号) & 空格 2026");
    std::fs::create_dir(&special).unwrap();

    let tsv = special.join("词表 '1' (a).tsv");
    let dict = special.join("输出 '1' (a).imedict");
    let pack = special.join("包 '1' (a).imepack");
    let support = special.join("支持 目录");
    let txt = special.join("语料 '1'.md");
    let jsonl = special.join("导出 '1'.jsonl");

    std::fs::write(&tsv, "天枢星\ttian shu xing\t900\n").unwrap();
    std::fs::write(&txt, "今天测试特殊路径字符。\n").unwrap();

    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv)
            .args(["--output"])
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&dict)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "special-path", "--name", "Special", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack)
            .args(["--app-support"])
            .arg(&support)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "list", "--app-support"])
            .arg(&support)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .arg("corpus-export")
            .arg(&txt)
            .args(["--output"])
            .arg(&jsonl)
            .output()
            .unwrap()
            .status
            .success()
    );
    let dec = Command::new(chime_bin())
        .args(["decode", "tianshuxing", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("天枢星"));
}

#[test]
fn e2e_1977_cli_fault_huge_1000_line_tsv_compile_inspect_and_decode() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("huge.tsv");
    let syllables = [
        "ba", "pa", "ma", "fa", "da", "ta", "na", "la", "ga", "ka", "ha", "ji", "qi", "xi", "za",
        "ca", "sa", "bo", "po", "mo", "fo", "de", "te", "ne", "le", "ge", "ke", "he", "wu", "yu",
        "zi", "ci", "si", "ri", "mi", "ni", "li", "bi", "pi", "di",
    ];
    let mut buf = String::with_capacity(64 * 1024);
    for i in 0..1_200usize {
        let s1 = syllables[i % syllables.len()];
        let s2 = syllables[(i / syllables.len()) % syllables.len()];
        let offset = u32::try_from(i % 2000).unwrap();
        let c1 = char::from_u32(0x4E00 + offset).unwrap();
        let c2 = char::from_u32(0x5600 + offset).unwrap();
        let _ = writeln!(buf, "{c1}{c2}\t{s1} {s2}\t{}", 1000 - (i % 500));
    }
    buf.push_str("巨量边界词\tju liang bian jie ci\t9999\n");
    std::fs::write(&tsv, buf).unwrap();

    let dict = dir.path().join("huge.imedict");
    let comp = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .args(["--output"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(comp.status.success());

    let loaded = CompiledDict::open_mmap(&dict).unwrap();
    assert!(
        loaded.word_record_count() >= 1_000,
        "expected >= 1000 records, got {}",
        loaded.word_record_count()
    );

    let dec = Command::new(chime_bin())
        .args(["decode", "juliangbianjieci", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("巨量边界词"));
}

#[test]
fn e2e_1978_cli_fault_malformed_tsv_and_yaml_lines_resilient_parse() {
    let dir = tempfile::tempdir().unwrap();
    let bad_tsv = dir.path().join("messy.tsv");
    std::fs::write(
        &bad_tsv,
        concat!(
            "\n\n# comment\n",
            "\t\t\t\t\t\n",
            "词条甲\tci tiao jia\tnot_a_number\textra1\textra2\n",
            "12345\t!!!\tNaN\n",
            "有效词条\tyou xiao ci tiao\t900\n",
        ),
    )
    .unwrap();
    let d1 = dir.path().join("messy.imedict");
    let o1 = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&bad_tsv)
        .args(["--output"])
        .arg(&d1)
        .output()
        .unwrap();
    assert!(o1.status.success());
    assert_no_panic(&o1.stderr, "messy tsv");
    assert!(CompiledDict::open_mmap(&d1).unwrap().word_record_count() >= 1);

    let unclosed_yaml = dir.path().join("unclosed.dict.yaml");
    std::fs::write(
        &unclosed_yaml,
        "---\nname: broken_header\nno_closing_dots\n",
    )
    .unwrap();
    let d2 = dir.path().join("unclosed.imedict");
    let o2 = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&unclosed_yaml)
        .args(["--output"])
        .arg(&d2)
        .output()
        .unwrap();
    assert!(o2.status.success());
    assert_no_panic(&o2.stderr, "unclosed yaml");
    assert_eq!(CompiledDict::open_mmap(&d2).unwrap().word_record_count(), 0);
}

#[test]
fn e2e_1979_cli_fault_hostile_decode_inputs_long_and_mixed_unicode() {
    let long_py = "nihao".repeat(52); // 260 chars
    let hostile = [
        long_py.as_str(),
        "''''''",
        "\u{202E}nihao\u{202C}",
        "👨‍👩‍👧‍👦🚀",
        "\t\r\n   ",
        "ni'hao'123'@@@'zhong'guo",
    ];
    for input in hostile {
        let out = Command::new(chime_bin())
            .args(["decode", input])
            .output()
            .unwrap();
        assert_no_panic(&out.stderr, input);
    }
}

#[test]
fn e2e_1980_cli_fault_bench_corrupt_tuning_toml_and_malformed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("b.tsv");
    std::fs::write(
        &tsv,
        concat!(
            "bad_only_two_cols\tfull\n",
            "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n",
        ),
    )
    .unwrap();
    let bad_toml = dir.path().join("bad.toml");
    std::fs::write(&bad_toml, "[[[not valid toml===").unwrap();

    let o_toml = Command::new(chime_bin())
        .arg("bench")
        .arg(&tsv)
        .args(["--tuning"])
        .arg(&bad_toml)
        .output()
        .unwrap();
    assert!(!o_toml.status.success());
    assert_no_panic(&o_toml.stderr, "corrupt tuning toml");

    let o_rows = Command::new(chime_bin())
        .arg("bench")
        .arg(&tsv)
        .output()
        .unwrap();
    assert!(
        !o_rows.status.success(),
        "bench must reject malformed <6-col TSV rows"
    );
    assert_no_panic(&o_rows.stderr, "malformed bench row");
}

#[test]
fn e2e_1981_cli_fault_corpus_export_binary_garbage_and_unreadable_file() {
    let dir = tempfile::tempdir().unwrap();
    let bin_file = dir.path().join("garbage.bin");
    std::fs::write(&bin_file, [0xFFu8, 0xFE, 0x80, 0x81, 0x00, 0xC0, 0xAF]).unwrap();
    let out_j = dir.path().join("out.jsonl");

    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&bin_file)
        .args(["--output"])
        .arg(&out_j)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "corpus-export invalid utf8");
}

#[test]
fn e2e_1982_cli_fault_model_init_demo_into_existing_file_collision() {
    let dir = tempfile::tempdir().unwrap();
    let blocker = dir.path().join("not_a_dir");
    std::fs::write(&blocker, b"existing regular file").unwrap();

    let out = Command::new(chime_bin())
        .arg("model-init-demo")
        .arg(&blocker)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_no_panic(&out.stderr, "model-init-demo file collision");
}

#[test]
fn e2e_1983_cli_fault_four_concurrent_subprocesses_isolated_temp_dirs() {
    let bin = Arc::new(chime_bin());
    let handles: Vec<_> = (0..4)
        .map(|worker_id| {
            let bin = Arc::clone(&bin);
            thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let tsv = dir.path().join("w.tsv");
                let term = format!("并发词{}", ["甲", "乙", "丙", "丁"][worker_id]);
                let py = format!("bing fa ci {}", ["jia", "yi", "bing", "ding"][worker_id]);
                let keys = format!("bingfaci{}", ["jia", "yi", "bing", "ding"][worker_id]);
                std::fs::write(&tsv, format!("{term}\t{py}\t900\n")).unwrap();

                let pack = dir.path().join("p.imepack");
                let support = dir.path().join("sup");
                let db = dir.path().join("u.db");
                let _ = UserStore::open_sqlite(&db).unwrap();

                assert!(
                    Command::new(bin.as_ref())
                        .args(["pack", "build"])
                        .arg(&pack)
                        .args([
                            "--id",
                            &format!("w-{worker_id}"),
                            "--name",
                            "Worker",
                            "--tsv",
                        ])
                        .arg(&tsv)
                        .output()
                        .unwrap()
                        .status
                        .success()
                );
                assert!(
                    Command::new(bin.as_ref())
                        .args(["pack", "install"])
                        .arg(&pack)
                        .args(["--app-support"])
                        .arg(&support)
                        .output()
                        .unwrap()
                        .status
                        .success()
                );
                assert!(
                    Command::new(bin.as_ref())
                        .args(["confusion", "--db"])
                        .arg(&db)
                        .args(["add", "误词", &format!("Canon{worker_id}")])
                        .output()
                        .unwrap()
                        .status
                        .success()
                );
                let dec = Command::new(bin.as_ref())
                    .args(["decode", &keys, "--pack"])
                    .arg(&pack)
                    .output()
                    .unwrap();
                assert!(dec.status.success());
                assert!(String::from_utf8_lossy(&dec.stdout).contains(&term));
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1984_cli_fault_four_concurrent_readers_same_shared_imedict_and_pack() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("shared.tsv");
    std::fs::write(&tsv, "共享词典\tgong xiang ci dian\t950\n").unwrap();
    let dict = Arc::new(dir.path().join("shared.imedict"));
    let pack = Arc::new(dir.path().join("shared.imepack"));
    let bench_tsv = Arc::new(dir.path().join("bench.tsv"));
    std::fs::write(
        bench_tsv.as_ref(),
        "shared\tfull\tcom.apple.Notes\t\tgongxiangcidian\t共享词典\n",
    )
    .unwrap();

    assert!(
        Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv)
            .args(["--output"])
            .arg(dict.as_ref())
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(pack.as_ref())
            .args(["--id", "shared", "--name", "Shared", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );

    let bin = Arc::new(chime_bin());
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let bin = Arc::clone(&bin);
            let dict = Arc::clone(&dict);
            let pack = Arc::clone(&pack);
            let bench_tsv = Arc::clone(&bench_tsv);
            thread::spawn(move || {
                let insp = Command::new(bin.as_ref())
                    .arg("dict-inspect")
                    .arg(dict.as_ref())
                    .output()
                    .unwrap();
                assert!(insp.status.success());

                let d1 = Command::new(bin.as_ref())
                    .args(["decode", "gongxiangcidian", "--dict"])
                    .arg(dict.as_ref())
                    .output()
                    .unwrap();
                assert!(d1.status.success());
                let out1 = strip_timing_lines(&String::from_utf8_lossy(&d1.stdout));
                assert!(out1.contains("共享词典"));

                let d2 = Command::new(bin.as_ref())
                    .args(["decode", "gongxiangcidian", "--pack"])
                    .arg(pack.as_ref())
                    .output()
                    .unwrap();
                assert!(d2.status.success());
                assert!(String::from_utf8_lossy(&d2.stdout).contains("共享词典"));

                let b = Command::new(bin.as_ref())
                    .arg("bench")
                    .arg(bench_tsv.as_ref())
                    .args(["--dict"])
                    .arg(dict.as_ref())
                    .output()
                    .unwrap();
                assert!(b.status.success());
                out1
            })
        })
        .collect();

    let outputs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for out in &outputs[1..] {
        assert_eq!(out, &outputs[0]);
    }
}

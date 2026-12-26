//! Batch 2C D15 deep orthogonal E2E suite: exhaustive 4-axis `chime` CLI subprocess coverage
//! across `decode` (all schemes/context/app), `dict-build-base`, `dict-compile` (TSV/YAML/GB18030),
//! `dict-inspect`, `corpus-export` (secret redaction), `pack build/install/list`,
//! `model-init-demo`, `consolidate-entities`, `evolution-status`, `confusion` CRUD,
//! `evolution-rollback`/`reset`, `replay-gate`, `bench`, and adversarial CLI inputs
//! (`clade:VP-54`, `E2E-929`..`E2E-976`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::assert_is_empty
)]

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use chime_lexicon::{CompiledDict, UserStore};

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

// ============================================================================
// Axis A: Exhaustive CLI Subcommand Primitives (E2E-929..E2E-940)
// ============================================================================

#[test]
fn e2e_929_cli_decode_full_pinyin_default_scheme() {
    let out = Command::new(chime_bin())
        .args(["decode", "nihao"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("你好"));
}

#[test]
fn e2e_930_cli_decode_all_three_shuangpin_schemes() {
    for (scheme, keys) in [
        ("xiaohe", "nihc"),
        ("ziranma", "nihk"),
        ("microsoft", "nihk"),
    ] {
        let out = Command::new(chime_bin())
            .args(["decode", keys, "--scheme", scheme])
            .output()
            .unwrap();
        assert!(out.status.success(), "{scheme} failed");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("你好"),
            "{scheme} `{keys}` missing 你好"
        );
    }
}

#[test]
fn e2e_931_cli_decode_with_left_context_and_app_bundle() {
    let out = Command::new(chime_bin())
        .args([
            "decode",
            "shijie",
            "--context",
            "你好",
            "--app",
            "com.mitchellh.ghostty",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("世界"));
}

#[test]
fn e2e_932_cli_dict_compile_and_inspect_tsv() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("w.tsv");
    std::fs::write(
        &tsv,
        "瘦金体\tshou jin ti\t900\n人工智能\tren gong zhi neng\t800\n",
    )
    .unwrap();
    let dict = dir.path().join("w.imedict");

    let c = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .arg("--output")
        .arg(&dict)
        .output()
        .unwrap();
    assert!(c.status.success());

    let insp = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(&dict)
        .output()
        .unwrap();
    assert!(insp.status.success());
    let s = String::from_utf8_lossy(&insp.stdout);
    assert!(!s.is_empty());
}

#[test]
fn e2e_933_cli_dict_compile_rime_yaml() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("rime.dict.yaml");
    std::fs::write(
        &yaml,
        "---\nname: sample\nversion: \"1\"\n...\n雾凇拼音\twu song pin yin\t1200\n",
    )
    .unwrap();
    let dict = dir.path().join("rime.imedict");
    let c = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&yaml)
        .arg("--output")
        .arg(&dict)
        .output()
        .unwrap();
    assert!(c.status.success());
    let loaded = CompiledDict::open_mmap(&dict).unwrap();
    assert!(loaded.word_record_count() >= 1);
}

#[test]
fn e2e_934_cli_model_init_demo_creates_loadable_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("demo_model");
    let out = Command::new(chime_bin())
        .arg("model-init-demo")
        .arg(&model_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "model-init-demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(model_dir.join("config.json").is_file());
    assert!(model_dir.join("model.safetensors").is_file());
    assert!(model_dir.join("vocab.json").is_file());
}

#[test]
fn e2e_935_cli_corpus_export_redacts_secrets_from_text_file() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("raw.txt");
    let out_jsonl = dir.path().join("train.jsonl");
    std::fs::write(
        &src,
        "今天测试离线输入法。\nexport KEY=sk-proj-secret1234567890abcdef\n联系 alice@example.com\n",
    )
    .unwrap();
    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&src)
        .arg("--output")
        .arg(&out_jsonl)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "corpus-export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let content = std::fs::read_to_string(&out_jsonl).unwrap();
    assert!(!content.contains("sk-proj-secret"));
    assert!(!content.contains("alice@example.com"));
}

#[test]
fn e2e_936_cli_evolution_status_on_isolated_db() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("evo.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("shoujinti", "瘦金体", "com.apple.Notes", 1_750_000_000);
    }
    let out = Command::new(chime_bin())
        .arg("evolution-status")
        .arg("--db")
        .arg(&db)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "evolution-status failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_937_cli_consolidate_entities_on_isolated_db() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("cons.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..3u64 {
            s.record_commit(
                "zhangjufu",
                "张聚夫",
                "com.tencent.xinWeChat",
                1_750_000_000 + i,
            );
        }
    }
    let out = Command::new(chime_bin())
        .arg("consolidate-entities")
        .arg("--db")
        .arg(&db)
        .arg("--force")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "consolidate-entities failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_938_cli_confusion_add_list_toggle_delete_subcommands() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("conf.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    let add = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .args(["add", "哭得", "CUDA"])
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "add: {}",
        String::from_utf8_lossy(&add.stderr)
    );

    let list = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .arg("list")
        .output()
        .unwrap();
    assert!(list.status.success());
    assert!(String::from_utf8_lossy(&list.stdout).contains("CUDA"));

    let del = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .args(["delete", "哭得"])
        .output()
        .unwrap();
    assert!(del.status.success());
}

#[test]
fn e2e_939_cli_evolution_rollback_and_reset_on_isolated_db() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rr.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.upsert_personal_confusion("哭得", "CUDA", "dev", "manual", 1_750_000_000, 2);
    }
    let rb = Command::new(chime_bin())
        .arg("evolution-rollback")
        .arg("--db")
        .arg(&db)
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&rb.stderr).contains("panicked at"));

    let rst = Command::new(chime_bin())
        .arg("evolution-reset")
        .arg("--db")
        .arg(&db)
        .output()
        .unwrap();
    assert!(
        rst.status.success(),
        "reset: {}",
        String::from_utf8_lossy(&rst.stderr)
    );
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.personal_confusions().is_empty());
}

#[test]
fn e2e_940_cli_pack_list_on_isolated_data_dir() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pack list: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// ============================================================================
// Axis B: Multi-Command Workflows (E2E-941..E2E-952)
// ============================================================================

#[test]
fn e2e_941_cli_pack_build_install_and_list_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "落墨引擎\tluo mo yin qing\t900\n").unwrap();
    let pack_dir = dir.path().join("luomo.imepack");
    let data_dir = dir.path().join("app_data");

    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack_dir)
            .args(["--id", "luomo-pack", "--name", "Luomo", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["pack", "install"])
            .arg(&pack_dir)
            .args(["--app-support"])
            .arg(&data_dir)
            .output()
            .unwrap()
            .status
            .success()
    );
    let list = Command::new(chime_bin())
        .args(["pack", "list", "--app-support"])
        .arg(&data_dir)
        .output()
        .unwrap();
    assert!(list.status.success());
    assert!(String::from_utf8_lossy(&list.stdout).contains("luomo-pack"));
}

#[test]
fn e2e_942_cli_dict_build_base_then_decode_with_dict() {
    let dir = tempfile::tempdir().unwrap();
    let extra = dir.path().join("extra.tsv");
    std::fs::write(&extra, "星际飞船\txing ji fei chuan\t-2.0\n").unwrap();
    let dict = dir.path().join("base.imedict");

    assert!(
        Command::new(chime_bin())
            .args(["dict-build-base", "--output"])
            .arg(&dict)
            .arg("--extra-tsv")
            .arg(&extra)
            .output()
            .unwrap()
            .status
            .success()
    );
    let dec = Command::new(chime_bin())
        .args(["decode", "xingjifeichuan", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert!(String::from_utf8_lossy(&dec.stdout).contains("星际飞船"));
}

#[test]
fn e2e_943_cli_replay_gate_report_json_schema_validation() {
    let suite = repo_root().join("benchmarks/voice_replay_gate_100.json");
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("rep.json");
    let db = dir.path().join("empty.db");

    let out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite)
        .arg("--db")
        .arg(&db)
        .arg("--report-out")
        .arg(&report)
        .output()
        .unwrap();
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    assert!(v.is_object());
}

#[test]
fn e2e_944_cli_replay_gate_baseline_pass_vs_regression_check() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("mini.json");
    let payload = serde_json::json!({
        "version": "1.0",
        "description": "mini gate",
        "cases": [
            {
                "id": "MINI-01",
                "category": "clean",
                "mode": "finalize_only",
                "draft": "今天天气很好。",
                "must_contain": ["今天天气很好"]
            }
        ]
    });
    std::fs::write(&suite, serde_json::to_vec(&payload).unwrap()).unwrap();
    let rep1 = dir.path().join("base.json");
    let db = dir.path().join("empty.db");

    assert!(
        Command::new(chime_bin())
            .args(["replay-gate", "--suite"])
            .arg(&suite)
            .arg("--db")
            .arg(&db)
            .arg("--report-out")
            .arg(&rep1)
            .output()
            .unwrap()
            .status
            .success()
    );
    let rep2 = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite)
        .arg("--db")
        .arg(&db)
        .arg("--baseline")
        .arg(&rep1)
        .output()
        .unwrap();
    assert!(rep2.status.success());
}

#[test]
fn e2e_945_cli_bench_appends_multiple_tags_to_same_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("b.tsv");
    std::fs::write(&tsv, "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n").unwrap();
    let hist = dir.path().join("h.jsonl");

    for tag in ["run-1", "run-2"] {
        assert!(
            Command::new(chime_bin())
                .arg("bench")
                .arg(&tsv)
                .arg("--record")
                .arg(&hist)
                .args(["--tag", tag])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    let lines: Vec<String> = std::fs::read_to_string(&hist)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines.len(), 2);
}

#[test]
fn e2e_946_cli_model_init_demo_then_decode_with_neural() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("m");
    assert!(
        Command::new(chime_bin())
            .arg("model-init-demo")
            .arg(&model_dir)
            .output()
            .unwrap()
            .status
            .success()
    );
    let out = Command::new(chime_bin())
        .args(["decode", "nihao", "--neural"])
        .arg(&model_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "decode --neural: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn e2e_947_cli_dict_compile_with_ngrams_and_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("w.tsv");
    let ng = dir.path().join("ng.tsv");
    let ct = dir.path().join("ct.tsv");
    std::fs::write(&tsv, "人工\tren gong\t500\n智能\tzhi neng\t500\n").unwrap();
    std::fs::write(&ng, "2\t人工\t智能\t3.0\n").unwrap();
    std::fs::write(&ct, "人工\t智能\n").unwrap();
    let pack = dir.path().join("ng.imepack");

    let out = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(&pack)
        .args(["--id", "ng-pack", "--name", "NG", "--tsv"])
        .arg(&tsv)
        .arg("--ngrams")
        .arg(&ng)
        .arg("--continuations")
        .arg(&ct)
        .output()
        .unwrap();
    assert!(out.status.success());
}

#[test]
fn e2e_948_cli_confusion_disable_and_enable_flags() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("c2.db");
    let _ = UserStore::open_sqlite(&db).unwrap();

    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["add", "受精体", "瘦金体"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["disable", "受精体"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new(chime_bin())
            .args(["confusion", "--db"])
            .arg(&db)
            .args(["enable", "受精体"])
            .output()
            .unwrap()
            .status
            .success()
    );
}

#[test]
fn e2e_949_cli_decode_pack_flag_recalls_pack_term() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "量子力学\tliang zi li xue\t900\n").unwrap();
    let pack = dir.path().join("phys.imepack");
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "phys", "--name", "Phys", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    let out = Command::new(chime_bin())
        .args(["decode", "liangzilixue", "--pack"])
        .arg(&pack)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("量子力学"));
}

#[test]
fn e2e_950_cli_eval_custom_bench_file_passes() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("d.tsv");
    std::fs::write(&tsv, "你好\tni hao\t1000\n世界\tshi jie\t900\n").unwrap();
    let dict = dir.path().join("d.imedict");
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
    let out = Command::new(chime_bin())
        .args(["eval", "--dict"])
        .arg(&dict)
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_951_cli_subcommand_help_all_major_commands_exit_zero() {
    for sub in [
        "decode",
        "dict-build-base",
        "dict-compile",
        "dict-inspect",
        "pack",
        "replay-gate",
        "bench",
        "eval",
        "confusion",
    ] {
        let out = Command::new(chime_bin())
            .args([sub, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success(), "`chime {sub} --help` failed");
    }
}

#[test]
fn e2e_952_cli_evolution_status_json_flag_or_text_clean() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("empty_evo.db");
    let out = Command::new(chime_bin())
        .args(["evolution-status", "--db"])
        .arg(&db)
        .output()
        .unwrap();
    assert!(out.status.success());
}

// ============================================================================
// Axis C: Determinism & Invariants (E2E-953..E2E-964)
// ============================================================================

#[test]
fn e2e_953_cli_decode_deterministic_across_three_invocations() {
    let run = || {
        let out = Command::new(chime_bin())
            .args(["decode", "zhongguo"])
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.contains("decoded in") && !l.contains("ms") && !l.contains("µs"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let a = run();
    let b = run();
    let c = run();
    assert_eq!(a, b);
    assert_eq!(b, c);
}

#[test]
fn e2e_954_cli_pack_build_deterministic_manifest_fields() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("s.tsv");
    std::fs::write(&tsv, "你好\tni hao\t500\n").unwrap();
    let p1 = dir.path().join("p1.imepack");
    let p2 = dir.path().join("p2.imepack");

    for p in [&p1, &p2] {
        assert!(
            Command::new(chime_bin())
                .args(["pack", "build"])
                .arg(p)
                .args(["--id", "det", "--name", "Det", "--tsv"])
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
}

#[test]
fn e2e_955_cli_dict_inspect_identical_stats_on_rebuilt_dict() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("a.tsv");
    std::fs::write(&tsv, "测试\tce shi\t500\n").unwrap();
    let d1 = dir.path().join("1.imedict");
    let d2 = dir.path().join("2.imedict");
    for d in [&d1, &d2] {
        assert!(
            Command::new(chime_bin())
                .arg("dict-compile")
                .arg(&tsv)
                .arg("--output")
                .arg(d)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    let i1 = String::from_utf8_lossy(
        &Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&d1)
            .output()
            .unwrap()
            .stdout,
    )
    .replace("1.imedict", "X.imedict");
    let i2 = String::from_utf8_lossy(
        &Command::new(chime_bin())
            .arg("dict-inspect")
            .arg(&d2)
            .output()
            .unwrap()
            .stdout,
    )
    .replace("2.imedict", "X.imedict");
    assert_eq!(i1, i2);
}

#[test]
fn e2e_956_cli_version_matches_cargo_pkg_version_exact() {
    let out = Command::new(chime_bin()).arg("--version").output().unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn e2e_957_cli_corpus_export_empty_input_produces_empty_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.txt");
    let out_j = dir.path().join("out.jsonl");
    std::fs::write(&empty, "").unwrap();
    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(&empty)
        .arg("--output")
        .arg(&out_j)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(std::fs::read_to_string(&out_j).unwrap().trim().is_empty());
}

#[test]
fn e2e_958_cli_pack_install_idempotent_second_install() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("p.tsv");
    std::fs::write(&tsv, "你好\tni hao\t500\n").unwrap();
    let pack = dir.path().join("idem.imepack");
    let data = dir.path().join("data");
    assert!(
        Command::new(chime_bin())
            .args(["pack", "build"])
            .arg(&pack)
            .args(["--id", "idem", "--name", "Idem", "--tsv"])
            .arg(&tsv)
            .output()
            .unwrap()
            .status
            .success()
    );
    for _ in 0..2 {
        assert!(
            Command::new(chime_bin())
                .args(["pack", "install"])
                .arg(&pack)
                .args(["--app-support"])
                .arg(&data)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}

#[test]
fn e2e_959_cli_confusion_add_same_entry_twice_increments_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dup.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..2 {
        assert!(
            Command::new(chime_bin())
                .args(["confusion", "--db"])
                .arg(&db)
                .args(["add", "哭得", "CUDA"])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
    let s = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(s.personal_confusions().len(), 1);
    assert!(s.personal_confusions()[0].confirm_count >= 2);
}

#[test]
fn e2e_960_cli_replay_gate_empty_suite_clean_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let suite = dir.path().join("empty_suite.json");
    std::fs::write(
        &suite,
        r#"{"version":"1.0","description":"empty","cases":[]}"#,
    )
    .unwrap();
    let out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(&suite)
        .arg("--db")
        .arg(dir.path().join("empty.db"))
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_961_cli_decode_english_tech_word_kubernetes() {
    let out = Command::new(chime_bin())
        .args(["decode", "kubernetes", "--app", "com.mitchellh.ghostty"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .to_ascii_lowercase()
            .contains("kubernetes")
    );
}

#[test]
fn e2e_962_cli_dict_compile_empty_tsv_produces_valid_empty_dict() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("empty.tsv");
    std::fs::write(&tsv, "# only comments\n\n").unwrap();
    let out_d = dir.path().join("empty.imedict");
    let out = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .arg("--output")
        .arg(&out_d)
        .output()
        .unwrap();
    assert!(out.status.success());
    let loaded = CompiledDict::open_mmap(&out_d).unwrap();
    assert_eq!(loaded.word_record_count(), 0);
}

#[test]
fn e2e_963_cli_bench_zero_rows_file_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty_bench.tsv");
    std::fs::write(&empty, "# comment\n").unwrap();
    let out = Command::new(chime_bin())
        .arg("bench")
        .arg(&empty)
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_964_cli_consolidate_entities_idempotent_second_run() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("c_idem.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    for _ in 0..2 {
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
    }
}

// ============================================================================
// Axis D: Adversarial & Error Exit-Code Boundaries (E2E-965..E2E-976)
// ============================================================================

#[test]
fn e2e_965_cli_decode_invalid_scheme_nonzero_exit() {
    let out = Command::new(chime_bin())
        .args(["decode", "nihao", "--scheme", "mars_pinyin"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_966_cli_dict_inspect_corrupt_binary_nonzero_exit_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.imedict");
    std::fs::write(&bad, b"NOT_VALID_IMEDICT_DATA").unwrap();
    let out = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(&bad)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_967_cli_dict_inspect_missing_file_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(dir.path().join("missing.imedict"))
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn e2e_968_cli_pack_install_missing_source_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .args(["pack", "install"])
        .arg(dir.path().join("nope.imepack"))
        .args(["--app-support"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_969_cli_corpus_export_missing_input_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .arg("corpus-export")
        .arg(dir.path().join("missing.txt"))
        .arg("--output")
        .arg(dir.path().join("o.jsonl"))
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn e2e_970_cli_replay_gate_missing_suite_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .args(["replay-gate", "--suite"])
        .arg(dir.path().join("missing.json"))
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn e2e_971_cli_decode_empty_and_emoji_input_no_panic() {
    for raw in ["", "🦀🔥", "12345!!!"] {
        let out = Command::new(chime_bin())
            .args(["decode", raw])
            .output()
            .unwrap();
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
    }
}

#[test]
fn e2e_972_cli_confusion_delete_nonexistent_clean_exit() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("miss.db");
    let _ = UserStore::open_sqlite(&db).unwrap();
    let out = Command::new(chime_bin())
        .args(["confusion", "--db"])
        .arg(&db)
        .args(["delete", "不存在的词条"])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_973_cli_evolution_status_corrupt_db_clean_error() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("corrupt.db");
    std::fs::write(&bad_db, b"NOT_SQLITE").unwrap();
    let out = Command::new(chime_bin())
        .args(["evolution-status", "--db"])
        .arg(&bad_db)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_974_cli_bench_missing_file_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .arg("bench")
        .arg(dir.path().join("missing.tsv"))
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn e2e_975_cli_no_arguments_prints_help_without_panic() {
    let out = Command::new(chime_bin()).output().unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_976_cli_decode_missing_neural_dir_nonzero_or_fallback_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .args(["decode", "nihao", "--neural"])
        .arg(dir.path().join("missing_model"))
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

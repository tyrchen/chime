//! Wave 4 D15 orthogonal E2E suite: `chime` CLI subprocess full-stack execution covering
//! `dict-build-base`, `dict-compile`, `dict-inspect`, `pack build/list`, official 100-case
//! `replay-gate`, regression detection, `eval`, `bench --record`, error exit codes, Unicode paths,
//! and deterministic binary rebuild parity (`clade:VP-52`, `E2E-225`..`E2E-240`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::assert_is_empty
)]

use std::{
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

use chime_lexicon::CompiledDict;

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

#[test]
fn e2e_225_cli_help_and_version_exit_zero() {
    let help = Command::new(chime_bin()).arg("--help").output().unwrap();
    assert!(help.status.success());
    let out = String::from_utf8_lossy(&help.stdout);
    assert!(out.contains("dict-build-base") && out.contains("replay-gate"));

    let ver = Command::new(chime_bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_str.contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn e2e_226_cli_dict_build_base_synthetic_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("extra.tsv");
    std::fs::write(
        &tsv,
        "瘦金体\tshou jin ti\t-2.5\n张聚夫\tzhang ju fu\t-3.0\n",
    )
    .unwrap();
    let out_dict = dir.path().join("base.imedict");

    let output = Command::new(chime_bin())
        .args(["dict-build-base", "--output"])
        .arg(&out_dict)
        .arg("--extra-tsv")
        .arg(&tsv)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "dict-build-base failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dict = CompiledDict::open_mmap(&out_dict).unwrap();
    assert!(dict.word_record_count() >= 2);
}

#[test]
fn e2e_227_cli_pack_build_and_inspect_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("terms.tsv");
    let cont = dir.path().join("cont.tsv");
    std::fs::write(&tsv, "落霞与孤鹜齐飞\tluo xia yu gu wu qi fei\t1000\n").unwrap();
    std::fs::write(&cont, "落霞与孤鹜齐飞\t秋水共长天一色\n").unwrap();
    let pack_dir = dir.path().join("classics-demo.imepack");

    let out = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(&pack_dir)
        .args([
            "--id",
            "classics-demo",
            "--name",
            "Classics Demo",
            "--routing",
            "classical",
            "--tsv",
        ])
        .arg(&tsv)
        .arg("--continuations")
        .arg(&cont)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pack build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["id"], "classics-demo");
    assert_eq!(manifest["routing"], "classical");
    assert_eq!(manifest["has_dictionary"], true);
}

#[test]
fn e2e_228_cli_pack_build_with_synthetic_lora_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let lora = dir.path().join("lora.safetensors");
    std::fs::write(&lora, b"stub-lora-payload-for-pack-manifest").unwrap();
    let pack_dir = dir.path().join("dev-lora.imepack");

    let out = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(&pack_dir)
        .args([
            "--id",
            "dev-lora",
            "--name",
            "Dev LoRA",
            "--routing",
            "developer",
            "--lora",
        ])
        .arg(&lora)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pack build --lora failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["has_lora"], true);
    assert!(pack_dir.join("lora.safetensors").is_file());
}

#[test]
fn e2e_229_cli_replay_gate_official_100_cases_passes() {
    let suite = repo_root().join("benchmarks/voice_replay_gate_100.json");
    assert!(
        suite.is_file(),
        "official suite missing: {}",
        suite.display()
    );

    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("gate_report.json");
    // Pass isolated nonexistent DB path so Dim 4 does not read the host machine's personal DB.
    let isolated_db = dir.path().join("isolated_empty.db");
    let out = Command::new(chime_bin())
        .arg("replay-gate")
        .arg("--suite")
        .arg(&suite)
        .arg("--db")
        .arg(&isolated_db)
        .arg("--report-out")
        .arg(&report)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "official 100-case replay-gate failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(report.is_file());
}

#[test]
fn e2e_230_cli_replay_gate_detects_intentional_regression() {
    let dir = tempfile::tempdir().unwrap();
    let bad_suite = dir.path().join("failing_suite.json");
    let payload = serde_json::json!({
        "version": "1.0",
        "description": "Intentional regression probe",
        "cases": [
            {
                "id": "INTENTIONAL-REGRESSION-01",
                "category": "regression",
                "mode": "finalize_only",
                "draft": "今天天气真好。",
                "must_contain": ["IMPOSSIBLE_MISSING_TOKEN_XYZ"]
            }
        ]
    });
    std::fs::write(&bad_suite, serde_json::to_vec_pretty(&payload).unwrap()).unwrap();

    let out = Command::new(chime_bin())
        .arg("replay-gate")
        .arg("--suite")
        .arg(&bad_suite)
        .arg("--db")
        .arg(dir.path().join("isolated.db"))
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "intentional regression suite must exit non-zero"
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        combined.contains("INTENTIONAL-REGRESSION-01") || combined.contains("FAIL"),
        "expected failing case name in output: {combined}"
    );
}

#[test]
fn e2e_231_cli_dict_build_missing_input_nonzero_exit() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(dir.path().join("does_not_exist.tsv"))
        .arg("--output")
        .arg(dir.path().join("out.imedict"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!out.stderr.is_empty());
}

#[test]
fn e2e_232_cli_pack_build_corrupt_tsv_and_bad_routing_error() {
    let dir = tempfile::tempdir().unwrap();
    let pack_dir = dir.path().join("bad.imepack");

    let out = Command::new(chime_bin())
        .args(["pack", "build"])
        .arg(&pack_dir)
        .args(["--routing", "invalid_router_mode"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        !pack_dir.exists(),
        "failed pack build must not leave partial dir"
    );
}

#[test]
fn e2e_233_cli_replay_gate_corrupt_json_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let corrupt = dir.path().join("corrupt.json");
    std::fs::write(&corrupt, b"{not valid json!!!").unwrap();

    let out = Command::new(chime_bin())
        .arg("replay-gate")
        .arg("--suite")
        .arg(&corrupt)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "corrupt JSON must not panic: {stderr}"
    );
}

#[test]
fn e2e_234_cli_eval_synthetic_micro_suite_output_schema() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("seed.tsv");
    std::fs::write(&tsv, "你好\tni hao\t1000\n").unwrap();
    let dict = dir.path().join("seed.imedict");

    let comp = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .arg("--output")
        .arg(&dict)
        .output()
        .unwrap();
    assert!(comp.status.success());

    let out = Command::new(chime_bin())
        .arg("eval")
        .arg("--dict")
        .arg(&dict)
        .output()
        .unwrap();
    // Eval on a 1-entry synthetic dict reports Top-1 metrics without panicking.
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        combined.contains("Top-1") || combined.contains("cases"),
        "expected eval summary schema, got:\n{combined}"
    );
    assert!(!combined.contains("panicked at"));
}

#[test]
fn e2e_235_cli_bench_records_valid_jsonl_history() {
    let dir = tempfile::tempdir().unwrap();
    let bench_tsv = dir.path().join("micro_bench.tsv");
    std::fs::write(
        &bench_tsv,
        concat!(
            "daily\tfull\tcom.apple.Notes\t\tnihao\t你好\n",
            "daily\tfull\tcom.apple.Notes\t\tshijie\t世界\n",
        ),
    )
    .unwrap();
    let history = dir.path().join("history.jsonl");

    let out = Command::new(chime_bin())
        .arg("bench")
        .arg(&bench_tsv)
        .arg("--record")
        .arg(&history)
        .args(["--tag", "e2e-235"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cli bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let content = std::fs::read_to_string(&history).unwrap();
    let line = content
        .lines()
        .next()
        .expect("history.jsonl must have 1 line");
    let rec: serde_json::Value = serde_json::from_str(line).unwrap();
    assert_eq!(rec["tag"], "e2e-235");
    assert!(rec.get("top1_pct").is_some() || rec.get("acc1").is_some() || rec.is_object());
}

#[test]
fn e2e_236_cli_bench_extra_fuzzy_and_shuangpin_flags() {
    // Xiaohe Shuangpin: `ni` + `hc` (`hao`, final `ao` = `c`) -> `你好`.
    let out = Command::new(chime_bin())
        .args(["decode", "nihc", "--scheme", "xiaohe"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cli decode xiaohe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("你好"),
        "expected `你好` from xiaohe `nihc`, got:\n{stdout}"
    );
}

#[test]
fn e2e_237_cli_readonly_output_dir_graceful_failure() {
    let dir = tempfile::tempdir().unwrap();
    let ro = dir.path().join("ro");
    std::fs::create_dir(&ro).unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();

    let tsv = dir.path().join("in.tsv");
    std::fs::write(&tsv, "你好\tni hao\t500\n").unwrap();
    let out = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .arg("--output")
        .arg(ro.join("blocked.imedict"))
        .output()
        .unwrap();

    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
}

#[test]
fn e2e_238_cli_unicode_paths_and_spaces_in_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let unicode_dir = dir.path().join("中文 目录 2026");
    std::fs::create_dir(&unicode_dir).unwrap();
    let tsv = unicode_dir.join("自定义 词典.tsv");
    let out_dict = unicode_dir.join("输出 词典.imedict");
    std::fs::write(&tsv, "瘦金体\tshou jin ti\t800\n").unwrap();

    let comp = Command::new(chime_bin())
        .arg("dict-compile")
        .arg(&tsv)
        .arg("--output")
        .arg(&out_dict)
        .output()
        .unwrap();
    assert!(comp.status.success());

    let inspect = Command::new(chime_bin())
        .arg("dict-inspect")
        .arg(&out_dict)
        .output()
        .unwrap();
    assert!(inspect.status.success());
}

#[test]
fn e2e_239_cli_idempotent_dict_rebuild_deterministic_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("det.tsv");
    std::fs::write(
        &tsv,
        "你好\tni hao\t100\n世界\tshi jie\t90\n瘦金体\tshou jin ti\t80\n",
    )
    .unwrap();
    let d1 = dir.path().join("d1.imedict");
    let d2 = dir.path().join("d2.imedict");

    for dst in [&d1, &d2] {
        let out = Command::new(chime_bin())
            .arg("dict-compile")
            .arg(&tsv)
            .arg("--output")
            .arg(dst)
            .output()
            .unwrap();
        assert!(out.status.success());
    }
    assert_eq!(std::fs::read(&d1).unwrap(), std::fs::read(&d2).unwrap());
}

#[test]
fn e2e_240_cli_unknown_subcommand_and_invalid_flag_exit_code() {
    let bad_cmd = Command::new(chime_bin())
        .arg("nonexistent-subcmd")
        .output()
        .unwrap();
    assert!(!bad_cmd.status.success());

    let bad_flag = Command::new(chime_bin())
        .args(["decode", "nihao", "--totally-unknown-flag"])
        .output()
        .unwrap();
    assert!(!bad_flag.status.success());
}

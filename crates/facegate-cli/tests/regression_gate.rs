//! M6 acceptance: the regression gate passes on the committed fixture and
//! fails (non-zero exit) on a deliberately degraded one. Needs no models or
//! datasets, so it runs in CI.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn facegate(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_facegate"))
        .current_dir(root())
        .args(args)
        .output()
        .expect("running facegate")
}

fn temp(name: &str) -> String {
    std::env::temp_dir()
        .join(format!("facegate-{}-{name}", std::process::id()))
        .display()
        .to_string()
}

#[test]
fn clean_fixture_passes_the_gate() {
    let current = temp("clean.json");
    let eval = facegate(&["eval", "--protocol", "fixture", "--out", &current]);
    assert!(
        eval.status.success(),
        "{}",
        String::from_utf8_lossy(&eval.stderr)
    );
    let report = facegate(&[
        "report",
        "--compare",
        "fixtures/baseline.json",
        "--current",
        &current,
    ]);
    let stdout = String::from_utf8_lossy(&report.stdout);
    assert!(report.status.success(), "{stdout}");
    assert!(stdout.contains("PASS"));
    std::fs::remove_file(current).ok();
}

#[test]
fn degraded_fixture_fails_the_gate() {
    let current = temp("degraded.json");
    let eval = facegate(&[
        "eval",
        "--protocol",
        "fixture",
        "--degrade",
        "0.06",
        "--out",
        &current,
    ]);
    assert!(
        eval.status.success(),
        "{}",
        String::from_utf8_lossy(&eval.stderr)
    );
    let report = facegate(&[
        "report",
        "--compare",
        "fixtures/baseline.json",
        "--current",
        &current,
    ]);
    let stdout = String::from_utf8_lossy(&report.stdout);
    assert_eq!(report.status.code(), Some(1), "{stdout}");
    assert!(stdout.contains("REGRESSION") && stdout.contains("FAIL"));
    std::fs::remove_file(current).ok();
}

#[test]
fn a_looser_tolerance_cannot_hide_a_gross_regression() {
    let current = temp("degraded-tol.json");
    facegate(&[
        "eval",
        "--protocol",
        "fixture",
        "--degrade",
        "0.06",
        "--out",
        &current,
    ]);
    let report = facegate(&[
        "report",
        "--compare",
        "fixtures/baseline.json",
        "--current",
        &current,
        "--tolerance",
        "0.05",
    ]);
    assert_eq!(report.status.code(), Some(1));
    std::fs::remove_file(current).ok();
}

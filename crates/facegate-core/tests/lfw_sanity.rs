//! M1 acceptance: on 20 LFW pairs, same-identity pairs must score well above
//! different-identity pairs. Skipped (with a notice) when models or data have
//! not been fetched, so CI stays hermetic.

use std::path::{Path, PathBuf};

use facegate_core::embed::cosine;
use facegate_core::pipeline::load_rgb;
use facegate_core::{Config, Engine};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn image(root: &Path, name: &str, n: usize) -> PathBuf {
    root.join(format!("data/lfw/{name}/{name}_{n:04}.jpg"))
}

#[test]
fn same_identity_pairs_score_above_different_identity_pairs() {
    let root = root();
    let mut cfg = Config::load(&root.join("configs/default.toml")).unwrap();
    cfg.models.detector = root.join(&cfg.models.detector);
    cfg.models.embedder = root.join(&cfg.models.embedder);
    let pairs_file = root.join("data/pairs.txt");
    if !cfg.models.detector.exists() || !cfg.models.embedder.exists() || !pairs_file.exists() {
        eprintln!("SKIPPED: models/data missing; run scripts/fetch.sh");
        return;
    }
    let mut engine = Engine::new(&cfg).unwrap();
    let mut embed = |path: PathBuf| {
        let face = engine.analyze(&load_rgb(&path).unwrap()).unwrap();
        face.unwrap_or_else(|| panic!("no face in {}", path.display()))
            .embedding
    };

    // Fold 1 of pairs.txt: lines 2..=301 are matched, 302..=601 mismatched.
    let text = std::fs::read_to_string(pairs_file).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut same = Vec::new();
    let mut diff = Vec::new();
    for line in &lines[1..11] {
        let f: Vec<&str> = line.split('\t').collect();
        let a = embed(image(&root, f[0], f[1].parse().unwrap()));
        let b = embed(image(&root, f[0], f[2].parse().unwrap()));
        same.push(cosine(&a, &b));
    }
    for line in &lines[301..311] {
        let f: Vec<&str> = line.split('\t').collect();
        let a = embed(image(&root, f[0], f[1].parse().unwrap()));
        let b = embed(image(&root, f[2], f[3].parse().unwrap()));
        diff.push(cosine(&a, &b));
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let min_same = same.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_diff = diff.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!(
        "same: mean {:.3} min {:.3} | different: mean {:.3} max {:.3}",
        mean(&same),
        min_same,
        mean(&diff),
        max_diff
    );
    assert!(mean(&same) > mean(&diff) + 0.3);
    assert!(min_same > max_diff, "the 20 sanity pairs must separate");
}

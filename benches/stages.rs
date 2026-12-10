//! Criterion benchmarks: per-stage latency for the FP32 and INT8 embedders.
//!
//!     cargo bench -p facegate-core
//!
//! Needs `scripts/fetch.sh` (and `tools/quantize.py` for the INT8 group).
//! The README's p50/p95 table comes from `facegate bench`, which times the
//! same stages inside the full pipeline; this is the statistical cross-check.

use std::hint::black_box;
use std::path::{Path, PathBuf};

use criterion::{criterion_group, criterion_main, Criterion};
use facegate_core::config::RuntimeConfig;
use facegate_core::detect::{self, Detector};
use facegate_core::embed::Embedder;
use facegate_core::pipeline::load_rgb;
use facegate_core::{align, quality, Config};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn stages(c: &mut Criterion) {
    let root = root();
    let cfg = Config::load(&root.join("configs/default.toml")).expect("config");
    let image_path = root.join("data/lfw/Aaron_Eckhart/Aaron_Eckhart_0001.jpg");
    let detector_path = root.join(&cfg.models.detector);
    if !image_path.exists() || !detector_path.exists() {
        eprintln!("SKIPPED: run scripts/fetch.sh to download models and data");
        return;
    }
    let rt = RuntimeConfig {
        intra_threads: 1,
        ..cfg.runtime.clone()
    };
    let img = load_rgb(&image_path).expect("image");

    let mut detector = Detector::new(&detector_path, &cfg.detect, &rt).expect("detector");
    let dets = detector.detect(&img).expect("detect");
    let face = *detect::largest(&dets).expect("a face");
    let (aligned, _) = align::align(&img, &face.landmarks).expect("align");

    c.bench_function("detect/yunet", |b| {
        b.iter(|| detector.detect(black_box(&img)).unwrap())
    });
    c.bench_function("align/umeyama+warp", |b| {
        b.iter(|| align::align(black_box(&img), black_box(&face.landmarks)).unwrap())
    });
    c.bench_function("quality/gate", |b| {
        b.iter(|| quality::assess(black_box(&aligned), &face.landmarks, &cfg.quality))
    });

    let embedders = [
        ("embed/arcface_r50_fp32", root.join(&cfg.models.embedder)),
        (
            "embed/arcface_r50_int8",
            root.join("models/w600k_r50_int8.onnx"),
        ),
    ];
    for (name, path) in embedders {
        if !path.exists() {
            eprintln!("SKIPPED {name}: {} not found", path.display());
            continue;
        }
        let mut embedder = Embedder::new(&path, &rt).expect("embedder");
        c.bench_function(name, |b| {
            b.iter(|| embedder.embed(black_box(&aligned)).unwrap())
        });
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(50);
    targets = stages
}
criterion_main!(benches);

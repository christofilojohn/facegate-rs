//! `facegate bench`: per-stage latency percentiles, memory and model size
//! for one embedder / execution-provider / thread-count configuration.
//!
//! Each configuration should run in its own process so peak RSS is not
//! polluted by another model; `scripts/bench.sh` does that.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;
use facegate_core::config::ExecutionProvider;
use facegate_core::pipeline::load_rgb;
use facegate_core::{Config, Engine};
use facegate_eval::data;
use serde::Serialize;

use crate::util;

#[derive(Args)]
pub struct BenchArgs {
    /// Embedder model to benchmark instead of the configured one.
    #[arg(long)]
    embedder: Option<PathBuf>,
    /// Short model tag for the output, e.g. `fp32` or `int8`.
    #[arg(long, default_value = "fp32")]
    tag: String,
    /// Execution provider: `cpu` or `coreml`.
    #[arg(long, default_value = "cpu")]
    ep: String,
    /// ONNX Runtime intra-op threads.
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Number of distinct LFW images to cycle through.
    #[arg(long, default_value_t = 50)]
    images: usize,
    /// Timed pipeline runs (after warm-up).
    #[arg(long, default_value_t = 300)]
    iters: usize,
    #[arg(long, default_value_t = 20)]
    warmup: usize,
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// Output JSON (default: `results/bench_<tag>_<ep>_t<threads>.json`).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Serialize)]
struct StageStats {
    p50_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
}

#[derive(Serialize)]
struct BenchReport {
    date: String,
    machine: String,
    tag: String,
    embedder: String,
    embedder_bytes: u64,
    detector_bytes: u64,
    execution_provider: String,
    intra_threads: usize,
    images: usize,
    iterations: usize,
    detect: StageStats,
    align: StageStats,
    quality: StageStats,
    embed: StageStats,
    total: StageStats,
    /// Resident memory before any model is loaded.
    rss_baseline_bytes: u64,
    /// Resident memory after the timed runs.
    rss_after_bytes: u64,
    /// Process-lifetime peak resident memory (`getrusage` max RSS, the same
    /// number `/usr/bin/time -l` prints).
    rss_peak_bytes: u64,
}

fn stats(samples: &[Duration]) -> StageStats {
    let mut ms: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e3).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| ms[((q * ms.len() as f64).ceil() as usize).clamp(1, ms.len()) - 1];
    StageStats {
        p50_ms: at(0.50),
        p95_ms: at(0.95),
        mean_ms: ms.iter().sum::<f64>() / ms.len() as f64,
    }
}

fn rss_now() -> u64 {
    memory_stats::memory_stats().map_or(0, |m| m.physical_mem as u64)
}

fn rss_peak() -> u64 {
    // SAFETY: getrusage only writes into the zero-initialised struct we pass.
    let max = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage.ru_maxrss as u64
    };
    // macOS reports bytes, Linux kilobytes.
    if cfg!(target_os = "macos") {
        max
    } else {
        max * 1024
    }
}

pub fn run(cfg: &Config, args: &BenchArgs) -> Result<ExitCode> {
    let mut cfg = cfg.clone();
    if let Some(p) = &args.embedder {
        cfg.models.embedder = p.clone();
    }
    cfg.runtime.intra_threads = args.threads;
    cfg.runtime.execution_provider = match args.ep.as_str() {
        "cpu" => ExecutionProvider::Cpu,
        "coreml" => ExecutionProvider::Coreml,
        other => bail!("unknown execution provider {other:?} (use cpu or coreml)"),
    };

    let specs = data::load_lfw_pairs(&args.data.join("pairs.txt"))
        .context("loading LFW pairs; run scripts/fetch.sh")?;
    let images: Vec<_> = specs
        .iter()
        .take(args.images.max(1))
        .map(|s| load_rgb(&args.data.join("lfw").join(&s.a)))
        .collect::<Result<_>>()?;

    let rss_baseline_bytes = rss_now();
    let mut engine = Engine::new(&cfg)?;
    for img in images.iter().cycle().take(args.warmup) {
        engine.analyze(img)?;
    }

    let (mut detect, mut align, mut quality, mut embed, mut total) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for img in images.iter().cycle().take(args.iters.max(1)) {
        let Some(face) = engine.analyze(img)? else {
            continue;
        };
        let t = face.timings;
        detect.push(t.detect);
        align.push(t.align);
        quality.push(t.quality);
        embed.push(t.embed);
        total.push(t.detect + t.align + t.quality + t.embed);
    }
    if total.is_empty() {
        bail!("no faces detected in the benchmark images");
    }

    let report = BenchReport {
        date: util::today(),
        machine: util::machine(),
        tag: args.tag.clone(),
        embedder: cfg.models.embedder.display().to_string(),
        embedder_bytes: std::fs::metadata(&cfg.models.embedder)?.len(),
        detector_bytes: std::fs::metadata(&cfg.models.detector)?.len(),
        execution_provider: args.ep.clone(),
        intra_threads: args.threads,
        images: images.len(),
        iterations: total.len(),
        detect: stats(&detect),
        align: stats(&align),
        quality: stats(&quality),
        embed: stats(&embed),
        total: stats(&total),
        rss_baseline_bytes,
        rss_after_bytes: rss_now(),
        rss_peak_bytes: rss_peak(),
    };

    let out = args.out.clone().unwrap_or_else(|| {
        PathBuf::from(format!(
            "results/bench_{}_{}_t{}.json",
            args.tag, args.ep, args.threads
        ))
    });
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;

    println!(
        "{} | {} | {} thread(s) | {} runs | {}",
        report.tag,
        report.execution_provider,
        report.intra_threads,
        report.iterations,
        report.machine
    );
    for (name, s) in [
        ("detect", &report.detect),
        ("align", &report.align),
        ("quality", &report.quality),
        ("embed", &report.embed),
        ("total", &report.total),
    ] {
        println!(
            "  {name:<8} p50 {:>8.3} ms   p95 {:>8.3} ms   mean {:>8.3} ms",
            s.p50_ms, s.p95_ms, s.mean_ms
        );
    }
    println!(
        "  embedder {:.1} MB on disk | RSS baseline {:.0} MB, after {:.0} MB, peak {:.0} MB",
        report.embedder_bytes as f64 / 1e6,
        report.rss_baseline_bytes as f64 / 1e6,
        report.rss_after_bytes as f64 / 1e6,
        report.rss_peak_bytes as f64 / 1e6
    );
    println!("report  {}", out.display());
    Ok(ExitCode::SUCCESS)
}

//! `facegate eval`: score a protocol, write the JSON report and plots.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, ValueEnum};
use facegate_core::config::{ExecutionProvider, FaceSelection};
use facegate_core::detect::Detection;
use facegate_core::pipeline::load_rgb;
use facegate_core::quality::{self, QualityScores};
use facegate_core::{Config, Engine};
use facegate_eval::data::{self, Fixture, FixtureImage, FixturePair, PairSpec};
use facegate_eval::metrics::RocPoint;
use facegate_eval::plots;
use facegate_eval::protocol::{ImageQuality, ScoredPair, HEADLINE};
use facegate_eval::report::{self, Counts, EvalReport, Evaluation, ModelInfo};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::util;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Protocol {
    /// The official LFW 6,000-pair, 10-fold protocol.
    Lfw,
    /// A small file of precomputed embeddings, scored at a frozen threshold.
    Fixture,
}

#[derive(Args)]
pub struct EvalArgs {
    #[arg(long, value_enum, default_value = "lfw")]
    protocol: Protocol,
    /// Directory holding `lfw/` and `pairs.txt`.
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// Embedder model to evaluate instead of the configured one.
    #[arg(long)]
    embedder: Option<PathBuf>,
    /// Short model tag used in file names (default: `fp32`, or the model's
    /// file stem when `--embedder` is given).
    #[arg(long)]
    tag: Option<String>,
    /// Directory for reports, plots and the embedding cache.
    #[arg(long, default_value = "results")]
    results: PathBuf,
    /// Report path (default: `<results>/eval_<tag>_<date>.json` for LFW,
    /// `<results>/latest.json` for a fixture).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Face to score when an image has several: `center` or `largest`.
    /// LFW crops are centred on the labelled subject, so `center` is the
    /// default here; `largest` reproduces the deployment rule.
    #[arg(long, default_value = "center")]
    face_selection: String,
    /// Execution provider for this run: `cpu`, `gpu`, `ane` or `coreml`
    /// (default: the configured one). Non-CPU runs get `-<ep>` in their tag.
    #[arg(long)]
    ep: Option<ExecutionProvider>,
    /// Recompute embeddings even if a cache exists.
    #[arg(long)]
    no_cache: bool,
    /// Fixture file for `--protocol fixture`.
    #[arg(long, default_value = "fixtures/lfw200.json")]
    fixture: PathBuf,
    /// Fixture only: add Gaussian noise of this standard deviation to every
    /// embedding component, simulating a broken model (regression-gate demo).
    #[arg(long)]
    degrade: Option<f64>,
    /// LFW only: also write a 200-pair fixture (10 genuine + 10 impostor
    /// pairs per fold) with its frozen threshold.
    #[arg(long)]
    export_fixture: Option<PathBuf>,
}

/// One image's cached pipeline output.
#[derive(Clone, Serialize, Deserialize)]
struct ImageRecord {
    path: String,
    /// `None` when no face was detected.
    face: Option<FaceRecord>,
}

#[derive(Clone, Serialize, Deserialize)]
struct FaceRecord {
    detection: Detection,
    n_faces: usize,
    scores: QualityScores,
    embedding: Vec<f32>,
}

pub fn run(cfg: &Config, args: &EvalArgs) -> Result<ExitCode> {
    match args.protocol {
        Protocol::Lfw => run_lfw(cfg, args),
        Protocol::Fixture => run_fixture(args),
    }
}

fn model_info(cfg: &Config, args: &EvalArgs) -> Result<(Config, ModelInfo)> {
    let mut cfg = cfg.clone();
    let tag = match (&args.tag, &args.embedder) {
        (Some(t), _) => t.clone(),
        (None, None) => "fp32".to_string(),
        (None, Some(p)) => p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .ok_or_else(|| anyhow!("--embedder has no file name"))?,
    };
    if let Some(p) = &args.embedder {
        cfg.models.embedder = p.clone();
    }
    cfg.detect.face_selection = match args.face_selection.as_str() {
        "center" => FaceSelection::Center,
        "largest" => FaceSelection::Largest,
        other => bail!("unknown --face-selection {other:?} (use center or largest)"),
    };
    let tag = match cfg.detect.face_selection {
        FaceSelection::Center => tag,
        FaceSelection::Largest => format!("{tag}-largest"),
    };
    if let Some(ep) = args.ep {
        cfg.runtime.execution_provider = ep;
    }
    let tag = match cfg.runtime.execution_provider {
        ExecutionProvider::Cpu => tag,
        ep => format!("{tag}-{}", ep.name()),
    };
    let bytes = std::fs::metadata(&cfg.models.embedder)
        .with_context(|| {
            format!(
                "embedder {} not found; run scripts/fetch.sh",
                cfg.models.embedder.display()
            )
        })?
        .len();
    let info = ModelInfo {
        tag,
        file: cfg.models.embedder.display().to_string(),
        bytes,
    };
    Ok((cfg, info))
}

/// Run the pipeline over `paths` (relative to `root`) in parallel, with one
/// engine per rayon worker thread (sessions are built once, not per task).
fn compute_records(cfg: &Config, root: &Path, paths: &[String]) -> Result<Vec<ImageRecord>> {
    // An accelerator is one shared device: more sessions add memory, not speed.
    let n_engines = match cfg.runtime.execution_provider {
        ExecutionProvider::Cpu => rayon::current_num_threads(),
        _ => 2,
    };
    let engines: Vec<Mutex<Engine>> = (0..n_engines)
        .map(|_| Engine::new(cfg).map(Mutex::new))
        .collect::<Result<_>>()?;
    let done = AtomicUsize::new(0);
    paths
        .par_iter()
        .map(|path| {
            let worker = rayon::current_thread_index().unwrap_or(0) % engines.len();
            let mut engine = engines[worker]
                .lock()
                .map_err(|_| anyhow!("engine mutex poisoned"))?;
            let img = load_rgb(&root.join(path))?;
            let face = engine.analyze(&img)?.map(|f| FaceRecord {
                detection: f.detection,
                n_faces: f.n_faces,
                scores: f.quality.scores,
                embedding: f.embedding,
            });
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_multiple_of(1000) {
                eprintln!("  embedded {n}/{}", paths.len());
            }
            Ok(ImageRecord {
                path: path.clone(),
                face,
            })
        })
        .collect()
}

fn load_or_compute(
    cfg: &Config,
    args: &EvalArgs,
    model: &ModelInfo,
    paths: &[String],
) -> Result<Vec<ImageRecord>> {
    let cache = args
        .results
        .join("cache")
        .join(format!("embeddings_{}_{}.json", model.tag, model.bytes));
    if !args.no_cache && cache.exists() {
        let records: Vec<ImageRecord> = serde_json::from_str(&std::fs::read_to_string(&cache)?)
            .with_context(|| format!("parsing cache {}", cache.display()))?;
        if records.iter().map(|r| &r.path).eq(paths.iter()) {
            eprintln!("using cached embeddings: {}", cache.display());
            return Ok(records);
        }
        eprintln!("cache {} is stale; recomputing", cache.display());
    }
    eprintln!(
        "embedding {} images with {} on {}",
        paths.len(),
        model.file,
        cfg.runtime.execution_provider.name()
    );
    let start = std::time::Instant::now();
    let records = compute_records(cfg, &args.data.join("lfw"), paths)?;
    eprintln!("  done in {:.1}s", start.elapsed().as_secs_f64());
    std::fs::create_dir_all(cache.parent().unwrap())?;
    std::fs::write(&cache, serde_json::to_string(&records)?)?;
    Ok(records)
}

fn image_quality(cfg: &Config, face: &FaceRecord) -> (ImageQuality, Vec<String>) {
    let report = quality::gate(&face.scores, &cfg.quality);
    (
        ImageQuality {
            sharpness: face.scores.sharpness,
            mean: face.scores.mean,
            yaw_deg: face.scores.yaw_deg,
            iod_px: face.scores.iod_px,
            gate_pass: report.pass,
        },
        report.reasons,
    )
}

fn run_lfw(cfg: &Config, args: &EvalArgs) -> Result<ExitCode> {
    let (cfg, model) = model_info(cfg, args)?;
    let specs = data::load_lfw_pairs(&args.data.join("pairs.txt"))
        .context("loading LFW pairs; run scripts/fetch.sh")?;
    let paths: Vec<String> = specs
        .iter()
        .flat_map(|s| [s.a.clone(), s.b.clone()])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let records = load_or_compute(&cfg, args, &model, &paths)?;

    // Per-image quality, gate decision and reject reasons.
    let mut by_path: BTreeMap<&str, (&ImageRecord, Option<ImageQuality>)> = BTreeMap::new();
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut images_rejected = 0;
    for r in &records {
        let q = match &r.face {
            Some(face) => {
                let (q, why) = image_quality(&cfg, face);
                for reason in &why {
                    let key = reason.split(':').next().unwrap_or(reason).to_string();
                    *reasons.entry(key).or_default() += 1;
                }
                images_rejected += usize::from(!q.gate_pass);
                Some(q)
            }
            None => {
                *reasons.entry("no face detected".to_string()).or_default() += 1;
                images_rejected += 1;
                None
            }
        };
        by_path.insert(r.path.as_str(), (r, q));
    }

    let embedding = |r: &'_ ImageRecord| -> Vec<f32> {
        r.face
            .as_ref()
            .map(|f| f.embedding.clone())
            .unwrap_or_default()
    };
    let pairs: Vec<ScoredPair> = specs
        .iter()
        .map(|s| {
            let (ra, qa) = &by_path[s.a.as_str()];
            let (rb, qb) = &by_path[s.b.as_str()];
            data::score_pair(
                s.fold,
                s.same,
                (&embedding(ra), qa.as_ref()),
                (&embedding(rb), qb.as_ref()),
            )
        })
        .collect();

    let counts = Counts {
        images: records.len(),
        images_no_face: records.iter().filter(|r| r.face.is_none()).count(),
        ..Counts::default()
    };
    let date = util::today();
    let Evaluation { mut report, roc } =
        report::evaluate_cross_validated(&pairs, "lfw", &date, model.clone(), counts);
    if let Some(study) = report.gate_study.as_mut() {
        study.images_total = records.len();
        study.images_rejected = images_rejected;
        study.image_rejection_rate = images_rejected as f64 / records.len().max(1) as f64;
        study.image_reject_reasons = reasons;
    }

    let out = args.out.clone().unwrap_or_else(|| {
        args.results
            .join(format!("eval_{}_{}.json", model.tag, date))
    });
    report.save(&out)?;
    report.save(&args.results.join("latest.json"))?;
    let slices = if model.tag == "fp32" {
        args.results.join("slices.json")
    } else {
        args.results.join(format!("slices_{}.json", model.tag))
    };
    write_slices(&report, &slices)?;
    let plot_files = write_plots(&args.results, &model.tag, &roc)?;

    print_summary(&report);
    println!("report  {}", out.display());
    println!("slices  {}", slices.display());
    for f in plot_files {
        println!("plot    {}", f.display());
    }

    if let Some(path) = &args.export_fixture {
        let fixture = build_fixture(&specs, &by_path, &report, &model)?;
        fixture.save(path)?;
        println!(
            "fixture {} ({} pairs, {} images, threshold {:.4})",
            path.display(),
            fixture.pairs.len(),
            fixture.images.len(),
            fixture.threshold
        );
    }
    Ok(ExitCode::SUCCESS)
}

#[derive(Serialize)]
struct Slices<'a> {
    model: &'a ModelInfo,
    date: &'a str,
    operating_point: &'a str,
    cohorts: &'a [facegate_eval::slicing::Cohort],
    gate_study: &'a Option<facegate_eval::slicing::GateStudy>,
}

fn write_slices(report: &EvalReport, path: &Path) -> Result<()> {
    let slices = Slices {
        model: &report.model,
        date: &report.date,
        operating_point: "FMR = 1e-3, out-of-fold thresholds",
        cohorts: &report.cohorts,
        gate_study: &report.gate_study,
    };
    std::fs::write(path, serde_json::to_string_pretty(&slices)? + "\n")?;
    Ok(())
}

/// Plot this model's curves and, when curves for other tags are cached, a
/// combined comparison plot.
fn write_plots(results: &Path, tag: &str, roc: &[RocPoint]) -> Result<Vec<PathBuf>> {
    let cache = results.join("cache");
    std::fs::create_dir_all(&cache)?;
    std::fs::write(
        cache.join(format!("roc_{tag}.json")),
        serde_json::to_string(roc)?,
    )?;
    let dir = results.join("plots");
    let mut files = plots::write_plots(&dir, tag, &[(tag, roc)])?;

    let mut curves: BTreeMap<String, Vec<RocPoint>> = BTreeMap::new();
    for entry in std::fs::read_dir(&cache)? {
        let path = entry?.path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(t) = name
            .strip_prefix("roc_")
            .and_then(|n| n.strip_suffix(".json"))
        {
            curves.insert(
                t.to_string(),
                serde_json::from_str(&std::fs::read_to_string(&path)?)?,
            );
        }
    }
    if curves.len() > 1 {
        let labelled: Vec<plots::Curve> = curves
            .iter()
            .map(|(t, c)| (t.as_str(), c.as_slice()))
            .collect();
        files.extend(plots::write_plots(&dir, "compare", &labelled)?);
    }
    Ok(files)
}

/// The first 10 genuine and 10 impostor pairs of every fold, with embeddings
/// rounded to four decimals to keep the committed file small.
fn build_fixture(
    specs: &[PairSpec],
    by_path: &BTreeMap<&str, (&ImageRecord, Option<ImageQuality>)>,
    report: &EvalReport,
    model: &ModelInfo,
) -> Result<Fixture> {
    const PER_CLASS: usize = 10;
    let threshold = report
        .frozen_thresholds
        .get(HEADLINE)
        .ok_or_else(|| anyhow!("report has no FMR=1e-3 threshold"))?
        .threshold;
    let mut taken: BTreeMap<(usize, bool), usize> = BTreeMap::new();
    let mut index: BTreeMap<&str, usize> = BTreeMap::new();
    let mut images = Vec::new();
    let mut pairs = Vec::new();
    for s in specs {
        let n = taken.entry((s.fold, s.same)).or_default();
        if *n >= PER_CLASS {
            continue;
        }
        *n += 1;
        let mut id = |path: &'_ str| -> usize {
            let (key, (record, q)) = by_path.get_key_value(path).expect("scored image");
            *index.entry(key).or_insert_with(|| {
                let mut embedding: Vec<f32> = record
                    .face
                    .as_ref()
                    .map(|f| f.embedding.clone())
                    .unwrap_or_default();
                for v in &mut embedding {
                    *v = (*v * 1e4).round() / 1e4;
                }
                images.push(FixtureImage {
                    quality: *q,
                    embedding,
                });
                images.len() - 1
            })
        };
        let (a, b) = (id(&s.a), id(&s.b));
        pairs.push(FixturePair {
            fold: s.fold,
            same: s.same,
            a,
            b,
        });
    }
    Ok(Fixture {
        description: format!(
            "First {PER_CLASS} genuine and {PER_CLASS} impostor LFW pairs of each fold; \
             embeddings from {} rounded to 4 decimals. Threshold frozen at FMR=1e-3 \
             from the full LFW run of {}.",
            model.file, report.date
        ),
        model_tag: model.tag.clone(),
        threshold,
        images,
        pairs,
    })
}

fn run_fixture(args: &EvalArgs) -> Result<ExitCode> {
    if args.export_fixture.is_some() {
        bail!("--export-fixture needs --protocol lfw");
    }
    let mut fixture = Fixture::load(&args.fixture)?;
    let mut tag = fixture.model_tag.clone();
    if let Some(sigma) = args.degrade {
        fixture.degrade(sigma, report::SEED);
        tag = format!("{tag}+noise{sigma}");
        eprintln!("degrading fixture embeddings with Gaussian noise, sigma = {sigma}");
    }
    let pairs = fixture.scored_pairs()?;
    let counts = Counts {
        images: fixture.images.len(),
        images_no_face: fixture
            .images
            .iter()
            .filter(|i| i.quality.is_none())
            .count(),
        ..Counts::default()
    };
    let model = ModelInfo {
        tag,
        file: args.fixture.display().to_string(),
        bytes: std::fs::metadata(&args.fixture)?.len(),
    };
    let Evaluation { report, .. } = report::evaluate_frozen(
        &pairs,
        fixture.threshold,
        "fixture",
        &util::today(),
        model,
        counts,
    );
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| args.results.join("latest.json"));
    report.save(&out)?;
    print_summary(&report);
    println!("report  {}", out.display());
    Ok(ExitCode::SUCCESS)
}

pub fn print_summary(r: &EvalReport) {
    println!(
        "{} | model {} ({:.1} MB) | {}",
        r.protocol,
        r.model.tag,
        r.model.bytes as f64 / 1e6,
        r.date
    );
    println!(
        "pairs {} ({} genuine, {} impostor) | images {} ({} without a face, {} pairs not acquired)",
        r.counts.pairs,
        r.counts.genuine,
        r.counts.impostor,
        r.counts.images,
        r.counts.images_no_face,
        r.counts.pairs_not_acquired
    );
    println!(
        "accuracy {:.2}% +- {:.2}%   AUC {:.5}   EER {:.2}%",
        100.0 * r.overall.accuracy_mean,
        100.0 * r.overall.accuracy_std,
        r.overall.auc,
        100.0 * r.overall.eer
    );
    for op in &r.operating_points {
        println!(
            "FNMR@FMR={:.0e}: {:.2}% [{:.2}, {:.2}] ({}/{})   realised FMR {:.2}% ({}/{})   threshold {:.4} +- {:.4}",
            op.target_fmr,
            100.0 * op.fnmr.value,
            100.0 * op.fnmr.ci_lo,
            100.0 * op.fnmr.ci_hi,
            op.fnmr.errors,
            op.fnmr.n,
            100.0 * op.realized_fmr,
            op.false_matches,
            op.n_impostor,
            op.threshold_mean,
            op.threshold_std
        );
    }
    if let Some(c) = &r.calibration {
        println!(
            "calibration: ECE {:.4} (naive (cos+1)/2: {:.4})   Brier {:.4}   Platt a={:.2} b={:.2}",
            c.ece, c.ece_uncalibrated, c.brier, c.platt_a_mean, c.platt_b_mean
        );
    }
    if !r.cohorts.is_empty() {
        println!("cohorts at FMR=1e-3:");
        for c in &r.cohorts {
            println!(
                "  {:<11} {:<9} [{:>7.1}, {:>7.1})  genuine {:>4}  FNMR {:>6.2}% [{:.2}, {:.2}]",
                c.dimension,
                c.bucket,
                c.lo,
                c.hi,
                c.n_genuine,
                100.0 * c.fnmr.value,
                100.0 * c.fnmr.ci_lo,
                100.0 * c.fnmr.ci_hi
            );
        }
    }
    if let Some(g) = &r.gate_study {
        println!(
            "quality gate: rejects {}/{} images ({:.2}%), {}/{} pairs ({:.2}%)",
            g.images_rejected,
            g.images_total,
            100.0 * g.image_rejection_rate,
            g.pairs_rejected,
            g.pairs_total,
            100.0 * g.pair_rejection_rate
        );
        for (reason, n) in &g.image_reject_reasons {
            println!("  {reason}: {n}");
        }
        for ((b, a), d) in g.before.iter().zip(&g.after).zip(&g.delta) {
            println!(
                "  FNMR@FMR={:.0e}: {:.2}% -> {:.2}%   reduction {:.2} pp [{:.2}, {:.2}]",
                b.target_fmr,
                100.0 * b.fnmr.value,
                100.0 * a.fnmr.value,
                100.0 * d.fnmr_reduction,
                100.0 * d.ci_lo,
                100.0 * d.ci_hi
            );
        }
    }
}

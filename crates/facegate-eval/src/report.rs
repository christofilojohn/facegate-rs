//! The evaluation report written to `results/*.json`, and the two ways to
//! produce one: the cross-validated LFW protocol and a frozen-threshold run.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::metrics::{self, RocPoint};
use crate::protocol::{
    self, Calibration, FoldResult, OperatingPoint, ScoredPair, FMR_TARGETS, HEADLINE,
};
use crate::slicing::{self, Cohort, GateStudy};

/// Seed for every bootstrap in a report, so reruns reproduce the intervals.
pub const SEED: u64 = 20_240_601;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Short tag, e.g. `fp32` or `int8`.
    pub tag: String,
    pub file: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Counts {
    pub pairs: usize,
    pub genuine: usize,
    pub impostor: usize,
    pub images: usize,
    /// Images in which the detector found no face.
    pub images_no_face: usize,
    /// Pairs with at least one such image; scored as non-matches.
    pub pairs_not_acquired: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Overall {
    pub auc: f64,
    pub eer: f64,
    pub eer_threshold: f32,
    /// Standard LFW accuracy: threshold picked on 9 folds, tested on the 10th.
    pub accuracy_mean: f64,
    pub accuracy_std: f64,
    pub genuine_score_mean: f64,
    pub impostor_score_mean: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FrozenThreshold {
    pub target_fmr: f64,
    pub threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub schema: u32,
    pub protocol: String,
    pub date: String,
    pub model: ModelInfo,
    pub counts: Counts,
    pub overall: Overall,
    /// One entry per target FMR (1e-2, then 1e-3).
    pub operating_points: Vec<OperatingPoint>,
    /// Thresholds for deployment: mean of the ten training-fold thresholds.
    pub frozen_thresholds: Vec<FrozenThreshold>,
    pub calibration: Option<Calibration>,
    pub folds: Vec<FoldResult>,
    /// Quality cohorts at the headline operating point (FMR = 1e-3).
    pub cohorts: Vec<Cohort>,
    pub gate_study: Option<GateStudy>,
}

impl EvalReport {
    pub fn headline(&self) -> Option<&OperatingPoint> {
        self.operating_points
            .iter()
            .find(|op| (op.target_fmr - FMR_TARGETS[HEADLINE]).abs() < 1e-12)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading report {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing report {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)? + "\n")
            .with_context(|| format!("writing report {}", path.display()))
    }
}

fn overall(pairs: &[ScoredPair], accuracy: (f64, f64)) -> (Overall, Vec<RocPoint>) {
    let (genuine, impostor) = protocol::split_scores(pairs);
    let curve = metrics::roc(&genuine, &impostor);
    let (eer, eer_threshold) = metrics::eer(&curve);
    let mean = |v: &[f32]| v.iter().map(|&s| s as f64).sum::<f64>() / v.len().max(1) as f64;
    (
        Overall {
            auc: metrics::auc(&genuine, &impostor),
            eer,
            eer_threshold,
            accuracy_mean: accuracy.0,
            accuracy_std: accuracy.1,
            genuine_score_mean: mean(&genuine),
            impostor_score_mean: mean(&impostor),
        },
        curve,
    )
}

fn pair_counts(pairs: &[ScoredPair], counts: &mut Counts) {
    counts.pairs = pairs.len();
    counts.genuine = pairs.iter().filter(|p| p.same).count();
    counts.impostor = counts.pairs - counts.genuine;
    counts.pairs_not_acquired = pairs.iter().filter(|p| p.quality.is_none()).count();
}

/// Everything the harness derives from scored pairs.
pub struct Evaluation {
    pub report: EvalReport,
    /// Pooled ROC over all pairs, for plotting.
    pub roc: Vec<RocPoint>,
}

/// The cross-validated protocol: out-of-fold thresholds, calibration,
/// cohorts and the gate study.
pub fn evaluate_cross_validated(
    pairs: &[ScoredPair],
    protocol_name: &str,
    date: &str,
    model: ModelInfo,
    mut counts: Counts,
) -> Evaluation {
    pair_counts(pairs, &mut counts);
    let cv = protocol::cross_validate(pairs, SEED);
    let (overall, roc) = overall(pairs, (cv.accuracy_mean, cv.accuracy_std));
    let accept: Vec<bool> = cv.oof.iter().map(|o| o.accept[HEADLINE]).collect();
    let cohorts = slicing::slice(pairs, &accept, SEED + 1000);
    let gate_study = slicing::gate_study(pairs, SEED);
    let frozen_thresholds = cv
        .operating_points
        .iter()
        .map(|op| FrozenThreshold {
            target_fmr: op.target_fmr,
            threshold: op.threshold_mean as f32,
        })
        .collect();
    Evaluation {
        report: EvalReport {
            schema: 1,
            protocol: protocol_name.to_string(),
            date: date.to_string(),
            model,
            counts,
            overall,
            operating_points: cv.operating_points,
            frozen_thresholds,
            calibration: Some(cv.calibration),
            folds: cv.folds,
            cohorts,
            gate_study: Some(gate_study),
        },
        roc,
    }
}

/// Evaluate at a threshold fixed in advance (a deployed operating point).
/// Used for the CI fixture, which is too small to re-derive FMR = 1e-3.
pub fn evaluate_frozen(
    pairs: &[ScoredPair],
    threshold: f32,
    protocol_name: &str,
    date: &str,
    model: ModelInfo,
    mut counts: Counts,
) -> Evaluation {
    pair_counts(pairs, &mut counts);
    let (genuine, impostor) = protocol::split_scores(pairs);
    let accept: Vec<bool> = pairs.iter().map(|p| p.score > threshold).collect();
    let (overall, roc) = overall(
        pairs,
        (metrics::accuracy(&genuine, &impostor, threshold), 0.0),
    );
    let target_fmr = FMR_TARGETS[HEADLINE];
    let fnmr = metrics::fnmr(&genuine, threshold);
    let point = protocol::pooled_point(
        pairs,
        &accept,
        target_fmr,
        SEED + HEADLINE as u64,
        (threshold as f64, 0.0),
        (fnmr, 0.0),
    );
    Evaluation {
        report: EvalReport {
            schema: 1,
            protocol: protocol_name.to_string(),
            date: date.to_string(),
            model,
            counts,
            overall,
            operating_points: vec![point],
            frozen_thresholds: vec![FrozenThreshold {
                target_fmr,
                threshold,
            }],
            calibration: None,
            folds: Vec::new(),
            cohorts: slicing::slice(pairs, &accept, SEED + 1000),
            gate_study: None,
        },
        roc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::testing::synthetic_pairs;

    fn model() -> ModelInfo {
        ModelInfo {
            tag: "test".into(),
            file: "none".into(),
            bytes: 0,
        }
    }

    #[test]
    fn cross_validated_report_round_trips_through_json() {
        let pairs = synthetic_pairs(100, 2);
        let eval = evaluate_cross_validated(
            &pairs,
            "synthetic",
            "2026-01-01",
            model(),
            Counts::default(),
        );
        let r = &eval.report;
        assert_eq!((r.counts.pairs, r.counts.genuine), (2000, 1000));
        assert_eq!(r.operating_points.len(), 2);
        assert_eq!(r.headline().unwrap().target_fmr, 1e-3);
        assert!(r.overall.auc > 0.99);
        let json = serde_json::to_string(r).unwrap();
        let back: EvalReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back.headline().unwrap().fnmr, r.headline().unwrap().fnmr);
        assert_eq!(back.cohorts.len(), r.cohorts.len());
    }

    #[test]
    fn evaluation_is_deterministic() {
        let pairs = synthetic_pairs(100, 2);
        let a = evaluate_cross_validated(&pairs, "s", "d", model(), Counts::default());
        let b = evaluate_cross_validated(&pairs, "s", "d", model(), Counts::default());
        assert_eq!(
            serde_json::to_string(&a.report).unwrap(),
            serde_json::to_string(&b.report).unwrap()
        );
    }

    #[test]
    fn frozen_evaluation_uses_the_given_threshold() {
        let pairs = synthetic_pairs(50, 6);
        let eval = evaluate_frozen(&pairs, 0.3, "fixture", "d", model(), Counts::default());
        let (genuine, impostor) = protocol::split_scores(&pairs);
        let op = eval.report.headline().unwrap();
        assert_eq!(op.fnmr.value, metrics::fnmr(&genuine, 0.3));
        assert_eq!(op.realized_fmr, metrics::fmr(&impostor, 0.3));
        assert_eq!(op.threshold_mean as f32, 0.3);
        assert!(eval.report.gate_study.is_none());
    }
}

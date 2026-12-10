//! Leakage-free 10-fold evaluation.
//!
//! For each held-out fold, every data-dependent choice (the accuracy
//! threshold, the thresholds at each target FMR, the Platt parameters) is
//! made on the other nine folds only, then applied to the held-out fold.
//! Each pair therefore gets exactly one out-of-fold decision per target FMR
//! and one out-of-fold calibrated probability.

use serde::{Deserialize, Serialize};

use crate::calibration::{self, Platt, ReliabilityBin};
use crate::metrics::{self, mean_std, Rate, BOOTSTRAP_RESAMPLES};

/// Operating points reported everywhere, in this order.
pub const FMR_TARGETS: [f64; 2] = [1e-2, 1e-3];
/// Index of FMR = 1e-3 in [`FMR_TARGETS`]; the headline operating point.
pub const HEADLINE: usize = 1;
/// Score assigned to a pair when either image yields no face: never a match.
pub const NOT_ACQUIRED_SCORE: f32 = -1.0;
pub const ECE_BINS: usize = 10;

/// Per-image quality measurements the harness slices on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageQuality {
    pub sharpness: f32,
    pub mean: f32,
    pub yaw_deg: f32,
    pub iod_px: f32,
    /// Did the image pass the configured quality gate?
    pub gate_pass: bool,
}

/// A pair is as good as its worse image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairQuality {
    pub min_sharpness: f32,
    pub min_mean: f32,
    pub max_abs_yaw: f32,
    pub min_iod: f32,
    pub gate_pass: bool,
}

impl PairQuality {
    pub fn of(a: &ImageQuality, b: &ImageQuality) -> Self {
        Self {
            min_sharpness: a.sharpness.min(b.sharpness),
            min_mean: a.mean.min(b.mean),
            max_abs_yaw: a.yaw_deg.abs().max(b.yaw_deg.abs()),
            min_iod: a.iod_px.min(b.iod_px),
            gate_pass: a.gate_pass && b.gate_pass,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredPair {
    pub fold: usize,
    pub same: bool,
    pub score: f32,
    /// `None` when a face was not found in one of the images.
    pub quality: Option<PairQuality>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldOp {
    pub target_fmr: f64,
    /// Chosen on the nine training folds.
    pub threshold: f32,
    /// Measured on the held-out fold.
    pub fnmr: f64,
    pub fmr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldResult {
    pub fold: usize,
    pub accuracy_threshold: f32,
    pub accuracy: f64,
    pub operating_points: Vec<FoldOp>,
    pub platt: Platt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatingPoint {
    pub target_fmr: f64,
    /// Pooled out-of-fold FNMR with a bootstrap CI over genuine pairs.
    pub fnmr: Rate,
    /// Pooled out-of-fold FMR actually realised on held-out impostors.
    pub realized_fmr: f64,
    pub false_matches: usize,
    pub n_impostor: usize,
    pub threshold_mean: f64,
    pub threshold_std: f64,
    pub fnmr_fold_mean: f64,
    pub fnmr_fold_std: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    /// ECE of out-of-fold Platt probabilities.
    pub ece: f64,
    /// ECE of the naive mapping `(cosine + 1) / 2`, for contrast.
    pub ece_uncalibrated: f64,
    pub brier: f64,
    pub platt_a_mean: f64,
    pub platt_b_mean: f64,
    pub bins: Vec<ReliabilityBin>,
}

/// One pair's out-of-fold outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutOfFold {
    /// Match decision at each of [`FMR_TARGETS`].
    pub accept: [bool; FMR_TARGETS.len()],
    pub prob: f64,
}

#[derive(Debug, Clone)]
pub struct TenFold {
    pub folds: Vec<FoldResult>,
    pub accuracy_mean: f64,
    pub accuracy_std: f64,
    pub operating_points: Vec<OperatingPoint>,
    pub calibration: Calibration,
    /// Same order and length as the input pairs.
    pub oof: Vec<OutOfFold>,
}

pub fn split_scores(pairs: &[ScoredPair]) -> (Vec<f32>, Vec<f32>) {
    let genuine = pairs.iter().filter(|p| p.same).map(|p| p.score).collect();
    let impostor = pairs.iter().filter(|p| !p.same).map(|p| p.score).collect();
    (genuine, impostor)
}

/// Run the protocol over whatever folds are present in `pairs`.
pub fn cross_validate(pairs: &[ScoredPair], seed: u64) -> TenFold {
    let mut fold_ids: Vec<usize> = pairs.iter().map(|p| p.fold).collect();
    fold_ids.sort_unstable();
    fold_ids.dedup();

    let mut oof = vec![
        OutOfFold {
            accept: [false; FMR_TARGETS.len()],
            prob: 0.0,
        };
        pairs.len()
    ];
    let mut folds = Vec::new();

    for &k in &fold_ids {
        let train: Vec<ScoredPair> = pairs.iter().filter(|p| p.fold != k).copied().collect();
        let test: Vec<ScoredPair> = pairs.iter().filter(|p| p.fold == k).copied().collect();
        let (train_gen, train_imp) = split_scores(&train);
        let (test_gen, test_imp) = split_scores(&test);

        let accuracy_threshold = metrics::best_accuracy_threshold(&train_gen, &train_imp);
        let thresholds: Vec<f32> = FMR_TARGETS
            .iter()
            .map(|&t| metrics::threshold_at_fmr(&train_imp, t))
            .collect();
        let train_scores: Vec<f32> = train.iter().map(|p| p.score).collect();
        let train_labels: Vec<bool> = train.iter().map(|p| p.same).collect();
        let platt = calibration::fit_platt(&train_scores, &train_labels);

        for (i, p) in pairs.iter().enumerate().filter(|(_, p)| p.fold == k) {
            for (j, &t) in thresholds.iter().enumerate() {
                oof[i].accept[j] = p.score > t;
            }
            oof[i].prob = platt.prob(p.score);
        }

        folds.push(FoldResult {
            fold: k,
            accuracy_threshold,
            accuracy: metrics::accuracy(&test_gen, &test_imp, accuracy_threshold),
            operating_points: FMR_TARGETS
                .iter()
                .zip(&thresholds)
                .map(|(&target_fmr, &threshold)| FoldOp {
                    target_fmr,
                    threshold,
                    fnmr: metrics::fnmr(&test_gen, threshold),
                    fmr: metrics::fmr(&test_imp, threshold),
                })
                .collect(),
            platt,
        });
    }

    let accuracies: Vec<f64> = folds.iter().map(|f| f.accuracy).collect();
    let (accuracy_mean, accuracy_std) = mean_std(&accuracies);

    let operating_points = FMR_TARGETS
        .iter()
        .enumerate()
        .map(|(j, &target_fmr)| {
            let accept: Vec<bool> = oof.iter().map(|o| o.accept[j]).collect();
            let thresholds: Vec<f64> = folds
                .iter()
                .map(|f| f.operating_points[j].threshold as f64)
                .collect();
            let fold_fnmr: Vec<f64> = folds.iter().map(|f| f.operating_points[j].fnmr).collect();
            let (threshold_mean, threshold_std) = mean_std(&thresholds);
            let (fnmr_fold_mean, fnmr_fold_std) = mean_std(&fold_fnmr);
            pooled_point(
                pairs,
                &accept,
                target_fmr,
                seed + j as u64,
                (threshold_mean, threshold_std),
                (fnmr_fold_mean, fnmr_fold_std),
            )
        })
        .collect();

    let probs: Vec<f64> = oof.iter().map(|o| o.prob).collect();
    let naive: Vec<f64> = pairs
        .iter()
        .map(|p| ((p.score as f64 + 1.0) / 2.0).clamp(0.0, 1.0))
        .collect();
    let labels: Vec<bool> = pairs.iter().map(|p| p.same).collect();
    let (ece, bins) = calibration::ece(&probs, &labels, ECE_BINS);
    let (ece_uncalibrated, _) = calibration::ece(&naive, &labels, ECE_BINS);
    let (platt_a_mean, _) = mean_std(&folds.iter().map(|f| f.platt.a).collect::<Vec<_>>());
    let (platt_b_mean, _) = mean_std(&folds.iter().map(|f| f.platt.b).collect::<Vec<_>>());

    TenFold {
        folds,
        accuracy_mean,
        accuracy_std,
        operating_points,
        calibration: Calibration {
            ece,
            ece_uncalibrated,
            brier: calibration::brier(&probs, &labels),
            platt_a_mean,
            platt_b_mean,
            bins,
        },
        oof,
    }
}

/// Pool per-pair match decisions into one operating point.
pub fn pooled_point(
    pairs: &[ScoredPair],
    accept: &[bool],
    target_fmr: f64,
    seed: u64,
    threshold: (f64, f64),
    fold_fnmr: (f64, f64),
) -> OperatingPoint {
    let genuine_errors: Vec<bool> = pairs
        .iter()
        .zip(accept)
        .filter(|(p, _)| p.same)
        .map(|(_, &a)| !a)
        .collect();
    let n_impostor = pairs.iter().filter(|p| !p.same).count();
    let false_matches = pairs
        .iter()
        .zip(accept)
        .filter(|(p, &a)| !p.same && a)
        .count();
    OperatingPoint {
        target_fmr,
        fnmr: metrics::rate_with_ci(&genuine_errors, BOOTSTRAP_RESAMPLES, seed),
        realized_fmr: if n_impostor == 0 {
            0.0
        } else {
            false_matches as f64 / n_impostor as f64
        },
        false_matches,
        n_impostor,
        threshold_mean: threshold.0,
        threshold_std: threshold.1,
        fnmr_fold_mean: fold_fnmr.0,
        fnmr_fold_std: fold_fnmr.1,
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::rng::SplitMix64;

    /// Synthetic protocol data: 10 folds, `per_fold` genuine and impostor
    /// pairs each, genuine ~ N(0.7, 0.12), impostor ~ N(0.0, 0.08).
    pub fn synthetic_pairs(per_fold: usize, seed: u64) -> Vec<ScoredPair> {
        let mut rng = SplitMix64::new(seed);
        let mut pairs = Vec::new();
        for fold in 0..10 {
            for same in [true, false] {
                for _ in 0..per_fold {
                    let score = if same {
                        0.7 + 0.12 * rng.gaussian()
                    } else {
                        0.08 * rng.gaussian()
                    };
                    let q = ImageQuality {
                        sharpness: (100.0 + 400.0 * rng.next_f64()) as f32,
                        mean: (80.0 + 100.0 * rng.next_f64()) as f32,
                        yaw_deg: (60.0 * rng.next_f64() - 30.0) as f32,
                        iod_px: (40.0 + 20.0 * rng.next_f64()) as f32,
                        gate_pass: rng.next_f64() > 0.1,
                    };
                    pairs.push(ScoredPair {
                        fold,
                        same,
                        score: score.clamp(-1.0, 1.0) as f32,
                        quality: Some(PairQuality::of(&q, &q)),
                    });
                }
            }
        }
        pairs
    }
}

#[cfg(test)]
mod tests {
    use super::testing::synthetic_pairs;
    use super::*;

    #[test]
    fn cross_validation_covers_every_pair_once() {
        let pairs = synthetic_pairs(300, 11);
        let cv = cross_validate(&pairs, 1);
        assert_eq!(cv.folds.len(), 10);
        assert_eq!(cv.oof.len(), pairs.len());
        let op = &cv.operating_points[HEADLINE];
        assert_eq!(op.fnmr.n, 3000);
        assert_eq!(op.n_impostor, 3000);
        // Well-separated synthetic scores: near-perfect accuracy.
        assert!(cv.accuracy_mean > 0.99, "{}", cv.accuracy_mean);
        // A stricter FMR target can only raise the threshold and the FNMR.
        assert!(cv.operating_points[1].threshold_mean >= cv.operating_points[0].threshold_mean);
        assert!(cv.operating_points[1].fnmr.value >= cv.operating_points[0].fnmr.value);
        assert!(cv.calibration.ece < 0.02, "{}", cv.calibration.ece);
        assert!(cv.calibration.ece < cv.calibration.ece_uncalibrated);
    }

    #[test]
    fn thresholds_come_from_training_folds_only() {
        // Poison fold 0's impostors with very high scores. If fold 0's own
        // data leaked into its threshold, the threshold would rise to exclude
        // them and its realised FMR would stay at the target. Without leakage
        // fold 0's threshold matches the other folds' data and its FMR blows up.
        let mut pairs = synthetic_pairs(300, 5);
        for p in pairs.iter_mut().filter(|p| p.fold == 0 && !p.same) {
            p.score = 0.95;
        }
        let cv = cross_validate(&pairs, 1);
        let fold0 = &cv.folds[0].operating_points[HEADLINE];
        assert!(fold0.threshold < 0.5, "threshold {}", fold0.threshold);
        assert_eq!(fold0.fmr, 1.0);
        // The other folds train on the poisoned impostors and adapt.
        let fold1 = &cv.folds[1].operating_points[HEADLINE];
        assert!(fold1.threshold >= 0.95);
    }

    #[test]
    fn out_of_fold_decisions_match_fold_thresholds() {
        let pairs = synthetic_pairs(100, 9);
        let cv = cross_validate(&pairs, 1);
        for (p, o) in pairs.iter().zip(&cv.oof) {
            for j in 0..FMR_TARGETS.len() {
                let t = cv.folds[p.fold].operating_points[j].threshold;
                assert_eq!(o.accept[j], p.score > t);
            }
        }
    }

    #[test]
    fn pair_quality_takes_the_worse_image() {
        let a = ImageQuality {
            sharpness: 100.0,
            mean: 90.0,
            yaw_deg: -25.0,
            iod_px: 50.0,
            gate_pass: true,
        };
        let b = ImageQuality {
            sharpness: 300.0,
            mean: 60.0,
            yaw_deg: 10.0,
            iod_px: 40.0,
            gate_pass: false,
        };
        let q = PairQuality::of(&a, &b);
        assert_eq!(
            (q.min_sharpness, q.min_mean, q.max_abs_yaw, q.min_iod),
            (100.0, 60.0, 25.0, 40.0)
        );
        assert!(!q.gate_pass);
    }
}

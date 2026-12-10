//! Verification metrics over genuine (same-identity) and impostor scores.
//!
//! Decision rule everywhere: **match iff score > threshold**.
//! FMR  = share of impostor pairs that match (false match rate).
//! FNMR = share of genuine pairs that do not match (false non-match rate).

use serde::{Deserialize, Serialize};

use crate::rng::SplitMix64;

/// Scores are cosine similarities in [-1, 1]; this threshold accepts all.
pub const ACCEPT_ALL: f32 = -2.0;

pub fn fmr(impostor: &[f32], threshold: f32) -> f64 {
    if impostor.is_empty() {
        return 0.0;
    }
    impostor.iter().filter(|&&s| s > threshold).count() as f64 / impostor.len() as f64
}

pub fn fnmr(genuine: &[f32], threshold: f32) -> f64 {
    if genuine.is_empty() {
        return 0.0;
    }
    genuine.iter().filter(|&&s| s <= threshold).count() as f64 / genuine.len() as f64
}

pub fn accuracy(genuine: &[f32], impostor: &[f32], threshold: f32) -> f64 {
    let n = genuine.len() + impostor.len();
    if n == 0 {
        return 0.0;
    }
    let correct = genuine.iter().filter(|&&s| s > threshold).count()
        + impostor.iter().filter(|&&s| s <= threshold).count();
    correct as f64 / n as f64
}

/// The lowest threshold whose FMR on `impostor` does not exceed `target`:
/// with `k = floor(target * n)` false matches allowed, it is the (k+1)-th
/// highest impostor score.
pub fn threshold_at_fmr(impostor: &[f32], target: f64) -> f32 {
    let n = impostor.len();
    if n == 0 {
        return ACCEPT_ALL;
    }
    let mut sorted = impostor.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let allowed = (target * n as f64 + 1e-9).floor() as usize;
    if allowed >= n {
        ACCEPT_ALL
    } else {
        sorted[allowed]
    }
}

/// Threshold that maximises accuracy on the given scores (lowest on ties).
pub fn best_accuracy_threshold(genuine: &[f32], impostor: &[f32]) -> f32 {
    let mut all: Vec<(f32, bool)> = genuine
        .iter()
        .map(|&s| (s, true))
        .chain(impostor.iter().map(|&s| (s, false)))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Start with the threshold below every score: all genuine correct.
    let mut correct = genuine.len() as i64;
    let mut best = (correct, ACCEPT_ALL);
    let mut i = 0;
    while i < all.len() {
        let score = all[i].0;
        // Raise the threshold to `score`: everything equal to it is rejected.
        while i < all.len() && all[i].0 == score {
            correct += if all[i].1 { -1 } else { 1 };
            i += 1;
        }
        if correct > best.0 {
            best = (correct, score);
        }
    }
    best.1
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RocPoint {
    pub threshold: f32,
    pub fmr: f64,
    pub fnmr: f64,
}

/// One point per distinct score, from the strictest threshold to accept-all.
pub fn roc(genuine: &[f32], impostor: &[f32]) -> Vec<RocPoint> {
    let mut all: Vec<(f32, bool)> = genuine
        .iter()
        .map(|&s| (s, true))
        .chain(impostor.iter().map(|&s| (s, false)))
        .collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (ng, ni) = (genuine.len().max(1) as f64, impostor.len().max(1) as f64);
    let (mut g_above, mut i_above) = (0usize, 0usize);
    let mut points = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let score = all[i].0;
        points.push(RocPoint {
            threshold: score,
            fmr: i_above as f64 / ni,
            fnmr: 1.0 - g_above as f64 / ng,
        });
        while i < all.len() && all[i].0 == score {
            if all[i].1 {
                g_above += 1;
            } else {
                i_above += 1;
            }
            i += 1;
        }
    }
    points.push(RocPoint {
        threshold: ACCEPT_ALL,
        fmr: i_above as f64 / ni,
        fnmr: 1.0 - g_above as f64 / ng,
    });
    points
}

/// Area under the ROC curve as the Mann-Whitney statistic:
/// P(genuine > impostor) + 0.5 P(genuine == impostor).
pub fn auc(genuine: &[f32], impostor: &[f32]) -> f64 {
    if genuine.is_empty() || impostor.is_empty() {
        return 0.0;
    }
    let mut imp = impostor.to_vec();
    imp.sort_by(|a, b| a.total_cmp(b));
    let mut total = 0.0f64;
    for &g in genuine {
        let below = imp.partition_point(|&s| s < g);
        let not_above = imp.partition_point(|&s| s <= g);
        total += below as f64 + 0.5 * (not_above - below) as f64;
    }
    total / (genuine.len() as f64 * impostor.len() as f64)
}

/// Equal error rate: the ROC point where FMR and FNMR are closest.
/// Returns `(eer, threshold)`.
pub fn eer(points: &[RocPoint]) -> (f64, f32) {
    points
        .iter()
        .min_by(|a, b| (a.fmr - a.fnmr).abs().total_cmp(&(b.fmr - b.fnmr).abs()))
        .map(|p| ((p.fmr + p.fnmr) / 2.0, p.threshold))
        .unwrap_or((0.0, ACCEPT_ALL))
}

/// An error rate with a 95% percentile-bootstrap confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rate {
    pub value: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub errors: usize,
    pub n: usize,
}

pub const BOOTSTRAP_RESAMPLES: usize = 1000;

/// Error rate of a set of binary outcomes with a bootstrap CI
/// (resampling trials with replacement, 2.5th-97.5th percentile).
pub fn rate_with_ci(errors: &[bool], resamples: usize, seed: u64) -> Rate {
    let n = errors.len();
    let count = errors.iter().filter(|&&e| e).count();
    if n == 0 {
        return Rate {
            value: 0.0,
            ci_lo: 0.0,
            ci_hi: 0.0,
            errors: 0,
            n: 0,
        };
    }
    let mut rng = SplitMix64::new(seed);
    let mut stats: Vec<f64> = (0..resamples)
        .map(|_| {
            let hits = (0..n).filter(|_| errors[rng.below(n)]).count();
            hits as f64 / n as f64
        })
        .collect();
    let (lo, hi) = percentile_interval(&mut stats);
    Rate {
        value: count as f64 / n as f64,
        ci_lo: lo,
        ci_hi: hi,
        errors: count,
        n,
    }
}

/// 2.5th and 97.5th percentiles (nearest rank) of bootstrap statistics.
pub fn percentile_interval(stats: &mut [f64]) -> (f64, f64) {
    if stats.is_empty() {
        return (0.0, 0.0);
    }
    stats.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| stats[((q * stats.len() as f64).ceil() as usize).clamp(1, stats.len()) - 1];
    (at(0.025), at(0.975))
}

pub fn mean_std(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEN: [f32; 5] = [0.9, 0.8, 0.7, 0.4, 0.2];
    const IMP: [f32; 5] = [0.5, 0.3, 0.1, 0.0, -0.1];

    #[test]
    fn rates_follow_the_strict_greater_rule() {
        assert_eq!(fmr(&IMP, 0.3), 0.2); // only 0.5 > 0.3
        assert_eq!(fnmr(&GEN, 0.4), 0.4); // 0.4 and 0.2 are <= 0.4
        assert_eq!(accuracy(&GEN, &IMP, 0.5), 0.8);
    }

    #[test]
    fn threshold_at_fmr_allows_exactly_floor_target_n_false_matches() {
        // 0 allowed: threshold is the top impostor score, which then fails `>`.
        let t0 = threshold_at_fmr(&IMP, 0.0);
        assert_eq!(t0, 0.5);
        assert_eq!(fmr(&IMP, t0), 0.0);
        // 20% of 5 = 1 allowed.
        let t1 = threshold_at_fmr(&IMP, 0.2);
        assert_eq!(t1, 0.3);
        assert_eq!(fmr(&IMP, t1), 0.2);
        assert_eq!(threshold_at_fmr(&IMP, 1.0), ACCEPT_ALL);
    }

    #[test]
    fn threshold_at_fmr_never_exceeds_target_with_ties() {
        let imp = [0.5, 0.5, 0.5, 0.1];
        let t = threshold_at_fmr(&imp, 0.25);
        assert!(fmr(&imp, t) <= 0.25);
    }

    #[test]
    fn auc_is_one_when_separable_and_half_when_identical() {
        assert_eq!(auc(&[0.9, 0.8], &[0.1, 0.2]), 1.0);
        assert_eq!(auc(&[0.5, 0.5], &[0.5, 0.5]), 0.5);
        // 25 pairs, genuine wins all but (0.4 vs 0.5), (0.2 vs 0.5), (0.2 vs 0.3).
        assert!((auc(&GEN, &IMP) - 22.0 / 25.0).abs() < 1e-12);
    }

    #[test]
    fn roc_runs_from_reject_all_to_accept_all() {
        let points = roc(&GEN, &IMP);
        let first = points.first().unwrap();
        let last = points.last().unwrap();
        assert_eq!((first.fmr, first.fnmr), (0.0, 1.0));
        assert_eq!((last.fmr, last.fnmr), (1.0, 0.0));
        for w in points.windows(2) {
            assert!(w[1].fmr >= w[0].fmr && w[1].fnmr <= w[0].fnmr);
        }
        for p in &points {
            assert!((p.fmr - fmr(&IMP, p.threshold)).abs() < 1e-12);
            assert!((p.fnmr - fnmr(&GEN, p.threshold)).abs() < 1e-12);
        }
    }

    #[test]
    fn eer_of_the_toy_set_is_twenty_percent() {
        let (e, t) = eer(&roc(&GEN, &IMP));
        assert!((e - 0.2).abs() < 1e-12);
        assert_eq!(fmr(&IMP, t), 0.2);
        assert_eq!(fnmr(&GEN, t), 0.2);
    }

    #[test]
    fn best_accuracy_threshold_maximises_accuracy() {
        let t = best_accuracy_threshold(&GEN, &IMP);
        let best = accuracy(&GEN, &IMP, t);
        assert_eq!(best, 0.8);
        for c in [-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9] {
            assert!(accuracy(&GEN, &IMP, c) <= best);
        }
    }

    #[test]
    fn bootstrap_interval_brackets_the_rate_and_is_reproducible() {
        let errors: Vec<bool> = (0..500).map(|i| i % 10 == 0).collect();
        let r = rate_with_ci(&errors, 1000, 7);
        assert_eq!(r.value, 0.1);
        assert_eq!((r.errors, r.n), (50, 500));
        assert!(r.ci_lo < 0.1 && r.ci_hi > 0.1);
        // Binomial sd is ~0.0134, so the 95% band is roughly 0.074-0.126.
        assert!(r.ci_lo > 0.06 && r.ci_hi < 0.14, "{r:?}");
        assert_eq!(r, rate_with_ci(&errors, 1000, 7));
    }

    #[test]
    fn bootstrap_of_no_errors_is_degenerate() {
        let r = rate_with_ci(&[false; 100], 200, 1);
        assert_eq!((r.value, r.ci_lo, r.ci_hi), (0.0, 0.0, 0.0));
    }
}

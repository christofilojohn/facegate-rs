//! Score calibration: Platt scaling and expected calibration error.

use serde::{Deserialize, Serialize};

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// `P(same | score) = sigmoid(a * score + b)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Platt {
    pub a: f64,
    pub b: f64,
}

impl Platt {
    pub fn prob(&self, score: f32) -> f64 {
        sigmoid(self.a * score as f64 + self.b)
    }
}

fn nll(a: f64, b: f64, scores: &[f32], targets: &[f64]) -> f64 {
    scores
        .iter()
        .zip(targets)
        .map(|(&s, &t)| {
            let p = sigmoid(a * s as f64 + b).clamp(1e-12, 1.0 - 1e-12);
            -(t * p.ln() + (1.0 - t) * (1.0 - p).ln())
        })
        .sum()
}

/// Fit Platt scaling by Newton's method with backtracking.
///
/// Uses Platt's smoothed targets, `(N+ + 1) / (N+ + 2)` for positives and
/// `1 / (N- + 2)` for negatives, which keeps the fit finite when the two
/// classes are (nearly) separable, as they are on LFW.
pub fn fit_platt(scores: &[f32], labels: &[bool]) -> Platt {
    assert_eq!(scores.len(), labels.len());
    let n_pos = labels.iter().filter(|&&l| l).count() as f64;
    let n_neg = labels.len() as f64 - n_pos;
    let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
    let t_neg = 1.0 / (n_neg + 2.0);
    let targets: Vec<f64> = labels
        .iter()
        .map(|&l| if l { t_pos } else { t_neg })
        .collect();

    let (mut a, mut b) = (1.0f64, 0.0f64);
    let mut loss = nll(a, b, scores, &targets);
    for _ in 0..100 {
        let (mut ga, mut gb) = (0.0, 0.0);
        let (mut haa, mut hab, mut hbb) = (1e-9, 0.0, 1e-9);
        for (&s, &t) in scores.iter().zip(&targets) {
            let s = s as f64;
            let p = sigmoid(a * s + b);
            let w = p * (1.0 - p);
            ga += (p - t) * s;
            gb += p - t;
            haa += w * s * s;
            hab += w * s;
            hbb += w;
        }
        let det = haa * hbb - hab * hab;
        if det.abs() < 1e-18 {
            break;
        }
        let da = (hbb * ga - hab * gb) / det;
        let db = (haa * gb - hab * ga) / det;
        let mut step = 1.0;
        let mut improved = false;
        while step > 1e-8 {
            let (na, nb) = (a - step * da, b - step * db);
            let new_loss = nll(na, nb, scores, &targets);
            if new_loss < loss {
                let gain = loss - new_loss;
                (a, b, loss) = (na, nb, new_loss);
                improved = gain > 1e-10;
                break;
            }
            step /= 2.0;
        }
        if !improved {
            break;
        }
    }
    Platt { a, b }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub lo: f64,
    pub hi: f64,
    pub n: usize,
    /// Mean predicted probability of "same" in the bin.
    pub mean_confidence: f64,
    /// Observed share of "same" pairs in the bin.
    pub frac_positive: f64,
}

/// Expected calibration error with equal-width bins on the predicted
/// probability of the positive class: `sum_b (n_b / N) |frac_pos_b - conf_b|`.
pub fn ece(probs: &[f64], labels: &[bool], n_bins: usize) -> (f64, Vec<ReliabilityBin>) {
    assert_eq!(probs.len(), labels.len());
    let mut sum_p = vec![0.0f64; n_bins];
    let mut pos = vec![0usize; n_bins];
    let mut count = vec![0usize; n_bins];
    for (&p, &l) in probs.iter().zip(labels) {
        let b = ((p * n_bins as f64) as usize).min(n_bins - 1);
        sum_p[b] += p;
        count[b] += 1;
        pos[b] += l as usize;
    }
    let total = probs.len().max(1) as f64;
    let mut error = 0.0;
    let mut bins = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let n = count[b];
        let (conf, frac) = if n == 0 {
            (0.0, 0.0)
        } else {
            (sum_p[b] / n as f64, pos[b] as f64 / n as f64)
        };
        error += n as f64 / total * (frac - conf).abs();
        bins.push(ReliabilityBin {
            lo: b as f64 / n_bins as f64,
            hi: (b + 1) as f64 / n_bins as f64,
            n,
            mean_confidence: conf,
            frac_positive: frac,
        });
    }
    (error, bins)
}

pub fn brier(probs: &[f64], labels: &[bool]) -> f64 {
    if probs.is_empty() {
        return 0.0;
    }
    probs
        .iter()
        .zip(labels)
        .map(|(&p, &l)| (p - l as u8 as f64).powi(2))
        .sum::<f64>()
        / probs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn platt_recovers_a_known_logistic_model() {
        // Labels drawn from sigmoid(8 s - 2): the fit must land close.
        let mut rng = SplitMix64::new(3);
        let mut scores = Vec::new();
        let mut labels = Vec::new();
        for _ in 0..20_000 {
            let s = (rng.next_f64() * 2.0 - 1.0) as f32;
            scores.push(s);
            labels.push(rng.next_f64() < sigmoid(8.0 * s as f64 - 2.0));
        }
        let fit = fit_platt(&scores, &labels);
        assert!((fit.a - 8.0).abs() < 0.4, "{fit:?}");
        assert!((fit.b + 2.0).abs() < 0.2, "{fit:?}");
        let probs: Vec<f64> = scores.iter().map(|&s| fit.prob(s)).collect();
        let (e, _) = ece(&probs, &labels, 10);
        assert!(e < 0.02, "ece {e}");
    }

    #[test]
    fn platt_stays_finite_on_separable_data() {
        let scores = [0.9, 0.8, 0.7, 0.1, 0.0, -0.1];
        let labels = [true, true, true, false, false, false];
        let fit = fit_platt(&scores, &labels);
        assert!(fit.a.is_finite() && fit.b.is_finite() && fit.a > 0.0);
        assert!(fit.prob(0.9) > 0.7 && fit.prob(-0.1) < 0.3);
    }

    #[test]
    fn ece_is_zero_when_calibrated_and_large_when_overconfident() {
        // 10 predictions of 0.75, of which 7.5 "should" be positive: use 0.8.
        let probs = vec![0.8; 10];
        let labels: Vec<bool> = (0..10).map(|i| i < 8).collect();
        let (e, bins) = ece(&probs, &labels, 10);
        assert!(e < 1e-12);
        assert_eq!(bins[8].n, 10);
        // Always predicting 1.0 on a 50/50 set is off by 0.5.
        let (e, _) = ece(&[1.0; 4], &[true, false, true, false], 10);
        assert!((e - 0.5).abs() < 1e-12);
    }

    #[test]
    fn brier_matches_hand_computation() {
        let b = brier(&[1.0, 0.0, 0.5], &[true, true, false]);
        assert!((b - (0.0 + 1.0 + 0.25) / 3.0).abs() < 1e-12);
    }
}

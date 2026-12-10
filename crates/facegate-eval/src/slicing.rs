//! Cohort slicing by capture quality, and the quality-gate study.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::metrics::{self, Rate, BOOTSTRAP_RESAMPLES};
use crate::protocol::{self, OperatingPoint, PairQuality, ScoredPair, FMR_TARGETS};
use crate::rng::SplitMix64;

/// FNMR of one quality bucket at the headline operating point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cohort {
    pub dimension: String,
    pub bucket: String,
    /// Bucket covers `lo <= value < hi` of the pair-level quality value.
    pub lo: f64,
    pub hi: f64,
    pub n_genuine: usize,
    pub n_impostor: usize,
    pub fnmr: Rate,
    pub false_matches: usize,
}

struct Dimension {
    name: &'static str,
    value: fn(&PairQuality) -> f64,
    /// `None` = tertiles of the observed values; `Some` = fixed inner edges.
    edges: Option<&'static [f64]>,
    labels: [&'static str; 3],
}

const DIMENSIONS: [Dimension; 4] = [
    Dimension {
        name: "sharpness",
        value: |q| q.min_sharpness as f64,
        edges: None,
        labels: ["low", "mid", "high"],
    },
    Dimension {
        name: "exposure",
        value: |q| q.min_mean as f64,
        edges: None,
        labels: ["dark", "mid", "bright"],
    },
    Dimension {
        name: "yaw",
        value: |q| q.max_abs_yaw as f64,
        edges: Some(&[10.0, 20.0]),
        labels: ["<10deg", "10-20deg", ">=20deg"],
    },
    Dimension {
        name: "face_size",
        value: |q| q.min_iod as f64,
        edges: None,
        labels: ["small", "medium", "large"],
    },
];

/// Inner edges that split `values` into three equally sized groups.
pub fn tertile_edges(values: &[f64]) -> [f64; 2] {
    if values.is_empty() {
        return [0.0, 0.0];
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    [sorted[sorted.len() / 3], sorted[2 * sorted.len() / 3]]
}

fn cohort(
    dimension: &str,
    bucket: &str,
    range: (f64, f64),
    members: &[(&ScoredPair, bool)],
    seed: u64,
) -> Cohort {
    let errors: Vec<bool> = members
        .iter()
        .filter(|(p, _)| p.same)
        .map(|(_, a)| !a)
        .collect();
    Cohort {
        dimension: dimension.to_string(),
        bucket: bucket.to_string(),
        lo: range.0,
        hi: range.1,
        n_genuine: errors.len(),
        n_impostor: members.iter().filter(|(p, _)| !p.same).count(),
        fnmr: metrics::rate_with_ci(&errors, BOOTSTRAP_RESAMPLES, seed),
        false_matches: members.iter().filter(|(p, a)| !p.same && *a).count(),
    }
}

/// Slice pairs into quality buckets and report FNMR per bucket using the
/// supplied per-pair match decisions (out-of-fold at the headline FMR).
pub fn slice(pairs: &[ScoredPair], accept: &[bool], seed: u64) -> Vec<Cohort> {
    assert_eq!(pairs.len(), accept.len());
    let mut cohorts = Vec::new();
    let mut seed = seed;
    for dim in &DIMENSIONS {
        let values: Vec<f64> = pairs
            .iter()
            .filter_map(|p| p.quality.as_ref().map(dim.value))
            .collect();
        let inner = match dim.edges {
            Some(e) => [e[0], e[1]],
            None => tertile_edges(&values),
        };
        let bounds = [f64::MIN, inner[0], inner[1], f64::MAX];
        for b in 0..3 {
            let members: Vec<(&ScoredPair, bool)> = pairs
                .iter()
                .zip(accept)
                .filter(|(p, _)| {
                    p.quality
                        .as_ref()
                        .map(dim.value)
                        .is_some_and(|v| v >= bounds[b] && v < bounds[b + 1])
                })
                .map(|(p, &a)| (p, a))
                .collect();
            let lo = if b == 0 {
                values.iter().cloned().fold(f64::INFINITY, f64::min)
            } else {
                bounds[b]
            };
            let hi = if b == 2 {
                values.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            } else {
                bounds[b + 1]
            };
            let range = if values.is_empty() {
                (0.0, 0.0)
            } else {
                (lo, hi)
            };
            seed += 1;
            cohorts.push(cohort(dim.name, dim.labels[b], range, &members, seed));
        }
    }
    let not_acquired: Vec<(&ScoredPair, bool)> = pairs
        .iter()
        .zip(accept)
        .filter(|(p, _)| p.quality.is_none())
        .map(|(p, &a)| (p, a))
        .collect();
    if !not_acquired.is_empty() {
        cohorts.push(cohort(
            "acquisition",
            "no_face",
            (0.0, 0.0),
            &not_acquired,
            seed + 1,
        ));
    }
    cohorts
}

/// Paired difference "before minus after" with a bootstrap CI.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Delta {
    pub target_fmr: f64,
    /// FNMR(all pairs) - FNMR(gate-passing pairs); positive = the gate helps.
    pub fnmr_reduction: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
}

/// Effect of rejecting low-quality captures before matching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateStudy {
    pub pairs_total: usize,
    pub pairs_rejected: usize,
    pub pair_rejection_rate: f64,
    pub genuine_rejected: usize,
    pub impostor_rejected: usize,
    /// Per-image numbers and reject reasons; filled in by the caller, which
    /// knows the images behind the pairs.
    pub images_total: usize,
    pub images_rejected: usize,
    pub image_rejection_rate: f64,
    pub image_reject_reasons: BTreeMap<String, usize>,
    /// Operating points over all pairs (failed acquisitions count as errors).
    pub before: Vec<OperatingPoint>,
    /// Operating points re-derived on gate-passing pairs only.
    pub after: Vec<OperatingPoint>,
    pub delta: Vec<Delta>,
}

/// Compare the full protocol with the protocol restricted to pairs whose two
/// images both pass the gate. Thresholds are re-derived (out of fold) on the
/// surviving pairs so both sides are measured at the same target FMR.
pub fn gate_study(pairs: &[ScoredPair], seed: u64) -> GateStudy {
    let passes = |p: &ScoredPair| p.quality.is_some_and(|q| q.gate_pass);
    let kept: Vec<ScoredPair> = pairs.iter().filter(|p| passes(p)).copied().collect();
    let before = protocol::cross_validate(pairs, seed);
    let after = protocol::cross_validate(&kept, seed);

    // Paired bootstrap over genuine pairs: each draw keeps a pair's "before"
    // error and, if it survives the gate, its "after" error.
    struct Row {
        err_before: [bool; FMR_TARGETS.len()],
        after: Option<[bool; FMR_TARGETS.len()]>,
    }
    let mut after_iter = after.oof.iter();
    let mut rows = Vec::new();
    for (p, o) in pairs.iter().zip(&before.oof) {
        let after_oof = if passes(p) { after_iter.next() } else { None };
        if p.same {
            rows.push(Row {
                err_before: o.accept.map(|a| !a),
                after: after_oof.map(|a| a.accept.map(|x| !x)),
            });
        }
    }
    let reduction = |sample: &[&Row], j: usize| -> f64 {
        let before =
            sample.iter().filter(|r| r.err_before[j]).count() as f64 / sample.len().max(1) as f64;
        let kept: Vec<&[bool; FMR_TARGETS.len()]> =
            sample.iter().filter_map(|r| r.after.as_ref()).collect();
        let after = kept.iter().filter(|e| e[j]).count() as f64 / kept.len().max(1) as f64;
        before - after
    };
    let all: Vec<&Row> = rows.iter().collect();
    let delta = FMR_TARGETS
        .iter()
        .enumerate()
        .map(|(j, &target_fmr)| {
            let mut rng = SplitMix64::new(seed + 100 + j as u64);
            let mut stats: Vec<f64> = (0..BOOTSTRAP_RESAMPLES)
                .map(|_| {
                    let sample: Vec<&Row> = (0..rows.len())
                        .map(|_| &rows[rng.below(rows.len())])
                        .collect();
                    reduction(&sample, j)
                })
                .collect();
            let (ci_lo, ci_hi) = metrics::percentile_interval(&mut stats);
            Delta {
                target_fmr,
                fnmr_reduction: reduction(&all, j),
                ci_lo,
                ci_hi,
            }
        })
        .collect();

    let rejected: Vec<&ScoredPair> = pairs.iter().filter(|p| !passes(p)).collect();
    GateStudy {
        pairs_total: pairs.len(),
        pairs_rejected: rejected.len(),
        pair_rejection_rate: rejected.len() as f64 / pairs.len().max(1) as f64,
        genuine_rejected: rejected.iter().filter(|p| p.same).count(),
        impostor_rejected: rejected.iter().filter(|p| !p.same).count(),
        images_total: 0,
        images_rejected: 0,
        image_rejection_rate: 0.0,
        image_reject_reasons: BTreeMap::new(),
        before: before.operating_points,
        after: after.operating_points,
        delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::testing::synthetic_pairs;
    use crate::protocol::{cross_validate, HEADLINE};

    #[test]
    fn tertiles_split_evenly() {
        let values: Vec<f64> = (0..9).map(f64::from).collect();
        assert_eq!(tertile_edges(&values), [3.0, 6.0]);
    }

    #[test]
    fn every_dimension_partitions_the_acquired_pairs() {
        let mut pairs = synthetic_pairs(100, 4);
        pairs[0].quality = None;
        pairs[0].score = protocol::NOT_ACQUIRED_SCORE;
        let cv = cross_validate(&pairs, 1);
        let accept: Vec<bool> = cv.oof.iter().map(|o| o.accept[HEADLINE]).collect();
        let cohorts = slice(&pairs, &accept, 1);
        for dim in ["sharpness", "exposure", "yaw", "face_size"] {
            let n: usize = cohorts
                .iter()
                .filter(|c| c.dimension == dim)
                .map(|c| c.n_genuine + c.n_impostor)
                .sum();
            assert_eq!(n, pairs.len() - 1, "{dim}");
            let errors: usize = cohorts
                .iter()
                .filter(|c| c.dimension == dim)
                .map(|c| c.fnmr.errors)
                .sum();
            // The unacquired genuine pair is the one error outside the buckets.
            assert_eq!(errors + 1, cv.operating_points[HEADLINE].fnmr.errors);
        }
        let na = cohorts
            .iter()
            .find(|c| c.dimension == "acquisition")
            .unwrap();
        assert_eq!((na.n_genuine, na.fnmr.value), (1, 1.0));
    }

    #[test]
    fn a_bad_bucket_shows_a_higher_fnmr() {
        // Make low-sharpness genuine pairs score poorly.
        let mut pairs = synthetic_pairs(300, 8);
        for p in pairs.iter_mut().filter(|p| p.same) {
            if p.quality.unwrap().min_sharpness < 150.0 {
                p.score -= 0.5;
            }
        }
        let cv = cross_validate(&pairs, 1);
        let accept: Vec<bool> = cv.oof.iter().map(|o| o.accept[HEADLINE]).collect();
        let cohorts = slice(&pairs, &accept, 1);
        let get = |b: &str| {
            cohorts
                .iter()
                .find(|c| c.dimension == "sharpness" && c.bucket == b)
                .unwrap()
        };
        assert!(get("low").fnmr.value > 0.2);
        assert!(get("high").fnmr.value < 0.05);
        assert!(get("low").fnmr.ci_lo > get("high").fnmr.ci_hi);
    }

    #[test]
    fn gate_study_detects_a_helpful_gate_and_a_useless_one() {
        // Helpful: the pairs the gate rejects are exactly the weak genuine ones.
        let mut pairs = synthetic_pairs(300, 21);
        for p in pairs.iter_mut() {
            let q = p.quality.as_mut().unwrap();
            if p.same && !q.gate_pass {
                p.score -= 0.6;
            }
        }
        let study = gate_study(&pairs, 1);
        let d = study.delta[HEADLINE];
        assert!(d.fnmr_reduction > 0.05 && d.ci_lo > 0.0, "{d:?}");
        assert!(study.pair_rejection_rate > 0.05 && study.pair_rejection_rate < 0.15);
        assert_eq!(
            study.pairs_rejected,
            study.genuine_rejected + study.impostor_rejected
        );
        assert_eq!(study.after[HEADLINE].fnmr.n, 3000 - study.genuine_rejected);

        // Useless: the gate is independent of the score.
        let study = gate_study(&synthetic_pairs(300, 21), 1);
        let d = study.delta[HEADLINE];
        assert!(d.ci_lo <= 0.0 && d.ci_hi >= 0.0, "{d:?}");
    }
}

//! Regression gate: compare a current report against a committed baseline.
//!
//! Two rules, both on FNMR at FMR = 1e-3:
//! 1. Overall: fail if `current - baseline > tolerance` (absolute).
//! 2. Per cohort: fail if the current FNMR leaves the baseline's band, i.e.
//!    exceeds `max(baseline CI upper bound, baseline + tolerance)`. The
//!    tolerance floor matters for cohorts with zero baseline errors, whose
//!    bootstrap interval is the degenerate [0, 0].

use serde::Serialize;

use crate::report::EvalReport;

pub const DEFAULT_TOLERANCE: f64 = 0.005;

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: String,
    pub baseline: f64,
    pub current: f64,
    /// Highest current value that still passes.
    pub limit: f64,
    pub pass: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub tolerance: f64,
    pub checks: Vec<Check>,
    /// Structural problems (missing operating point or cohort).
    pub errors: Vec<String>,
    pub pass: bool,
}

pub fn compare(baseline: &EvalReport, current: &EvalReport, tolerance: f64) -> Comparison {
    let mut checks = Vec::new();
    let mut errors = Vec::new();

    match (baseline.headline(), current.headline()) {
        (Some(b), Some(c)) => {
            let limit = b.fnmr.value + tolerance;
            checks.push(Check {
                name: "overall FNMR@FMR=1e-3".to_string(),
                baseline: b.fnmr.value,
                current: c.fnmr.value,
                limit,
                pass: c.fnmr.value <= limit + 1e-12,
            });
        }
        _ => errors.push("missing FMR=1e-3 operating point".to_string()),
    }

    for b in &baseline.cohorts {
        let name = format!("cohort {}/{}", b.dimension, b.bucket);
        if b.n_genuine == 0 {
            continue;
        }
        let Some(c) = current
            .cohorts
            .iter()
            .find(|c| c.dimension == b.dimension && c.bucket == b.bucket)
        else {
            errors.push(format!("{name} missing from current report"));
            continue;
        };
        let limit = b.fnmr.ci_hi.max(b.fnmr.value + tolerance);
        checks.push(Check {
            name,
            baseline: b.fnmr.value,
            current: c.fnmr.value,
            limit,
            pass: c.fnmr.value <= limit + 1e-12,
        });
    }

    let pass = errors.is_empty() && checks.iter().all(|c| c.pass);
    Comparison {
        tolerance,
        checks,
        errors,
        pass,
    }
}

impl Comparison {
    pub fn render(&self) -> String {
        let mut out = format!(
            "{:<34} {:>9} {:>9} {:>9}  result\n",
            "check", "baseline", "current", "limit"
        );
        for c in &self.checks {
            out += &format!(
                "{:<34} {:>8.3}% {:>8.3}% {:>8.3}%  {}\n",
                c.name,
                100.0 * c.baseline,
                100.0 * c.current,
                100.0 * c.limit,
                if c.pass { "ok" } else { "REGRESSION" }
            );
        }
        for e in &self.errors {
            out += &format!("error: {e}\n");
        }
        out += &format!(
            "tolerance {:.3}% absolute -> {}\n",
            100.0 * self.tolerance,
            if self.pass { "PASS" } else { "FAIL" }
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::testing::synthetic_pairs;
    use crate::report::{evaluate_frozen, Counts, ModelInfo};

    fn report(shift_genuine: f32) -> EvalReport {
        let mut pairs = synthetic_pairs(100, 13);
        for p in pairs.iter_mut().filter(|p| p.same) {
            p.score -= shift_genuine;
        }
        let model = ModelInfo {
            tag: "t".into(),
            file: "f".into(),
            bytes: 0,
        };
        evaluate_frozen(&pairs, 0.3, "fixture", "d", model, Counts::default()).report
    }

    #[test]
    fn identical_reports_pass() {
        let base = report(0.0);
        let cmp = compare(&base, &base, DEFAULT_TOLERANCE);
        assert!(cmp.pass, "{}", cmp.render());
        assert!(cmp.checks.len() > 12);
    }

    #[test]
    fn degraded_scores_fail_overall_and_cohorts() {
        let cmp = compare(&report(0.0), &report(0.3), DEFAULT_TOLERANCE);
        assert!(!cmp.pass);
        assert!(!cmp.checks[0].pass, "{}", cmp.render());
        assert!(cmp.checks[1..].iter().any(|c| !c.pass));
        assert!(cmp.render().contains("REGRESSION"));
    }

    #[test]
    fn improvement_passes_and_tolerance_is_respected() {
        let base = report(0.1);
        assert!(compare(&base, &report(0.0), DEFAULT_TOLERANCE).pass);
        // A small regression passes only under a generous tolerance.
        let worse = report(0.2);
        assert!(!compare(&base, &worse, 0.0).pass);
        assert!(compare(&base, &worse, 1.0).pass);
    }

    #[test]
    fn a_missing_cohort_is_an_error() {
        let base = report(0.0);
        let mut current = base.clone();
        current.cohorts.pop();
        let cmp = compare(&base, &current, DEFAULT_TOLERANCE);
        assert!(!cmp.pass);
        assert_eq!(cmp.errors.len(), 1);
    }
}

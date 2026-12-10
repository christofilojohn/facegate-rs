//! facegate-eval: the evaluation harness.
//!
//! Pure functions over scored pairs: metrics and bootstrap intervals
//! ([`metrics`]), the leakage-free 10-fold protocol ([`protocol`]), Platt
//! calibration ([`calibration`]), quality cohorts and the gate study
//! ([`slicing`]), the JSON report ([`report`]), the regression gate
//! ([`regression`]) and ROC/DET plots ([`plots`]). Nothing here runs a model.

pub mod calibration;
pub mod data;
pub mod metrics;
pub mod plots;
pub mod protocol;
pub mod regression;
pub mod report;
pub mod rng;
pub mod slicing;

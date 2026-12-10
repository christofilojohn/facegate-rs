//! facegate-core: on-device face verification building blocks.
//!
//! `detect` (YuNet) -> `align` (5-point similarity) -> `quality` (classical
//! CV gate) -> `embed` (ArcFace) -> cosine score, tied together by
//! [`pipeline::Engine`].

pub mod align;
pub mod config;
pub mod detect;
pub mod embed;
pub mod pipeline;
pub mod quality;
pub mod runtime;

pub use config::Config;
pub use pipeline::{Decision, Engine, FaceAnalysis, VerifyOutcome};

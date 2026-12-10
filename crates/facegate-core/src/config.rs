//! Configuration loaded from `configs/default.toml`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub models: ModelPaths,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub detect: DetectConfig,
    #[serde(default)]
    pub verify: VerifyConfig,
    #[serde(default)]
    pub quality: QualityConfig,
    #[serde(default)]
    pub regression: RegressionConfig,
}

/// Settings for `facegate report --compare`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionConfig {
    /// Largest tolerated absolute increase in FNMR at FMR = 1e-3.
    pub tolerance: f64,
}

impl Default for RegressionConfig {
    fn default() -> Self {
        Self { tolerance: 0.005 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPaths {
    pub detector: PathBuf,
    pub embedder: PathBuf,
}

/// Where inference runs. Everything except `Cpu` goes through the CoreML
/// execution provider and is available on Apple platforms only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionProvider {
    /// ONNX Runtime's CPU provider.
    Cpu,
    /// CoreML on the GPU (Metal). Ops CoreML cannot place there run on CPU.
    Gpu,
    /// CoreML on the Neural Engine, with CPU fallback.
    Ane,
    /// CoreML choosing freely among CPU, GPU and Neural Engine.
    Coreml,
}

impl ExecutionProvider {
    pub const NAMES: [&'static str; 4] = ["cpu", "gpu", "ane", "coreml"];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Ane => "ane",
            Self::Coreml => "coreml",
        }
    }
}

impl std::str::FromStr for ExecutionProvider {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "ane" => Ok(Self::Ane),
            "coreml" => Ok(Self::Coreml),
            other => Err(anyhow::anyhow!(
                "unknown execution provider {other:?} (use one of {:?})",
                Self::NAMES
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub intra_threads: usize,
    pub execution_provider: ExecutionProvider,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            intra_threads: 1,
            execution_provider: ExecutionProvider::Cpu,
        }
    }
}

/// Which detected face the pipeline verifies when there are several.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FaceSelection {
    /// Largest box by area: the person closest to the camera.
    Largest,
    /// Box centre nearest the image centre. LFW crops are centred on the
    /// labelled subject, so this is the rule its protocol implies.
    Center,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectConfig {
    pub score_threshold: f32,
    pub nms_iou_threshold: f32,
    #[serde(default = "default_selection")]
    pub face_selection: FaceSelection,
}

fn default_selection() -> FaceSelection {
    FaceSelection::Largest
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.6,
            nms_iou_threshold: 0.3,
            face_selection: FaceSelection::Largest,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyConfig {
    /// Match iff cosine similarity is strictly greater than this.
    pub threshold: f32,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self { threshold: 0.2014 }
    }
}

/// Limits for the classical-CV quality gate. See `quality.rs` for definitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityConfig {
    pub min_sharpness: f32,
    pub min_mean: f32,
    pub max_mean: f32,
    pub max_clipped_ratio: f32,
    pub min_contrast: f32,
    pub min_iod_px: f32,
    pub max_abs_yaw_deg: f32,
    pub max_abs_roll_deg: f32,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            min_sharpness: 60.0,
            min_mean: 50.0,
            max_mean: 205.0,
            max_clipped_ratio: 0.20,
            min_contrast: 25.0,
            min_iod_px: 30.0,
            max_abs_yaw_deg: 30.0,
            max_abs_roll_deg: 25.0,
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_file_parses() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/default.toml");
        let cfg = Config::load(&path).unwrap();
        assert_eq!(cfg.runtime.intra_threads, 1);
        assert_eq!(cfg.runtime.execution_provider, ExecutionProvider::Cpu);
        assert!(cfg.quality.min_mean < cfg.quality.max_mean);
    }

    #[test]
    fn execution_provider_names_round_trip() {
        for name in ExecutionProvider::NAMES {
            let ep: ExecutionProvider = name.parse().unwrap();
            assert_eq!(ep.name(), name);
            let toml = format!("intra_threads = 1\nexecution_provider = \"{name}\"");
            let rt: RuntimeConfig = toml::from_str(&toml).unwrap();
            assert_eq!(rt.execution_provider, ep);
        }
        assert!("cuda".parse::<ExecutionProvider>().is_err());
    }
}

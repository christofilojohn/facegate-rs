//! The end-to-end pipeline:
//! detect -> select face -> align -> quality gate -> embed -> cosine -> decision.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use image::RgbImage;
use serde::Serialize;

use crate::align;
use crate::config::Config;
use crate::detect::{self, Detection, Detector};
use crate::embed::{self, Embedder};
use crate::quality::{self, QualityReport};

/// Everything the pipeline knows about the face it picked in one image.
#[derive(Debug, Clone)]
pub struct FaceAnalysis {
    pub detection: Detection,
    /// Number of faces the detector found; one was selected.
    pub n_faces: usize,
    pub aligned: RgbImage,
    pub quality: QualityReport,
    /// L2-normalised embedding.
    pub embedding: Vec<f32>,
    pub timings: StageTimings,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings {
    pub detect: Duration,
    pub align: Duration,
    pub quality: Duration,
    pub embed: Duration,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum Decision {
    Match,
    NoMatch,
    /// No comparison was made; `reasons` says why (no face, failed quality).
    Rejected {
        reasons: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyOutcome {
    /// Cosine similarity, when both images produced an embedding.
    pub score: Option<f32>,
    pub threshold: f32,
    #[serde(flatten)]
    pub decision: Decision,
}

pub struct Engine {
    pub detector: Detector,
    pub embedder: Embedder,
    pub cfg: Config,
}

pub fn load_rgb(path: &Path) -> Result<RgbImage> {
    Ok(image::open(path)
        .with_context(|| format!("opening image {}", path.display()))?
        .to_rgb8())
}

impl Engine {
    pub fn new(cfg: &Config) -> Result<Self> {
        Ok(Self {
            detector: Detector::new(&cfg.models.detector, &cfg.detect, &cfg.runtime)?,
            embedder: Embedder::new(&cfg.models.embedder, &cfg.runtime)?,
            cfg: cfg.clone(),
        })
    }

    /// Run every stage on one image. `Ok(None)` means no face was found.
    pub fn analyze(&mut self, img: &RgbImage) -> Result<Option<FaceAnalysis>> {
        let mut timings = StageTimings::default();

        let t = Instant::now();
        let dets = self.detector.detect(img)?;
        timings.detect = t.elapsed();
        let rule = self.cfg.detect.face_selection;
        let Some(&detection) = detect::select(&dets, rule, img.width(), img.height()) else {
            return Ok(None);
        };

        let t = Instant::now();
        let Some((aligned, _)) = align::align(img, &detection.landmarks) else {
            return Ok(None);
        };
        timings.align = t.elapsed();

        let t = Instant::now();
        let quality = quality::assess(&aligned, &detection.landmarks, &self.cfg.quality);
        timings.quality = t.elapsed();

        let t = Instant::now();
        let embedding = self.embedder.embed(&aligned)?;
        timings.embed = t.elapsed();

        Ok(Some(FaceAnalysis {
            detection,
            n_faces: dets.len(),
            aligned,
            quality,
            embedding,
            timings,
        }))
    }

    /// Verify that two images show the same person.
    pub fn verify(&mut self, a: &RgbImage, b: &RgbImage) -> Result<VerifyOutcome> {
        let threshold = self.cfg.verify.threshold;
        let fa = self.analyze(a)?;
        let fb = self.analyze(b)?;

        let mut reasons = Vec::new();
        for (name, face) in [("image A", &fa), ("image B", &fb)] {
            match face {
                None => reasons.push(format!("{name}: no face detected")),
                Some(f) => reasons.extend(f.quality.reasons.iter().map(|r| format!("{name}: {r}"))),
            }
        }
        let score = match (&fa, &fb) {
            (Some(x), Some(y)) => Some(embed::cosine(&x.embedding, &y.embedding)),
            _ => None,
        };
        let decision = match score {
            _ if !reasons.is_empty() => Decision::Rejected { reasons },
            Some(s) if s > threshold => Decision::Match,
            _ => Decision::NoMatch,
        };
        Ok(VerifyOutcome {
            score,
            threshold,
            decision,
        })
    }
}

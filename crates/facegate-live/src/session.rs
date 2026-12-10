//! Per-frame verification against an enrolled reference.
//!
//! The decision is slow to accept and quick to reject: a match needs both the
//! current frame and the rolling mean above the threshold, so one lucky frame
//! does not flash "match" and a change of person is rejected on the next frame.

use std::collections::VecDeque;

use facegate_core::detect::Detection;
use facegate_core::embed;
use facegate_core::quality::QualityReport;

/// How many compared frames the rolling mean covers (about a third of a
/// second at 30 fps).
pub const WINDOW: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Nothing enrolled yet, so there is nothing to compare against.
    NoReference,
    NoFace,
    /// The quality gate rejected the frame; it was not compared.
    LowQuality,
    Match,
    NoMatch,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Self::NoReference => "NO REFERENCE",
            Self::NoFace => "NO FACE",
            Self::LowQuality => "LOW QUALITY",
            Self::Match => "MATCH",
            Self::NoMatch => "NO MATCH",
        }
    }
}

#[derive(Debug, Clone)]
pub struct FrameResult {
    /// A match needs this frame and the rolling mean above the threshold.
    pub status: Status,
    /// Cosine similarity of this frame to the reference.
    pub score: Option<f32>,
    /// Mean score over the last [`WINDOW`] compared frames.
    pub smoothed: Option<f32>,
    pub threshold: f32,
    /// Why the quality gate objected (listed even when the gate is off).
    pub reasons: Vec<String>,
    pub detection: Option<Detection>,
    pub n_faces: usize,
}

pub struct Session {
    reference: Option<Vec<f32>>,
    pub threshold: f32,
    /// When off, frames that fail the quality gate are still compared.
    pub gate: bool,
    window: VecDeque<f32>,
}

/// What one frame's analysis produced, borrowed from the pipeline.
pub struct Face<'a> {
    pub embedding: &'a [f32],
    pub quality: &'a QualityReport,
    pub detection: Detection,
    pub n_faces: usize,
}

impl Session {
    pub fn new(threshold: f32) -> Self {
        Self {
            reference: None,
            threshold,
            gate: true,
            window: VecDeque::with_capacity(WINDOW),
        }
    }

    pub fn set_reference(&mut self, embedding: Option<Vec<f32>>) {
        self.reference = embedding;
        self.window.clear();
    }

    pub fn judge(&mut self, face: Option<Face<'_>>) -> FrameResult {
        let mut out = FrameResult {
            status: Status::NoFace,
            score: None,
            smoothed: None,
            threshold: self.threshold,
            reasons: Vec::new(),
            detection: None,
            n_faces: 0,
        };
        let Some(face) = face else {
            // Whoever comes into frame next starts from a clean window.
            self.window.clear();
            return out;
        };
        out.detection = Some(face.detection);
        out.n_faces = face.n_faces;
        out.reasons = face.quality.reasons.clone();

        let Some(reference) = &self.reference else {
            out.status = Status::NoReference;
            return out;
        };
        let score = embed::cosine(reference, face.embedding);
        out.score = Some(score);
        if self.gate && !face.quality.pass {
            out.status = Status::LowQuality;
            return out;
        }

        if self.window.len() == WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(score);
        let mean = self.window.iter().sum::<f32>() / self.window.len() as f32;
        out.smoothed = Some(mean);
        // Same rule as `Engine::verify` (match iff score > threshold),
        // applied to both the frame and the mean.
        out.status = if score > self.threshold && mean > self.threshold {
            Status::Match
        } else {
            Status::NoMatch
        };
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facegate_core::quality::QualityScores;

    fn quality(pass: bool) -> QualityReport {
        QualityReport {
            scores: QualityScores {
                sharpness: 100.0,
                mean: 120.0,
                clipped_ratio: 0.0,
                contrast: 40.0,
                iod_px: 60.0,
                yaw_deg: 0.0,
                roll_deg: 0.0,
            },
            pass,
            reasons: if pass {
                vec![]
            } else {
                vec!["blurry: test".into()]
            },
        }
    }

    fn detection() -> Detection {
        Detection {
            bbox: [10.0, 10.0, 50.0, 50.0],
            landmarks: [[0.0; 2]; 5],
            score: 0.9,
        }
    }

    fn face<'a>(embedding: &'a [f32], quality: &'a QualityReport) -> Option<Face<'a>> {
        Some(Face {
            embedding,
            quality,
            detection: detection(),
            n_faces: 1,
        })
    }

    const SAME: [f32; 2] = [1.0, 0.0];
    const OTHER: [f32; 2] = [0.0, 1.0];

    #[test]
    fn without_a_reference_nothing_is_compared() {
        let mut s = Session::new(0.2);
        let q = quality(true);
        let r = s.judge(face(&SAME, &q));
        assert_eq!(r.status, Status::NoReference);
        assert_eq!(r.score, None);
        assert!(r.detection.is_some());
    }

    #[test]
    fn same_embedding_matches_and_orthogonal_does_not() {
        let mut s = Session::new(0.2);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(true);
        assert_eq!(s.judge(face(&SAME, &q)).status, Status::Match);
        s.set_reference(Some(SAME.to_vec()));
        let r = s.judge(face(&OTHER, &q));
        assert_eq!(r.status, Status::NoMatch);
        assert_eq!(r.score, Some(0.0));
    }

    #[test]
    fn a_score_equal_to_the_threshold_is_not_a_match() {
        let mut s = Session::new(0.0);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(true);
        assert_eq!(s.judge(face(&OTHER, &q)).status, Status::NoMatch);
    }

    #[test]
    fn gate_rejects_low_quality_unless_switched_off() {
        let mut s = Session::new(0.2);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(false);
        let r = s.judge(face(&SAME, &q));
        assert_eq!(r.status, Status::LowQuality);
        assert_eq!(r.smoothed, None);
        assert_eq!(r.reasons, vec!["blurry: test".to_string()]);

        s.gate = false;
        let r = s.judge(face(&SAME, &q));
        assert_eq!(r.status, Status::Match);
        assert_eq!(r.reasons.len(), 1);
    }

    #[test]
    fn a_change_of_person_is_rejected_on_the_next_frame() {
        let mut s = Session::new(0.2);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(true);
        for _ in 0..WINDOW {
            s.judge(face(&SAME, &q));
        }
        let r = s.judge(face(&OTHER, &q));
        assert_eq!(r.score, Some(0.0));
        assert!((r.smoothed.unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(r.status, Status::NoMatch);
    }

    #[test]
    fn one_lucky_frame_is_not_a_match() {
        let mut s = Session::new(0.2);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(true);
        for _ in 0..WINDOW {
            s.judge(face(&OTHER, &q));
        }
        let r = s.judge(face(&SAME, &q));
        assert_eq!(r.score, Some(1.0));
        assert!((r.smoothed.unwrap() - 0.1).abs() < 1e-6);
        assert_eq!(r.status, Status::NoMatch);
    }

    #[test]
    fn losing_the_face_resets_the_window() {
        let mut s = Session::new(0.2);
        s.set_reference(Some(SAME.to_vec()));
        let q = quality(true);
        for _ in 0..WINDOW {
            s.judge(face(&SAME, &q));
        }
        assert_eq!(s.judge(None).status, Status::NoFace);
        let r = s.judge(face(&OTHER, &q));
        assert_eq!(r.status, Status::NoMatch);
        assert_eq!(r.smoothed, Some(0.0));
    }
}

//! Classical-CV quality gate. No learned components.
//!
//! All image statistics are computed on the aligned 112x112 crop converted to
//! grey (Rec. 601 luma), so they describe exactly the pixels the embedder
//! sees. Geometry comes from the detector's five landmarks in source pixels.

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::config::QualityConfig;
use crate::detect::Landmarks;

/// Assumed ratio of nose-tip depth (in front of the pupil plane) to half the
/// inter-pupillary distance. Both are roughly 30 mm in adults, so 1.0. It is
/// used only to express the nose offset in degrees; the proxy is monotonic
/// in yaw but has not been calibrated against ground-truth pose.
const NOSE_DEPTH_RATIO: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QualityScores {
    /// Variance of the 4-neighbour Laplacian. Low = blurry.
    pub sharpness: f32,
    /// Mean grey level, 0-255.
    pub mean: f32,
    /// Share of pixels that are near-black (<= 5) or near-white (>= 250).
    pub clipped_ratio: f32,
    /// Standard deviation of the grey level.
    pub contrast: f32,
    /// Inter-ocular distance in source-image pixels.
    pub iod_px: f32,
    /// Yaw proxy in degrees; positive when the nose points to image-right.
    pub yaw_deg: f32,
    /// In-plane rotation of the eye line in degrees.
    pub roll_deg: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityReport {
    pub scores: QualityScores,
    pub pass: bool,
    pub reasons: Vec<String>,
}

/// Rec. 601 luma of an RGB image as row-major `f32`.
pub fn to_grey(img: &RgbImage) -> Vec<f32> {
    img.pixels()
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

/// Variance of the 4-neighbour Laplacian over the image interior.
pub fn laplacian_variance(grey: &[f32], width: usize, height: usize) -> f32 {
    if width < 3 || height < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let i = y * width + x;
            let lap = grey[i - 1] + grey[i + 1] + grey[i - width] + grey[i + width] - 4.0 * grey[i];
            sum += lap as f64;
            sum_sq += (lap as f64) * (lap as f64);
        }
    }
    let n = ((width - 2) * (height - 2)) as f64;
    let mean = sum / n;
    (sum_sq / n - mean * mean).max(0.0) as f32
}

/// Mean, standard deviation and clipped-pixel ratio of a grey image.
pub fn exposure_stats(grey: &[f32]) -> (f32, f32, f32) {
    let n = grey.len().max(1) as f64;
    let mean = grey.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = grey.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let clipped = grey.iter().filter(|&&v| v <= 5.0 || v >= 250.0).count() as f64 / n;
    (mean as f32, var.sqrt() as f32, clipped as f32)
}

/// Inter-ocular distance, yaw proxy and roll from the five landmarks.
///
/// Roll is the angle of the eye line. For yaw, model the eyes at lateral
/// offsets `+-e` in a plane and the nose tip a depth `d` in front of it:
/// turning the head by `yaw` moves the projected nose by `d sin(yaw)` while
/// the projected eye distance shrinks to `2 e cos(yaw)`, so
/// `tan(yaw) = (e / d) * nose_offset / half_iod`, with `d / e` assumed 1.
pub fn pose_from_landmarks(lm: &Landmarks) -> (f32, f32, f32) {
    let (le, re, nose) = (lm[0], lm[1], lm[2]);
    let (dx, dy) = (re[0] - le[0], re[1] - le[1]);
    let iod = dx.hypot(dy);
    if iod < 1e-6 {
        return (0.0, 0.0, 0.0);
    }
    let roll = dy.atan2(dx);
    // Nose offset from the eye midpoint, measured along the eye line.
    let (mx, my) = ((le[0] + re[0]) / 2.0, (le[1] + re[1]) / 2.0);
    let along = ((nose[0] - mx) * dx + (nose[1] - my) * dy) / iod;
    let yaw = (along / (iod / 2.0) / NOSE_DEPTH_RATIO).atan();
    (iod, yaw.to_degrees(), roll.to_degrees())
}

pub fn measure(aligned: &RgbImage, landmarks: &Landmarks) -> QualityScores {
    let grey = to_grey(aligned);
    let (w, h) = (aligned.width() as usize, aligned.height() as usize);
    let (mean, contrast, clipped_ratio) = exposure_stats(&grey);
    let (iod_px, yaw_deg, roll_deg) = pose_from_landmarks(landmarks);
    QualityScores {
        sharpness: laplacian_variance(&grey, w, h),
        mean,
        clipped_ratio,
        contrast,
        iod_px,
        yaw_deg,
        roll_deg,
    }
}

/// Apply the configured limits; every violated limit adds one reason.
pub fn gate(scores: &QualityScores, cfg: &QualityConfig) -> QualityReport {
    let mut reasons = Vec::new();
    let s = scores;
    if s.sharpness < cfg.min_sharpness {
        reasons.push(format!(
            "blurry: sharpness {:.1} < {:.1}",
            s.sharpness, cfg.min_sharpness
        ));
    }
    if s.mean < cfg.min_mean {
        reasons.push(format!(
            "underexposed: mean {:.1} < {:.1}",
            s.mean, cfg.min_mean
        ));
    }
    if s.mean > cfg.max_mean {
        reasons.push(format!(
            "overexposed: mean {:.1} > {:.1}",
            s.mean, cfg.max_mean
        ));
    }
    if s.clipped_ratio > cfg.max_clipped_ratio {
        reasons.push(format!(
            "clipped: ratio {:.3} > {:.3}",
            s.clipped_ratio, cfg.max_clipped_ratio
        ));
    }
    if s.contrast < cfg.min_contrast {
        reasons.push(format!(
            "low contrast: std {:.1} < {:.1}",
            s.contrast, cfg.min_contrast
        ));
    }
    if s.iod_px < cfg.min_iod_px {
        reasons.push(format!(
            "face too small: inter-ocular {:.1}px < {:.1}px",
            s.iod_px, cfg.min_iod_px
        ));
    }
    if s.yaw_deg.abs() > cfg.max_abs_yaw_deg {
        reasons.push(format!(
            "excess yaw: {:.1} deg beyond +-{:.1}",
            s.yaw_deg, cfg.max_abs_yaw_deg
        ));
    }
    if s.roll_deg.abs() > cfg.max_abs_roll_deg {
        reasons.push(format!(
            "excess roll: {:.1} deg beyond +-{:.1}",
            s.roll_deg, cfg.max_abs_roll_deg
        ));
    }
    QualityReport {
        scores: *scores,
        pass: reasons.is_empty(),
        reasons,
    }
}

pub fn assess(aligned: &RgbImage, landmarks: &Landmarks, cfg: &QualityConfig) -> QualityReport {
    gate(&measure(aligned, landmarks), cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::ARCFACE_TEMPLATE;
    use image::{imageops, Rgb};

    /// A deterministic textured 112x112 image with mid-range exposure.
    fn textured() -> RgbImage {
        RgbImage::from_fn(112, 112, |x, y| {
            let checker = if (x / 4 + y / 4) % 2 == 0 {
                70.0
            } else {
                180.0
            };
            let wave = 25.0 * ((x as f32) * 0.37).sin() * ((y as f32) * 0.23).cos();
            let v = (checker + wave).clamp(0.0, 255.0) as u8;
            Rgb([v, v, v])
        })
    }

    fn scaled(img: &RgbImage, gain: f32) -> RgbImage {
        RgbImage::from_fn(img.width(), img.height(), |x, y| {
            let p = img.get_pixel(x, y);
            Rgb([
                (p[0] as f32 * gain).clamp(0.0, 255.0) as u8,
                (p[1] as f32 * gain).clamp(0.0, 255.0) as u8,
                (p[2] as f32 * gain).clamp(0.0, 255.0) as u8,
            ])
        })
    }

    #[test]
    fn clean_synthetic_image_passes() {
        let report = assess(&textured(), &ARCFACE_TEMPLATE, &QualityConfig::default());
        assert!(report.pass, "{:?}", report.reasons);
    }

    #[test]
    fn blurred_copy_has_lower_sharpness_and_fails() {
        let img = textured();
        let blurred = imageops::blur(&img, 3.0);
        let cfg = QualityConfig::default();
        let sharp = assess(&img, &ARCFACE_TEMPLATE, &cfg);
        let soft = assess(&blurred, &ARCFACE_TEMPLATE, &cfg);
        assert!(soft.scores.sharpness < sharp.scores.sharpness / 10.0);
        assert!(!soft.pass);
        assert!(soft.reasons.iter().any(|r| r.starts_with("blurry")));
    }

    #[test]
    fn darkened_copy_fails_exposure() {
        let dark = scaled(&textured(), 0.2);
        let report = assess(&dark, &ARCFACE_TEMPLATE, &QualityConfig::default());
        assert!(!report.pass);
        assert!(report.reasons.iter().any(|r| r.starts_with("underexposed")));
    }

    #[test]
    fn blown_out_copy_fails_clipping() {
        let bright = scaled(&textured(), 4.0);
        let report = assess(&bright, &ARCFACE_TEMPLATE, &QualityConfig::default());
        assert!(report.reasons.iter().any(|r| r.starts_with("clipped")));
    }

    #[test]
    fn flat_image_has_no_contrast_or_sharpness() {
        let flat = RgbImage::from_pixel(112, 112, Rgb([128, 128, 128]));
        let s = measure(&flat, &ARCFACE_TEMPLATE);
        assert!(s.sharpness < 1e-3 && s.contrast < 1e-3);
        assert!((s.mean - 128.0).abs() < 0.5);
    }

    #[test]
    fn laplacian_of_a_linear_ramp_is_zero() {
        let grey: Vec<f32> = (0..20 * 20).map(|i| (i % 20) as f32 * 3.0).collect();
        assert!(laplacian_variance(&grey, 20, 20) < 1e-6);
    }

    #[test]
    fn frontal_template_has_near_zero_pose() {
        let (iod, yaw, roll) = pose_from_landmarks(&ARCFACE_TEMPLATE);
        assert!((iod - 35.24).abs() < 0.05);
        assert!(yaw.abs() < 2.0, "yaw {yaw}");
        assert!(roll.abs() < 1.0, "roll {roll}");
    }

    #[test]
    fn rolled_and_yawed_landmarks_are_measured() {
        // Rotate the template by 20 degrees about its eye midpoint.
        let theta = 20f32.to_radians();
        let (cx, cy) = (55.9, 51.6);
        let mut rolled = ARCFACE_TEMPLATE;
        for p in &mut rolled {
            let (x, y) = (p[0] - cx, p[1] - cy);
            *p = [
                cx + x * theta.cos() - y * theta.sin(),
                cy + x * theta.sin() + y * theta.cos(),
            ];
        }
        let (_, yaw, roll) = pose_from_landmarks(&rolled);
        assert!((roll - 20.0).abs() < 1.0, "roll {roll}");
        assert!(yaw.abs() < 2.0, "yaw must be roll-invariant, got {yaw}");

        // Shift the nose toward the right eye: positive yaw, beyond the limit.
        let mut yawed = ARCFACE_TEMPLATE;
        yawed[2][0] += 12.0;
        let (_, yaw, _) = pose_from_landmarks(&yawed);
        assert!(yaw > 30.0, "yaw {yaw}");
        let scores = QualityScores {
            yaw_deg: yaw,
            ..measure(&textured(), &ARCFACE_TEMPLATE)
        };
        let report = gate(&scores, &QualityConfig::default());
        assert!(report.reasons.iter().any(|r| r.starts_with("excess yaw")));
    }

    #[test]
    fn small_face_fails_size_limit() {
        let mut small = ARCFACE_TEMPLATE;
        for p in &mut small {
            p[0] *= 0.5;
            p[1] *= 0.5;
        }
        let report = assess(&textured(), &small, &QualityConfig::default());
        assert!(report
            .reasons
            .iter()
            .any(|r| r.starts_with("face too small")));
    }
}

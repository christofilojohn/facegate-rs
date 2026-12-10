//! YuNet face detection: pre-processing, anchor-free decoding and NMS.
//!
//! The 2023mar model takes a fixed 1x3x640x640 BGR image with raw 0-255
//! values and emits, for strides 8, 16 and 32, a class score, an objectness
//! score, a box and five landmarks per grid cell.

use std::path::Path;

use anyhow::{anyhow, Result};
use image::{imageops, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::config::{DetectConfig, FaceSelection, RuntimeConfig};
use crate::runtime;

pub const INPUT_SIZE: u32 = 640;
const STRIDES: [usize; 3] = [8, 16, 32];

/// Five landmarks in image order: left eye, right eye, nose, left mouth
/// corner, right mouth corner ("left" = smaller x for an upright face).
pub type Landmarks = [[f32; 2]; 5];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Top-left x, top-left y, width, height in source-image pixels.
    pub bbox: [f32; 4],
    pub landmarks: Landmarks,
    pub score: f32,
}

impl Detection {
    pub fn area(&self) -> f32 {
        self.bbox[2].max(0.0) * self.bbox[3].max(0.0)
    }
}

/// Raw per-stride outputs, flattened row-major over the grid.
pub struct StrideOutput<'a> {
    pub stride: usize,
    pub cls: &'a [f32],
    pub obj: &'a [f32],
    pub bbox: &'a [f32],
    pub kps: &'a [f32],
}

/// Decode one stride's grid into detections in network-input coordinates.
pub fn decode_stride(
    out: &StrideOutput,
    input_size: usize,
    score_threshold: f32,
) -> Vec<Detection> {
    let cols = input_size / out.stride;
    let rows = input_size / out.stride;
    let s = out.stride as f32;
    let mut dets = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let cls = out.cls[i].clamp(0.0, 1.0);
            let obj = out.obj[i].clamp(0.0, 1.0);
            let score = (cls * obj).sqrt();
            if score < score_threshold {
                continue;
            }
            let b = &out.bbox[i * 4..i * 4 + 4];
            let cx = (c as f32 + b[0]) * s;
            let cy = (r as f32 + b[1]) * s;
            let w = b[2].exp() * s;
            let h = b[3].exp() * s;
            let k = &out.kps[i * 10..i * 10 + 10];
            let mut landmarks = [[0.0f32; 2]; 5];
            for (n, lm) in landmarks.iter_mut().enumerate() {
                lm[0] = (k[2 * n] + c as f32) * s;
                lm[1] = (k[2 * n + 1] + r as f32) * s;
            }
            dets.push(Detection {
                bbox: [cx - w / 2.0, cy - h / 2.0, w, h],
                landmarks,
                score,
            });
        }
    }
    dets
}

pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Greedy non-maximum suppression; returns detections sorted by score.
pub fn nms(mut dets: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        if keep.iter().all(|k| iou(&k.bbox, &d.bbox) <= iou_threshold) {
            keep.push(d);
        }
    }
    keep
}

/// Letterbox `img` into the top-left of a 640x640 canvas and return the BGR
/// CHW tensor data plus the scale that maps source pixels to input pixels.
pub fn preprocess(img: &RgbImage) -> (Vec<f32>, f32) {
    let size = INPUT_SIZE as usize;
    let (w, h) = img.dimensions();
    let scale = (INPUT_SIZE as f32 / w as f32).min(INPUT_SIZE as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);
    let resized = imageops::resize(img, nw, nh, imageops::FilterType::Triangle);
    let mut data = vec![0.0f32; 3 * size * size];
    let plane = size * size;
    for (x, y, p) in resized.enumerate_pixels() {
        let i = y as usize * size + x as usize;
        data[i] = p[2] as f32; // B
        data[plane + i] = p[1] as f32; // G
        data[2 * plane + i] = p[0] as f32; // R
    }
    (data, scale)
}

pub struct Detector {
    session: Session,
    cfg: DetectConfig,
}

impl Detector {
    pub fn new(model: &Path, cfg: &DetectConfig, rt: &RuntimeConfig) -> Result<Self> {
        Ok(Self {
            session: runtime::session(model, rt)?,
            cfg: cfg.clone(),
        })
    }

    /// Detect faces; results are in source-image pixels, best score first.
    pub fn detect(&mut self, img: &RgbImage) -> Result<Vec<Detection>> {
        let size = INPUT_SIZE as usize;
        let (data, scale) = preprocess(img);
        let input = Tensor::from_array(([1usize, 3, size, size], data))
            .map_err(|e| anyhow!("detector input tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => input])
            .map_err(|e| anyhow!("detector inference: {e}"))?;

        let mut dets = Vec::new();
        for stride in STRIDES {
            let get = |name: String| -> Result<&[f32]> {
                let (_, data) = outputs[name.as_str()]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("detector output {name}: {e}"))?;
                Ok(data)
            };
            let out = StrideOutput {
                stride,
                cls: get(format!("cls_{stride}"))?,
                obj: get(format!("obj_{stride}"))?,
                bbox: get(format!("bbox_{stride}"))?,
                kps: get(format!("kps_{stride}"))?,
            };
            dets.extend(decode_stride(&out, size, self.cfg.score_threshold));
        }

        let mut dets = nms(dets, self.cfg.nms_iou_threshold);
        for d in &mut dets {
            for v in &mut d.bbox {
                *v /= scale;
            }
            for lm in &mut d.landmarks {
                lm[0] /= scale;
                lm[1] /= scale;
            }
        }
        Ok(dets)
    }
}

/// The largest box by area.
pub fn largest(dets: &[Detection]) -> Option<&Detection> {
    dets.iter().max_by(|a, b| a.area().total_cmp(&b.area()))
}

/// The box whose centre is nearest the centre of a `width` x `height` image.
pub fn most_central(dets: &[Detection], width: u32, height: u32) -> Option<&Detection> {
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let dist =
        |d: &Detection| (d.bbox[0] + d.bbox[2] / 2.0 - cx).hypot(d.bbox[1] + d.bbox[3] / 2.0 - cy);
    dets.iter().min_by(|a, b| dist(a).total_cmp(&dist(b)))
}

/// The face the pipeline verifies, under the configured rule.
pub fn select(
    dets: &[Detection],
    rule: FaceSelection,
    width: u32,
    height: u32,
) -> Option<&Detection> {
    match rule {
        FaceSelection::Largest => largest(dets),
        FaceSelection::Center => most_central(dets, width, height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x: f32, y: f32, w: f32, h: f32, score: f32) -> Detection {
        Detection {
            bbox: [x, y, w, h],
            landmarks: [[0.0; 2]; 5],
            score,
        }
    }

    #[test]
    fn iou_of_identical_and_disjoint_boxes() {
        assert!((iou(&[0.0, 0.0, 10.0, 10.0], &[0.0, 0.0, 10.0, 10.0]) - 1.0).abs() < 1e-6);
        assert_eq!(iou(&[0.0, 0.0, 10.0, 10.0], &[20.0, 20.0, 5.0, 5.0]), 0.0);
        // Half-overlapping boxes: intersection 50, union 150.
        assert!((iou(&[0.0, 0.0, 10.0, 10.0], &[5.0, 0.0, 10.0, 10.0]) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn nms_keeps_best_of_overlapping_and_all_disjoint() {
        let kept = nms(
            vec![
                det(0.0, 0.0, 10.0, 10.0, 0.7),
                det(1.0, 1.0, 10.0, 10.0, 0.9),
                det(50.0, 50.0, 10.0, 10.0, 0.8),
            ],
            0.3,
        );
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].score, 0.9);
        assert_eq!(kept[1].score, 0.8);
    }

    #[test]
    fn decode_places_box_and_landmarks_on_the_grid() {
        let stride = 32;
        let cells = (640 / stride) * (640 / stride);
        let mut cls = vec![0.0; cells];
        let mut obj = vec![0.0; cells];
        let mut bbox = vec![0.0; cells * 4];
        let mut kps = vec![0.0; cells * 10];
        // Cell at row 2, column 3.
        let i = 2 * 20 + 3;
        cls[i] = 0.81;
        obj[i] = 1.0;
        bbox[i * 4..i * 4 + 4].copy_from_slice(&[0.5, 0.5, 0.0, (2.0f32).ln()]);
        kps[i * 10] = 0.25;
        kps[i * 10 + 1] = -0.5;
        let dets = decode_stride(
            &StrideOutput {
                stride,
                cls: &cls,
                obj: &obj,
                bbox: &bbox,
                kps: &kps,
            },
            640,
            0.5,
        );
        assert_eq!(dets.len(), 1);
        let d = dets[0];
        assert!((d.score - 0.9).abs() < 1e-6);
        // Centre (3.5, 2.5) * 32 = (112, 80); size 32 x 64.
        assert!((d.bbox[0] - 96.0).abs() < 1e-4);
        assert!((d.bbox[1] - 48.0).abs() < 1e-4);
        assert!((d.bbox[2] - 32.0).abs() < 1e-4);
        assert!((d.bbox[3] - 64.0).abs() < 1e-4);
        assert!((d.landmarks[0][0] - 104.0).abs() < 1e-4);
        assert!((d.landmarks[0][1] - 48.0).abs() < 1e-4);
    }

    #[test]
    fn preprocess_is_bgr_and_letterboxed() {
        let mut img = RgbImage::new(320, 160);
        for p in img.pixels_mut() {
            *p = image::Rgb([10, 20, 30]);
        }
        let (data, scale) = preprocess(&img);
        assert_eq!(scale, 2.0);
        let plane = 640 * 640;
        assert_eq!(data[0], 30.0);
        assert_eq!(data[plane], 20.0);
        assert_eq!(data[2 * plane], 10.0);
        // Row 400 is below the 320-row image area: padding.
        assert_eq!(data[400 * 640], 0.0);
    }

    #[test]
    fn largest_picks_by_area() {
        let dets = [
            det(0.0, 0.0, 10.0, 10.0, 0.99),
            det(0.0, 0.0, 30.0, 30.0, 0.7),
        ];
        assert_eq!(largest(&dets).unwrap().bbox[2], 30.0);
        assert!(largest(&[]).is_none());
    }

    #[test]
    fn most_central_picks_by_distance_to_image_centre() {
        // A big face in the corner and a smaller one in the middle of 250x250.
        let dets = [
            det(0.0, 0.0, 90.0, 90.0, 0.9),
            det(100.0, 95.0, 60.0, 60.0, 0.8),
        ];
        assert_eq!(most_central(&dets, 250, 250).unwrap().bbox[2], 60.0);
        let pick = |rule| select(&dets, rule, 250, 250).unwrap().bbox[2];
        assert_eq!(pick(FaceSelection::Largest), 90.0);
        assert_eq!(pick(FaceSelection::Center), 60.0);
    }
}

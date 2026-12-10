//! ArcFace embedding: 112x112 aligned RGB crop -> L2-normalised 512-d vector.

use std::path::Path;

use anyhow::{anyhow, Result};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

use crate::align::ALIGNED_SIZE;
use crate::config::RuntimeConfig;
use crate::runtime;

pub const EMBEDDING_DIM: usize = 512;

/// RGB, CHW, scaled to [-1, 1] as `(x - 127.5) / 127.5`.
pub fn preprocess(aligned: &RgbImage) -> Array4<f32> {
    let (w, h) = (aligned.width() as usize, aligned.height() as usize);
    let mut input = Array4::<f32>::zeros((1, 3, h, w));
    for (x, y, p) in aligned.enumerate_pixels() {
        for c in 0..3 {
            input[[0, c, y as usize, x as usize]] = (p[c] as f32 - 127.5) / 127.5;
        }
    }
    input
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Cosine similarity of two L2-normalised vectors (their dot product).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct Embedder {
    session: Session,
    input_name: String,
}

impl Embedder {
    pub fn new(model: &Path, rt: &RuntimeConfig) -> Result<Self> {
        let session = runtime::session(model, rt)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("embedder model has no inputs"))?;
        Ok(Self {
            session,
            input_name,
        })
    }

    pub fn embed(&mut self, aligned: &RgbImage) -> Result<Vec<f32>> {
        if aligned.dimensions() != (ALIGNED_SIZE, ALIGNED_SIZE) {
            return Err(anyhow!(
                "embedder expects a {ALIGNED_SIZE}x{ALIGNED_SIZE} crop, got {:?}",
                aligned.dimensions()
            ));
        }
        let input = Tensor::from_array(preprocess(aligned))
            .map_err(|e| anyhow!("embedder input tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|e| anyhow!("embedder inference: {e}"))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("embedder output: {e}"))?;
        if data.len() != EMBEDDING_DIM {
            return Err(anyhow!(
                "expected {EMBEDDING_DIM}-d output, got {}",
                data.len()
            ));
        }
        let mut v = data.to_vec();
        l2_normalize(&mut v);
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn preprocess_scales_to_unit_range_in_rgb_chw() {
        let img = RgbImage::from_pixel(112, 112, Rgb([255, 0, 51]));
        let t = preprocess(&img);
        assert_eq!(t.shape(), &[1, 3, 112, 112]);
        assert!((t[[0, 0, 5, 7]] - 1.0).abs() < 1e-6);
        assert!((t[[0, 1, 5, 7]] + 1.0).abs() < 1e-6);
        assert!((t[[0, 2, 5, 7]] + 0.6).abs() < 1e-6);
    }

    #[test]
    fn normalised_vectors_have_unit_cosine_with_themselves() {
        let mut a = vec![3.0, 4.0, 0.0];
        l2_normalize(&mut a);
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
        let mut b = vec![-4.0, 3.0, 0.0];
        l2_normalize(&mut b);
        assert!(cosine(&a, &b).abs() < 1e-6);
    }
}

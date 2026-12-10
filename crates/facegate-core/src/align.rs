//! Five-point alignment to the standard ArcFace 112x112 template.
//!
//! The transform is the least-squares similarity (rotation, uniform scale,
//! translation) of Umeyama (1991), the same estimator InsightFace uses.

use image::{Rgb, RgbImage};
use imageproc::geometric_transformations::{warp_into_with, Border, Interpolation};
use nalgebra::{Matrix2, Vector2};

use crate::detect::Landmarks;

pub const ALIGNED_SIZE: u32 = 112;

/// Reference landmark positions in the 112x112 ArcFace crop.
pub const ARCFACE_TEMPLATE: Landmarks = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// A 2-D similarity transform `p -> s * R * p + t`, stored as the matrix
/// `[[a, -b, tx], [b, a, ty]]` with `a = s cos(theta)`, `b = s sin(theta)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity {
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let (x, y) = (p[0] as f64, p[1] as f64);
        [
            (self.a * x - self.b * y + self.tx) as f32,
            (self.b * x + self.a * y + self.ty) as f32,
        ]
    }

    pub fn scale(&self) -> f64 {
        self.a.hypot(self.b)
    }

    pub fn inverse(&self) -> Similarity {
        let d = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / d, -self.b / d);
        Similarity {
            a,
            b,
            tx: -(a * self.tx - b * self.ty),
            ty: -(b * self.tx + a * self.ty),
        }
    }
}

/// Least-squares similarity transform mapping `src` onto `dst` (Umeyama).
/// Returns `None` for degenerate input (all source points coincide).
pub fn umeyama(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Option<Similarity> {
    assert_eq!(src.len(), dst.len());
    let n = src.len() as f64;
    if src.len() < 2 {
        return None;
    }
    let to_v = |p: &[f32; 2]| Vector2::new(p[0] as f64, p[1] as f64);
    let mu_s = src.iter().map(to_v).sum::<Vector2<f64>>() / n;
    let mu_d = dst.iter().map(to_v).sum::<Vector2<f64>>() / n;

    let mut var_s = 0.0;
    let mut cov = Matrix2::<f64>::zeros();
    for (s, d) in src.iter().zip(dst) {
        let ds = to_v(s) - mu_s;
        let dd = to_v(d) - mu_d;
        var_s += ds.norm_squared();
        cov += dd * ds.transpose();
    }
    var_s /= n;
    cov /= n;
    if var_s < 1e-12 {
        return None;
    }

    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    // Guard against a reflection: force det(R) = +1.
    let sign = if (u.determinant() * v_t.determinant()) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let s = Matrix2::new(1.0, 0.0, 0.0, sign);
    let r = u * s * v_t;
    let scale = (svd.singular_values[0] + sign * svd.singular_values[1]) / var_s;
    let t = mu_d - scale * r * mu_s;

    Some(Similarity {
        a: scale * r[(0, 0)],
        b: scale * r[(1, 0)],
        tx: t[0],
        ty: t[1],
    })
}

/// Warp `img` so that `landmarks` land on the ArcFace template.
/// Returns the 112x112 crop and the forward transform that produced it.
pub fn align(img: &RgbImage, landmarks: &Landmarks) -> Option<(RgbImage, Similarity)> {
    let fwd = umeyama(landmarks, &ARCFACE_TEMPLATE)?;
    let inv = fwd.inverse();
    let mut out = RgbImage::new(ALIGNED_SIZE, ALIGNED_SIZE);
    warp_into_with(
        img,
        |x, y| {
            let p = inv.apply([x, y]);
            (p[0], p[1])
        },
        Interpolation::Bilinear,
        Border::Constant(Rgb([0, 0, 0])),
        &mut out,
    );
    Some((out, fwd))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform(points: &[[f32; 2]], scale: f64, theta: f64, tx: f64, ty: f64) -> Vec<[f32; 2]> {
        let t = Similarity {
            a: scale * theta.cos(),
            b: scale * theta.sin(),
            tx,
            ty,
        };
        points.iter().map(|p| t.apply(*p)).collect()
    }

    #[test]
    fn recovers_a_known_similarity_within_1e3() {
        // Template points moved by a known scale/rotation/translation must map
        // back onto the template.
        let src = transform(&ARCFACE_TEMPLATE, 2.3, 0.4, 31.0, -12.5);
        let t = umeyama(&src, &ARCFACE_TEMPLATE).unwrap();
        for (s, want) in src.iter().zip(ARCFACE_TEMPLATE.iter()) {
            let got = t.apply(*s);
            assert!((got[0] - want[0]).abs() < 1e-3, "{got:?} vs {want:?}");
            assert!((got[1] - want[1]).abs() < 1e-3, "{got:?} vs {want:?}");
        }
        assert!((t.scale() - 1.0 / 2.3).abs() < 1e-4);
    }

    #[test]
    fn matches_closed_form_parameters() {
        let src = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        // Rotate 90 degrees, scale 2, translate (3, 4).
        let dst = [[3.0, 4.0], [3.0, 6.0], [1.0, 4.0], [1.0, 6.0]];
        let t = umeyama(&src, &dst).unwrap();
        assert!((t.a - 0.0).abs() < 1e-9);
        assert!((t.b - 2.0).abs() < 1e-9);
        assert!((t.tx - 3.0).abs() < 1e-9);
        assert!((t.ty - 4.0).abs() < 1e-9);
    }

    #[test]
    fn never_returns_a_reflection() {
        // dst is src mirrored in x; the best proper similarity must keep det > 0.
        let src = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
        let dst = [[0.0, 0.0], [-2.0, 0.0], [-2.0, 1.0], [0.0, 1.0]];
        let t = umeyama(&src, &dst).unwrap();
        // The fit must not be the (reflecting) perfect match.
        let p = t.apply([2.0, 1.0]);
        assert!((p[0] + 2.0).abs() > 1e-3 || (p[1] - 1.0).abs() > 1e-3);
    }

    #[test]
    fn inverse_round_trips() {
        let t = Similarity {
            a: 0.7,
            b: -0.3,
            tx: 12.0,
            ty: -5.0,
        };
        let p = [17.25f32, 42.5];
        let q = t.inverse().apply(t.apply(p));
        assert!((q[0] - p[0]).abs() < 1e-3 && (q[1] - p[1]).abs() < 1e-3);
    }

    #[test]
    fn degenerate_points_are_rejected() {
        assert!(umeyama(&[[1.0, 1.0]; 5], &ARCFACE_TEMPLATE).is_none());
    }

    #[test]
    fn warp_moves_marked_landmarks_onto_the_template() {
        // Paint a bright blob at each (transformed) landmark; after alignment
        // each blob must sit on its template position.
        let src_pts = transform(&ARCFACE_TEMPLATE, 1.8, -0.2, 40.0, 30.0);
        let mut img = RgbImage::new(320, 320);
        for p in &src_pts {
            for dy in -3i32..=3 {
                for dx in -3i32..=3 {
                    let (x, y) = (p[0].round() as i32 + dx, p[1].round() as i32 + dy);
                    img.put_pixel(x as u32, y as u32, Rgb([255, 255, 255]));
                }
            }
        }
        let lm: Landmarks = src_pts.clone().try_into().unwrap();
        let (aligned, _) = align(&img, &lm).unwrap();
        assert_eq!(aligned.dimensions(), (ALIGNED_SIZE, ALIGNED_SIZE));
        for t in ARCFACE_TEMPLATE {
            let px = aligned.get_pixel(t[0].round() as u32, t[1].round() as u32);
            assert!(px[0] > 200, "template point {t:?} is dark: {px:?}");
        }
        assert!(aligned.get_pixel(5, 5)[0] < 10);
    }
}

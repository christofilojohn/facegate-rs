//! Evaluation inputs: the LFW `pairs.txt` protocol and the small embedding
//! fixture used by CI.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::protocol::{ImageQuality, PairQuality, ScoredPair, NOT_ACQUIRED_SCORE};
use crate::rng::SplitMix64;

/// One line of `pairs.txt`, with image paths relative to the LFW root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairSpec {
    pub fold: usize,
    pub same: bool,
    pub a: String,
    pub b: String,
}

fn image_path(name: &str, index: &str) -> Result<String> {
    let n: usize = index
        .parse()
        .map_err(|_| anyhow!("bad image index {index:?}"))?;
    Ok(format!("{name}/{name}_{n:04}.jpg"))
}

/// Parse the official LFW protocol: a header `folds per_class`, then for each
/// fold `per_class` matched lines (`name i j`) followed by `per_class`
/// mismatched lines (`name1 i name2 j`).
pub fn parse_lfw_pairs(text: &str) -> Result<Vec<PairSpec>> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<usize> = lines
        .next()
        .ok_or_else(|| anyhow!("empty pairs file"))?
        .split_whitespace()
        .map(|t| t.parse().context("pairs header"))
        .collect::<Result<_>>()?;
    let [folds, per_class] = header[..] else {
        bail!("pairs header must be `<folds> <pairs per class>`");
    };
    let mut pairs = Vec::with_capacity(folds * per_class * 2);
    for fold in 0..folds {
        for same in [true, false] {
            for _ in 0..per_class {
                let line = lines
                    .next()
                    .ok_or_else(|| anyhow!("pairs file ends early in fold {fold}"))?;
                let f: Vec<&str> = line.split_whitespace().collect();
                let (a, b) = match (same, f.len()) {
                    (true, 3) => (image_path(f[0], f[1])?, image_path(f[0], f[2])?),
                    (false, 4) => (image_path(f[0], f[1])?, image_path(f[2], f[3])?),
                    _ => bail!("unexpected pairs line in fold {fold}: {line:?}"),
                };
                pairs.push(PairSpec { fold, same, a, b });
            }
        }
    }
    if lines.next().is_some() {
        bail!("pairs file has trailing lines");
    }
    Ok(pairs)
}

pub fn load_lfw_pairs(path: &Path) -> Result<Vec<PairSpec>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse_lfw_pairs(&text)
}

/// One image's stored pipeline output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureImage {
    /// `None` when no face was found.
    pub quality: Option<ImageQuality>,
    /// L2-normalised embedding (empty when no face was found).
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FixturePair {
    pub fold: usize,
    pub same: bool,
    pub a: usize,
    pub b: usize,
}

/// A small, self-contained set of precomputed embeddings so CI can run the
/// regression gate without models or datasets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fixture {
    pub description: String,
    pub model_tag: String,
    /// Operating threshold frozen from the full LFW run (FMR = 1e-3).
    pub threshold: f32,
    pub images: Vec<FixtureImage>,
    pub pairs: Vec<FixturePair>,
}

impl Fixture {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading fixture {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing fixture {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string(self)? + "\n")
            .with_context(|| format!("writing fixture {}", path.display()))
    }

    /// Simulate a broken embedder: add i.i.d. Gaussian noise of standard
    /// deviation `sigma` to every embedding component and re-normalise.
    pub fn degrade(&mut self, sigma: f64, seed: u64) {
        let mut rng = SplitMix64::new(seed);
        for img in &mut self.images {
            for v in &mut img.embedding {
                *v += (sigma * rng.gaussian()) as f32;
            }
            let norm = img.embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                img.embedding.iter_mut().for_each(|v| *v /= norm);
            }
        }
    }

    pub fn scored_pairs(&self) -> Result<Vec<ScoredPair>> {
        self.pairs
            .iter()
            .map(|p| {
                let (a, b) = match (self.images.get(p.a), self.images.get(p.b)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => bail!("fixture pair references a missing image"),
                };
                Ok(score_pair(
                    p.fold,
                    p.same,
                    (&a.embedding, a.quality.as_ref()),
                    (&b.embedding, b.quality.as_ref()),
                ))
            })
            .collect()
    }
}

/// Score a pair from two images' embeddings and quality (`None` = no face).
pub fn score_pair(
    fold: usize,
    same: bool,
    a: (&[f32], Option<&ImageQuality>),
    b: (&[f32], Option<&ImageQuality>),
) -> ScoredPair {
    match (a.1, b.1) {
        (Some(qa), Some(qb)) => ScoredPair {
            fold,
            same,
            score: a.0.iter().zip(b.0).map(|(x, y)| x * y).sum(),
            quality: Some(PairQuality::of(qa, qb)),
        },
        _ => ScoredPair {
            fold,
            same,
            score: NOT_ACQUIRED_SCORE,
            quality: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "2\t2\n\
        Abel_Pacheco\t1\t4\n\
        Akhmed_Zakayev\t1\t3\n\
        Abdel_Madi_Shabneh\t1\tDean_Barker\t1\n\
        Abdel_Madi_Shabneh\t1\tGiancarlo_Fisichella\t1\n\
        Amber_Tamblyn\t1\t2\n\
        Anders_Fogh_Rasmussen\t1\t3\n\
        Ben_Howland\t1\tDorothy_Wilson\t1\n\
        Carlos_Ortega\t2\tDennis_Hastert\t6\n";

    #[test]
    fn parses_folds_and_builds_paths() {
        let pairs = parse_lfw_pairs(SAMPLE).unwrap();
        assert_eq!(pairs.len(), 8);
        assert_eq!(
            pairs[0],
            PairSpec {
                fold: 0,
                same: true,
                a: "Abel_Pacheco/Abel_Pacheco_0001.jpg".into(),
                b: "Abel_Pacheco/Abel_Pacheco_0004.jpg".into(),
            }
        );
        assert!(!pairs[2].same && pairs[2].b == "Dean_Barker/Dean_Barker_0001.jpg");
        assert_eq!(pairs[7].fold, 1);
        assert_eq!(pairs[7].b, "Dennis_Hastert/Dennis_Hastert_0006.jpg");
    }

    #[test]
    fn rejects_malformed_files() {
        assert!(parse_lfw_pairs("").is_err());
        assert!(parse_lfw_pairs("1\t1\nA\t1\t2\n").is_err()); // truncated
        assert!(parse_lfw_pairs("1\t1\nA\t1\tB\t2\nA\t1\t2\n").is_err()); // wrong order
    }

    fn quality() -> ImageQuality {
        ImageQuality {
            sharpness: 200.0,
            mean: 120.0,
            yaw_deg: 5.0,
            iod_px: 50.0,
            gate_pass: true,
        }
    }

    #[test]
    fn unacquired_pairs_never_match() {
        let e = [1.0f32, 0.0];
        let q = quality();
        let p = score_pair(0, true, (&e, Some(&q)), (&e, None));
        assert_eq!(p.score, NOT_ACQUIRED_SCORE);
        assert!(p.quality.is_none());
        let p = score_pair(0, true, (&e, Some(&q)), (&e, Some(&q)));
        assert_eq!(p.score, 1.0);
    }

    #[test]
    fn degrading_a_fixture_lowers_genuine_scores() {
        let mut emb = vec![0.0f32; 512];
        emb[0] = 1.0;
        let img = FixtureImage {
            quality: Some(quality()),
            embedding: emb,
        };
        let mut fixture = Fixture {
            description: String::new(),
            model_tag: "t".into(),
            threshold: 0.3,
            images: vec![img.clone(), img],
            pairs: vec![FixturePair {
                fold: 0,
                same: true,
                a: 0,
                b: 1,
            }],
        };
        assert_eq!(fixture.scored_pairs().unwrap()[0].score, 1.0);
        fixture.degrade(0.1, 1);
        let s = fixture.scored_pairs().unwrap()[0].score;
        // Noise norm ~ 0.1 * sqrt(512) = 2.26, so cosine ~ 1 / (1 + 2.26^2) = 0.16.
        assert!(s < 0.3, "score {s}");
    }
}

//! The processing loop: read a frame, run the pipeline, judge it against the
//! reference, hand the result to whoever is displaying it.

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use facegate_core::pipeline::{load_rgb, Engine};
use image::RgbImage;

use crate::capture::{Capture, Source};
use crate::session::{Face, FrameResult, Session};

pub enum Command {
    /// Use the face in the next usable frame as the reference. While the
    /// quality gate is on, a frame that fails it is not usable.
    Enroll,
    Clear,
    SetGate(bool),
}

/// One processed frame.
pub struct Output {
    pub seq: u64,
    pub frame: Arc<RgbImage>,
    pub result: FrameResult,
    /// Detect + align + quality + embed for this frame.
    pub pipeline_ms: f32,
    /// Frames per second over the last second of processing.
    pub fps: f32,
    /// Aligned crop of the enrolled face, for display.
    pub reference: Option<Arc<RgbImage>>,
    /// One-off message, e.g. after enrolling.
    pub notice: Option<String>,
}

pub struct Worker {
    pub engine: Engine,
    pub session: Session,
    /// Where an enrolled frame is saved, and loaded from at start-up.
    pub reference_path: PathBuf,
    reference_crop: Option<Arc<RgbImage>>,
}

impl Worker {
    pub fn new(engine: Engine, reference_path: PathBuf) -> Self {
        let threshold = engine.cfg.verify.threshold;
        Self {
            engine,
            session: Session::new(threshold),
            reference_path,
            reference_crop: None,
        }
    }

    /// Enrol from an image file. Returns `false` if it has no face.
    pub fn enroll_file(&mut self, path: &Path) -> Result<bool> {
        let img = load_rgb(path)?;
        let Some(face) = self.engine.analyze(&img)? else {
            return Ok(false);
        };
        self.reference_crop = Some(Arc::new(face.aligned));
        self.session.set_reference(Some(face.embedding));
        Ok(true)
    }

    /// Process frames until the source ends, `max_frames` is reached, or
    /// `on_output` returns `false`.
    pub fn run(
        &mut self,
        source: &Source,
        commands: &Receiver<Command>,
        max_frames: Option<u64>,
        mut on_output: impl FnMut(Output) -> bool,
    ) -> Result<()> {
        let mut capture = Capture::open(source)?;
        let hint = match source {
            Source::Camera(_) => {
                "camera failed. Allow camera access for your terminal in System Settings > \
                 Privacy & Security > Camera, or pick another camera with --camera"
            }
            Source::File { .. } => "video input failed",
        };
        let mut enroll_pending = false;
        let mut seq = 0u64;
        let mut fps = 0.0f32;
        let (mut window_start, mut window_frames) = (Instant::now(), 0u32);

        while let Some(frame) = capture.next_frame().context(hint)? {
            let mut notice = None;
            for cmd in commands.try_iter() {
                match cmd {
                    Command::Enroll => enroll_pending = true,
                    Command::Clear => {
                        enroll_pending = false;
                        self.reference_crop = None;
                        self.session.set_reference(None);
                        notice = Some("Reference cleared".to_string());
                    }
                    Command::SetGate(on) => self.session.gate = on,
                }
            }

            let t = Instant::now();
            let face = self.engine.analyze(&frame)?;
            let pipeline_ms = t.elapsed().as_secs_f32() * 1e3;

            if enroll_pending {
                let usable = face
                    .as_ref()
                    .filter(|f| f.quality.pass || !self.session.gate);
                if let Some(f) = usable {
                    enroll_pending = false;
                    self.reference_crop = Some(Arc::new(f.aligned.clone()));
                    self.session.set_reference(Some(f.embedding.clone()));
                    notice = Some(match save_jpeg(&frame, &self.reference_path) {
                        Ok(()) => format!("Enrolled; saved {}", self.reference_path.display()),
                        Err(e) => format!("Enrolled, but not saved: {e:#}"),
                    });
                } else {
                    notice = Some(match &face {
                        Some(f) => format!("Enroll: waiting, {}", f.quality.reasons.join("; ")),
                        None => "Enroll: waiting for a face".to_string(),
                    });
                }
            }

            let result = self.session.judge(face.as_ref().map(|f| Face {
                embedding: &f.embedding,
                quality: &f.quality,
                detection: f.detection,
                n_faces: f.n_faces,
            }));

            seq += 1;
            window_frames += 1;
            let elapsed = window_start.elapsed().as_secs_f32();
            if elapsed >= 1.0 {
                fps = window_frames as f32 / elapsed;
                window_start = Instant::now();
                window_frames = 0;
            }

            let keep_going = on_output(Output {
                seq,
                frame: Arc::new(frame),
                result,
                pipeline_ms,
                fps,
                reference: self.reference_crop.clone(),
                notice,
            });
            if !keep_going || max_frames.is_some_and(|n| seq >= n) {
                break;
            }
        }
        Ok(())
    }
}

fn save_jpeg(frame: &RgbImage, path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    frame
        .save(path)
        .with_context(|| format!("writing {}", path.display()))
}

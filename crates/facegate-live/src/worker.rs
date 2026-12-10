//! The processing loop: take the newest frame, run the pipeline, judge it
//! against the reference, hand the result to whoever is displaying it.
//!
//! Threads: `capture::Stream` owns a reader thread that only reads frames.
//! This loop runs on its own thread (or the main one with `--no-gui`) and is
//! the only place the models run. Neither ever waits on the window.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use facegate_core::pipeline::{load_rgb, Engine};
use image::RgbImage;

use crate::capture::{Next, Source, Stream, Tap};
use crate::session::{Face, FrameResult, Session};

/// How long to wait for a frame before checking the stop flag again.
const POLL: Duration = Duration::from_millis(200);
/// A camera can take a while to start, especially with a permission prompt.
const FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(20);
/// Once frames are flowing, this long without one means the camera hung.
const STALL_TIMEOUT: Duration = Duration::from_secs(3);
const RETRY_DELAY: Duration = Duration::from_millis(1500);
/// Give up on a source whose frames keep failing in the pipeline.
const MAX_CONSECUTIVE_ERRORS: u32 = 30;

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
    pub result: FrameResult,
    /// Detect + align + quality + embed for this frame.
    pub pipeline_ms: f32,
    /// Processed frames per second over the last second.
    pub fps: f32,
    /// Camera frames skipped since start because a newer one was ready.
    pub skipped: u64,
    /// What the camera is delivering, e.g. "1280x720, 30 fps".
    pub camera_mode: Option<String>,
    /// Aligned crop of the enrolled face, for display.
    pub reference: Option<Arc<RgbImage>>,
    /// One-off message, e.g. after enrolling.
    pub notice: Option<String>,
}

pub enum Event {
    Frame(Output),
    /// The source is not delivering frames; the text says why. Followed by
    /// a restart attempt when `Options::retry` is set.
    Trouble(String),
}

pub struct Options {
    /// Camera-like source: keep only the newest frame, never fall behind.
    pub live: bool,
    /// On a failed or hung source, report it and reopen instead of stopping.
    pub retry: bool,
    pub max_frames: Option<u64>,
    /// Sees every captured frame straight from the reader thread, so a
    /// preview can run at camera rate however long the pipeline takes.
    pub tap: Option<Tap>,
    /// Testing aid: extra time added to every pipeline run.
    pub delay: Duration,
}

pub struct Worker {
    pub engine: Engine,
    pub session: Session,
    /// Where an enrolled frame is saved, and loaded from at start-up.
    pub reference_path: PathBuf,
    reference_crop: Option<Arc<RgbImage>>,
    enroll_pending: bool,
    seq: u64,
    skipped: u64,
}

enum Flow {
    /// Stop for good: end of input, frame limit, or stop requested.
    Done,
    /// The source failed or hung.
    Failed(anyhow::Error),
}

impl Worker {
    pub fn new(engine: Engine, reference_path: PathBuf) -> Self {
        let threshold = engine.cfg.verify.threshold;
        Self {
            engine,
            session: Session::new(threshold),
            reference_path,
            reference_crop: None,
            enroll_pending: false,
            seq: 0,
            skipped: 0,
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

    /// Process frames until the source ends, the frame limit is reached or
    /// `stop` is set. `on_event` must not block: it runs on this thread.
    pub fn run(
        &mut self,
        source: &Source,
        commands: &Receiver<Command>,
        stop: &AtomicBool,
        opts: &Options,
        mut on_event: impl FnMut(Event),
    ) -> Result<()> {
        let mut source = source.clone();
        loop {
            let before = self.seq;
            let error = match self.run_stream(&source, commands, stop, opts, &mut on_event) {
                Ok(Flow::Done) => return Ok(()),
                Ok(Flow::Failed(e)) | Err(e) => e,
            };
            // A camera that produced nothing at the requested size may not
            // offer that size: try once more with its default.
            if let Source::Camera { size, .. } = &mut source {
                if size.is_some() && self.seq == before {
                    eprintln!("camera: {error:#}; retrying at its default size");
                    *size = None;
                    continue;
                }
            }
            let source = &source;
            if !opts.retry {
                return Err(error.context(source_hint(source)));
            }
            on_event(Event::Trouble(format!("{error:#}")));
            // The old stream is dropped by now, so its ffmpeg is gone and
            // the camera is free to be opened again.
            let wake = Instant::now() + RETRY_DELAY;
            while Instant::now() < wake {
                if stop.load(Ordering::Relaxed) {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    /// One ffmpeg lifetime.
    fn run_stream(
        &mut self,
        source: &Source,
        commands: &Receiver<Command>,
        stop: &AtomicBool,
        opts: &Options,
        on_event: &mut impl FnMut(Event),
    ) -> Result<Flow> {
        let stream = Stream::open(source, opts.live, opts.tap.clone())?;
        let mut last_frame = Instant::now();
        let mut limit = FIRST_FRAME_TIMEOUT;
        let mut errors = 0u32;
        let mut fps = 0.0f32;
        let (mut window_start, mut window_frames) = (Instant::now(), 0u32);
        let mut mode: Option<String> = None;

        loop {
            if stop.load(Ordering::Relaxed) {
                return Ok(Flow::Done);
            }
            let frame = match stream.next(POLL) {
                Ok(Next::Frame { frame, skipped }) => {
                    self.skipped += skipped;
                    frame
                }
                Ok(Next::Ended) => return Ok(Flow::Done),
                Ok(Next::Timeout) => {
                    if last_frame.elapsed() > limit {
                        bail!("no frame for {} s", limit.as_secs());
                    }
                    continue;
                }
                Err(e) => return Ok(Flow::Failed(e)),
            };
            last_frame = Instant::now();
            limit = STALL_TIMEOUT;
            if mode.is_none() {
                mode = stream.mode();
                if let Some(m) = &mode {
                    eprintln!("input: {m}");
                }
            }

            let mut notice = self.apply_commands(commands);

            let t = Instant::now();
            let face = match self.engine.analyze(&frame) {
                Ok(face) => {
                    errors = 0;
                    face
                }
                Err(e) => {
                    // One bad frame should not end the session.
                    errors += 1;
                    if errors >= MAX_CONSECUTIVE_ERRORS {
                        return Err(e.context("the pipeline failed on every recent frame"));
                    }
                    continue;
                }
            };
            std::thread::sleep(opts.delay);
            let pipeline_ms = t.elapsed().as_secs_f32() * 1e3;

            if self.enroll_pending {
                let usable = face
                    .as_ref()
                    .filter(|f| f.quality.pass || !self.session.gate);
                notice = Some(match (usable, &face) {
                    (Some(f), _) => {
                        self.enroll_pending = false;
                        self.reference_crop = Some(Arc::new(f.aligned.clone()));
                        self.session.set_reference(Some(f.embedding.clone()));
                        match save_jpeg(&frame, &self.reference_path) {
                            Ok(()) => format!("Enrolled; saved {}", self.reference_path.display()),
                            Err(e) => format!("Enrolled, but not saved: {e:#}"),
                        }
                    }
                    (None, Some(f)) => format!("Enroll: waiting, {}", f.quality.reasons.join("; ")),
                    (None, None) => "Enroll: waiting for a face".to_string(),
                });
            }

            let result = self.session.judge(face.as_ref().map(|f| Face {
                embedding: &f.embedding,
                quality: &f.quality,
                detection: f.detection,
                n_faces: f.n_faces,
            }));

            self.seq += 1;
            window_frames += 1;
            let elapsed = window_start.elapsed().as_secs_f32();
            if elapsed >= 1.0 {
                fps = window_frames as f32 / elapsed;
                window_start = Instant::now();
                window_frames = 0;
            }

            on_event(Event::Frame(Output {
                seq: self.seq,
                result,
                pipeline_ms,
                fps,
                skipped: self.skipped,
                camera_mode: mode.clone(),
                reference: self.reference_crop.clone(),
                notice,
            }));
            if opts.max_frames.is_some_and(|n| self.seq >= n) {
                return Ok(Flow::Done);
            }
        }
    }

    fn apply_commands(&mut self, commands: &Receiver<Command>) -> Option<String> {
        let mut notice = None;
        for cmd in commands.try_iter() {
            match cmd {
                Command::Enroll => self.enroll_pending = true,
                Command::Clear => {
                    self.enroll_pending = false;
                    self.reference_crop = None;
                    self.session.set_reference(None);
                    notice = Some("Reference cleared".to_string());
                }
                Command::SetGate(on) => self.session.gate = on,
            }
        }
        notice
    }
}

fn source_hint(source: &Source) -> &'static str {
    match source {
        Source::Camera { .. } => {
            "camera failed. Allow camera access for your terminal in System Settings > \
             Privacy & Security > Camera, or pick another camera with --camera"
        }
        Source::File { .. } => "video input failed",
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

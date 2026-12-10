//! facegate-live: verify a face continuously against an enrolled reference,
//! from a camera, in a small window (or as text lines with `--no-gui`).

mod app;
mod capture;
mod session;
mod worker;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use eframe::egui;
use facegate_core::config::ExecutionProvider;
use facegate_core::{Config, Engine};

use crate::app::{App, Shared};
use crate::capture::Source;
use crate::worker::{Command, Event, Options, Worker};

#[derive(Parser)]
#[command(version, about = "Live face verification from a camera")]
struct Cli {
    /// Configuration file
    #[arg(long, default_value = "configs/default.toml")]
    config: PathBuf,
    /// Camera index (list them with `scripts/camera.sh devices`)
    #[arg(long, default_value_t = 0)]
    camera: u32,
    /// Play a video file instead of the camera
    #[arg(long)]
    input: Option<PathBuf>,
    /// Reference photo: loaded at start if it exists, written by Enroll
    #[arg(long, default_value = "data/camera/reference.jpg")]
    reference: PathBuf,
    /// Enroll the first usable face from the camera as the new reference
    #[arg(long)]
    enroll: bool,
    /// Where the models run: cpu, gpu, ane or coreml. The default is coreml
    /// on Apple platforms and the
    /// config file's setting elsewhere.
    #[arg(long)]
    ep: Option<ExecutionProvider>,
    /// No window: print one line per frame
    #[arg(long)]
    no_gui: bool,
    /// Stop after this many frames
    #[arg(long)]
    frames: Option<u64>,
    /// Save a screenshot of the window after `--frames` frames (default 30), then quit
    #[arg(long, hide = true)]
    screenshot: Option<PathBuf>,
    /// Testing aid: slow every pipeline run down by this many milliseconds
    #[arg(long, hide = true, default_value_t = 0)]
    delay_ms: u64,
}

#[cfg(target_vendor = "apple")]
const DEFAULT_EP: Option<ExecutionProvider> = Some(ExecutionProvider::Coreml);
#[cfg(not(target_vendor = "apple"))]
const DEFAULT_EP: Option<ExecutionProvider> = None;

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cfg = Config::load(&cli.config)?;
    if let Some(ep) = cli.ep.or(DEFAULT_EP) {
        cfg.runtime.execution_provider = ep;
    }
    eprintln!("models run on: {}", cfg.runtime.execution_provider.name());
    let engine = Engine::new(&cfg).context("loading models (run scripts/fetch.sh models)")?;
    let mut worker = Worker::new(engine, cli.reference.clone());

    if cli.reference.exists() && !cli.enroll {
        if worker.enroll_file(&cli.reference)? {
            eprintln!("reference: {}", cli.reference.display());
        } else {
            eprintln!("no face found in {}; ignoring it", cli.reference.display());
        }
    }

    let source = match &cli.input {
        Some(path) => Source::File {
            path: path.clone(),
            realtime: !cli.no_gui,
        },
        None => Source::Camera {
            index: cli.camera,
            size: Some(capture::CAMERA_SIZE),
        },
    };

    let delay = Duration::from_millis(cli.delay_ms);
    let (tx, rx) = mpsc::channel();
    if cli.enroll {
        tx.send(Command::Enroll).expect("receiver is alive");
    }
    if cli.no_gui {
        return run_headless(&mut worker, &source, &rx, cli.frames, delay);
    }
    let screenshot = cli.screenshot.map(|p| (p, cli.frames.unwrap_or(30)));
    let max_frames = if screenshot.is_some() {
        None
    } else {
        cli.frames
    };
    run_gui(worker, source, (tx, rx), max_frames, delay, screenshot)
}

fn run_headless(
    worker: &mut Worker,
    source: &Source,
    commands: &Receiver<Command>,
    frames: Option<u64>,
    delay: Duration,
) -> Result<()> {
    let opts = Options {
        // Only a camera is live; a file is processed frame by frame.
        live: matches!(source, Source::Camera { .. }),
        retry: false,
        max_frames: frames,
        tap: None,
        delay,
    };
    let stop = AtomicBool::new(false);
    worker.run(source, commands, &stop, &opts, |event| {
        let Event::Frame(out) = event else { return };
        if let Some(notice) = &out.notice {
            eprintln!("{notice}");
        }
        let r = &out.result;
        let fmt = |v: Option<f32>| v.map_or("     -".to_string(), |s| format!("{s:6.3}"));
        println!(
            "frame {:5}  {:12}  score {}  mean {}  faces {}  {:5.1} ms{}",
            out.seq,
            r.status.label(),
            fmt(r.score),
            fmt(r.smoothed),
            r.n_faces,
            out.pipeline_ms,
            if r.reasons.is_empty() {
                String::new()
            } else {
                format!("  [{}]", r.reasons.join("; "))
            }
        );
    })
}

fn run_gui(
    mut worker: Worker,
    source: Source,
    (tx, rx): (Sender<Command>, Receiver<Command>),
    max_frames: Option<u64>,
    delay: Duration,
    screenshot: Option<(PathBuf, u64)>,
) -> Result<()> {
    let shared = Arc::new(Shared::default());
    let stop = Arc::new(AtomicBool::new(false));
    let handle: Arc<Mutex<Option<JoinHandle<()>>>> = Arc::default();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("facegate")
            .with_inner_size([1250.0, 620.0])
            .with_min_inner_size([760.0, 620.0]),
        ..Default::default()
    };
    let (for_app, for_stop, for_handle) =
        (Arc::clone(&shared), Arc::clone(&stop), Arc::clone(&handle));
    let outcome = eframe::run_native(
        "facegate",
        options,
        Box::new(move |cc| {
            // The worker starts here because it needs the egui context to
            // ask for a repaint whenever a frame is ready.
            let ctx = cc.egui_ctx.clone();
            let for_worker = Arc::clone(&for_app);
            // Preview path: reader thread -> window, bypassing the pipeline.
            let (for_tap, tap_ctx) = (Arc::clone(&for_app), ctx.clone());
            let opts = Options {
                live: true,
                retry: true,
                max_frames,
                tap: Some(Arc::new(move |frame| {
                    {
                        let mut state = for_tap.lock();
                        state.preview = Some(Arc::clone(frame));
                        state.last_frame = Some(Instant::now());
                        state.trouble = None;
                    }
                    tap_ctx.request_repaint();
                })),
                delay,
            };
            let thread = std::thread::spawn(move || {
                let outcome = worker.run(&source, &rx, &for_stop, &opts, |event| {
                    // Hold the lock only to swap a value in; never while
                    // calling into egui.
                    {
                        let mut state = for_worker.lock();
                        match event {
                            Event::Frame(out) => state.latest = Some(out),
                            Event::Trouble(text) => state.trouble = Some(text),
                        }
                    }
                    ctx.request_repaint();
                });
                for_worker.lock().stopped = Some(outcome.map_err(|e| format!("{e:#}")));
                ctx.request_repaint();
            });
            *for_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
            Ok(Box::new(App::new(for_app, tx, screenshot)))
        }),
    );

    // Stop the worker and wait for it, so its ffmpeg is killed rather than
    // left holding the camera.
    stop.store(true, Ordering::Relaxed);
    if let Some(thread) = handle.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = thread.join();
    }
    outcome.map_err(|e| anyhow!("window: {e}"))
}

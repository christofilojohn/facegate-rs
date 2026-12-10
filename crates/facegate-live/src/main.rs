//! facegate-live: verify a face continuously against an enrolled reference,
//! from a camera, in a small window (or as text lines with `--no-gui`).

mod app;
mod capture;
mod session;
mod worker;

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use eframe::egui;
use facegate_core::{Config, Engine};

use crate::app::{App, Shared};
use crate::capture::Source;
use crate::worker::{Command, Worker};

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
    /// No window: print one line per frame
    #[arg(long)]
    no_gui: bool,
    /// Stop after this many frames
    #[arg(long)]
    frames: Option<u64>,
    /// Save a screenshot of the window after `--frames` frames (default 30), then quit
    #[arg(long, hide = true)]
    screenshot: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::load(&cli.config)?;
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
        None => Source::Camera(cli.camera),
    };

    let (tx, rx) = mpsc::channel();
    if cli.enroll {
        tx.send(Command::Enroll).expect("receiver is alive");
    }
    if cli.no_gui {
        return run_headless(&mut worker, &source, &rx, cli.frames);
    }
    let screenshot = cli.screenshot.map(|p| (p, cli.frames.unwrap_or(30)));
    let max_frames = if screenshot.is_some() {
        None
    } else {
        cli.frames
    };
    run_gui(worker, source, (tx, rx), max_frames, screenshot)
}

fn run_headless(
    worker: &mut Worker,
    source: &Source,
    commands: &Receiver<Command>,
    frames: Option<u64>,
) -> Result<()> {
    worker.run(source, commands, frames, |out| {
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
        true
    })
}

fn run_gui(
    mut worker: Worker,
    source: Source,
    (tx, rx): (Sender<Command>, Receiver<Command>),
    max_frames: Option<u64>,
    screenshot: Option<(PathBuf, u64)>,
) -> Result<()> {
    let shared = Arc::new(Mutex::new(Shared::default()));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("facegate")
            .with_inner_size([1250.0, 540.0])
            .with_min_inner_size([760.0, 400.0]),
        ..Default::default()
    };
    let for_app = Arc::clone(&shared);
    eframe::run_native(
        "facegate",
        options,
        Box::new(move |cc| {
            // The worker starts here because it needs the egui context to
            // ask for a repaint whenever a frame is ready.
            let ctx = cc.egui_ctx.clone();
            let for_worker = Arc::clone(&for_app);
            std::thread::spawn(move || {
                let outcome = worker.run(&source, &rx, max_frames, |out| {
                    for_worker.lock().unwrap().latest = Some(out);
                    ctx.request_repaint();
                    true
                });
                for_worker.lock().unwrap().stopped = Some(outcome.map_err(|e| format!("{e:#}")));
                ctx.request_repaint();
            });
            Ok(Box::new(App::new(for_app, tx, screenshot)))
        }),
    )
    .map_err(|e| anyhow!("window: {e}"))
}

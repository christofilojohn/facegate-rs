//! The window: mirrored live video with the face box on the left, the
//! decision, score and controls on the right.

use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Vec2,
};
use image::RgbImage;

use crate::session::Status;
use crate::worker::{Command, Output};

/// What the worker thread shares with the window.
#[derive(Default)]
pub struct State {
    /// Newest camera frame, straight from the reader thread.
    pub preview: Option<Arc<RgbImage>>,
    /// Newest pipeline result. It can be a few frames behind the preview.
    pub latest: Option<Output>,
    /// When the camera last delivered a frame.
    pub last_frame: Option<Instant>,
    /// Why the camera is not delivering frames; cleared by the next frame.
    pub trouble: Option<String>,
    /// Set when the worker stopped: `Err` text, or `Ok` for end of input.
    pub stopped: Option<Result<(), String>>,
}

#[derive(Default)]
pub struct Shared(Mutex<State>);

impl Shared {
    /// Both sides hold this only long enough to move a value in or out, so
    /// neither can stall the other. A panic on one side must not freeze the
    /// other, hence no `unwrap` on a poisoned lock.
    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Repaint at least this often, so the window keeps responding and can
/// report a stalled camera even when no frames arrive to trigger a repaint.
const HEARTBEAT: Duration = Duration::from_millis(250);
/// Frames older than this are flagged on screen.
const STALE_AFTER: Duration = Duration::from_millis(1000);

pub struct App {
    shared: Arc<Shared>,
    commands: Sender<Command>,
    current: Option<Output>,
    last_frame: Option<Instant>,
    trouble: Option<String>,
    preview_frames: u32,
    preview_since: Instant,
    preview_fps: f32,
    video: Option<TextureHandle>,
    reference: Option<(TextureHandle, Arc<RgbImage>)>,
    gate: bool,
    notice: String,
    stopped: Option<Result<(), String>>,
    /// Debug aid: save a screenshot once this many frames were shown, then quit.
    screenshot: Option<(PathBuf, u64)>,
    screenshot_requested: bool,
}

const GREEN: Color32 = Color32::from_rgb(52, 199, 89);
const RED: Color32 = Color32::from_rgb(255, 69, 58);
const AMBER: Color32 = Color32::from_rgb(255, 179, 64);
const GREY: Color32 = Color32::from_rgb(142, 142, 147);

fn status_color(status: Status) -> Color32 {
    match status {
        Status::Match => GREEN,
        Status::NoMatch => RED,
        Status::LowQuality => AMBER,
        Status::NoFace | Status::NoReference => GREY,
    }
}

fn color_image(img: &RgbImage) -> ColorImage {
    ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw())
}

impl App {
    pub fn new(
        shared: Arc<Shared>,
        commands: Sender<Command>,
        screenshot: Option<(PathBuf, u64)>,
    ) -> Self {
        Self {
            shared,
            commands,
            current: None,
            last_frame: None,
            trouble: None,
            preview_frames: 0,
            preview_since: Instant::now(),
            preview_fps: 0.0,
            video: None,
            reference: None,
            gate: true,
            notice: String::new(),
            stopped: None,
            screenshot,
            screenshot_requested: false,
        }
    }

    /// Take whatever the worker produced since the last repaint.
    fn pull(&mut self, ctx: &egui::Context) {
        // Copy out under the lock, do the texture work after releasing it.
        let (preview, latest) = {
            let mut state = self.shared.lock();
            self.stopped.clone_from(&state.stopped);
            self.trouble.clone_from(&state.trouble);
            self.last_frame = state.last_frame;
            (state.preview.take(), state.latest.take())
        };
        if let Some(frame) = preview {
            let image = color_image(&frame);
            match &mut self.video {
                Some(tex) => tex.set(image, TextureOptions::LINEAR),
                None => self.video = Some(ctx.load_texture("video", image, TextureOptions::LINEAR)),
            }
            self.preview_frames += 1;
        }
        let elapsed = self.preview_since.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            self.preview_fps = self.preview_frames as f32 / elapsed;
            self.preview_frames = 0;
            self.preview_since = Instant::now();
        }
        let Some(out) = latest else { return };

        match (&out.reference, &self.reference) {
            (None, _) => self.reference = None,
            (Some(new), Some((_, old))) if Arc::ptr_eq(new, old) => {}
            (Some(new), _) => {
                let tex = ctx.load_texture("reference", color_image(new), TextureOptions::LINEAR);
                self.reference = Some((tex, Arc::clone(new)));
            }
        }
        if let Some(text) = &out.notice {
            self.notice.clone_from(text);
        }
        self.current = Some(out);
    }

    fn video_panel(&self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let (rect, _) = ui.allocate_exact_size(avail, Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);

        let (Some(tex), Some(out)) = (&self.video, &self.current) else {
            let text = match (&self.stopped, &self.trouble) {
                (Some(Err(e)), _) => format!("Stopped\n\n{e}"),
                (Some(Ok(())), _) => "The video ended".to_string(),
                (None, Some(e)) => format!("Camera problem, retrying\n\n{e}"),
                (None, None) => "Starting camera...".to_string(),
            };
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(16.0),
                Color32::LIGHT_GRAY,
            );
            return;
        };

        // Fit the frame into the panel, keeping its aspect ratio.
        let size = tex.resolution_vec2();
        let scale = (rect.width() / size.x).min(rect.height() / size.y);
        let shown = Rect::from_center_size(rect.center(), size * scale);
        // Mirrored, like a mirror: u runs from 1 down to 0.
        let uv = Rect::from_min_max(Pos2::new(1.0, 0.0), Pos2::new(0.0, 1.0));
        painter.image(tex.id(), shown, uv, Color32::WHITE);

        if let Some(det) = out.result.detection {
            let color = status_color(out.result.status);
            // Frame pixels -> mirrored screen points.
            let to_screen =
                |x: f32, y: f32| Pos2::new(shown.right() - x * scale, shown.top() + y * scale);
            let [x, y, w, h] = det.bbox;
            let face = Rect::from_two_pos(to_screen(x, y), to_screen(x + w, y + h));
            painter.rect_stroke(face, 6.0, Stroke::new(3.0, color), StrokeKind::Outside);
            for [lx, ly] in det.landmarks {
                painter.circle_filled(to_screen(lx, ly), 2.5, color);
            }
            painter.text(
                face.left_top() - Vec2::new(0.0, 8.0),
                Align2::LEFT_BOTTOM,
                out.result.status.label(),
                FontId::proportional(18.0),
                color,
            );
        }
        if let Some(text) = self.camera_banner() {
            let pos = shown.center_top() + Vec2::new(0.0, 14.0);
            let font = FontId::proportional(16.0);
            let galley = painter.layout_no_wrap(text, font, Color32::WHITE);
            let bg = Rect::from_center_size(
                pos + Vec2::new(0.0, galley.size().y / 2.0),
                galley.size() + Vec2::new(20.0, 10.0),
            );
            painter.rect_filled(bg, 6.0, Color32::from_rgba_unmultiplied(180, 30, 30, 230));
            painter.galley(bg.center() - galley.size() / 2.0, galley, Color32::WHITE);
        }
    }

    /// A message for when the picture on screen is not live.
    fn camera_banner(&self) -> Option<String> {
        if let Some(Err(e)) = &self.stopped {
            return Some(format!("Stopped: {e}"));
        }
        if let Some(Ok(())) = &self.stopped {
            return Some("The video ended".to_string());
        }
        if let Some(e) = &self.trouble {
            return Some(format!("Camera problem, retrying: {e}"));
        }
        let age = self.last_frame?.elapsed();
        (age > STALE_AFTER).then(|| format!("No new frame for {:.1} s", age.as_secs_f32()))
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        let Some(out) = &self.current else {
            ui.heading("facegate");
            ui.label("Waiting for the first frame.");
            return;
        };
        let r = &out.result;

        ui.label(
            RichText::new(r.status.label())
                .size(30.0)
                .strong()
                .color(status_color(r.status)),
        );
        ui.label(match r.status {
            Status::NoReference => "Look at the camera and press Enroll.",
            Status::NoFace => "No face in the frame.",
            Status::LowQuality => "Frame rejected by the quality gate.",
            Status::Match => "Same person as the reference.",
            Status::NoMatch => "Not the reference person.",
        });
        ui.add_space(10.0);

        score_bar(
            ui,
            r.smoothed.or(r.score),
            r.threshold,
            status_color(r.status),
        );
        let fmt = |v: Option<f32>| v.map_or("-".to_string(), |s| format!("{s:.3}"));
        egui::Grid::new("numbers").num_columns(2).show(ui, |ui| {
            ui.label("Score, this frame");
            ui.monospace(fmt(r.score));
            ui.end_row();
            ui.label("Score, rolling mean");
            ui.monospace(fmt(r.smoothed));
            ui.end_row();
            ui.label("Threshold");
            ui.monospace(format!("{:.3}", r.threshold));
            ui.end_row();
            ui.label("Faces in frame");
            ui.monospace(r.n_faces.to_string());
            ui.end_row();
            ui.label("Pipeline");
            ui.monospace(format!("{:.1} ms", out.pipeline_ms));
            ui.end_row();
            ui.label("Camera");
            ui.monospace(out.camera_mode.as_deref().unwrap_or("-"));
            ui.end_row();
            ui.label("Preview");
            ui.monospace(format!("{:.0} fps", self.preview_fps));
            ui.end_row();
            ui.label("Verified");
            ui.monospace(format!("{:.0} fps", out.fps));
            ui.end_row();
            ui.label("Frames not verified");
            ui.monospace(out.skipped.to_string());
            ui.end_row();
        });

        ui.add_space(10.0);
        ui.strong("Quality");
        if r.detection.is_none() {
            ui.weak("-");
        } else if r.reasons.is_empty() {
            ui.colored_label(GREEN, "ok");
        } else {
            for reason in &r.reasons {
                ui.colored_label(AMBER, reason);
            }
        }
        if ui
            .checkbox(&mut self.gate, "Reject low-quality frames")
            .changed()
        {
            let _ = self.commands.send(Command::SetGate(self.gate));
        }

        ui.add_space(10.0);
        ui.separator();
        ui.strong("Reference");
        match &self.reference {
            Some((tex, _)) => {
                ui.add(egui::Image::from_texture(tex).fit_to_exact_size(Vec2::splat(112.0)));
            }
            None => {
                ui.weak("none enrolled");
            }
        }
        ui.horizontal(|ui| {
            if ui.button("Enroll this face").clicked() {
                let _ = self.commands.send(Command::Enroll);
            }
            if ui
                .add_enabled(self.reference.is_some(), egui::Button::new("Clear"))
                .clicked()
            {
                let _ = self.commands.send(Command::Clear);
            }
        });
        if !self.notice.is_empty() {
            ui.add_space(4.0);
            ui.weak(&self.notice);
        }
    }

    fn maybe_screenshot(&mut self, ctx: &egui::Context) {
        let Some((path, after)) = &self.screenshot else {
            return;
        };
        let ready = self.current.as_ref().is_some_and(|o| o.seq >= *after);
        if !ready || self.screenshot_requested {
            return;
        }
        self.screenshot_requested = true;
        let path = path.clone();
        let ctx2 = ctx.clone();
        ctx.request_screenshot(move |image| {
            let [w, h] = image.resolution();
            let rgba = image.as_raw().to_vec();
            match image::RgbaImage::from_raw(w as u32, h as u32, rgba) {
                Some(img) => match img.save(&path) {
                    Ok(()) => eprintln!("screenshot saved to {}", path.display()),
                    Err(e) => eprintln!("screenshot not saved: {e}"),
                },
                None => eprintln!("screenshot had an unexpected size"),
            }
            ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
        });
    }
}

/// A horizontal bar for a cosine score in [-0.2, 1], with a tick at the threshold.
fn score_bar(ui: &mut egui::Ui, score: Option<f32>, threshold: f32, color: Color32) {
    const LO: f32 = -0.2;
    const HI: f32 = 1.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 14.0), Sense::hover());
    let painter = ui.painter_at(rect.expand(3.0));
    painter.rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
    let x_of = |v: f32| rect.left() + rect.width() * ((v - LO) / (HI - LO)).clamp(0.0, 1.0);
    if let Some(s) = score {
        let fill = Rect::from_min_max(rect.min, Pos2::new(x_of(s), rect.bottom()));
        painter.rect_filled(fill, 4.0, color);
    }
    let x = x_of(threshold);
    painter.line_segment(
        [
            Pos2::new(x, rect.top() - 3.0),
            Pos2::new(x, rect.bottom() + 3.0),
        ],
        Stroke::new(2.0, ui.visuals().strong_text_color()),
    );
    ui.add_space(4.0);
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.pull(&ctx);
        egui::Panel::right("side")
            .resizable(false)
            .exact_size(290.0)
            .show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.video_panel(ui));
        self.maybe_screenshot(&ctx);
        ctx.request_repaint_after(HEARTBEAT);
    }
}

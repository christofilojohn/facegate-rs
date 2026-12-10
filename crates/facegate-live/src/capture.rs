//! Frame capture: an `ffmpeg` child process that writes raw RGB frames of a
//! fixed size to its stdout.
//!
//! ffmpeg is used rather than a native camera binding because it handles
//! AVFoundation's formats and permissions already and can also play a video
//! file, which is how the live pipeline is tested without a camera.

use std::io::{self, BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use image::RgbImage;

/// Every frame is scaled and letterboxed to this size.
pub const WIDTH: u32 = 960;
pub const HEIGHT: u32 = 540;

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Camera {
        /// AVFoundation camera index (see `scripts/camera.sh devices`).
        index: u32,
        /// Capture size to ask for; `None` takes the camera's default.
        size: Option<(u32, u32)>,
    },
    /// A video file, played instead of the camera.
    File {
        path: PathBuf,
        /// Play at the file's frame rate and loop forever, like a camera.
        realtime: bool,
    },
}

/// The capture size asked of a camera. Without one, ffmpeg takes the
/// camera's largest mode (12 MP on recent MacBooks); converting frames that
/// big takes a whole core, ffmpeg falls behind and the picture lags by seconds.
pub const CAMERA_SIZE: (u32, u32) = (1280, 720);

/// The ffmpeg command line for a source.
pub fn ffmpeg_args(source: &Source) -> Vec<String> {
    // `info` so the chosen input mode is reported; `-nostats` keeps the
    // per-frame progress line out of it.
    let mut args: Vec<String> = ["-hide_banner", "-loglevel", "info", "-nostats", "-nostdin"]
        .map(String::from)
        .to_vec();
    match source {
        Source::Camera { index, size } => {
            // Do not buffer or probe: every queued frame is latency.
            args.extend(
                [
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-probesize",
                    "32",
                    "-analyzeduration",
                    "0",
                    "-f",
                    "avfoundation",
                    "-pixel_format",
                    "uyvy422",
                    "-framerate",
                    "30",
                ]
                .map(String::from),
            );
            if let Some((w, h)) = size {
                args.push("-video_size".into());
                args.push(format!("{w}x{h}"));
            }
            args.push("-i".into());
            args.push(format!("{index}:none"));
        }
        Source::File { path, realtime } => {
            if *realtime {
                args.extend(["-re", "-stream_loop", "-1"].map(String::from));
            }
            args.push("-i".into());
            args.push(path.to_string_lossy().into_owned());
        }
    }
    args.push("-vf".into());
    args.push(format!(
        "scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=fast_bilinear,\
         pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    ));
    if matches!(source, Source::Camera { .. }) {
        // Pass frames through as they come; never duplicate or hold them
        // back to fake a constant rate.
        args.extend(["-fps_mode", "passthrough"].map(String::from));
    }
    args.extend(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"].map(String::from));
    args
}

/// Pull "1280x720, 30 fps" out of ffmpeg's description of the input stream,
/// e.g. `Stream #0:0: Video: rawvideo (UYVY / 0x59565955), uyvy422,
/// 1280x720, 30 tbr, 1000k tbn`.
pub fn parse_input_mode(line: &str) -> Option<String> {
    if !(line.contains("Stream #0") && line.contains("Video:")) {
        return None;
    }
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    let size = fields.iter().find_map(|f| {
        let token = f.split_whitespace().next()?;
        let (w, h) = token.split_once('x')?;
        (w.parse::<u32>().is_ok() && h.parse::<u32>().is_ok()).then_some(token)
    })?;
    let rate = fields.iter().find_map(|f| {
        let (n, unit) = f.split_once(' ')?;
        (matches!(unit, "fps" | "tbr") && n.parse::<f32>().is_ok()).then_some(n)
    });
    Some(match rate {
        Some(r) => format!("{size}, {r} fps"),
        None => size.to_string(),
    })
}

/// Read one `width` x `height` RGB frame. `Ok(None)` is a clean end of
/// stream; a stream that ends part-way through a frame is an error.
pub fn read_frame<R: Read>(
    reader: &mut R,
    width: u32,
    height: u32,
) -> io::Result<Option<RgbImage>> {
    let mut buf = vec![0u8; (width * height * 3) as usize];
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(RgbImage::from_raw(width, height, buf))
}

/// What [`Stream::next`] returned.
pub enum Next {
    /// The newest frame, and how many older ones were skipped to get to it.
    Frame { frame: Arc<RgbImage>, skipped: u64 },
    /// The source finished normally (a video file reached its end).
    Ended,
    /// Nothing arrived within the timeout; the source may be hung.
    Timeout,
}

#[derive(Default)]
struct Slot {
    frame: Option<Arc<RgbImage>>,
    skipped: u64,
    /// Set once by the reader thread when it stops.
    ended: Option<Result<(), String>>,
    /// Set by the owner to make the reader thread stop.
    closed: bool,
    /// The input mode ffmpeg reported, e.g. "1280x720, 30 fps".
    mode: Option<String>,
}

struct Mailbox {
    slot: Mutex<Slot>,
    changed: Condvar,
}

impl Mailbox {
    /// A panic elsewhere must not take the frame hand-off down with it.
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Called on the reader thread with every frame as it arrives, before any
/// processing. It must return quickly.
pub type Tap = Arc<dyn Fn(&Arc<RgbImage>) + Send + Sync>;

/// A running ffmpeg and the thread that reads its frames.
///
/// The reader thread does nothing but read, so ffmpeg's pipe never backs up
/// behind slow processing. With `live` set, an unread frame is replaced by
/// the next one (a camera: only the newest matters). Without it the reader
/// waits for each frame to be taken (a file: every frame is processed).
pub struct Stream {
    mailbox: Arc<Mailbox>,
    child: Arc<Mutex<Child>>,
    reader: Option<JoinHandle<()>>,
}

impl Stream {
    pub fn open(source: &Source, live: bool, tap: Option<Tap>) -> Result<Self> {
        let mut command = Command::new("ffmpeg");
        command.args(ffmpeg_args(source));
        Self::spawn(command, live, tap)
            .context("starting ffmpeg (is it installed? `brew install ffmpeg`)")
    }

    /// Run any command that writes raw frames to stdout.
    fn spawn(mut command: Command, live: bool, tap: Option<Tap>) -> Result<Self> {
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdout = child.stdout.take().expect("stdout was piped");
        let mut err_pipe = child.stderr.take().expect("stderr was piped");
        let child = Arc::new(Mutex::new(child));
        let mailbox = Arc::new(Mailbox {
            slot: Mutex::new(Slot::default()),
            changed: Condvar::new(),
        });

        let for_mode = Arc::clone(&mailbox);
        let stderr = std::thread::spawn(move || {
            // Keep only the tail: a long session must not grow this forever.
            const KEEP: usize = 8 * 1024;
            let mut text = String::new();
            for line in BufReader::new(&mut err_pipe).lines() {
                let Ok(line) = line else { break };
                if let Some(mode) = parse_input_mode(&line) {
                    for_mode.lock().mode.get_or_insert(mode);
                }
                text.push_str(&line);
                text.push('\n');
                if text.len() > 2 * KEEP {
                    let cut = text.len() - KEEP;
                    let cut = (cut..text.len())
                        .find(|&i| text.is_char_boundary(i))
                        .unwrap_or(text.len());
                    text.drain(..cut);
                }
            }
            text
        });

        let (mb, kid) = (Arc::clone(&mailbox), Arc::clone(&child));
        let reader = std::thread::spawn(move || {
            let outcome = loop {
                match read_frame(&mut stdout, WIDTH, HEIGHT) {
                    Ok(Some(frame)) => {
                        let frame = Arc::new(frame);
                        if let Some(tap) = &tap {
                            tap(&frame);
                        }
                        let mut slot = mb.lock();
                        if !live {
                            while slot.frame.is_some() && !slot.closed {
                                slot = mb.changed.wait(slot).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                        if slot.closed {
                            return;
                        }
                        if slot.frame.replace(frame).is_some() {
                            slot.skipped += 1;
                        }
                        mb.changed.notify_all();
                    }
                    Ok(None) => break Ok(()),
                    Err(e) => break Err(format!("reading frames from ffmpeg: {e}")),
                }
            };
            // The pipe is closed, so ffmpeg has exited or is about to.
            let status = kid.lock().unwrap_or_else(|e| e.into_inner()).wait();
            let text = stderr.join().unwrap_or_default();
            let outcome = match (outcome, status) {
                (Ok(()), Ok(st)) if st.success() => Ok(()),
                (Err(e), _) => Err(e),
                (Ok(()), st) => {
                    let text = text.trim();
                    Err(if text.is_empty() {
                        format!("ffmpeg stopped: {st:?}")
                    } else {
                        last_lines(text, 4)
                    })
                }
            };
            mb.lock().ended = Some(outcome);
            mb.changed.notify_all();
        });

        Ok(Self {
            mailbox,
            child,
            reader: Some(reader),
        })
    }

    /// The input mode ffmpeg reported, once it has.
    pub fn mode(&self) -> Option<String> {
        self.mailbox.lock().mode.clone()
    }

    /// Wait up to `timeout` for the next frame.
    pub fn next(&self, timeout: Duration) -> Result<Next> {
        let deadline = Instant::now() + timeout;
        let mut slot = self.mailbox.lock();
        loop {
            if let Some(frame) = slot.frame.take() {
                let skipped = std::mem::take(&mut slot.skipped);
                self.mailbox.changed.notify_all();
                return Ok(Next::Frame { frame, skipped });
            }
            match &slot.ended {
                Some(Ok(())) => return Ok(Next::Ended),
                Some(Err(e)) => return Err(anyhow!("{e}")),
                None => {}
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(Next::Timeout);
            }
            slot = self
                .mailbox
                .changed
                .wait_timeout(slot, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.mailbox.lock().closed = true;
        self.mailbox.changed.notify_all();
        // SIGKILL: an ffmpeg that is stuck opening a camera ignores SIGTERM,
        // and a leftover one keeps the camera busy for the next run.
        // `try_lock` because the reader may already be holding it in `wait`.
        if let Ok(mut child) = self.child.try_lock() {
            let _ = child.kill();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        // Reap it, in case the reader stopped before doing so.
        let _ = self.child.lock().unwrap_or_else(|e| e.into_inner()).wait();
    }
}

fn last_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_consecutive_frames_then_ends() {
        let (w, h) = (4u32, 2u32);
        let n = (w * h * 3) as usize;
        let mut data = vec![7u8; n];
        data.extend(vec![9u8; n]);
        let mut cur = Cursor::new(data);
        let a = read_frame(&mut cur, w, h).unwrap().unwrap();
        let b = read_frame(&mut cur, w, h).unwrap().unwrap();
        assert_eq!((a.width(), a.height()), (w, h));
        assert!(a.as_raw().iter().all(|&v| v == 7));
        assert!(b.as_raw().iter().all(|&v| v == 9));
        assert!(read_frame(&mut cur, w, h).unwrap().is_none());
    }

    #[test]
    fn a_truncated_frame_is_an_error() {
        let mut cur = Cursor::new(vec![0u8; 10]);
        let err = read_frame(&mut cur, 4, 2).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    const FRAME_BYTES: usize = (WIDTH * HEIGHT * 3) as usize;

    /// A stand-in for ffmpeg: a shell command writing zero-filled frames.
    fn shell(script: &str, live: bool) -> Stream {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        Stream::spawn(command, live, None).unwrap()
    }

    fn frames(n: usize) -> String {
        format!("head -c {} /dev/zero", n * FRAME_BYTES)
    }

    #[test]
    fn a_file_like_stream_delivers_every_frame_then_ends() {
        let stream = shell(&frames(5), false);
        let mut seen = 0;
        loop {
            // A slow consumer must not lose frames when the source is not live.
            std::thread::sleep(Duration::from_millis(20));
            match stream.next(Duration::from_secs(5)).unwrap() {
                Next::Frame { skipped, .. } => {
                    assert_eq!(skipped, 0);
                    seen += 1;
                }
                Next::Ended => break,
                Next::Timeout => panic!("timed out"),
            }
        }
        assert_eq!(seen, 5);
    }

    #[test]
    fn a_live_stream_skips_to_the_newest_frame() {
        let stream = shell(&frames(20), true);
        // Let the reader get ahead of us.
        std::thread::sleep(Duration::from_millis(500));
        let (mut seen, mut skipped_total) = (0u64, 0u64);
        loop {
            match stream.next(Duration::from_secs(5)).unwrap() {
                Next::Frame { skipped, .. } => {
                    seen += 1;
                    skipped_total += skipped;
                }
                Next::Ended => break,
                Next::Timeout => panic!("timed out"),
            }
        }
        assert_eq!(seen + skipped_total, 20);
        assert!(skipped_total > 0, "the reader should have overtaken us");
    }

    #[test]
    fn a_hung_source_times_out_and_is_killed_on_drop() {
        // One frame, then silence: what a stalled camera looks like.
        let stream = shell(&format!("{}; exec sleep 600", frames(1)), true);
        assert!(matches!(
            stream.next(Duration::from_secs(5)).unwrap(),
            Next::Frame { .. }
        ));
        let t = Instant::now();
        assert!(matches!(
            stream.next(Duration::from_millis(300)).unwrap(),
            Next::Timeout
        ));
        assert!(t.elapsed() >= Duration::from_millis(300));
        // Dropping must not wait for the sleep to finish.
        let t = Instant::now();
        drop(stream);
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn the_tap_sees_every_frame_even_when_the_consumer_is_slow() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let count = Arc::new(AtomicU64::new(0));
        let seen_by_tap = Arc::clone(&count);
        let mut command = Command::new("sh");
        command.args(["-c", &frames(12)]);
        let tap: Tap = Arc::new(move |_| {
            seen_by_tap.fetch_add(1, Ordering::Relaxed);
        });
        let stream = Stream::spawn(command, true, Some(tap)).unwrap();
        std::thread::sleep(Duration::from_millis(500));
        let mut consumed = 0;
        while let Next::Frame { .. } = stream.next(Duration::from_secs(5)).unwrap() {
            consumed += 1;
        }
        assert_eq!(count.load(Ordering::Relaxed), 12);
        assert!(
            consumed < 12,
            "the slow consumer should have skipped frames"
        );
    }

    #[test]
    fn a_failing_source_reports_its_error_output() {
        let stream = shell("echo 'device busy' >&2; exit 3", true);
        let err = match stream.next(Duration::from_secs(5)) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected an error"),
        };
        assert!(err.contains("device busy"), "{err}");
    }

    #[test]
    fn camera_args_select_the_device_and_fixed_output() {
        let args = ffmpeg_args(&Source::Camera {
            index: 1,
            size: Some(CAMERA_SIZE),
        });
        let joined = args.join(" ");
        assert!(joined.contains("-f avfoundation"));
        assert!(joined.contains("-video_size 1280x720 -i 1:none"));
        assert!(joined.contains("-fps_mode passthrough"));
        let fallback = ffmpeg_args(&Source::Camera {
            index: 1,
            size: None,
        })
        .join(" ");
        assert!(!fallback.contains("-video_size"));
        assert!(fallback.contains("-i 1:none"));
        assert!(joined.contains("scale=960:540"));
        assert!(joined.ends_with("-pix_fmt rgb24 -f rawvideo -"));
    }

    #[test]
    fn input_mode_is_read_from_ffmpegs_stream_line() {
        let line = "  Stream #0:0: Video: rawvideo (UYVY / 0x59565955), uyvy422, \
                    1280x720, 30 tbr, 1000k tbn";
        assert_eq!(parse_input_mode(line).as_deref(), Some("1280x720, 30 fps"));
        let file = "  Stream #0:0[0x1](und): Video: h264 (High), yuv420p(progressive), \
                    250x250, 12 kb/s, 30 fps, 30 tbr, 15360 tbn (default)";
        assert_eq!(parse_input_mode(file).as_deref(), Some("250x250, 30 fps"));
        assert_eq!(
            parse_input_mode("Input #0, avfoundation, from '0:none':"),
            None
        );
    }

    #[test]
    fn file_args_loop_only_in_realtime_mode() {
        let path = PathBuf::from("clip.mp4");
        let live = ffmpeg_args(&Source::File {
            path: path.clone(),
            realtime: true,
        })
        .join(" ");
        let batch = ffmpeg_args(&Source::File {
            path,
            realtime: false,
        })
        .join(" ");
        assert!(live.contains("-re -stream_loop -1 -i clip.mp4"));
        assert!(!batch.contains("-re"));
        assert!(batch.contains("-i clip.mp4"));
    }
}

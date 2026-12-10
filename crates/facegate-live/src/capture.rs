//! Frame capture: an `ffmpeg` child process that writes raw RGB frames of a
//! fixed size to its stdout.
//!
//! ffmpeg is used rather than a native camera binding because it handles
//! AVFoundation's formats and permissions already and can also play a video
//! file, which is how the live pipeline is tested without a camera.

use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use image::RgbImage;

/// Every frame is scaled and letterboxed to this size.
pub const WIDTH: u32 = 960;
pub const HEIGHT: u32 = 540;

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// AVFoundation camera index (see `scripts/camera.sh devices`).
    Camera(u32),
    /// A video file, played instead of the camera.
    File {
        path: PathBuf,
        /// Play at the file's frame rate and loop forever, like a camera.
        realtime: bool,
    },
}

/// The ffmpeg command line for a source.
pub fn ffmpeg_args(source: &Source) -> Vec<String> {
    let mut args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-nostdin"]
        .map(String::from)
        .to_vec();
    match source {
        Source::Camera(index) => {
            args.extend(
                [
                    "-f",
                    "avfoundation",
                    "-pixel_format",
                    "uyvy422",
                    "-framerate",
                    "30",
                    "-i",
                ]
                .map(String::from),
            );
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
        "scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,\
         pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    ));
    args.extend(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"].map(String::from));
    args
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

pub struct Capture {
    child: Child,
    stdout: ChildStdout,
    stderr: Arc<Mutex<String>>,
}

impl Capture {
    pub fn open(source: &Source) -> Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args(ffmpeg_args(source))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("starting ffmpeg (is it installed? `brew install ffmpeg`)")?;
        let stdout = child.stdout.take().expect("stdout was piped");
        let mut err_pipe = child.stderr.take().expect("stderr was piped");
        let stderr = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&stderr);
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = err_pipe.read_to_string(&mut text);
            *sink.lock().unwrap() = text;
        });
        Ok(Self {
            child,
            stdout,
            stderr,
        })
    }

    /// The next frame, or `Ok(None)` when the source has ended. If ffmpeg
    /// stopped without producing a frame, its error output is returned.
    pub fn next_frame(&mut self) -> Result<Option<RgbImage>> {
        match read_frame(&mut self.stdout, WIDTH, HEIGHT) {
            Ok(Some(frame)) => Ok(Some(frame)),
            Ok(None) => {
                let status = self.child.wait().context("waiting for ffmpeg")?;
                if status.success() {
                    return Ok(None);
                }
                // Give the stderr reader a moment to finish.
                std::thread::sleep(std::time::Duration::from_millis(50));
                let text = self.stderr.lock().unwrap().trim().to_string();
                if text.is_empty() {
                    bail!("ffmpeg exited with {status}");
                }
                Err(anyhow!("{}", last_lines(&text, 4)))
            }
            Err(e) => Err(anyhow!("reading frames from ffmpeg: {e}")),
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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

    #[test]
    fn camera_args_select_the_device_and_fixed_output() {
        let args = ffmpeg_args(&Source::Camera(1));
        let joined = args.join(" ");
        assert!(joined.contains("-f avfoundation"));
        assert!(joined.contains("-i 1:none"));
        assert!(joined.contains("scale=960:540"));
        assert!(joined.ends_with("-pix_fmt rgb24 -f rawvideo -"));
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

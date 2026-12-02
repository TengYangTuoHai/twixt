use std::fs;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::metrics::ChildMonitor;

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub codec: String,
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub nb_frames: Option<u64>,
    pub duration: Option<f64>,
    pub pix_fmt: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Retain,
    Stream,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Retain => "retain",
            Mode::Stream => "stream",
        }
    }
}

pub struct DecodeOptions<'a> {
    pub ffmpeg: &'a str,
    pub input: &'a str,
    pub width: usize,
    pub height: usize,
    pub expected_frames: Option<usize>,
    pub limit_frames: usize,
    pub threads: Option<usize>,
    pub workers: usize,
    pub mode: Mode,
    pub hash: bool,
}

pub struct DecodeResult {
    pub frames: usize,
    pub values: u64,
    pub ffmpeg_peak_mb: f64,
    pub hash: Option<u64>,
    pub data: Option<Vec<f32>>,
    pub spawn_seconds: f64,
    pub read_seconds: f64,
    pub convert_seconds: f64,
    pub wait_seconds: f64,
}

pub fn probe(ffprobe: &str, input: &str) -> Result<VideoInfo, String> {
    probe_input(&mut Command::new(ffprobe), input)
}

#[cfg(feature = "server")]
pub fn probe_uploaded_mp4(input: &str) -> Result<VideoInfo, String> {
    // Let FFmpeg detect the container, but only allow a self-contained MOV/MP4 input.
    let mut command = Command::new("ffprobe");
    command.args(["-format_whitelist", "mov", "-protocol_whitelist", "file"]);
    probe_input(&mut command, input)
}

fn probe_input(command: &mut Command, input: &str) -> Result<VideoInfo, String> {
    let output = command
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,pix_fmt",
            "-of",
            "default=nw=1",
            input,
        ])
        .output()
        .map_err(|e| format!("failed to run ffprobe: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let mut info = VideoInfo {
        codec: String::new(),
        width: 0,
        height: 0,
        fps: 0.0,
        nb_frames: None,
        duration: None,
        pix_fmt: String::new(),
    };

    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key.trim() {
            "codec_name" => info.codec = value.trim().to_string(),
            "width" => info.width = value.trim().parse().unwrap_or(0),
            "height" => info.height = value.trim().parse().unwrap_or(0),
            "avg_frame_rate" => info.fps = parse_rate(value.trim()).unwrap_or(0.0),
            "nb_frames" => {
                info.nb_frames = value.trim().parse().ok();
            }
            "duration" => {
                info.duration = value.trim().parse().ok();
            }
            "pix_fmt" => info.pix_fmt = value.trim().to_string(),
            _ => {}
        }
    }

    if info.width == 0 || info.height == 0 {
        return Err(format!("no video stream found in {input}"));
    }
    Ok(info)
}

fn parse_rate(value: &str) -> Option<f64> {
    if let Some((num, den)) = value.split_once('/') {
        let num: f64 = num.parse().ok()?;
        let den: f64 = den.parse().ok()?;
        if den <= 0.0 {
            return None;
        }
        Some(num / den)
    } else {
        value.parse().ok()
    }
}

pub fn decode(opts: &DecodeOptions<'_>) -> Result<DecodeResult, String> {
    decode_impl::<fn(&[u8]) -> Result<(), String>>(opts, None)
}

pub fn decode_stream_rgb24<F>(opts: &DecodeOptions<'_>, sink: F) -> Result<DecodeResult, String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    decode_impl(opts, Some(sink))
}

pub fn decode_retain_rgb24(opts: &DecodeOptions<'_>) -> Result<(DecodeResult, Vec<u8>), String> {
    let frame_bytes = opts
        .width
        .checked_mul(opts.height)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| "frame size overflow".to_string())?;
    let frames = if opts.limit_frames > 0 {
        opts.limit_frames
    } else {
        opts.expected_frames.unwrap_or(0)
    };
    let mut data = Vec::with_capacity(frame_bytes.saturating_mul(frames));
    let result = decode_stream_rgb24(opts, |frame| {
        data.extend_from_slice(frame);
        Ok(())
    })?;
    Ok((result, data))
}

fn decode_impl<R>(
    opts: &DecodeOptions<'_>,
    mut rgb24_sink: Option<R>,
) -> Result<DecodeResult, String>
where
    R: FnMut(&[u8]) -> Result<(), String>,
{
    let frame_bytes = opts
        .width
        .checked_mul(opts.height)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "frame size overflow".to_string())?;

    let spawn_started = Instant::now();
    let mut child = spawn_ffmpeg(opts)?;
    let spawn_seconds = spawn_started.elapsed().as_secs_f64();
    let monitor = ChildMonitor::start(child.id());
    let stderr_thread = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        })
    });

    let mut stdout = child.stdout.take().ok_or("ffmpeg stdout unavailable")?;
    grow_pipe(stdout.as_raw_fd(), 1024 * 1024);
    let use_stream_buf = opts.mode == Mode::Stream && rgb24_sink.is_none();
    let mut stream_buf = if use_stream_buf {
        Some(vec![0f32; frame_bytes])
    } else {
        None
    };

    let retain = opts.mode == Mode::Retain && rgb24_sink.is_none();
    let capacity = estimate_capacity(opts);
    let mut frames = Vec::with_capacity(if retain { capacity } else { 0 });
    let mut frame_count = 0usize;
    let mut hash = Fnv1a::new();
    let mut read_error: Option<String> = None;
    let mut convert_seconds = 0.0f64;
    let mut read_seconds = 0.0f64;

    enum Work {
        Frame(Vec<u8>, usize),
        Error(String),
        Done(f64),
    }

    let limit = opts.limit_frames;
    let (work_tx, work_rx) = mpsc::sync_channel::<Work>(2);
    let (free_tx, free_rx) = mpsc::channel::<Vec<u8>>();
    for _ in 0..4 {
        let _ = free_tx.send(vec![0u8; frame_bytes]);
    }
    let reader = thread::spawn(move || {
        let started = Instant::now();
        let mut read_count = 0usize;
        loop {
            if limit > 0 && read_count >= limit {
                break;
            }
            let mut buf = match free_rx.recv() {
                Ok(buf) => buf,
                Err(_) => break,
            };
            match read_full(&mut stdout, &mut buf) {
                Ok(0) => break,
                Ok(n) if n == frame_bytes => {
                    if work_tx.send(Work::Frame(buf, n)).is_err() {
                        break;
                    }
                    read_count += 1;
                }
                Ok(n) => {
                    let _ = work_tx.send(Work::Error(format!(
                        "truncated frame: got {n} of {frame_bytes} bytes"
                    )));
                    break;
                }
                Err(err) => {
                    let _ =
                        work_tx.send(Work::Error(format!("failed reading ffmpeg stdout: {err}")));
                    break;
                }
            }
        }
        let _ = work_tx.send(Work::Done(started.elapsed().as_secs_f64()));
    });

    while let Ok(work) = work_rx.recv() {
        match work {
            Work::Frame(buf, n) => {
                let convert_started = Instant::now();
                if let Some(callback) = rgb24_sink.as_mut() {
                    if opts.hash {
                        hash.update_bytes(&buf[..n]);
                    }
                    if let Err(err) = callback(&buf[..n]) {
                        read_error = Some(err);
                        break;
                    }
                } else if retain {
                    let base = frames.len();
                    frames.resize(base + n, 0.0);
                    convert(&mut frames[base..], &buf[..n], opts.workers);
                } else if let Some(dst) = stream_buf.as_mut() {
                    convert(dst, &buf[..n], opts.workers);
                    if opts.hash {
                        hash.update_f32(dst);
                    }
                }
                convert_seconds += convert_started.elapsed().as_secs_f64();
                frame_count += 1;
                let _ = free_tx.send(buf);
            }
            Work::Error(err) => {
                read_error = Some(err);
                break;
            }
            Work::Done(seconds) => {
                read_seconds = seconds;
                break;
            }
        }
    }
    drop(work_rx);
    drop(free_tx);
    let _ = reader.join();

    let wait_started = Instant::now();
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for ffmpeg: {e}"))?;
    let wait_seconds = wait_started.elapsed().as_secs_f64();
    let ffmpeg_peak_mb = monitor.finish();
    let stderr = stderr_thread
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    if let Some(err) = read_error {
        return Err(err);
    }

    let stopped_after_limit = opts.limit_frames > 0 && frame_count >= opts.limit_frames;
    if !status.success() && !stopped_after_limit {
        return Err(format!(
            "ffmpeg decode failed ({}): {}",
            status,
            stderr.trim()
        ));
    }

    let values = (frame_count as u64).saturating_mul(frame_bytes as u64);
    let hash = if opts.hash && retain {
        Some(hash_f32(&frames))
    } else if opts.hash {
        Some(hash.finish())
    } else {
        None
    };

    Ok(DecodeResult {
        frames: frame_count,
        values,
        ffmpeg_peak_mb,
        hash,
        data: if retain { Some(frames) } else { None },
        spawn_seconds,
        read_seconds,
        convert_seconds,
        wait_seconds,
    })
}

fn spawn_ffmpeg(opts: &DecodeOptions<'_>) -> Result<Child, String> {
    let mut cmd = Command::new(opts.ffmpeg);
    cmd.arg("-v").arg("error").arg("-nostdin");
    if let Some(threads) = opts.threads {
        cmd.arg("-threads").arg(threads.to_string());
    }
    cmd.arg("-i").arg(opts.input).arg("-map").arg("0:v:0");
    if opts.limit_frames > 0 {
        cmd.arg("-frames:v").arg(opts.limit_frames.to_string());
    }
    cmd.arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgb24")
        .arg("-")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    cmd.spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", opts.ffmpeg))
}

fn estimate_capacity(opts: &DecodeOptions<'_>) -> usize {
    let frame_values = opts.width.saturating_mul(opts.height).saturating_mul(3);
    let frames = if opts.limit_frames > 0 {
        opts.limit_frames
    } else {
        opts.expected_frames.unwrap_or(0)
    };
    frame_values.saturating_mul(frames)
}

fn read_full<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

const LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32) / 255.0;
        i += 1;
    }
    table
};

fn convert(dst: &mut [f32], src: &[u8], workers: usize) {
    debug_assert_eq!(dst.len(), src.len());
    if workers <= 1 || src.len() < (1 << 20) {
        for (dst, &src) in dst.iter_mut().zip(src) {
            *dst = LUT[src as usize];
        }
        return;
    }
    let chunk = src.len().div_ceil(workers);
    thread::scope(|scope| {
        for (dst_chunk, src_chunk) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            scope.spawn(move || {
                for (dst, &src) in dst_chunk.iter_mut().zip(src_chunk) {
                    *dst = LUT[src as usize];
                }
            });
        }
    });
}

const F_SETPIPE_SZ: i32 = 1031;

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

fn grow_pipe(fd: i32, size: i32) {
    unsafe {
        fcntl(fd, F_SETPIPE_SZ, size);
    }
}

pub fn write_f32(path: &str, frames: &[f32]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let mut writer = io::BufWriter::with_capacity(8 * 1024 * 1024, file);
    let bytes =
        unsafe { std::slice::from_raw_parts(frames.as_ptr() as *const u8, frames.len() * 4) };
    writer
        .write_all(bytes)
        .map_err(|e| format!("write {path}: {e}"))?;
    writer.flush().map_err(|e| format!("flush {path}: {e}"))
}

struct Fnv1a(u64);

impl Fnv1a {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn update_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn update_f32(&mut self, values: &[f32]) {
        for &value in values {
            let bits = value.to_le_bytes();
            self.update_bytes(&bits);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_f32(values: &[f32]) -> u64 {
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
    let mut hash = Fnv1a::new();
    hash.update_bytes(bytes);
    hash.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn rgb24_stream_emits_complete_frames() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let input = std::env::temp_dir().join(format!(
            "enhance-engine-rgb24-stream-{}-{nonce}.mp4",
            std::process::id()
        ));
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=16x16:rate=3:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&input)
            .status()
            .unwrap();
        assert!(status.success());

        let options = DecodeOptions {
            ffmpeg: "ffmpeg",
            input: input.to_str().unwrap(),
            width: 16,
            height: 16,
            expected_frames: Some(3),
            limit_frames: 0,
            threads: Some(1),
            workers: 1,
            mode: Mode::Stream,
            hash: false,
        };
        let mut frame_lengths = Vec::new();
        let result = decode_stream_rgb24(&options, |frame| {
            frame_lengths.push(frame.len());
            Ok(())
        })
        .unwrap();
        let (retained, data) = decode_retain_rgb24(&options).unwrap();
        let _ = fs::remove_file(input);
        assert_eq!(result.frames, 3);
        assert_eq!(retained.frames, 3);
        assert_eq!(frame_lengths, vec![16 * 16 * 3; 3]);
        assert_eq!(data.len(), 3 * 16 * 16 * 3);
    }
}

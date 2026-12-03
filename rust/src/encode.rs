use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::thread;
use std::time::{Duration, Instant};

use crate::metrics;

#[derive(Debug, Clone, Copy)]
pub(crate) enum H264Encoder {
    X264 { crf: i64 },
    Nvenc { cq: u8, gpu: usize },
}

impl H264Encoder {
    pub(crate) fn report_fields(self) -> String {
        match self {
            Self::X264 { crf } => format!(r#""encoder": "libx264", "crf": {crf}"#),
            Self::Nvenc { cq, gpu } => format!(
                r#""encoder": "h264_nvenc", "cq": {cq}, "encoder_gpu": {gpu}, "preset": "p5""#
            ),
        }
    }
}

pub(crate) fn parse_nvenc_cq(value: &str) -> Result<u8, String> {
    value
        .parse::<u8>()
        .ok()
        .filter(|n| (1..=51).contains(n))
        .ok_or_else(|| format!("NVENC CQ must be 1..51, got {value:?}"))
}

#[derive(Debug)]
struct Args {
    input: String,
    width: i64,
    height: i64,
    frames: i64,
    fps: f64,
    encoding: H264Encoder,
    output: String,
    audio_source: Option<String>,
    ffmpeg: String,
    repeat: usize,
    json: Option<String>,
    label: String,
}

struct RunReport {
    run: usize,
    seconds: f64,
    frames: usize,
    output_bytes: u64,
    rss_after_mb: f64,
    rss_peak_mb: f64,
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv)?;
    let frame_len = (args.width * args.height * 3) as usize;
    let expected = frame_len
        .checked_mul(args.frames as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "input size overflow".to_string())?;
    let input = fs::read(&args.input).map_err(|e| format!("read {}: {e}", args.input))?;
    if input.len() != expected {
        return Err(format!(
            "{}: {} bytes, expected {expected}",
            args.input,
            input.len()
        ));
    }

    let baseline_rss_mb = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);
    for run in 1..=args.repeat {
        metrics::reset_peak_rss();
        let started = Instant::now();
        let frames = encode_once(&args, &input, frame_len, None)?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        let output_bytes = fs::metadata(&args.output)
            .map_err(|e| format!("stat {}: {e}", args.output))?
            .len();
        runs.push(RunReport {
            run,
            seconds,
            frames,
            output_bytes,
            rss_after_mb,
            rss_peak_mb,
        });
        println!(
            "run {run}: {:.4}s {} frames {:.1} MB peak_rss={:.1} MB",
            seconds,
            frames,
            output_bytes as f64 / (1024.0 * 1024.0),
            rss_peak_mb
        );
    }

    let json = report_json(&args, baseline_rss_mb, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn encode_frames(
    input: &[f32],
    width: i64,
    height: i64,
    frames: i64,
    fps: f64,
    crf: i64,
    output: &str,
    audio_source: Option<&str>,
    ffmpeg: &str,
) -> Result<(), String> {
    let frame_len = (width * height * 3) as usize;
    let expected = frame_len
        .checked_mul(frames as usize)
        .ok_or_else(|| "encode input size overflow".to_string())?;
    if input.len() != expected {
        return Err(format!(
            "encode input size mismatch: {} f32 values, expected {expected}",
            input.len()
        ));
    }
    let args = Args {
        input: "<memory>".to_string(),
        width,
        height,
        frames,
        fps,
        encoding: H264Encoder::X264 { crf },
        output: output.to_string(),
        audio_source: audio_source.map(str::to_string),
        ffmpeg: ffmpeg.to_string(),
        repeat: 1,
        json: None,
        label: String::new(),
    };
    let bytes = unsafe {
        std::slice::from_raw_parts(
            input.as_ptr() as *const u8,
            input.len() * std::mem::size_of::<f32>(),
        )
    };
    encode_once(&args, bytes, frame_len, None).map(|_| ())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_frames_indexed(
    input: &[f32],
    indices: &[usize],
    width: i64,
    height: i64,
    fps: f64,
    encoding: H264Encoder,
    output: &str,
    audio_source: Option<&str>,
    ffmpeg: &str,
) -> Result<usize, String> {
    let frame_len = (width * height * 3) as usize;
    if input.len() % frame_len != 0 {
        return Err("indexed encode input is not a whole number of frames".to_string());
    }
    let input_frames = input.len() / frame_len;
    if indices.iter().any(|&idx| idx >= input_frames) {
        return Err("indexed encode frame index out of range".to_string());
    }
    let args = Args {
        input: "<memory>".to_string(),
        width,
        height,
        frames: indices.len() as i64,
        fps,
        encoding,
        output: output.to_string(),
        audio_source: audio_source.map(str::to_string),
        ffmpeg: ffmpeg.to_string(),
        repeat: 1,
        json: None,
        label: String::new(),
    };
    let bytes = unsafe {
        std::slice::from_raw_parts(
            input.as_ptr() as *const u8,
            input.len() * std::mem::size_of::<f32>(),
        )
    };
    encode_once(&args, bytes, frame_len, Some(indices))
}

struct StreamEncoder {
    child: Option<Child>,
    writer: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<thread::JoinHandle<Vec<u8>>>,
    progress_thread: Option<thread::JoinHandle<io::Result<Option<usize>>>>,
    staged: Option<tempfile::TempPath>,
    output: PathBuf,
    encoded_frames: usize,
    shortest: bool,
    ffmpeg: String,
}

impl StreamEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: i64,
        height: i64,
        fps: f64,
        encoding: H264Encoder,
        output: &str,
        audio_source: Option<&str>,
        ffmpeg: &str,
    ) -> Result<Self, String> {
        let output = Path::new(output);
        let suffix = output
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy()))
            .unwrap_or_default();
        let parent = output.parent().filter(|path| !path.as_os_str().is_empty());
        let mut builder = tempfile::Builder::new();
        builder.prefix(".enhance-").suffix(&suffix);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let permissions = output
                .metadata()
                .map(|meta| meta.permissions().mode() & 0o777)
                .unwrap_or(0o666);
            builder.permissions(fs::Permissions::from_mode(permissions));
        }
        let staged = builder
            .tempfile_in(parent.unwrap_or(Path::new(".")))
            .map_err(|e| format!("create temporary output for {}: {e}", output.display()))?
            .into_temp_path();
        let mut child =
            spawn_video_encoder(width, height, fps, encoding, &staged, audio_source, ffmpeg)?;
        let progress = child.stdout.take().unwrap();
        let progress_thread = thread::spawn(move || {
            let mut frames = None;
            for line in BufReader::new(progress).lines() {
                if let Some(value) = line?.strip_prefix("frame=") {
                    frames = value.trim().parse().ok();
                }
            }
            Ok(frames)
        });
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "ffmpeg stderr unavailable".to_string())?;
        let stderr_thread = thread::spawn(move || {
            let mut reader = stderr;
            let mut out = Vec::new();
            let _ = reader.read_to_end(&mut out);
            out
        });
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ffmpeg stdin unavailable".to_string())?;
        Ok(Self {
            child: Some(child),
            writer: Some(BufWriter::with_capacity(8 * 1024 * 1024, stdin)),
            stderr_thread: Some(stderr_thread),
            progress_thread: Some(progress_thread),
            staged: Some(staged),
            output: output.to_owned(),
            shortest: audio_source.is_some(),
            encoded_frames: 0,
            ffmpeg: ffmpeg.to_string(),
        })
    }

    fn write_rgb24(&mut self, frame: &[u8]) -> Result<bool, String> {
        if let Some(writer) = self.writer.as_mut() {
            match writer.write_all(frame) {
                Ok(()) => return Ok(true),
                Err(err) => self.close_input(Some(err))?,
            }
        }
        Ok(false)
    }

    fn close_input(&mut self, write_error: Option<io::Error>) -> Result<(), String> {
        let mut writer = self.writer.take().unwrap();
        let write_error = write_error.or_else(|| writer.flush().err());
        drop(writer.into_parts());
        let status = self
            .child
            .take()
            .ok_or_else(|| "encoder already finished".to_string())?
            .wait()
            .map_err(|e| format!("wait {}: {e}", self.ffmpeg))?;
        let stderr = self
            .stderr_thread
            .take()
            .map(|handle| handle.join().unwrap_or_default())
            .unwrap_or_default();
        if !status.success() {
            return Err(format!(
                "ffmpeg encode failed ({status}) for {}: {}",
                self.output.display(),
                String::from_utf8_lossy(&stderr)
            ));
        }
        if let Some(err) = write_error {
            if !self.shortest || err.kind() != io::ErrorKind::BrokenPipe {
                return Err(format!("ffmpeg pipe write failed: {err}"));
            }
        }
        self.encoded_frames = self
            .progress_thread
            .take()
            .unwrap()
            .join()
            .map_err(|_| "ffmpeg progress reader panicked".to_string())?
            .map_err(|e| format!("read ffmpeg progress: {e}"))?
            .ok_or_else(|| "ffmpeg did not report the encoded frame count".to_string())?;
        Ok(())
    }

    fn finish(mut self) -> Result<usize, String> {
        if self.writer.is_some() {
            self.close_input(None)?;
        }
        self.staged
            .take()
            .unwrap()
            .persist(&self.output)
            .map_err(|e| format!("replace {}: {e}", self.output.display()))?;
        Ok(self.encoded_frames)
    }
}

enum EncoderMessage {
    Pooled(Vec<u8>),
    Owned(Vec<u8>),
    Finish,
    Abort,
}

pub struct AsyncEncoder {
    tx: Option<SyncSender<EncoderMessage>>,
    free_rx: Receiver<Vec<u8>>,
    handle: Option<thread::JoinHandle<Result<usize, String>>>,
    frame_len: usize,
}

impl AsyncEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: i64,
        height: i64,
        fps: f64,
        encoding: H264Encoder,
        output: &str,
        audio_source: Option<&str>,
        ffmpeg: &str,
        queue_depth: usize,
    ) -> Result<Self, String> {
        let encoder =
            StreamEncoder::new(width, height, fps, encoding, output, audio_source, ffmpeg)?;
        let frame_len = (width * height * 3) as usize;
        let queue_depth = queue_depth.max(1);
        let (tx, rx) = mpsc::sync_channel(queue_depth);
        let (free_tx, free_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let mut encoder = encoder;
            while let Ok(message) = rx.recv() {
                match message {
                    EncoderMessage::Owned(frame) => {
                        encoder.write_rgb24(&frame)?;
                    }
                    EncoderMessage::Pooled(frame) => {
                        encoder.write_rgb24(&frame)?;
                        let _ = free_tx.send(frame);
                    }
                    EncoderMessage::Finish => return encoder.finish(),
                    EncoderMessage::Abort => {
                        return Err("encoding cancelled".to_string());
                    }
                }
            }
            Err("encoder channel closed before finish".to_string())
        });
        Ok(Self {
            tx: Some(tx),
            free_rx,
            handle: Some(handle),
            frame_len,
        })
    }

    pub fn write_rgb24_frame(&mut self, frame: &[u8]) -> Result<Duration, String> {
        if frame.len() != self.frame_len {
            return Err(format!(
                "RGB24 frame has {} bytes, expected {}",
                frame.len(),
                self.frame_len
            ));
        }
        let mut buffer = self
            .free_rx
            .try_recv()
            .unwrap_or_else(|_| vec![0u8; self.frame_len]);
        buffer.copy_from_slice(frame);
        self.send(EncoderMessage::Pooled(buffer))
    }

    pub fn write_owned_rgb24_frame(&mut self, frame: Vec<u8>) -> Result<Duration, String> {
        if frame.len() != self.frame_len {
            return Err(format!(
                "expected {} RGB24 bytes, got {}",
                self.frame_len,
                frame.len()
            ));
        }
        self.send(EncoderMessage::Owned(frame))
    }

    fn send(&mut self, message: EncoderMessage) -> Result<Duration, String> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| "encoder already finished".to_string())?;
        let message = match tx.try_send(message) {
            Ok(()) => return Ok(Duration::ZERO),
            Err(TrySendError::Full(message)) => message,
            Err(TrySendError::Disconnected(_)) => return Err(self.worker_error()),
        };
        let started = Instant::now();
        tx.send(message).map_err(|_| self.worker_error())?;
        Ok(started.elapsed())
    }

    fn worker_error(&mut self) -> String {
        self.join_worker()
            .err()
            .unwrap_or_else(|| "encoder stopped before finish".to_string())
    }

    fn join_worker(&mut self) -> Result<usize, String> {
        self.handle
            .take()
            .ok_or_else(|| "encoder worker missing".to_string())?
            .join()
            .map_err(|_| "encoder worker panicked".to_string())?
    }

    pub fn finish(mut self) -> Result<usize, String> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(EncoderMessage::Finish);
        }
        self.join_worker()
    }
}

impl Drop for AsyncEncoder {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(EncoderMessage::Abort);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(crate) fn f32_to_rgb24_into(frame: &[f32], rgb: &mut [u8]) {
    debug_assert_eq!(frame.len(), rgb.len());
    for (dst, &value) in rgb.iter_mut().zip(frame) {
        *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
    }
}

impl Drop for StreamEncoder {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn encode_once(
    args: &Args,
    input: &[u8],
    frame_len: usize,
    indices: Option<&[usize]>,
) -> Result<usize, String> {
    let mut encoder = StreamEncoder::new(
        args.width,
        args.height,
        args.fps,
        args.encoding,
        &args.output,
        args.audio_source.as_deref(),
        &args.ffmpeg,
    )?;

    let mut rgb = vec![0u8; frame_len];
    let frame_count = indices
        .map(|items| items.len())
        .unwrap_or(args.frames as usize);
    for i in 0..frame_count {
        let source_idx = indices.map(|items| items[i]).unwrap_or(i);
        let start = source_idx * frame_len * 4;
        let src = &input[start..start + frame_len * 4];
        for (dst, px) in rgb.iter_mut().zip(src.chunks_exact(4)) {
            let value = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
        }
        if !encoder.write_rgb24(&rgb)? {
            break;
        }
    }
    encoder.finish()
}

#[allow(clippy::too_many_arguments)]
fn spawn_video_encoder(
    width: i64,
    height: i64,
    fps: f64,
    encoding: H264Encoder,
    output: &Path,
    audio_source: Option<&str>,
    ffmpeg: &str,
) -> Result<Child, String> {
    let size = format!("{width}x{height}");
    let fps = fps.to_string();
    let mut command = Command::new(ffmpeg);
    command.args([
        "-v",
        "error",
        "-nostats",
        "-progress",
        "pipe:1",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-color_range",
        "pc",
        "-colorspace",
        "rgb",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
        "-s",
        &size,
        "-r",
        &fps,
        "-i",
        "-",
    ]);
    if let Some(audio) = audio_source {
        command.arg("-i").arg(audio);
    }
    command.args(["-map", "0:v:0"]);
    match encoding {
        H264Encoder::X264 { crf } => {
            command
                .args(["-c:v", "libx264", "-crf"])
                .arg(crf.to_string());
        }
        H264Encoder::Nvenc { cq, gpu } => {
            command
                .args(["-filter_threads", "8", "-c:v", "h264_nvenc", "-gpu"])
                .arg(gpu.to_string())
                .args(["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq"])
                .arg(cq.to_string())
                .args(["-b:v", "0"]);
        }
    }
    command.args([
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]);
    if audio_source.is_some() {
        command.args(["-map", "1:a:0?", "-c:a", "aac", "-shortest"]);
    }
    command
        .arg(output)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {ffmpeg}: {e}"))
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        width: 0,
        height: 0,
        frames: 0,
        fps: 0.0,
        encoding: H264Encoder::X264 { crf: 16 },
        output: String::new(),
        audio_source: None,
        ffmpeg: "ffmpeg".to_string(),
        repeat: 1,
        json: None,
        label: String::new(),
    };
    let mut i = 0;
    while i < argv.len() {
        let flag = &argv[i];
        let mut next = || {
            i += 1;
            argv.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--input-f32" => args.input = next()?,
            "--width" => args.width = parse_i64(&next()?, flag)?,
            "--height" => args.height = parse_i64(&next()?, flag)?,
            "--frames" => args.frames = parse_i64(&next()?, flag)?,
            "--fps" => args.fps = parse_f64(&next()?, flag)?,
            "--crf" => {
                args.encoding = H264Encoder::X264 {
                    crf: parse_i64(&next()?, flag)?,
                }
            }
            "--output" => args.output = next()?,
            "--audio-source" => args.audio_source = Some(next()?),
            "--ffmpeg" => args.ffmpeg = next()?,
            "--repeat" => args.repeat = parse_i64(&next()?, flag)?.max(1) as usize,
            "--json" => args.json = Some(next()?),
            "--label" => args.label = next()?,
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if args.input.is_empty()
        || args.output.is_empty()
        || args.frames < 1
        || args.width <= 0
        || args.height <= 0
        || args.fps <= 0.0
    {
        return Err("--input-f32 --width --height --frames --fps --output required".into());
    }
    Ok(args)
}

fn parse_i64(value: &str, flag: &str) -> Result<i64, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn parse_f64(value: &str, flag: &str) -> Result<f64, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn print_usage() {
    println!(
        "twixt encode --input-f32 FILE --width W --height H --frames N \
         --fps FPS --output OUT.mp4 [--crf N] [--audio-source FILE] [--ffmpeg PATH] \
         [--repeat N] [--json FILE]"
    );
}

fn report_json(args: &Args, baseline_rss_mb: f64, runs: &[RunReport]) -> String {
    let mut seconds: Vec<f64> = runs.iter().map(|run| run.seconds).collect();
    seconds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if seconds.is_empty() {
        0.0
    } else if seconds.len() % 2 == 1 {
        seconds[seconds.len() / 2]
    } else {
        (seconds[seconds.len() / 2 - 1] + seconds[seconds.len() / 2]) / 2.0
    };
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-encode\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}, \"fps\": {:.6}}},\n",
        json_string(&args.input),
        args.width,
        args.height,
        args.frames,
        args.fps
    ));
    out.push_str(&format!(
        "  \"output\": {{\"path\": {}, {}, \"frames\": {}, \"bytes\": {}}},\n",
        json_string(&args.output),
        args.encoding.report_fields(),
        runs.first().map(|r| r.frames).unwrap_or(0),
        runs.first().map(|r| r.output_bytes).unwrap_or(0)
    ));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    out.push_str(&format!("  \"median_seconds\": {median:.6},\n"));
    out.push_str("  \"runs\": [\n");
    for (idx, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"run\": {}, \"seconds\": {:.6}, \"frames\": {}, \"output_bytes\": {}, \"rss_after_mb\": {:.1}, \"rss_peak_mb\": {:.1}}}",
            run.run,
            run.seconds,
            run.frames,
            run.output_bytes,
            run.rss_after_mb,
            run.rss_peak_mb
        ));
        if idx + 1 != runs.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_rgb24_truncates_and_clamps() {
        let frame = [-1.0, 0.0, 0.5, 1.0, 2.0, 0.25];
        let mut rgb = [0u8; 6];
        f32_to_rgb24_into(&frame, &mut rgb);
        assert_eq!(rgb, [0, 0, 127, 255, 255, 63]);
    }

    #[test]
    fn async_encoder_finishes_in_frame_order() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("ordered.mp4");
        let mut encoder = AsyncEncoder::new(
            8,
            8,
            4.0,
            H264Encoder::X264 { crf: 16 },
            output.to_str().unwrap(),
            None,
            "ffmpeg",
            2,
        )
        .unwrap();
        for (i, value) in [0u8, 64, 128, 255].into_iter().enumerate() {
            let frame = vec![value; 8 * 8 * 3];
            if i % 2 == 0 {
                encoder.write_rgb24_frame(&frame).unwrap();
            } else {
                encoder.write_owned_rgb24_frame(frame).unwrap();
            }
        }
        assert_eq!(encoder.finish().unwrap(), 4);
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(output)
            .args(["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        assert_eq!(decoded.stdout.len(), 4 * 8 * 8);
        let brightness: Vec<u32> = decoded
            .stdout
            .chunks_exact(8 * 8)
            .map(|frame| frame.iter().map(|&pixel| u32::from(pixel)).sum())
            .collect();
        assert!(
            brightness.windows(2).all(|pair| pair[0] < pair[1]),
            "{brightness:?}"
        );
    }

    #[test]
    fn async_write_returns_ffmpeg_error_and_preserves_existing_output() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("existing.mp4");
        fs::write(&output, b"original contents").unwrap();
        let mut encoder = AsyncEncoder::new(
            127,
            127,
            30.0,
            H264Encoder::X264 { crf: 16 },
            output.to_str().unwrap(),
            None,
            "ffmpeg",
            1,
        )
        .unwrap();
        let frame = vec![0; 127 * 127 * 3];
        let err = (0..600)
            .find_map(|_| encoder.write_rgb24_frame(&frame).err())
            .unwrap();
        assert!(
            err.contains("ffmpeg encode failed") && err.contains("not divisible by 2"),
            "{err}"
        );
        drop(encoder);
        assert_eq!(fs::read(output).unwrap(), b"original contents");
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    }

    #[test]
    fn short_audio_reports_muxed_frames_for_both_encoders() {
        let dir = tempfile::tempdir().unwrap();
        let audio = dir.path().join("short.wav");
        assert!(Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "sine=duration=0.5"])
            .arg(&audio)
            .status()
            .unwrap()
            .success());
        let audio = Some(audio.to_str().unwrap());
        let output = dir.path().join("short.mp4");
        let output = output.to_str().unwrap();
        let check_frames = |count| {
            let probe = crate::decode::probe("ffprobe", output).unwrap();
            assert_eq!(probe.nb_frames, Some(count as u64));
            assert!((1..600).contains(&count), "muxed {count} frames");
        };
        let frame_len = 96 * 96 * 3;
        let count = encode_frames_indexed(
            &vec![0.0; frame_len],
            &[0; 600],
            96,
            96,
            30.0,
            H264Encoder::X264 { crf: 16 },
            output,
            audio,
            "ffmpeg",
        )
        .unwrap();
        check_frames(count);
        let mut encoder = AsyncEncoder::new(
            96,
            96,
            30.0,
            H264Encoder::X264 { crf: 16 },
            output,
            audio,
            "ffmpeg",
            1,
        )
        .unwrap();
        let frame = vec![0; frame_len];
        for _ in 0..600 {
            encoder.write_rgb24_frame(&frame).unwrap();
        }
        check_frames(encoder.finish().unwrap());
    }
}

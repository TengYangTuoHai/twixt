use std::fs;
use std::io::{BufWriter, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread;
use std::time::Instant;

use crate::metrics;

#[derive(Debug)]
struct Args {
    input: String,
    width: i64,
    height: i64,
    frames: i64,
    fps: f64,
    crf: i64,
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
    frames: i64,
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
        encode_once(&args, &input, frame_len, None)?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        let output_bytes = fs::metadata(&args.output)
            .map_err(|e| format!("stat {}: {e}", args.output))?
            .len();
        runs.push(RunReport {
            run,
            seconds,
            frames: args.frames,
            output_bytes,
            rss_after_mb,
            rss_peak_mb,
        });
        println!(
            "run {run}: {:.4}s {} frames {:.1} MB peak_rss={:.1} MB",
            seconds,
            args.frames,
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
        crf,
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
    encode_once(&args, bytes, frame_len, None)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_frames_indexed(
    input: &[f32],
    indices: &[usize],
    width: i64,
    height: i64,
    fps: f64,
    crf: i64,
    output: &str,
    audio_source: Option<&str>,
    ffmpeg: &str,
) -> Result<(), String> {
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
        crf,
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

pub struct StreamEncoder {
    child: Option<Child>,
    writer: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<thread::JoinHandle<Vec<u8>>>,
    silent: String,
    output: String,
    audio_source: Option<String>,
    ffmpeg: String,
    rgb: Vec<u8>,
    frame_len: usize,
}

impl StreamEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: i64,
        height: i64,
        fps: f64,
        crf: i64,
        output: &str,
        audio_source: Option<&str>,
        ffmpeg: &str,
    ) -> Result<Self, String> {
        let silent = if audio_source.is_some() {
            format!("{output}.silent.mp4")
        } else {
            output.to_string()
        };
        let size = format!("{width}x{height}");
        let fps = format!("{fps}");
        let crf = crf.to_string();
        let mut child = Command::new(ffmpeg)
            .args([
                "-v",
                "error",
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
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                &crf,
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
                &silent,
            ])
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn {ffmpeg}: {e}"))?;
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
        let frame_len = (width * height * 3) as usize;
        Ok(Self {
            child: Some(child),
            writer: Some(BufWriter::with_capacity(8 * 1024 * 1024, stdin)),
            stderr_thread: Some(stderr_thread),
            silent,
            output: output.to_string(),
            audio_source: audio_source.map(str::to_string),
            ffmpeg: ffmpeg.to_string(),
            rgb: vec![0u8; frame_len],
            frame_len,
        })
    }

    pub fn write_frame(&mut self, frame: &[f32]) -> Result<(), String> {
        if frame.len() != self.frame_len {
            return Err(format!(
                "frame has {} values, expected {}",
                frame.len(),
                self.frame_len
            ));
        }
        for (dst, &value) in self.rgb.iter_mut().zip(frame) {
            *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
        }
        self.writer
            .as_mut()
            .ok_or_else(|| "encoder already finished".to_string())?
            .write_all(&self.rgb)
            .map_err(|e| format!("ffmpeg pipe write failed: {e}"))
    }

    pub fn finish(mut self) -> Result<(), String> {
        drop(self.writer.take());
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
                "ffmpeg encode failed ({status}): {}",
                String::from_utf8_lossy(&stderr)
            ));
        }
        if let Some(audio) = self.audio_source.as_deref() {
            let status = Command::new(&self.ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    &self.silent,
                    "-i",
                    audio,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    &self.output,
                ])
                .status()
                .map_err(|e| format!("spawn {} mux: {e}", self.ffmpeg))?;
            let _ = fs::remove_file(&self.silent);
            if !status.success() {
                return Err(format!("ffmpeg mux failed ({status})"));
            }
        }
        Ok(())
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
) -> Result<(), String> {
    let mut silent = args.output.clone();
    let has_audio = args.audio_source.is_some();
    if has_audio {
        silent = format!("{}.silent.mp4", args.output);
    }

    let size = format!("{}x{}", args.width, args.height);
    let fps = format!("{}", args.fps);
    let crf = args.crf.to_string();
    let mut child = Command::new(&args.ffmpeg)
        .args([
            "-v",
            "error",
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
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            &crf,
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
            &silent,
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", args.ffmpeg))?;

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

    let stdout = child
        .stdin
        .take()
        .ok_or_else(|| "ffmpeg stdin unavailable".to_string())?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, stdout);
    let mut rgb = vec![0u8; frame_len];
    let mut write_error = None;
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
        if let Err(err) = writer.write_all(&rgb) {
            write_error = Some(err.to_string());
            break;
        }
    }
    drop(writer);

    let status = child
        .wait()
        .map_err(|e| format!("wait {}: {e}", args.ffmpeg))?;
    let stderr = stderr_thread.join().unwrap_or_default();
    if let Some(err) = write_error {
        return Err(format!("ffmpeg pipe write failed: {err}"));
    }
    if !status.success() {
        return Err(format!(
            "ffmpeg encode failed ({status}): {}",
            String::from_utf8_lossy(&stderr)
                .chars()
                .rev()
                .take(2000)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        ));
    }

    if let Some(audio) = args.audio_source.as_deref() {
        let status = Command::new(&args.ffmpeg)
            .args([
                "-v",
                "error",
                "-y",
                "-i",
                &silent,
                "-i",
                audio,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                &args.output,
            ])
            .status()
            .map_err(|e| format!("spawn {} mux: {e}", args.ffmpeg))?;
        let _ = fs::remove_file(&silent);
        if !status.success() {
            return Err(format!("ffmpeg mux failed ({status})"));
        }
    }
    Ok(())
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        width: 0,
        height: 0,
        frames: 0,
        fps: 0.0,
        crf: 16,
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
            "--crf" => args.crf = parse_i64(&next()?, flag)?,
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
        "enhance-engine encode --input-f32 FILE --width W --height H --frames N \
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
        "  \"output\": {{\"path\": {}, \"crf\": {}, \"bytes\": {}}},\n",
        json_string(&args.output),
        args.crf,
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

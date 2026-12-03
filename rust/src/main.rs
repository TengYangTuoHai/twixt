// `pipeline` 只在 `upscale` 和 `resize` 同时开启时编译，它调用的编解码辅助函数
// 在默认 feature 下没有调用方。这里按 feature 放宽 `dead_code`，而不是把实现删掉：
// 这些函数正是完整链路要用的代码。
#![cfg_attr(not(all(feature = "upscale", feature = "resize")), allow(dead_code))]

mod decode;
mod encode;
#[cfg(feature = "upscale")]
mod gpu_stats;
#[cfg(feature = "upscale")]
mod interp;
mod metrics;
#[cfg(all(feature = "upscale", feature = "resize"))]
mod pipeline;
#[cfg(feature = "resize")]
mod post;
#[cfg(feature = "server")]
mod server;
#[cfg(feature = "upscale")]
mod upscale;

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use decode::{DecodeOptions, Mode};

const VERSION: &str = concat!(env!("CARGO_PKG_NAME"), " ", env!("CARGO_PKG_VERSION"));
const USAGE: &str = concat!(
    env!("CARGO_PKG_NAME"), " ", env!("CARGO_PKG_VERSION"), "

Usage:
  twixt decode --input FILE [options]
  twixt upscale --input-f32 FILE --width W --height H --frames N --model WEIGHTS.pt [options]
  twixt resize --input-f32 FILE --src-width W --src-height H --width W2 --height H2 --frames N [options]
  twixt blend --original-f32 FILE --enhanced-f32 FILE --width W --height H --frames N [options]
  twixt post --original-f32 FILE --enhanced-f32 FILE --src-width W --src-height H --enhanced-width W2 --enhanced-height H2 --width W3 --height H3 --frames N [options]
  twixt interp --input-f32 FILE --width W --height H --frames N --multiplier M (--model WEIGHTS.pt | --jit MODULE.pt) [options]
  twixt encode --input-f32 FILE --width W --height H --frames N --fps FPS --output OUT.mp4 [options]
  twixt chain --input VIDEO --output OUT.mp4 --width W --height H --upscale-model WEIGHTS.pt --interp-model WEIGHTS.pt [options]
  twixt serve --upscale-model WEIGHTS.pt --interp-model WEIGHTS.pt [--bind 127.0.0.1:8080] [--gpu 0|0,1,...]

Options:
  --input, -i FILE       input video
  --limit-frames N       decode at most N frames (0 = all, default 0)
  --repeat N             run decode N times (default 1)
  --mode retain|stream   retain all f32 frames (original behaviour) or stream them
  --threads N            FFmpeg decoder threads (default: FFmpeg auto)
  --workers N            conversion threads (0 = min(available CPUs, 8))
  --json FILE            write JSON report
  --dump-f32 FILE        write retained frames as raw little-endian f32
  --hash                 compute an FNV-1a hash of the f32 frames
  --label STR            label in the report
  --ffmpeg PATH          ffmpeg binary (default: ffmpeg)
  --ffprobe PATH         ffprobe binary (default: ffprobe)
");

#[derive(Debug)]
struct Args {
    input: String,
    limit_frames: usize,
    repeat: usize,
    mode: Mode,
    threads: Option<usize>,
    workers: usize,
    json: Option<String>,
    dump_f32: Option<String>,
    hash: bool,
    label: String,
    ffmpeg: String,
    ffprobe: String,
}

#[derive(Debug)]
struct RunReport {
    run: usize,
    seconds: f64,
    frames: usize,
    values: u64,
    bytes: u64,
    rss_after_mb: f64,
    rss_peak_mb: f64,
    ffmpeg_peak_mb: f64,
    total_peak_mb: f64,
    hash: Option<u64>,
    spawn_seconds: f64,
    read_seconds: f64,
    convert_seconds: f64,
    wait_seconds: f64,
}

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let result = match argv.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!("{VERSION}");
            Ok(())
        }
        Some("decode") => run_decode(&argv[1..]),
        Some("upscale") => run_upscale(&argv[1..]),
        Some("resize") => run_resize(&argv[1..]),
        Some("blend") => run_blend(&argv[1..]),
        Some("post") => run_post(&argv[1..]),
        Some("interp") => run_interp(&argv[1..]),
        Some("encode") => encode::run_cli(&argv[1..]),
        Some("chain") => run_chain(&argv[1..]),
        #[cfg(feature = "server")]
        Some("serve") => server::run_cli(&argv[1..]),
        #[cfg(not(feature = "server"))]
        Some("serve") => Err("HTTP server requires a build with --features server".into()),
        Some("-h" | "--help" | "help") => {
            print!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command {other:?}\n\n{USAGE}")),
        None => Err(USAGE.to_string()),
    };
    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(2);
    }
}

fn run_upscale(argv: &[String]) -> Result<(), String> {
    #[cfg(feature = "upscale")]
    {
        upscale::run_cli(argv)
    }
    #[cfg(not(feature = "upscale"))]
    {
        let _ = argv;
        Err("built without the `upscale` feature; rebuild with --features upscale".to_string())
    }
}

fn run_resize(argv: &[String]) -> Result<(), String> {
    #[cfg(feature = "resize")]
    {
        post::run_resize_cli(argv)
    }
    #[cfg(not(feature = "resize"))]
    {
        let _ = argv;
        Err("built without the `resize` feature; rebuild with --features resize".to_string())
    }
}

fn run_blend(argv: &[String]) -> Result<(), String> {
    #[cfg(feature = "resize")]
    {
        post::run_blend_cli(argv)
    }
    #[cfg(not(feature = "resize"))]
    {
        let _ = argv;
        Err("built without the `resize` feature; rebuild with --features resize".to_string())
    }
}

fn run_post(argv: &[String]) -> Result<(), String> {
    #[cfg(feature = "resize")]
    {
        post::run_post_cli(argv)
    }
    #[cfg(not(feature = "resize"))]
    {
        let _ = argv;
        Err("built without the `resize` feature; rebuild with --features resize".to_string())
    }
}

fn run_interp(argv: &[String]) -> Result<(), String> {
    #[cfg(feature = "upscale")]
    {
        interp::run_cli(argv)
    }
    #[cfg(not(feature = "upscale"))]
    {
        let _ = argv;
        Err("built without the `upscale` feature; rebuild with --features upscale".to_string())
    }
}

fn run_chain(argv: &[String]) -> Result<(), String> {
    #[cfg(all(feature = "upscale", feature = "resize"))]
    {
        pipeline::run_cli(argv)
    }
    #[cfg(not(all(feature = "upscale", feature = "resize")))]
    {
        let _ = argv;
        Err("built without the `upscale`/`resize` features; rebuild with --features \"upscale resize\""
            .to_string())
    }
}

fn run_decode(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv.iter().cloned())?;
    let info = decode::probe(&args.ffprobe, &args.input)?;
    let baseline_rss_mb = metrics::read_status().0;

    println!(
        "input: {}x{} frames={} fps={:.6} pix_fmt={} codec={}",
        info.width,
        info.height,
        info.nb_frames
            .map(|n| n.to_string())
            .unwrap_or_else(|| "?".to_string()),
        info.fps,
        info.pix_fmt,
        info.codec
    );

    let opts = DecodeOptions {
        ffmpeg: &args.ffmpeg,
        input: &args.input,
        width: info.width,
        height: info.height,
        expected_frames: info.nb_frames.map(|n| n as usize),
        limit_frames: args.limit_frames,
        threads: args.threads,
        workers: effective_workers(args.workers),
        mode: args.mode,
        hash: args.hash,
    };

    let mut runs = Vec::with_capacity(args.repeat);
    for run in 1..=args.repeat {
        metrics::reset_peak_rss();
        let started = Instant::now();
        let result = decode::decode(&opts)?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        let total_peak_mb = rss_peak_mb + result.ffmpeg_peak_mb;

        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                let data = result
                    .data
                    .as_deref()
                    .ok_or("--dump-f32 requires --mode retain")?;
                decode::write_f32(path, data)?;
            }
        }

        let bytes = result.values.saturating_mul(4);
        let report = RunReport {
            run,
            seconds,
            frames: result.frames,
            values: result.values,
            bytes,
            rss_after_mb,
            rss_peak_mb,
            ffmpeg_peak_mb: result.ffmpeg_peak_mb,
            total_peak_mb,
            hash: result.hash,
            spawn_seconds: result.spawn_seconds,
            read_seconds: result.read_seconds,
            convert_seconds: result.convert_seconds,
            wait_seconds: result.wait_seconds,
        };
        println!(
            "run {run}: {:.4}s {} frames {:.1} Mf32/s peak={:.1} MB (rust {:.1} + ffmpeg {:.1}) [spawn {:.3} read {:.3} convert {:.3} wait {:.3}]{}",
            report.seconds,
            report.frames,
            (report.values as f64 / 1e6) / report.seconds,
            report.total_peak_mb,
            report.rss_peak_mb,
            report.ffmpeg_peak_mb,
            report.spawn_seconds,
            report.read_seconds,
            report.convert_seconds,
            report.wait_seconds,
            report
                .hash
                .map(|h| format!(" fnv1a={h:016x}"))
                .unwrap_or_default()
        );
        runs.push(report);
    }

    let json = report_json(&args, &info, baseline_rss_mb, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn parse_args(mut argv: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        limit_frames: 0,
        repeat: 1,
        mode: Mode::Retain,
        threads: None,
        workers: 0,
        json: None,
        dump_f32: None,
        hash: false,
        label: String::new(),
        ffmpeg: "ffmpeg".to_string(),
        ffprobe: "ffprobe".to_string(),
    };

    while let Some(flag) = argv.next() {
        let mut value = || {
            argv.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--input" | "-i" => args.input = value()?,
            "--limit-frames" => args.limit_frames = parse_usize(&value()?, &flag)?,
            "--repeat" => args.repeat = parse_usize(&value()?, &flag)?.max(1),
            "--mode" => {
                args.mode = match value()?.as_str() {
                    "retain" => Mode::Retain,
                    "stream" => Mode::Stream,
                    other => return Err(format!("invalid --mode {other:?} (retain|stream)")),
                }
            }
            "--threads" => args.threads = Some(parse_usize(&value()?, &flag)?.max(1)),
            "--workers" => args.workers = parse_usize(&value()?, &flag)?,
            "--json" => args.json = Some(value()?),
            "--dump-f32" => args.dump_f32 = Some(value()?),
            "--hash" => args.hash = true,
            "--label" => args.label = value()?,
            "--ffmpeg" => args.ffmpeg = value()?,
            "--ffprobe" => args.ffprobe = value()?,
            "-h" | "--help" => {
                print!("{USAGE}");
                process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}\n\n{USAGE}")),
        }
    }

    if args.input.is_empty() {
        return Err(format!("--input is required\n\n{USAGE}"));
    }
    Ok(args)
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn effective_workers(workers: usize) -> usize {
    if workers > 0 {
        return workers;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
}

fn report_json(
    args: &Args,
    info: &decode::VideoInfo,
    baseline_rss_mb: f64,
    runs: &[RunReport],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!("  \"mode\": \"{}\",\n", args.mode.as_str()));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"codec\": {}, \"width\": {}, \"height\": {}, \"fps\": {:.9}, \"nb_frames\": {}, \"duration\": {}, \"pix_fmt\": {}}},\n",
        json_string(&args.input),
        json_string(&info.codec),
        info.width,
        info.height,
        info.fps,
        info.nb_frames
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string()),
        info.duration
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "null".to_string()),
        json_string(&info.pix_fmt)
    ));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    out.push_str("  \"runs\": [\n");
    for (idx, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"run\": {}, \"seconds\": {:.6}, \"frames\": {}, \"values\": {}, \"bytes\": {}, \"rss_after_mb\": {:.1}, \"rss_peak_mb\": {:.1}, \"ffmpeg_peak_rss_mb\": {:.1}, \"total_peak_rss_mb\": {:.1}, \"spawn_seconds\": {:.6}, \"read_seconds\": {:.6}, \"convert_seconds\": {:.6}, \"wait_seconds\": {:.6}, \"fnv1a\": {}}}",
            run.run,
            run.seconds,
            run.frames,
            run.values,
            run.bytes,
            run.rss_after_mb,
            run.rss_peak_mb,
            run.ffmpeg_peak_mb,
            run.total_peak_mb,
            run.spawn_seconds,
            run.read_seconds,
            run.convert_seconds,
            run.wait_seconds,
            run.hash
                .map(|v| format!("\"{v:016x}\""))
                .unwrap_or_else(|| "null".to_string())
        ));
        if idx + 1 != runs.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");

    let mut seconds: Vec<f64> = runs.iter().map(|r| r.seconds).collect();
    seconds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = seconds.first().copied().unwrap_or(0.0);
    let max = seconds.last().copied().unwrap_or(0.0);
    let median = if seconds.is_empty() {
        0.0
    } else if seconds.len() % 2 == 1 {
        seconds[seconds.len() / 2]
    } else {
        (seconds[seconds.len() / 2 - 1] + seconds[seconds.len() / 2]) / 2.0
    };
    let total_seconds: f64 = seconds.iter().sum();
    out.push_str(&format!(
        "  \"total_seconds\": {total_seconds:.6}, \"min_seconds\": {min:.6}, \"median_seconds\": {median:.6}, \"max_seconds\": {max:.6}\n"
    ));
    out.push_str("}\n");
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

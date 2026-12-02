use std::fs;
use std::io::{self, Write};
use std::thread;
use std::time::Instant;

use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

use crate::metrics;

const LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32) / 255.0;
        i += 1;
    }
    table
};

#[derive(Debug)]
struct RunReport {
    run: usize,
    seconds: f64,
    frames: usize,
    values: u64,
    rss_after_mb: f64,
    rss_peak_mb: f64,
}

#[derive(Debug)]
struct ResizeArgs {
    input: String,
    src_width: usize,
    src_height: usize,
    width: usize,
    height: usize,
    frames: usize,
    repeat: usize,
    workers: usize,
    json: Option<String>,
    dump_f32: Option<String>,
    label: String,
}

#[derive(Debug)]
struct BlendArgs {
    original: String,
    enhanced: String,
    src_width: usize,
    src_height: usize,
    width: usize,
    height: usize,
    frames: usize,
    factor: f32,
    repeat: usize,
    workers: usize,
    json: Option<String>,
    dump_f32: Option<String>,
    label: String,
}

#[derive(Debug)]
struct PostArgs {
    original: String,
    enhanced: String,
    src_width: usize,
    src_height: usize,
    enhanced_width: usize,
    enhanced_height: usize,
    width: usize,
    height: usize,
    frames: usize,
    factor: f32,
    repeat: usize,
    workers: usize,
    json: Option<String>,
    dump_f32: Option<String>,
    label: String,
}

pub fn run_resize_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_resize_args(argv)?;
    let in_len = args
        .src_width
        .checked_mul(args.src_height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("source size overflow")?;
    let out_len = args
        .width
        .checked_mul(args.height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("output size overflow")?;
    let input = read_f32(&args.input, args.frames * in_len)?;
    let baseline_rss = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);

    for run in 1..=args.repeat {
        metrics::reset_peak_rss();
        let started = Instant::now();
        let out = resize_frames(
            &input,
            args.frames,
            args.src_width,
            args.src_height,
            args.width,
            args.height,
            args.workers,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                write_f32(path, &out)?;
            }
        }
        let report = RunReport {
            run,
            seconds,
            frames: args.frames,
            values: out.len() as u64,
            rss_after_mb,
            rss_peak_mb,
        };
        println!(
            "run {run}: {:.4}s {} frames peak_rss={:.1} MB",
            report.seconds, report.frames, report.rss_peak_mb
        );
        runs.push(report);
    }

    let json = resize_json(&args, out_len, baseline_rss, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

pub fn run_blend_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_blend_args(argv)?;
    let src_len = args
        .src_width
        .checked_mul(args.src_height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("source size overflow")?;
    let out_len = args
        .width
        .checked_mul(args.height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("output size overflow")?;
    let original = read_f32(&args.original, args.frames * src_len)?;
    let enhanced = read_f32(&args.enhanced, args.frames * out_len)?;
    let baseline_rss = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);

    for run in 1..=args.repeat {
        metrics::reset_peak_rss();
        let started = Instant::now();
        let out = blend_frames(
            &original,
            &enhanced,
            args.frames,
            args.src_width,
            args.src_height,
            args.width,
            args.height,
            args.factor,
            args.workers,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                write_f32(path, &out)?;
            }
        }
        let report = RunReport {
            run,
            seconds,
            frames: args.frames,
            values: out.len() as u64,
            rss_after_mb,
            rss_peak_mb,
        };
        println!(
            "run {run}: {:.4}s {} frames peak_rss={:.1} MB",
            report.seconds, report.frames, report.rss_peak_mb
        );
        runs.push(report);
    }

    let json = blend_json(&args, out_len, baseline_rss, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

pub fn run_post_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_post_args(argv)?;
    let src_len = args.src_width * args.src_height * 3;
    let enh_src_len = args.enhanced_width * args.enhanced_height * 3;
    let out_len = args.width * args.height * 3;
    let original = read_f32(&args.original, args.frames * src_len)?;
    let enhanced = read_f32(&args.enhanced, args.frames * enh_src_len)?;
    let baseline_rss = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);

    for run in 1..=args.repeat {
        metrics::reset_peak_rss();
        let started = Instant::now();
        let out = post_frames(
            &original,
            &enhanced,
            args.frames,
            args.src_width,
            args.src_height,
            args.enhanced_width,
            args.enhanced_height,
            args.width,
            args.height,
            args.factor,
            args.workers,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                write_f32(path, &out)?;
            }
        }
        let report = RunReport {
            run,
            seconds,
            frames: args.frames,
            values: out.len() as u64,
            rss_after_mb,
            rss_peak_mb,
        };
        println!(
            "run {run}: {:.4}s {} frames peak_rss={:.1} MB",
            report.seconds, report.frames, report.rss_peak_mb
        );
        runs.push(report);
    }

    let json = post_json(&args, out_len, baseline_rss, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn resize_frames(
    input: &[f32],
    frames: usize,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    workers: usize,
) -> Result<Vec<f32>, String> {
    let in_len = src_w * src_h * 3;
    let out_len = dst_w * dst_h * 3;
    let mut out = vec![0f32; frames * out_len];
    let workers = workers.max(1).min(frames);
    let base = frames / workers;
    let extra = frames % workers;
    let mut start = 0usize;
    let mut out_rest = out.as_mut_slice();
    thread::scope(|scope| {
        for worker in 0..workers {
            let count = base + usize::from(worker < extra);
            if count == 0 {
                continue;
            }
            let (out_chunk, rest) = out_rest.split_at_mut(count * out_len);
            out_rest = rest;
            let in_start = start * in_len;
            let in_chunk = &input[in_start..in_start + count * in_len];
            scope.spawn(move || {
                let mut resizer = Resizer::new();
                let options = resize_options();
                let mut src_u8 = vec![0u8; in_len];
                let mut dst_u8 = vec![0u8; out_len];
                for frame in 0..count {
                    let src = &in_chunk[frame * in_len..(frame + 1) * in_len];
                    for (dst, &value) in src_u8.iter_mut().zip(src) {
                        *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
                    }
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut src_u8,
                        &mut dst_u8,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                    );
                    let dst = &mut out_chunk[frame * out_len..(frame + 1) * out_len];
                    for (dst, &src) in dst.iter_mut().zip(dst_u8.iter()) {
                        *dst = LUT[src as usize];
                    }
                }
            });
            start += count;
        }
    });
    Ok(out)
}

fn blend_frames(
    original: &[f32],
    enhanced: &[f32],
    frames: usize,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    factor: f32,
    workers: usize,
) -> Result<Vec<f32>, String> {
    let src_len = src_w * src_h * 3;
    let out_len = dst_w * dst_h * 3;
    let mut out = vec![0f32; frames * out_len];
    let workers = workers.max(1).min(frames);
    let base = frames / workers;
    let extra = frames % workers;
    let mut start = 0usize;
    let mut out_rest = out.as_mut_slice();
    thread::scope(|scope| {
        for worker in 0..workers {
            let count = base + usize::from(worker < extra);
            if count == 0 {
                continue;
            }
            let (out_chunk, rest) = out_rest.split_at_mut(count * out_len);
            out_rest = rest;
            let src_start = start * src_len;
            let src_chunk = &original[src_start..src_start + count * src_len];
            let enh_start = start * out_len;
            let enh_chunk = &enhanced[enh_start..enh_start + count * out_len];
            scope.spawn(move || {
                let mut resizer = Resizer::new();
                let options = resize_options();
                let mut src_u8 = vec![0u8; src_len];
                let mut dst_u8 = vec![0u8; out_len];
                for frame in 0..count {
                    let src = &src_chunk[frame * src_len..(frame + 1) * src_len];
                    for (dst, &value) in src_u8.iter_mut().zip(src) {
                        *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
                    }
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut src_u8,
                        &mut dst_u8,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                    );
                    let enh = &enh_chunk[frame * out_len..(frame + 1) * out_len];
                    let dst = &mut out_chunk[frame * out_len..(frame + 1) * out_len];
                    for ((dst, &orig), &enh) in dst.iter_mut().zip(dst_u8.iter()).zip(enh) {
                        *dst = (LUT[orig as usize] * (1.0 - factor) + enh * factor).clamp(0.0, 1.0);
                    }
                }
            });
            start += count;
        }
    });
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn post_frames(
    original: &[f32],
    enhanced: &[f32],
    frames: usize,
    src_w: usize,
    src_h: usize,
    enh_w: usize,
    enh_h: usize,
    dst_w: usize,
    dst_h: usize,
    factor: f32,
    workers: usize,
) -> Result<Vec<f32>, String> {
    let src_len = src_w * src_h * 3;
    let enh_src_len = enh_w * enh_h * 3;
    let out_len = dst_w * dst_h * 3;
    let mut out = vec![0f32; frames * out_len];
    let workers = workers.max(1).min(frames);
    let base = frames / workers;
    let extra = frames % workers;
    let mut start = 0usize;
    let mut out_rest = out.as_mut_slice();
    thread::scope(|scope| {
        for worker in 0..workers {
            let count = base + usize::from(worker < extra);
            if count == 0 {
                continue;
            }
            let (out_chunk, rest) = out_rest.split_at_mut(count * out_len);
            out_rest = rest;
            let src_start = start * src_len;
            let src_chunk = &original[src_start..src_start + count * src_len];
            let enh_start = start * enh_src_len;
            let enh_chunk = &enhanced[enh_start..enh_start + count * enh_src_len];
            scope.spawn(move || {
                let mut resizer = Resizer::new();
                let options = resize_options();
                let mut src_u8 = vec![0u8; src_len];
                let mut enh_u8 = vec![0u8; enh_src_len];
                let mut dst_src_u8 = vec![0u8; out_len];
                let mut dst_enh_u8 = vec![0u8; out_len];
                for frame in 0..count {
                    let src = &src_chunk[frame * src_len..(frame + 1) * src_len];
                    let enh = &enh_chunk[frame * enh_src_len..(frame + 1) * enh_src_len];
                    for (dst, &value) in src_u8.iter_mut().zip(src) {
                        *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
                    }
                    for (dst, &value) in enh_u8.iter_mut().zip(enh) {
                        *dst = (value * 255.0).clamp(0.0, 255.0) as u8;
                    }
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut src_u8,
                        &mut dst_src_u8,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                    );
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut enh_u8,
                        &mut dst_enh_u8,
                        enh_w,
                        enh_h,
                        dst_w,
                        dst_h,
                    );
                    let dst = &mut out_chunk[frame * out_len..(frame + 1) * out_len];
                    for ((dst, &orig), &enh) in
                        dst.iter_mut().zip(dst_src_u8.iter()).zip(dst_enh_u8.iter())
                    {
                        *dst = (LUT[orig as usize] * (1.0 - factor) + LUT[enh as usize] * factor)
                            .clamp(0.0, 1.0);
                    }
                }
            });
            start += count;
        }
    });
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn post_rgb24_frames(
    original: &[u8],
    enhanced: &[u8],
    frames: usize,
    src_w: usize,
    src_h: usize,
    enh_w: usize,
    enh_h: usize,
    dst_w: usize,
    dst_h: usize,
    factor: f32,
    workers: usize,
) -> Result<Vec<f32>, String> {
    let src_len = src_w * src_h * 3;
    let enh_src_len = enh_w * enh_h * 3;
    let out_len = dst_w * dst_h * 3;
    let expected_src = frames
        .checked_mul(src_len)
        .ok_or_else(|| "RGB24 source size overflow".to_string())?;
    let expected_enh = frames
        .checked_mul(enh_src_len)
        .ok_or_else(|| "RGB24 enhanced size overflow".to_string())?;
    if original.len() != expected_src {
        return Err(format!(
            "RGB24 source has {} bytes, expected {expected_src}",
            original.len()
        ));
    }
    if enhanced.len() != expected_enh {
        return Err(format!(
            "RGB24 enhanced has {} bytes, expected {expected_enh}",
            enhanced.len()
        ));
    }
    let mut out = vec![0f32; frames * out_len];
    let workers = workers.max(1).min(frames);
    let base = frames / workers;
    let extra = frames % workers;
    let mut start = 0usize;
    let mut out_rest = out.as_mut_slice();
    thread::scope(|scope| {
        for worker in 0..workers {
            let count = base + usize::from(worker < extra);
            if count == 0 {
                continue;
            }
            let (out_chunk, rest) = out_rest.split_at_mut(count * out_len);
            out_rest = rest;
            let src_start = start * src_len;
            let src_chunk = &original[src_start..src_start + count * src_len];
            let enh_start = start * enh_src_len;
            let enh_chunk = &enhanced[enh_start..enh_start + count * enh_src_len];
            scope.spawn(move || {
                let mut resizer = Resizer::new();
                let options = resize_options();
                let mut src_u8 = vec![0u8; src_len];
                let mut enh_u8 = vec![0u8; enh_src_len];
                let mut dst_src_u8 = vec![0u8; out_len];
                let mut dst_enh_u8 = vec![0u8; out_len];
                for frame in 0..count {
                    let src = &src_chunk[frame * src_len..(frame + 1) * src_len];
                    let enh = &enh_chunk[frame * enh_src_len..(frame + 1) * enh_src_len];
                    src_u8.copy_from_slice(src);
                    enh_u8.copy_from_slice(enh);
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut src_u8,
                        &mut dst_src_u8,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                    );
                    resize_u8(
                        &mut resizer,
                        &options,
                        &mut enh_u8,
                        &mut dst_enh_u8,
                        enh_w,
                        enh_h,
                        dst_w,
                        dst_h,
                    );
                    let dst = &mut out_chunk[frame * out_len..(frame + 1) * out_len];
                    for ((dst, &orig), &enh) in
                        dst.iter_mut().zip(dst_src_u8.iter()).zip(dst_enh_u8.iter())
                    {
                        *dst = (LUT[orig as usize] * (1.0 - factor) + LUT[enh as usize] * factor)
                            .clamp(0.0, 1.0);
                    }
                }
            });
            start += count;
        }
    });
    Ok(out)
}

fn resize_options() -> ResizeOptions {
    ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
}

#[allow(clippy::too_many_arguments)]
fn resize_u8(
    resizer: &mut Resizer,
    options: &ResizeOptions,
    src: &mut [u8],
    dst: &mut [u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) {
    {
        let src_img =
            Image::from_slice_u8(src_w as u32, src_h as u32, src, PixelType::U8x3).unwrap();
        let mut dst_img =
            Image::from_slice_u8(dst_w as u32, dst_h as u32, dst, PixelType::U8x3).unwrap();
        resizer
            .resize(&src_img, &mut dst_img, Some(options))
            .unwrap();
    }
}

fn read_f32(path: &str, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{path}: size is not a multiple of 4"));
    }
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if values.len() != expected {
        return Err(format!(
            "{path}: {} values, expected {expected}",
            values.len()
        ));
    }
    Ok(values)
}

fn write_f32(path: &str, values: &[f32]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let mut writer = io::BufWriter::with_capacity(8 * 1024 * 1024, file);
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
    writer
        .write_all(bytes)
        .map_err(|e| format!("write {path}: {e}"))?;
    writer.flush().map_err(|e| format!("flush {path}: {e}"))
}

fn parse_resize_args(argv: &[String]) -> Result<ResizeArgs, String> {
    let mut args = ResizeArgs {
        input: String::new(),
        src_width: 0,
        src_height: 0,
        width: 0,
        height: 0,
        frames: 0,
        repeat: 1,
        workers: default_workers(),
        json: None,
        dump_f32: None,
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
            "--src-width" => args.src_width = parse_usize(&next()?, flag)?,
            "--src-height" => args.src_height = parse_usize(&next()?, flag)?,
            "--width" => args.width = parse_usize(&next()?, flag)?,
            "--height" => args.height = parse_usize(&next()?, flag)?,
            "--frames" => args.frames = parse_usize(&next()?, flag)?,
            "--repeat" => args.repeat = parse_usize(&next()?, flag)?.max(1),
            "--workers" | "--threads" => args.workers = parse_usize(&next()?, flag)?.max(1),
            "--json" => args.json = Some(next()?),
            "--dump-f32" => args.dump_f32 = Some(next()?),
            "--label" => args.label = next()?,
            "-h" | "--help" => {
                print_resize_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if args.input.is_empty() || args.frames == 0 || args.width == 0 || args.height == 0 {
        return Err(
            "--input-f32 --src-width --src-height --width --height --frames are required".into(),
        );
    }
    Ok(args)
}

fn parse_blend_args(argv: &[String]) -> Result<BlendArgs, String> {
    let mut args = BlendArgs {
        original: String::new(),
        enhanced: String::new(),
        src_width: 0,
        src_height: 0,
        width: 0,
        height: 0,
        frames: 0,
        factor: 0.5,
        repeat: 1,
        workers: default_workers(),
        json: None,
        dump_f32: None,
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
            "--original-f32" => args.original = next()?,
            "--enhanced-f32" => args.enhanced = next()?,
            "--src-width" => args.src_width = parse_usize(&next()?, flag)?,
            "--src-height" => args.src_height = parse_usize(&next()?, flag)?,
            "--width" => args.width = parse_usize(&next()?, flag)?,
            "--height" => args.height = parse_usize(&next()?, flag)?,
            "--frames" => args.frames = parse_usize(&next()?, flag)?,
            "--factor" => args.factor = next()?.parse().map_err(|_| "invalid --factor")?,
            "--repeat" => args.repeat = parse_usize(&next()?, flag)?.max(1),
            "--workers" | "--threads" => args.workers = parse_usize(&next()?, flag)?.max(1),
            "--json" => args.json = Some(next()?),
            "--dump-f32" => args.dump_f32 = Some(next()?),
            "--label" => args.label = next()?,
            "-h" | "--help" => {
                print_blend_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if args.original.is_empty()
        || args.enhanced.is_empty()
        || args.frames == 0
        || args.width == 0
        || args.height == 0
    {
        return Err("--original-f32 --enhanced-f32 --src-width --src-height --width --height --frames are required".into());
    }
    Ok(args)
}

fn parse_post_args(argv: &[String]) -> Result<PostArgs, String> {
    let mut args = PostArgs {
        original: String::new(),
        enhanced: String::new(),
        src_width: 0,
        src_height: 0,
        enhanced_width: 0,
        enhanced_height: 0,
        width: 0,
        height: 0,
        frames: 0,
        factor: 0.5,
        repeat: 1,
        workers: default_workers(),
        json: None,
        dump_f32: None,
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
            "--original-f32" => args.original = next()?,
            "--enhanced-f32" => args.enhanced = next()?,
            "--src-width" => args.src_width = parse_usize(&next()?, flag)?,
            "--src-height" => args.src_height = parse_usize(&next()?, flag)?,
            "--enhanced-width" => args.enhanced_width = parse_usize(&next()?, flag)?,
            "--enhanced-height" => args.enhanced_height = parse_usize(&next()?, flag)?,
            "--width" => args.width = parse_usize(&next()?, flag)?,
            "--height" => args.height = parse_usize(&next()?, flag)?,
            "--frames" => args.frames = parse_usize(&next()?, flag)?,
            "--factor" => args.factor = next()?.parse().map_err(|_| "invalid --factor")?,
            "--repeat" => args.repeat = parse_usize(&next()?, flag)?.max(1),
            "--workers" | "--threads" => args.workers = parse_usize(&next()?, flag)?.max(1),
            "--json" => args.json = Some(next()?),
            "--dump-f32" => args.dump_f32 = Some(next()?),
            "--label" => args.label = next()?,
            "-h" | "--help" => {
                print_post_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if args.original.is_empty()
        || args.enhanced.is_empty()
        || args.frames == 0
        || args.width == 0
        || args.height == 0
        || args.enhanced_width == 0
        || args.enhanced_height == 0
    {
        return Err("--original-f32 --enhanced-f32 --src-width --src-height --enhanced-width --enhanced-height --width --height --frames are required".into());
    }
    Ok(args)
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
}

fn print_resize_usage() {
    println!(
        "enhance-engine resize --input-f32 FILE --src-width W --src-height H \
         --width W2 --height H2 --frames N [--repeat N] [--workers N] [--json FILE] [--dump-f32 FILE]"
    );
}

fn print_blend_usage() {
    println!(
        "enhance-engine blend --original-f32 FILE --enhanced-f32 FILE \
         --src-width W --src-height H --width W2 --height H2 --frames N [--factor F] [--repeat N] [--workers N]"
    );
}

fn print_post_usage() {
    println!(
        "enhance-engine post --original-f32 FILE --enhanced-f32 FILE \
         --src-width W --src-height H --enhanced-width W2 --enhanced-height H2 \
         --width W3 --height H3 --frames N [--factor F] [--repeat N] [--workers N]"
    );
}

fn resize_json(
    args: &ResizeArgs,
    out_len: usize,
    baseline_rss_mb: f64,
    runs: &[RunReport],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-resize\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}}},\n",
        json_string(&args.input),
        args.src_width,
        args.src_height,
        args.frames
    ));
    out.push_str(&format!(
        "  \"output\": {{\"width\": {}, \"height\": {}, \"values\": {}}},\n",
        args.width, args.height, out_len
    ));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    push_runs(&mut out, runs);
    out.push_str("}\n");
    out
}

fn blend_json(
    args: &BlendArgs,
    out_len: usize,
    baseline_rss_mb: f64,
    runs: &[RunReport],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-blend\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"original\": {}, \"enhanced\": {}, \"width\": {}, \"height\": {}, \"frames\": {}, \"factor\": {}}},\n",
        json_string(&args.original),
        json_string(&args.enhanced),
        args.src_width,
        args.src_height,
        args.frames,
        args.factor
    ));
    out.push_str(&format!(
        "  \"output\": {{\"width\": {}, \"height\": {}, \"values\": {}}},\n",
        args.width, args.height, out_len
    ));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    push_runs(&mut out, runs);
    out.push_str("}\n");
    out
}

fn post_json(args: &PostArgs, out_len: usize, baseline_rss_mb: f64, runs: &[RunReport]) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-post\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"original\": {}, \"enhanced\": {}, \"src_width\": {}, \"src_height\": {}, \"enhanced_width\": {}, \"enhanced_height\": {}, \"frames\": {}, \"factor\": {}}},\n",
        json_string(&args.original),
        json_string(&args.enhanced),
        args.src_width,
        args.src_height,
        args.enhanced_width,
        args.enhanced_height,
        args.frames,
        args.factor
    ));
    out.push_str(&format!(
        "  \"output\": {{\"width\": {}, \"height\": {}, \"values\": {}}},\n",
        args.width, args.height, out_len
    ));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    push_runs(&mut out, runs);
    out.push_str("}\n");
    out
}

fn push_runs(out: &mut String, runs: &[RunReport]) {
    out.push_str("  \"runs\": [\n");
    for (idx, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"run\": {}, \"seconds\": {:.6}, \"frames\": {}, \"values\": {}, \"rss_after_mb\": {:.1}, \"rss_peak_mb\": {:.1}}}",
            run.run, run.seconds, run.frames, run.values, run.rss_after_mb, run.rss_peak_mb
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
    out.push_str(&format!(
        "  \"min_seconds\": {min:.6}, \"median_seconds\": {median:.6}, \"max_seconds\": {max:.6}\n"
    ));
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
    fn rgb24_post_matches_f32_post() {
        let src_w = 4;
        let src_h = 4;
        let enh_w = 8;
        let enh_h = 8;
        let dst_w = 6;
        let dst_h = 6;
        let original_f32: Vec<f32> = (0..src_w * src_h * 3)
            .map(|index| (index % 255) as f32 / 255.0)
            .collect();
        let enhanced_f32: Vec<f32> = (0..enh_w * enh_h * 3)
            .map(|index| ((index * 7) % 255) as f32 / 255.0)
            .collect();
        let original_u8: Vec<u8> = original_f32
            .iter()
            .map(|value| (value * 255.0) as u8)
            .collect();
        let enhanced_u8: Vec<u8> = enhanced_f32
            .iter()
            .map(|value| (value * 255.0) as u8)
            .collect();

        let from_f32 = post_frames(
            &original_f32,
            &enhanced_f32,
            1,
            src_w,
            src_h,
            enh_w,
            enh_h,
            dst_w,
            dst_h,
            0.5,
            2,
        )
        .unwrap();
        let from_u8 = post_rgb24_frames(
            &original_u8,
            &enhanced_u8,
            1,
            src_w,
            src_h,
            enh_w,
            enh_h,
            dst_w,
            dst_h,
            0.5,
            2,
        )
        .unwrap();
        assert_eq!(from_f32, from_u8);
    }
}

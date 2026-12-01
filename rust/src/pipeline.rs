use std::fs;
use std::time::Instant;

use crate::decode::{self, DecodeOptions, Mode};
use crate::encode;
use crate::interp;
use crate::metrics;
use crate::post;
use crate::upscale;

#[derive(Debug)]
struct Args {
    input: String,
    output: String,
    width: i64,
    height: i64,
    target_fps: f64,
    output_fps: Option<f64>,
    upscale_model: String,
    interp_model: String,
    per_batch: i64,
    interp_batch: i64,
    precision: String,
    blend: f32,
    crf: i64,
    gpu: usize,
    workers: usize,
    limit_frames: usize,
    chunk_frames: usize,
    stream_decode: bool,
    fps_mode: String,
    warmup: bool,
    no_audio: bool,
    audio_source: Option<String>,
    ffmpeg: String,
    ffprobe: String,
    json: Option<String>,
    label: String,
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv)?;
    if let Some(parent) = std::path::Path::new(&args.output).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    let info = decode::probe(&args.ffprobe, &args.input)?;
    let src_w = info.width as i64;
    let src_h = info.height as i64;
    let source_fps = info.fps;
    let ratio = args.target_fps / source_fps;
    let multiplier = match args.fps_mode.as_str() {
        "round" => ratio.round(),
        _ => ratio.ceil(),
    }
    .clamp(1.0, 16.0) as i64;
    let warmup_started = Instant::now();
    if args.warmup {
        upscale::warmup(src_w, src_h, &args.upscale_model, &args.precision, args.gpu)?;
        if multiplier > 1 {
            let batch = if args.interp_batch > 0 {
                args.interp_batch
            } else {
                multiplier - 1
            };
            interp::warmup(
                args.width,
                args.height,
                &args.interp_model,
                &args.precision,
                args.gpu,
                batch,
            )?;
        }
    }
    let warmup_seconds = warmup_started.elapsed().as_secs_f64();
    metrics::reset_peak_rss();
    let baseline_rss = metrics::read_status().0;
    let total_started = Instant::now();
    let output_fps = args.output_fps.unwrap_or(if multiplier > 1 {
        args.target_fps
    } else {
        source_fps
    });
    let known_frames = if args.limit_frames > 0 {
        info.nb_frames
            .map(|n| (n as usize).min(args.limit_frames))
            .unwrap_or(args.limit_frames)
    } else {
        info.nb_frames.map(|n| n as usize).unwrap_or(0)
    };
    if args.stream_decode && args.chunk_frames > 0 && multiplier > 1 && known_frames > 32 {
        let (
            decode_seconds,
            upscale_seconds,
            post_seconds,
            interp_seconds,
            resample_seconds,
            encode_seconds,
            output_frames,
            output_bytes,
        ) = run_streaming_chain(
            &args,
            &info,
            known_frames,
            src_w,
            src_h,
            multiplier,
            source_fps,
            output_fps,
        )?;
        let total_seconds = total_started.elapsed().as_secs_f64();
        let (_, rss_peak_mb) = metrics::read_status();
        println!(
            "input {}x{} {} frames @ {:.3} fps -> {}x{} {} frames @ {:.3} fps (stream chunk={})",
            src_w,
            src_h,
            known_frames,
            source_fps,
            args.width,
            args.height,
            output_frames,
            output_fps,
            args.chunk_frames
        );
        println!(
            "stages: decode {:.3}s upscale {:.3}s post {:.3}s interp {:.3}s ({multiplier}x) resample {:.3}s encode {:.3}s",
            decode_seconds, upscale_seconds, post_seconds, interp_seconds, resample_seconds,
            encode_seconds
        );
        println!(
            "total {:.3}s, peak_rss={:.1} MB, output={:.1} MB ({output_bytes} bytes)",
            total_seconds,
            rss_peak_mb,
            output_bytes as f64 / (1024.0 * 1024.0)
        );
        let json = report_json(
            &args,
            &info,
            known_frames as i64,
            output_frames,
            multiplier,
            output_fps,
            decode_seconds,
            upscale_seconds,
            post_seconds,
            interp_seconds,
            resample_seconds,
            encode_seconds,
            total_seconds,
            warmup_seconds,
            baseline_rss,
            rss_peak_mb,
            output_bytes,
        );
        if let Some(path) = args.json.as_deref() {
            fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
        }
        println!("{json}");
        return Ok(());
    }

    let started = Instant::now();
    let decoded = decode::decode(&DecodeOptions {
        ffmpeg: &args.ffmpeg,
        input: &args.input,
        width: info.width,
        height: info.height,
        expected_frames: info.nb_frames.map(|n| n as usize),
        limit_frames: args.limit_frames,
        threads: None,
        workers: args.workers,
        mode: Mode::Retain,
        hash: false,
    })?;
    let decode_seconds = started.elapsed().as_secs_f64();
    let frames = decoded.frames as i64;
    let original = decoded
        .data
        .ok_or_else(|| "decode did not retain frames".to_string())?;
    if frames < 2 {
        return Err(format!("need at least 2 frames, got {frames}"));
    }
    if args.chunk_frames > 0 && multiplier > 1 {
        let (
            upscale_seconds,
            post_seconds,
            interp_seconds,
            resample_seconds,
            encode_seconds,
            output_frames,
            output_bytes,
        ) = run_chunked_chain(
            &args, &original, frames, src_w, src_h, multiplier, source_fps, output_fps,
        )?;
        let total_seconds = total_started.elapsed().as_secs_f64();
        let (_, rss_peak_mb) = metrics::read_status();
        println!(
            "input {}x{} {} frames @ {:.3} fps -> {}x{} {} frames @ {:.3} fps (chunk={})",
            src_w,
            src_h,
            frames,
            source_fps,
            args.width,
            args.height,
            output_frames,
            output_fps,
            args.chunk_frames
        );
        println!(
            "stages: decode {:.3}s upscale {:.3}s post {:.3}s interp {:.3}s ({multiplier}x) resample {:.3}s encode {:.3}s",
            decode_seconds, upscale_seconds, post_seconds, interp_seconds, resample_seconds,
            encode_seconds
        );
        println!(
            "total {:.3}s, peak_rss={:.1} MB, output={:.1} MB ({output_bytes} bytes)",
            total_seconds,
            rss_peak_mb,
            output_bytes as f64 / (1024.0 * 1024.0)
        );
        let json = report_json(
            &args,
            &info,
            frames,
            output_frames,
            multiplier,
            output_fps,
            decode_seconds,
            upscale_seconds,
            post_seconds,
            interp_seconds,
            resample_seconds,
            encode_seconds,
            total_seconds,
            warmup_seconds,
            baseline_rss,
            rss_peak_mb,
            output_bytes,
        );
        if let Some(path) = args.json.as_deref() {
            fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
        }
        println!("{json}");
        return Ok(());
    }

    let started = Instant::now();
    let (enhanced, enh_w, enh_h) = upscale::run_frames(
        &original,
        src_w,
        src_h,
        frames,
        &args.upscale_model,
        args.per_batch,
        &args.precision,
        args.gpu,
    )?;
    let upscale_seconds = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let post = post::post_frames(
        &original,
        &enhanced,
        frames as usize,
        src_w as usize,
        src_h as usize,
        enh_w as usize,
        enh_h as usize,
        args.width as usize,
        args.height as usize,
        args.blend,
        args.workers,
    )?;
    let post_seconds = started.elapsed().as_secs_f64();
    drop(original);
    drop(enhanced);

    let started = Instant::now();
    let interp_frames = if multiplier > 1 {
        let batch = if args.interp_batch > 0 {
            args.interp_batch
        } else {
            multiplier - 1
        };
        interp::interpolate_native(
            &post,
            args.width,
            args.height,
            frames,
            multiplier,
            batch,
            &args.interp_model,
            &args.precision,
            args.gpu,
            true,
        )?
    } else {
        post
    };
    let interp_seconds = started.elapsed().as_secs_f64();
    let interp_frame_count = if multiplier > 1 {
        ((frames - 1) * multiplier + 1) as usize
    } else {
        frames as usize
    };

    let started = Instant::now();
    let indices = resample_indices(
        interp_frame_count,
        multiplier as usize,
        source_fps,
        output_fps,
    );
    let resample_seconds = started.elapsed().as_secs_f64();
    let output_frames = indices.len();

    let audio_source = if args.no_audio {
        None
    } else {
        Some(args.audio_source.as_deref().unwrap_or(args.input.as_str()))
    };
    let started = Instant::now();
    encode::encode_frames_indexed(
        &interp_frames,
        &indices,
        args.width,
        args.height,
        output_fps,
        args.crf,
        &args.output,
        audio_source,
        &args.ffmpeg,
    )?;
    let encode_seconds = started.elapsed().as_secs_f64();
    let total_seconds = total_started.elapsed().as_secs_f64();
    let (_, rss_peak_mb) = metrics::read_status();
    let output_bytes = fs::metadata(&args.output)
        .map_err(|e| format!("stat {}: {e}", args.output))?
        .len();

    println!(
        "input {}x{} {} frames @ {:.3} fps -> {}x{} {} frames @ {:.3} fps",
        src_w, src_h, frames, source_fps, args.width, args.height, output_frames, output_fps
    );
    println!(
        "stages: decode {:.3}s upscale {:.3}s post {:.3}s interp {:.3}s ({multiplier}x) resample {:.3}s encode {:.3}s"
        , decode_seconds, upscale_seconds, post_seconds, interp_seconds, resample_seconds, encode_seconds
    );
    println!(
        "total {:.3}s, peak_rss={:.1} MB, output={:.1} MB ({output_bytes} bytes)",
        total_seconds,
        rss_peak_mb,
        output_bytes as f64 / (1024.0 * 1024.0)
    );

    let json = report_json(
        &args,
        &info,
        frames,
        output_frames,
        multiplier,
        output_fps,
        decode_seconds,
        upscale_seconds,
        post_seconds,
        interp_seconds,
        resample_seconds,
        encode_seconds,
        total_seconds,
        warmup_seconds,
        baseline_rss,
        rss_peak_mb,
        output_bytes,
    );
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

struct ChunkProcessor<'a> {
    args: &'a Args,
    encoder: encode::StreamEncoder,
    upscale_runner: &'a upscale::UpscaleRunner,
    interp_runner: &'a interp::InterpRunner,
    indices: Vec<usize>,
    idx_pos: usize,
    global_base: usize,
    output_frames: usize,
    out_len: usize,
    upscale_seconds: f64,
    post_seconds: f64,
    interp_seconds: f64,
    encode_seconds: f64,
}

impl<'a> ChunkProcessor<'a> {
    fn new(
        args: &'a Args,
        indices: Vec<usize>,
        encoder: encode::StreamEncoder,
        upscale_runner: &'a upscale::UpscaleRunner,
        interp_runner: &'a interp::InterpRunner,
    ) -> Self {
        Self {
            args,
            encoder,
            upscale_runner,
            interp_runner,
            indices,
            idx_pos: 0,
            global_base: 0,
            output_frames: 0,
            out_len: (args.width * args.height * 3) as usize,
            upscale_seconds: 0.0,
            post_seconds: 0.0,
            interp_seconds: 0.0,
            encode_seconds: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        src: &[f32],
        chunk_frames: i64,
        src_w: i64,
        src_h: i64,
        multiplier: i64,
        include_first: bool,
    ) -> Result<(), String> {
        let started = Instant::now();
        let (enhanced, enh_w, enh_h) =
            self.upscale_runner
                .run(src, src_w, src_h, chunk_frames, self.args.per_batch)?;
        self.upscale_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let post = post::post_frames(
            src,
            &enhanced,
            chunk_frames as usize,
            src_w as usize,
            src_h as usize,
            enh_w as usize,
            enh_h as usize,
            self.args.width as usize,
            self.args.height as usize,
            self.args.blend,
            self.args.workers,
        )?;
        self.post_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let batch = if self.args.interp_batch > 0 {
            self.args.interp_batch
        } else {
            multiplier - 1
        };
        let interp =
            self.interp_runner
                .run(&post, chunk_frames, multiplier, batch, include_first)?;
        self.interp_seconds += started.elapsed().as_secs_f64();
        let chunk_out = interp.len() / self.out_len;
        let global_end = self.global_base + chunk_out;

        let started = Instant::now();
        while self.idx_pos < self.indices.len() && self.indices[self.idx_pos] < global_end {
            let local = self.indices[self.idx_pos] - self.global_base;
            self.encoder
                .write_frame(&interp[local * self.out_len..(local + 1) * self.out_len])?;
            self.idx_pos += 1;
            self.output_frames += 1;
        }
        self.encode_seconds += started.elapsed().as_secs_f64();
        self.global_base = global_end;
        Ok(())
    }

    fn finish(mut self) -> Result<(f64, f64, f64, f64, usize, u64), String> {
        let started = Instant::now();
        self.encoder.finish()?;
        self.encode_seconds += started.elapsed().as_secs_f64();
        if self.idx_pos != self.indices.len() {
            return Err(format!(
                "resample only emitted {} of {} frames",
                self.idx_pos,
                self.indices.len()
            ));
        }
        let output_bytes = fs::metadata(&self.args.output)
            .map_err(|e| format!("stat {}: {e}", self.args.output))?
            .len();
        Ok((
            self.upscale_seconds,
            self.post_seconds,
            self.interp_seconds,
            self.encode_seconds,
            self.output_frames,
            output_bytes,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_streaming_chain(
    args: &Args,
    info: &decode::VideoInfo,
    total_frames: usize,
    src_w: i64,
    src_h: i64,
    multiplier: i64,
    source_fps: f64,
    output_fps: f64,
) -> Result<(f64, f64, f64, f64, f64, f64, usize, u64), String> {
    let total_interp = ((total_frames as i64 - 1) * multiplier + 1) as usize;
    let indices = resample_indices(total_interp, multiplier as usize, source_fps, output_fps);
    let upscale_runner =
        upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)?;
    let interp_runner = interp::InterpRunner::new(
        args.width,
        args.height,
        &args.interp_model,
        &args.precision,
        args.gpu,
    )?;
    let audio_source = if args.no_audio {
        None
    } else {
        Some(args.audio_source.as_deref().unwrap_or(args.input.as_str()))
    };
    let encoder = encode::StreamEncoder::new(
        args.width,
        args.height,
        output_fps,
        args.crf,
        &args.output,
        audio_source,
        &args.ffmpeg,
    )?;
    let mut processor =
        ChunkProcessor::new(args, indices, encoder, &upscale_runner, &interp_runner);
    let chunk_size = args.chunk_frames.max(2);
    let frame_len = (src_w * src_h * 3) as usize;
    let mut pending: Vec<f32> = Vec::with_capacity((chunk_size + 1) * frame_len);
    let mut pending_start = 0i64;
    let mut received = 0usize;
    let started = Instant::now();
    let opts = DecodeOptions {
        ffmpeg: &args.ffmpeg,
        input: &args.input,
        width: info.width,
        height: info.height,
        expected_frames: Some(total_frames),
        limit_frames: args.limit_frames,
        threads: None,
        workers: args.workers,
        mode: Mode::Retain,
        hash: false,
    };
    let decoded = decode::decode_stream(&opts, |frame| {
        pending.extend_from_slice(frame);
        received += 1;
        let pending_frames = pending.len() / frame_len;
        let target = if pending_start == 0 {
            chunk_size
        } else {
            chunk_size + 1
        };
        if received < total_frames && pending_frames >= target {
            processor.process(
                &pending,
                pending_frames as i64,
                src_w,
                src_h,
                multiplier,
                pending_start == 0,
            )?;
            let last = pending[(pending_frames - 1) * frame_len..].to_vec();
            pending.clear();
            pending.extend_from_slice(&last);
            pending_start += pending_frames as i64 - 1;
        }
        Ok(())
    })?;
    if decoded.frames != total_frames || received != total_frames {
        return Err(format!(
            "decoded {} frames (callback {received}), expected {total_frames}",
            decoded.frames
        ));
    }
    let pending_frames = pending.len() / frame_len;
    if pending_frames > 0 {
        processor.process(
            &pending,
            pending_frames as i64,
            src_w,
            src_h,
            multiplier,
            pending_start == 0,
        )?;
    }
    let process_seconds = processor.upscale_seconds
        + processor.post_seconds
        + processor.interp_seconds
        + processor.encode_seconds;
    let wall_seconds = started.elapsed().as_secs_f64();
    let decode_seconds = (wall_seconds - process_seconds).max(0.0);
    let (
        upscale_seconds,
        post_seconds,
        interp_seconds,
        encode_seconds,
        output_frames,
        output_bytes,
    ) = processor.finish()?;
    Ok((
        decode_seconds,
        upscale_seconds,
        post_seconds,
        interp_seconds,
        0.0,
        encode_seconds,
        output_frames,
        output_bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_chunked_chain(
    args: &Args,
    original: &[f32],
    frames: i64,
    src_w: i64,
    src_h: i64,
    multiplier: i64,
    source_fps: f64,
    output_fps: f64,
) -> Result<(f64, f64, f64, f64, f64, usize, u64), String> {
    let total_interp = ((frames - 1) * multiplier + 1) as usize;
    let indices = resample_indices(total_interp, multiplier as usize, source_fps, output_fps);
    let audio_source = if args.no_audio {
        None
    } else {
        Some(args.audio_source.as_deref().unwrap_or(args.input.as_str()))
    };
    let mut encoder = encode::StreamEncoder::new(
        args.width,
        args.height,
        output_fps,
        args.crf,
        &args.output,
        audio_source,
        &args.ffmpeg,
    )?;
    let upscale_runner =
        upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)?;
    let interp_runner = interp::InterpRunner::new(
        args.width,
        args.height,
        &args.interp_model,
        &args.precision,
        args.gpu,
    )?;
    let in_len = (src_w * src_h * 3) as usize;
    let out_len = (args.width * args.height * 3) as usize;
    let chunk_size = args.chunk_frames.max(2) as i64;
    let mut start = 0i64;
    let mut global_base = 0usize;
    let mut idx_pos = 0usize;
    let mut output_frames = 0usize;
    let mut upscale_seconds = 0.0;
    let mut post_seconds = 0.0;
    let mut interp_seconds = 0.0;
    let mut encode_seconds = 0.0;

    while start < frames - 1 {
        let end = (start + chunk_size - 1).min(frames - 1);
        let chunk_frames = end - start + 1;
        let include_first = start == 0;
        let src = &original[start as usize * in_len..(end as usize + 1) * in_len];

        let started = Instant::now();
        let (enhanced, enh_w, enh_h) =
            upscale_runner.run(src, src_w, src_h, chunk_frames, args.per_batch)?;
        upscale_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let post = post::post_frames(
            src,
            &enhanced,
            chunk_frames as usize,
            src_w as usize,
            src_h as usize,
            enh_w as usize,
            enh_h as usize,
            args.width as usize,
            args.height as usize,
            args.blend,
            args.workers,
        )?;
        post_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let batch = if args.interp_batch > 0 {
            args.interp_batch
        } else {
            multiplier - 1
        };
        let interp = interp_runner.run(&post, chunk_frames, multiplier, batch, include_first)?;
        interp_seconds += started.elapsed().as_secs_f64();
        let chunk_out = interp.len() / out_len;
        let global_end = global_base + chunk_out;

        let started = Instant::now();
        while idx_pos < indices.len() && indices[idx_pos] < global_end {
            let local = indices[idx_pos] - global_base;
            encoder.write_frame(&interp[local * out_len..(local + 1) * out_len])?;
            idx_pos += 1;
            output_frames += 1;
        }
        encode_seconds += started.elapsed().as_secs_f64();
        global_base = global_end;
        start = end;
    }
    let started = Instant::now();
    encoder.finish()?;
    encode_seconds += started.elapsed().as_secs_f64();
    if idx_pos != indices.len() {
        return Err(format!(
            "resample only emitted {idx_pos} of {} frames",
            indices.len()
        ));
    }
    let output_bytes = fs::metadata(&args.output)
        .map_err(|e| format!("stat {}: {e}", args.output))?
        .len();
    Ok((
        upscale_seconds,
        post_seconds,
        interp_seconds,
        0.0,
        encode_seconds,
        output_frames,
        output_bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn resample_indices(
    frames: usize,
    multiplier: usize,
    source_fps: f64,
    target_fps: f64,
) -> Vec<usize> {
    let source_frames = (frames - 1) / multiplier + 1;
    let output_frames = ((source_frames as f64 * target_fps / source_fps).round() as usize).max(1);
    let interp_fps = source_fps * multiplier as f64;
    if (interp_fps - target_fps).abs() < 1e-9 && output_frames <= frames {
        return (0..output_frames).collect();
    }
    let mut out = Vec::with_capacity(output_frames);
    for i in 0..output_frames {
        let idx = ((i as f64) * (interp_fps / target_fps)).round() as isize;
        let idx = idx.clamp(0, frames as isize - 1) as usize;
        out.push(idx);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn report_json(
    args: &Args,
    info: &decode::VideoInfo,
    input_frames: i64,
    output_frames: usize,
    multiplier: i64,
    output_fps: f64,
    decode_seconds: f64,
    upscale_seconds: f64,
    post_seconds: f64,
    interp_seconds: f64,
    resample_seconds: f64,
    encode_seconds: f64,
    total_seconds: f64,
    warmup_seconds: f64,
    baseline_rss_mb: f64,
    rss_peak_mb: f64,
    output_bytes: u64,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-chain\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}, \"fps\": {:.6}}},\n",
        json_string(&args.input),
        info.width,
        info.height,
        input_frames,
        info.fps
    ));
    out.push_str(&format!(
        "  \"output\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}, \"fps\": {:.6}, \"bytes\": {}}},\n",
        json_string(&args.output),
        args.width,
        args.height,
        output_frames,
        output_fps,
        output_bytes
    ));
    out.push_str(&format!(
        "  \"config\": {{\"upscale_model\": {}, \"interp_model\": {}, \"per_batch\": {}, \"interp_batch\": {}, \"chunk_frames\": {}, \"stream_decode\": {}, \"precision\": {}, \"blend\": {:.3}, \"crf\": {}, \"multiplier\": {}, \"fps_mode\": {}, \"audio\": {}}},\n",
        json_string(&args.upscale_model),
        json_string(&args.interp_model),
        args.per_batch,
        args.interp_batch,
        args.chunk_frames,
        args.stream_decode,
        json_string(&args.precision),
        args.blend,
        args.crf,
        multiplier,
        json_string(&args.fps_mode),
        !args.no_audio
    ));
    out.push_str(&format!(
        "  \"stages\": {{\"decode_seconds\": {decode_seconds:.6}, \"upscale_seconds\": {upscale_seconds:.6}, \"post_seconds\": {post_seconds:.6}, \"interp_seconds\": {interp_seconds:.6}, \"resample_seconds\": {resample_seconds:.6}, \"encode_seconds\": {encode_seconds:.6}}},\n"
    ));
    out.push_str(&format!("  \"total_seconds\": {total_seconds:.6},\n"));
    out.push_str(&format!("  \"warmup_seconds\": {warmup_seconds:.6},\n"));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    out.push_str(&format!("  \"rss_peak_mb\": {rss_peak_mb:.1}\n"));
    out.push_str("}\n");
    out
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        output: String::new(),
        width: 0,
        height: 0,
        target_fps: 120.0,
        output_fps: None,
        upscale_model: String::new(),
        interp_model: String::new(),
        per_batch: 1,
        interp_batch: 3,
        precision: "half".to_string(),
        blend: 0.5,
        crf: 16,
        gpu: 0,
        workers: default_workers(),
        limit_frames: 0,
        chunk_frames: 8,
        stream_decode: true,
        fps_mode: "exact".to_string(),
        warmup: false,
        no_audio: false,
        audio_source: None,
        ffmpeg: "ffmpeg".to_string(),
        ffprobe: "ffprobe".to_string(),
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
            "--input" => args.input = next()?,
            "--output" => args.output = next()?,
            "--width" => args.width = parse_i64(&next()?, flag)?,
            "--height" => args.height = parse_i64(&next()?, flag)?,
            "--target-fps" => args.target_fps = parse_f64(&next()?, flag)?,
            "--output-fps" => args.output_fps = Some(parse_f64(&next()?, flag)?),
            "--upscale-model" => args.upscale_model = next()?,
            "--interp-model" => args.interp_model = next()?,
            "--per-batch" => args.per_batch = parse_i64(&next()?, flag)?.max(1),
            "--interp-batch" => args.interp_batch = parse_i64(&next()?, flag)?.max(0),
            "--precision" => args.precision = next()?,
            "--blend" => args.blend = parse_f64(&next()?, flag)? as f32,
            "--crf" => args.crf = parse_i64(&next()?, flag)?,
            "--gpu" => args.gpu = parse_i64(&next()?, flag)?.max(0) as usize,
            "--workers" => args.workers = parse_i64(&next()?, flag)?.max(1) as usize,
            "--limit-frames" => args.limit_frames = parse_i64(&next()?, flag)?.max(0) as usize,
            "--chunk-frames" => args.chunk_frames = parse_i64(&next()?, flag)?.max(0) as usize,
            "--no-stream-decode" => args.stream_decode = false,
            "--fps-mode" => args.fps_mode = next()?,
            "--warmup" => args.warmup = true,
            "--no-audio" => args.no_audio = true,
            "--audio-source" => args.audio_source = Some(next()?),
            "--ffmpeg" => args.ffmpeg = next()?,
            "--ffprobe" => args.ffprobe = next()?,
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
        || args.upscale_model.is_empty()
        || args.interp_model.is_empty()
        || args.width <= 0
        || args.height <= 0
        || args.target_fps <= 0.0
    {
        return Err(
            "--input --output --width --height --upscale-model --interp-model required".into(),
        );
    }
    if args.fps_mode != "exact" && args.fps_mode != "round" {
        return Err("--fps-mode must be exact or round".into());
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

fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
}

fn print_usage() {
    println!(
        "enhance-engine chain --input VIDEO --output OUT.mp4 --width W --height H \
         --upscale-model WEIGHTS.pt --interp-model WEIGHTS.pt \
         [--target-fps 120] [--output-fps F] [--per-batch 1] [--interp-batch 3] \
         [--precision half] [--blend 0.5] [--crf 16] [--gpu 0] [--workers 8] \
         [--limit-frames N] [--chunk-frames N] [--fps-mode exact|round] [--warmup] \
         [--no-stream-decode] [--no-audio] [--audio-source FILE] \
         [--ffmpeg PATH] [--ffprobe PATH] [--json FILE] [--label STR]"
    );
    println!("  --chunk-frames N: 0 disables chunking; default 8.");
    println!("  --no-stream-decode: retain decoded frames; default streams for >32 frames.");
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

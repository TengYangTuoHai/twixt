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
    decode_threads: Option<usize>,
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
    let (mut prepared_upscale, mut prepared_interp) = if args.warmup {
        let upscale_runner =
            upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)?;
        upscale_runner.warmup(src_w, src_h)?;
        let interp_runner = if multiplier > 1 {
            let batch = if args.interp_batch > 0 {
                args.interp_batch
            } else {
                multiplier - 1
            };
            let runner = interp::InterpRunner::new(
                args.width,
                args.height,
                &args.interp_model,
                &args.precision,
                args.gpu,
            )?;
            runner.warmup(batch)?;
            Some(runner)
        } else {
            None
        };
        (Some(upscale_runner), interp_runner)
    } else {
        (None, None)
    };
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
        let upscale_runner = prepared_upscale.take().map(Ok).unwrap_or_else(|| {
            upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)
        })?;
        let interp_runner = prepared_interp.take().map(Ok).unwrap_or_else(|| {
            interp::InterpRunner::new(
                args.width,
                args.height,
                &args.interp_model,
                &args.precision,
                args.gpu,
            )
        })?;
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
            &upscale_runner,
            &interp_runner,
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
    let (decoded, original) = decode::decode_retain_rgb24(&DecodeOptions {
        ffmpeg: &args.ffmpeg,
        input: &args.input,
        width: info.width,
        height: info.height,
        expected_frames: info.nb_frames.map(|n| n as usize),
        limit_frames: args.limit_frames,
        threads: args.decode_threads,
        workers: args.workers,
        mode: Mode::Retain,
        hash: false,
    })?;
    let decode_seconds = started.elapsed().as_secs_f64();
    let frames = decoded.frames as i64;
    if frames < 2 {
        return Err(format!("need at least 2 frames, got {frames}"));
    }
    if multiplier > 1 {
        let upscale_runner = prepared_upscale.take().map(Ok).unwrap_or_else(|| {
            upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)
        })?;
        let interp_runner = prepared_interp.take().map(Ok).unwrap_or_else(|| {
            interp::InterpRunner::new(
                args.width,
                args.height,
                &args.interp_model,
                &args.precision,
                args.gpu,
            )
        })?;
        let (
            upscale_seconds,
            post_seconds,
            interp_seconds,
            resample_seconds,
            encode_seconds,
            output_frames,
            output_bytes,
        ) = run_chunked_chain(
            &args,
            &original,
            frames,
            src_w,
            src_h,
            multiplier,
            source_fps,
            output_fps,
            &upscale_runner,
            &interp_runner,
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

    let upscale_runner = prepared_upscale.take().map(Ok).unwrap_or_else(|| {
        upscale::UpscaleRunner::new(&args.upscale_model, &args.precision, args.gpu)
    })?;
    let started = Instant::now();
    let (enhanced, enh_w, enh_h) =
        upscale_runner.run_rgb24(&original, src_w, src_h, frames, args.per_batch)?;
    let upscale_seconds = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let post = post::post_rgb24_frames(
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
    encoder: encode::AsyncEncoder,
    upscale_runner: &'a upscale::UpscaleRunner,
    interp_runner: &'a interp::InterpRunner,
    previous_post: Option<Vec<f32>>,
    indices: Vec<usize>,
    idx_pos: usize,
    global_base: usize,
    output_frames: usize,
    upscale_seconds: f64,
    post_seconds: f64,
    interp_seconds: f64,
    encode_seconds: f64,
}

impl<'a> ChunkProcessor<'a> {
    fn new(
        args: &'a Args,
        indices: Vec<usize>,
        encoder: encode::AsyncEncoder,
        upscale_runner: &'a upscale::UpscaleRunner,
        interp_runner: &'a interp::InterpRunner,
    ) -> Self {
        Self {
            args,
            encoder,
            upscale_runner,
            interp_runner,
            previous_post: None,
            indices,
            idx_pos: 0,
            global_base: 0,
            output_frames: 0,
            upscale_seconds: 0.0,
            post_seconds: 0.0,
            interp_seconds: 0.0,
            encode_seconds: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        src: &[u8],
        chunk_frames: i64,
        src_w: i64,
        src_h: i64,
        multiplier: i64,
    ) -> Result<(), String> {
        let started = Instant::now();
        let (enhanced, enh_w, enh_h) =
            self.upscale_runner
                .run_rgb24(src, src_w, src_h, chunk_frames, self.args.per_batch)?;
        self.upscale_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let post = post::post_rgb24_frames(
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
        let source_frame_len = (self.args.width * self.args.height * 3) as usize;
        let previous_post = self.previous_post.as_deref();
        let include_first = previous_post.is_none();
        let runner = self.interp_runner;
        let encoder = &mut self.encoder;
        let indices = &self.indices;
        let idx_pos = &mut self.idx_pos;
        let output_frames = &mut self.output_frames;
        let global_base = self.global_base;
        let keep_timestep = |pair_index: usize, timestep_index: usize| {
            let local_index =
                usize::from(include_first) + pair_index * multiplier as usize + timestep_index;
            let global_index = global_base + local_index;
            let position = indices.partition_point(|&index| index < global_index);
            position < indices.len() && indices[position] == global_index
        };
        let chunk_out = runner.run_with_prefix_to(
            previous_post,
            &post,
            chunk_frames,
            multiplier,
            batch,
            include_first,
            keep_timestep,
            |frame, local_index| {
                let global_index = global_base + local_index;
                while *idx_pos < indices.len() && indices[*idx_pos] == global_index {
                    encoder.write_rgb24_frame(frame)?;
                    *idx_pos += 1;
                    *output_frames += 1;
                }
                Ok(())
            },
        )?;
        self.previous_post = Some(
            post[(chunk_frames as usize - 1) * source_frame_len
                ..chunk_frames as usize * source_frame_len]
                .to_vec(),
        );
        self.interp_seconds += started.elapsed().as_secs_f64();
        let global_end = self.global_base + chunk_out;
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
    upscale_runner: &upscale::UpscaleRunner,
    interp_runner: &interp::InterpRunner,
) -> Result<(f64, f64, f64, f64, f64, f64, usize, u64), String> {
    let total_interp = ((total_frames as i64 - 1) * multiplier + 1) as usize;
    let indices = resample_indices(total_interp, multiplier as usize, source_fps, output_fps);
    let audio_source = if args.no_audio {
        None
    } else {
        Some(args.audio_source.as_deref().unwrap_or(args.input.as_str()))
    };
    let encoder = encode::AsyncEncoder::new(
        args.width,
        args.height,
        output_fps,
        args.crf,
        &args.output,
        audio_source,
        &args.ffmpeg,
        2,
    )?;
    let mut processor = ChunkProcessor::new(args, indices, encoder, upscale_runner, interp_runner);
    let chunk_size = args.chunk_frames.max(2);
    let frame_len = (src_w * src_h * 3) as usize;
    let mut pending: Vec<u8> = Vec::with_capacity((chunk_size + 1) * frame_len);
    let mut received = 0usize;
    let started = Instant::now();
    let opts = DecodeOptions {
        ffmpeg: &args.ffmpeg,
        input: &args.input,
        width: info.width,
        height: info.height,
        expected_frames: Some(total_frames),
        limit_frames: args.limit_frames,
        threads: args.decode_threads,
        workers: args.workers,
        mode: Mode::Retain,
        hash: false,
    };
    let decoded = decode::decode_stream_rgb24(&opts, |frame| {
        pending.extend_from_slice(frame);
        received += 1;
        let pending_frames = pending.len() / frame_len;
        if received < total_frames && pending_frames >= chunk_size {
            processor.process(&pending, pending_frames as i64, src_w, src_h, multiplier)?;
            pending.clear();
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
        processor.process(&pending, pending_frames as i64, src_w, src_h, multiplier)?;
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
    original: &[u8],
    frames: i64,
    src_w: i64,
    src_h: i64,
    multiplier: i64,
    source_fps: f64,
    output_fps: f64,
    upscale_runner: &upscale::UpscaleRunner,
    interp_runner: &interp::InterpRunner,
) -> Result<(f64, f64, f64, f64, f64, usize, u64), String> {
    let total_interp = ((frames - 1) * multiplier + 1) as usize;
    let indices = resample_indices(total_interp, multiplier as usize, source_fps, output_fps);
    let audio_source = if args.no_audio {
        None
    } else {
        Some(args.audio_source.as_deref().unwrap_or(args.input.as_str()))
    };
    let mut encoder = encode::AsyncEncoder::new(
        args.width,
        args.height,
        output_fps,
        args.crf,
        &args.output,
        audio_source,
        &args.ffmpeg,
        2,
    )?;
    let in_len = (src_w * src_h * 3) as usize;
    let out_frame_len = (args.width * args.height * 3) as usize;
    let chunk_size = if args.chunk_frames == 0 {
        frames.max(1)
    } else {
        args.chunk_frames.max(2) as i64
    };
    let mut start = 0i64;
    let mut global_base = 0usize;
    let mut idx_pos = 0usize;
    let mut output_frames = 0usize;
    let mut upscale_seconds = 0.0;
    let mut post_seconds = 0.0;
    let mut interp_seconds = 0.0;
    let mut encode_seconds = 0.0;
    let mut previous_post: Option<Vec<f32>> = None;

    while start < frames {
        let end = (start + chunk_size).min(frames);
        let chunk_frames = end - start;
        let src = &original[start as usize * in_len..end as usize * in_len];

        let started = Instant::now();
        let (enhanced, enh_w, enh_h) =
            upscale_runner.run_rgb24(src, src_w, src_h, chunk_frames, args.per_batch)?;
        upscale_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let post = post::post_rgb24_frames(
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
        let previous_frame = previous_post.as_deref();
        let include_first = previous_frame.is_none();
        let keep_timestep = |pair_index: usize, timestep_index: usize| {
            let local_index =
                usize::from(include_first) + pair_index * multiplier as usize + timestep_index;
            let global_index = global_base + local_index;
            let position = indices.partition_point(|&index| index < global_index);
            position < indices.len() && indices[position] == global_index
        };
        let chunk_out = interp_runner.run_with_prefix_to(
            previous_frame,
            &post,
            chunk_frames,
            multiplier,
            batch,
            include_first,
            keep_timestep,
            |frame, local_index| {
                let global_index = global_base + local_index;
                while idx_pos < indices.len() && indices[idx_pos] == global_index {
                    encoder.write_rgb24_frame(frame)?;
                    idx_pos += 1;
                    output_frames += 1;
                }
                Ok(())
            },
        )?;
        previous_post = Some(
            post[(chunk_frames as usize - 1) * out_frame_len
                ..chunk_frames as usize * out_frame_len]
                .to_vec(),
        );
        interp_seconds += started.elapsed().as_secs_f64();
        let global_end = global_base + chunk_out;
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
        "  \"config\": {{\"upscale_model\": {}, \"interp_model\": {}, \"per_batch\": {}, \"interp_batch\": {}, \"chunk_frames\": {}, \"stream_decode\": {}, \"decode_threads\": {}, \"precision\": {}, \"blend\": {:.3}, \"crf\": {}, \"multiplier\": {}, \"fps_mode\": {}, \"audio\": {}}},\n",
        json_string(&args.upscale_model),
        json_string(&args.interp_model),
        args.per_batch,
        args.interp_batch,
        args.chunk_frames,
        args.stream_decode,
        args.decode_threads
            .map(|threads| threads.to_string())
            .unwrap_or_else(|| "null".to_string()),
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
        decode_threads: Some(2),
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
            "--decode-threads" => {
                let threads = parse_i64(&next()?, flag)?.max(0) as usize;
                args.decode_threads = (threads > 0).then_some(threads);
            }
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
         [--decode-threads 2] \
         [--limit-frames N] [--chunk-frames N] [--fps-mode exact|round] [--warmup] \
         [--no-stream-decode] [--no-audio] [--audio-source FILE] \
         [--ffmpeg PATH] [--ffprobe PATH] [--json FILE] [--label STR]"
    );
    println!("  --chunk-frames N: 0 disables chunking; default 8.");
    println!("  --decode-threads N: FFmpeg decoder threads; 0 uses FFmpeg auto, default 2.");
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

use super::*;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

struct Job {
    first: usize,
    source: Vec<u8>,
    previous: Option<Receiver<Arc<Vec<f32>>>>,
    next: Option<Sender<Arc<Vec<f32>>>>,
    result: Sender<Chunk>,
}

#[derive(Default)]
struct Chunk {
    frames: Vec<(usize, Vec<u8>)>,
    upscale: f64,
    post: f64,
    interp: f64,
}

struct Video<'a> {
    args: &'a Args,
    info: &'a decode::VideoInfo,
    frames: usize,
    multiplier: usize,
    indices: Vec<usize>,
}

impl Video<'_> {
    fn worker(&self, gpu: usize, jobs: Receiver<Job>, ready: Sender<()>) -> Result<(), String> {
        let args = self.args;
        let width = self.info.width as i64;
        let height = self.info.height as i64;
        let upscale = upscale::UpscaleRunner::new(
            &args.upscale_model,
            &args.precision,
            gpu,
            args.upscale_channels_last,
        )?;
        let interp = (self.multiplier > 1)
            .then(|| {
                interp::InterpRunner::new(
                    args.width,
                    args.height,
                    &args.interp_model,
                    &args.precision,
                    gpu,
                )
            })
            .transpose()?;
        let batch = if args.interp_batch > 0 {
            args.interp_batch
        } else {
            self.multiplier as i64 - 1
        };
        if args.warmup {
            upscale.warmup(width, height)?;
            if let Some(runner) = &interp {
                runner.warmup(batch)?;
            }
        }
        let _ = ready.send(());
        drop(ready);
        let frame_len = (args.width * args.height * 3) as usize;
        for job in jobs {
            let count = job.source.len() / (self.info.width * self.info.height * 3);
            let (post, upscale_time, post_time) =
                upscale_post(args, &upscale, &job.source, count as i64, width, height)?;
            drop(job.source);
            let mut chunk = Chunk {
                upscale: upscale_time,
                post: post_time,
                ..Chunk::default()
            };
            // Hand off the endpoint before waiting for our own prefix. Adjacent GPUs can
            // interpolate concurrently and each source frame goes through RealESRGAN once.
            let post = Arc::new(post);
            if let Some(next) = job.next {
                let endpoint = if count == 1 {
                    Arc::clone(&post)
                } else {
                    Arc::new(post[post.len() - frame_len..].to_vec())
                };
                let _ = next.send(endpoint);
            }
            let prefix = job
                .previous
                .map(|rx| rx.recv())
                .transpose()
                .map_err(|_| "missing interpolation boundary")?;
            let started = Instant::now();
            let range = output_range(job.first, count, self.multiplier);
            let base = range.start;
            let selected = &self.indices[self.indices.partition_point(|&i| i < base)
                ..self.indices.partition_point(|&i| i < range.end)];
            let keep = |i| selected.binary_search(&(base + i)).is_ok();
            if let Some(runner) = &interp {
                runner.run_with_prefix_to(
                    prefix.as_deref().map(Vec::as_slice),
                    &post,
                    count as i64,
                    self.multiplier as i64,
                    batch,
                    job.first == 0,
                    keep,
                    |frame, i| {
                        chunk.frames.push((base + i, frame.to_vec()));
                        Ok(())
                    },
                )?;
            } else {
                for (i, frame) in post
                    .chunks_exact(frame_len)
                    .enumerate()
                    .filter(|(i, _)| keep(*i))
                {
                    let mut rgb = vec![0; frame_len];
                    encode::f32_to_rgb24_into(frame, &mut rgb);
                    chunk.frames.push((base + i, rgb));
                }
            }
            chunk.interp = started.elapsed().as_secs_f64();
            if job.result.send(chunk).is_err() {
                break;
            }
        }
        Ok(())
    }
}

// Each source frame owns the interpolated frames immediately before it. The first
// frame has no predecessor, and each later block starts just after the previous endpoint.
fn output_range(first: usize, count: usize, multiplier: usize) -> Range<usize> {
    let start = if first == 0 {
        0
    } else {
        (first - 1) * multiplier + 1
    };
    start..(first + count - 1) * multiplier + 1
}

// Limit both the source frames a worker retains and the selected RGB24 frames it returns.
// The first output beyond the budget belongs to the next block. A single source frame
// is the smallest unit of work, including when it produces more outputs than the budget.
fn next_chunk_size(
    first: usize,
    remaining: usize,
    max_source: usize,
    budget: usize,
    multiplier: usize,
    indices: &[usize],
) -> usize {
    let start = output_range(first, 1, multiplier).start;
    let pos = indices.partition_point(|&i| i < start);
    let max_source = max_source.min(remaining);
    match indices.get(pos.saturating_add(budget)) {
        Some(&overflow) => max_source.min((overflow.div_ceil(multiplier) - first).max(1)),
        None => max_source,
    }
}

struct Dispatcher<'a> {
    workers: Vec<Sender<Job>>,
    pending: VecDeque<Receiver<Chunk>>,
    next_worker: usize,
    previous: Option<Receiver<Arc<Vec<f32>>>>,
    submitted: usize,
    emitted: usize,
    encoder: &'a mut encode::AsyncEncoder,
    report: &'a mut ChunkReport,
}

impl Dispatcher<'_> {
    fn submit(&mut self, source: Vec<u8>, video: &Video) -> Result<(), String> {
        let first = self.submitted;
        self.submitted += source.len() / (video.info.width * video.info.height * 3);
        if self.submitted > video.frames {
            return Err(format!(
                "decoded more than the expected {} frames",
                video.frames
            ));
        }
        let (result, rx) = mpsc::channel();
        let previous = self.previous.take();
        let next = if video.multiplier > 1 && self.submitted < video.frames {
            let (tx, rx) = mpsc::channel();
            self.previous = Some(rx);
            Some(tx)
        } else {
            None
        };
        self.workers[self.next_worker]
            .send(Job {
                first,
                source,
                previous,
                next,
                result,
            })
            .map_err(|_| "GPU worker stopped")?;
        self.next_worker = (self.next_worker + 1) % self.workers.len();
        self.pending.push_back(rx);
        // Queue one more block per GPU so encoding a completed block can overlap
        // inference on the next one. Backpressure also bounds reordered output.
        if self.pending.len() == 2 * self.workers.len() {
            self.collect(&video.indices)?;
        }
        Ok(())
    }

    fn process(
        &mut self,
        video: &Video,
        opts: &DecodeOptions,
        retained: Option<Vec<u8>>,
        max_source: usize,
        frame_budget: usize,
        decode_seconds: &mut f64,
    ) -> Result<(), String> {
        let source_bytes = video.info.width * video.info.height * 3;
        let chunk_bytes = |first| {
            next_chunk_size(
                first,
                video.frames - first,
                max_source,
                frame_budget,
                video.multiplier,
                &video.indices,
            ) * source_bytes
        };
        if let Some(data) = retained {
            let mut rest = data.as_slice();
            while !rest.is_empty() {
                let (chunk, tail) = rest.split_at(chunk_bytes(self.submitted));
                self.submit(chunk.to_vec(), video)?;
                rest = tail;
            }
        } else {
            let started = Instant::now();
            let mut dispatch_time = Duration::ZERO;
            let mut pending = Vec::new();
            let mut bytes = chunk_bytes(0);
            let decoded = decode::decode_stream_rgb24(opts, |frame| {
                if bytes == 0 {
                    return Err("decoded more frames than expected".into());
                }
                pending.extend_from_slice(frame);
                if pending.len() == bytes {
                    let submit = Instant::now();
                    self.submit(std::mem::take(&mut pending), video)?;
                    dispatch_time += submit.elapsed();
                    bytes = chunk_bytes(self.submitted);
                }
                Ok(())
            })?;
            *decode_seconds += started
                .elapsed()
                .saturating_sub(dispatch_time)
                .as_secs_f64();
            if decoded.frames != video.frames {
                return Err(format!(
                    "decoded {} frames, expected {}",
                    decoded.frames, video.frames
                ));
            }
            if !pending.is_empty() {
                self.submit(pending, video)?;
            }
        }
        while !self.pending.is_empty() {
            self.collect(&video.indices)?;
        }
        if self.emitted != video.indices.len() {
            return Err(format!(
                "emitted {} of {} frames",
                self.emitted,
                video.indices.len()
            ));
        }
        Ok(())
    }

    fn collect(&mut self, indices: &[usize]) -> Result<(), String> {
        let chunk = self
            .pending
            .pop_front()
            .unwrap()
            .recv()
            .map_err(|_| "GPU worker stopped")?;
        self.report.upscale_seconds += chunk.upscale;
        self.report.post_seconds += chunk.post;
        self.report.interp_seconds += chunk.interp;
        let started = Instant::now();
        for (i, rgb) in chunk.frames {
            while indices.get(self.emitted + 1) == Some(&i) {
                self.report.encode_timing.queue_wait += self.encoder.write_rgb24_frame(&rgb)?;
                self.emitted += 1;
            }
            debug_assert_eq!(indices.get(self.emitted), Some(&i));
            self.report.encode_timing.queue_wait += self.encoder.write_owned_rgb24_frame(rgb)?;
            self.emitted += 1;
        }
        self.report.encode_timing.enqueue += started.elapsed();
        Ok(())
    }
}

pub(super) fn run(
    args: &Args,
    info: &decode::VideoInfo,
    multiplier: i64,
    output_fps: f64,
) -> Result<(), String> {
    let available = tch::Cuda::device_count();
    if let Some(gpu) = args.gpus.iter().find(|&&gpu| gpu >= available as usize) {
        return Err(format!(
            "GPU {gpu} unavailable ({available} visible CUDA devices)"
        ));
    }
    let wall = Instant::now();
    metrics::reset_peak_rss();
    let baseline = metrics::read_status().0;
    let opts = DecodeOptions {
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
    };
    let decode_started = Instant::now();
    let (frames, retained) = match opts.expected_frames {
        Some(n) if args.stream_decode && args.chunk_frames > 0 => (
            if args.limit_frames == 0 {
                n
            } else {
                n.min(args.limit_frames)
            },
            None,
        ),
        _ => {
            let (result, data) = decode::decode_retain_rgb24(&opts)?;
            (result.frames, Some(data))
        }
    };
    let mut decode_seconds = decode_started.elapsed().as_secs_f64();
    if frames < 2 {
        return Err(format!("need at least 2 frames, got {frames}"));
    }
    let resample_started = Instant::now();
    let multiplier = multiplier as usize;
    let indices = resample_indices(
        (frames - 1) * multiplier + 1,
        multiplier,
        info.fps,
        output_fps,
    );
    let mut report = ChunkReport {
        upscale_seconds: 0.,
        post_seconds: 0.,
        interp_seconds: 0.,
        resample_seconds: resample_started.elapsed().as_secs_f64(),
        encode_timing: AsyncEncodeTiming::default(),
        output_frames: 0,
        output_bytes: 0,
    };
    let video = &Video {
        args,
        info,
        frames,
        multiplier,
        indices,
    };
    let devices = &args.gpus[..frames.min(args.gpus.len())];
    // Bound each worker's reordered RGB output even at 4K and high interpolation factors.
    let frame_bytes = (args.width * args.height * 3) as usize;
    let frame_budget = (128 * 1024 * 1024 / frame_bytes).max(1);
    let mut chunk_size = (frames / devices.len()).min(frame_budget);
    if args.chunk_frames > 0 {
        chunk_size = chunk_size.min(args.chunk_frames);
    }
    let audio = (!args.no_audio).then(|| args.audio_source.as_deref().unwrap_or(&args.input));
    let mut encoder = encode::AsyncEncoder::new(
        args.width,
        args.height,
        output_fps,
        args.encoding,
        &args.output,
        audio,
        &args.ffmpeg,
        2,
    )?;
    let mut warmup_seconds = 0.;
    thread::scope(|scope| -> Result<(), String> {
        let init = Instant::now();
        let (ready, initialized) = mpsc::channel();
        let mut workers = Vec::new();
        let mut handles = Vec::new();
        for &gpu in devices {
            let (tx, jobs) = mpsc::channel();
            workers.push(tx);
            let ready = ready.clone();
            handles.push((gpu, scope.spawn(move || video.worker(gpu, jobs, ready))));
        }
        drop(ready);
        let result = (|| {
            if initialized.into_iter().count() != devices.len() {
                return Err("GPU initialization failed".into());
            }
            if args.warmup {
                warmup_seconds = init.elapsed().as_secs_f64();
            }
            let mut dispatcher = Dispatcher {
                workers,
                pending: VecDeque::new(),
                next_worker: 0,
                previous: None,
                submitted: 0,
                emitted: 0,
                encoder: &mut encoder,
                report: &mut report,
            };
            dispatcher.process(
                video,
                &opts,
                retained,
                chunk_size,
                frame_budget,
                &mut decode_seconds,
            )
        })();
        for (gpu, handle) in handles {
            handle
                .join()
                .map_err(|_| format!("GPU {gpu} worker panicked"))?
                .map_err(|e| format!("GPU {gpu}: {e}"))?;
        }
        result
    })?;
    let finish = Instant::now();
    report.output_frames = encoder.finish()?;
    report.encode_timing.finish = finish.elapsed();
    report.output_bytes = fs::metadata(&args.output).map_err(|e| e.to_string())?.len();
    let total = wall.elapsed().as_secs_f64() - warmup_seconds;
    let json = report_json(
        args,
        info,
        frames as i64,
        report.output_frames,
        multiplier as i64,
        output_fps,
        decode_seconds,
        report.upscale_seconds,
        report.post_seconds,
        report.interp_seconds,
        report.resample_seconds,
        report.encode_timing.seconds(),
        Some(&report.encode_timing),
        total,
        warmup_seconds,
        baseline,
        metrics::read_status().1,
        report.output_bytes,
    );
    println!("GPUs {devices:?}, up to {chunk_size} source frames per chunk, {total:.3}s\n{json}");
    if let Some(path) = &args.json {
        fs::write(path, json).map_err(|e| format!("write {path}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_blocks_cover_the_global_resampling_schedule_once() {
        for frames in [2, 9, 17] {
            for chunk_size in [1, 2, 8] {
                for multiplier in [1, 3, 16] {
                    let end = (frames - 1) * multiplier + 1;
                    let ranges: Vec<_> = (0..frames)
                        .step_by(chunk_size)
                        .map(|first| {
                            output_range(first, chunk_size.min(frames - first), multiplier)
                        })
                        .collect();
                    assert_eq!(
                        ranges.iter().cloned().flatten().collect::<Vec<_>>(),
                        (0..end).collect::<Vec<_>>()
                    );
                    for fps in [8., 24., 59.94, 120.] {
                        let selected = resample_indices(end, multiplier, 24., fps);
                        let emitted: Vec<_> = ranges
                            .iter()
                            .flat_map(|r| selected.iter().copied().filter(|i| r.contains(i)))
                            .collect();
                        assert_eq!(emitted, selected);
                    }
                }
            }
        }
    }

    #[test]
    fn adaptive_chunks_fill_the_selected_output_budget() {
        let frames = 17;
        for multiplier in [1, 3, 16] {
            let end = (frames - 1) * multiplier + 1;
            for fps in [8., 24., 59.94, 120.] {
                let selected = resample_indices(end, multiplier, 24., fps);
                for budget in [1, 5, 32] {
                    for cap in [1, 3, 8] {
                        for first in 0..frames {
                            let max = cap.min(frames - first);
                            // Independent reference: try every block length and count its outputs,
                            // including duplicates and source frames with no selected output.
                            let expected = (1..=max)
                                .filter(|&n| {
                                    let range = output_range(first, n, multiplier);
                                    selected.iter().filter(|i| range.contains(i)).count() <= budget
                                })
                                .last()
                                .unwrap_or(1);
                            assert_eq!(
                                next_chunk_size(
                                    first,
                                    frames - first,
                                    cap,
                                    budget,
                                    multiplier,
                                    &selected
                                ),
                                expected
                            );
                        }
                        assert_eq!(
                            next_chunk_size(frames, 0, cap, budget, multiplier, &selected),
                            0
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_list_requires_distinct_device_indices() {
        assert_eq!(parse_gpu_list("2, 0,1").unwrap(), vec![2, 0, 1]);
        for invalid in ["", "0,", "-1", "0,00", "1,,2"] {
            assert!(parse_gpu_list(invalid).is_err());
        }
    }
}

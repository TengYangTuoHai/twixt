use std::fs;
use std::io::{self, Write};
use std::os::raw::c_void;
use std::time::Instant;

use tch::nn::Module;
use tch::{nn, no_grad, Device, Kind, Tensor};

use crate::gpu_stats::GpuSampler;
use crate::metrics;

#[derive(Clone)]
struct NetConfig {
    in_ch: i64,
    out_ch: i64,
    feat: i64,
    blocks: usize,
    grow: i64,
    scale: i64,
    shuffle: i64,
    channels_last: bool,
}

struct Conv {
    inner: nn::Conv2D,
}

impl Conv {
    fn new(path: nn::Path, in_ch: i64, out_ch: i64) -> Self {
        let config = nn::ConvConfig {
            padding: 1,
            bias: true,
            ..Default::default()
        };
        Self {
            inner: nn::conv2d(path, in_ch, out_ch, 3, config),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.inner.forward(x)
    }
}

struct Rdb {
    conv1: Conv,
    conv2: Conv,
    conv3: Conv,
    conv4: Conv,
    conv5: Conv,
}

impl Rdb {
    fn new(root: &nn::Path, prefix: &str, cfg: &NetConfig) -> Self {
        let f = cfg.feat;
        let g = cfg.grow;
        Self {
            conv1: Conv::new(sub_path(root, &format!("{prefix}.conv1")), f, g),
            conv2: Conv::new(sub_path(root, &format!("{prefix}.conv2")), f + g, g),
            conv3: Conv::new(sub_path(root, &format!("{prefix}.conv3")), f + 2 * g, g),
            conv4: Conv::new(sub_path(root, &format!("{prefix}.conv4")), f + 3 * g, g),
            conv5: Conv::new(sub_path(root, &format!("{prefix}.conv5")), f + 4 * g, f),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let x1 = leaky_relu(self.conv1.forward(x));
        let x2 = leaky_relu(self.conv2.forward(&Tensor::cat(&[x, &x1], 1)));
        let x3 = leaky_relu(self.conv3.forward(&Tensor::cat(&[x, &x1, &x2], 1)));
        let x4 = leaky_relu(self.conv4.forward(&Tensor::cat(&[x, &x1, &x2, &x3], 1)));
        let x5 = self
            .conv5
            .forward(&Tensor::cat(&[x, &x1, &x2, &x3, &x4], 1));
        (&x5 * 0.2) + x
    }
}

struct Rrdb {
    rdb1: Rdb,
    rdb2: Rdb,
    rdb3: Rdb,
}

impl Rrdb {
    fn new(root: &nn::Path, prefix: &str, cfg: &NetConfig) -> Self {
        Self {
            rdb1: Rdb::new(root, &format!("{prefix}.rdb1"), cfg),
            rdb2: Rdb::new(root, &format!("{prefix}.rdb2"), cfg),
            rdb3: Rdb::new(root, &format!("{prefix}.rdb3"), cfg),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let out = self.rdb1.forward(x);
        let out = self.rdb2.forward(&out);
        let out = self.rdb3.forward(&out);
        (&out * 0.2) + x
    }
}

struct RrdbNet {
    conv_first: Conv,
    body: Vec<Rrdb>,
    conv_body: Conv,
    conv_up1: Conv,
    conv_up2: Conv,
    conv_hr: Conv,
    conv_last: Conv,
    cfg: NetConfig,
}

impl RrdbNet {
    fn new(root: &nn::Path, cfg: &NetConfig) -> Self {
        let first_in = cfg.in_ch * cfg.shuffle * cfg.shuffle;
        let mut body = Vec::with_capacity(cfg.blocks);
        for i in 0..cfg.blocks {
            body.push(Rrdb::new(root, &format!("body.{i}"), cfg));
        }
        Self {
            conv_first: Conv::new(sub_path(root, "conv_first"), first_in, cfg.feat),
            body,
            conv_body: Conv::new(sub_path(root, "conv_body"), cfg.feat, cfg.feat),
            conv_up1: Conv::new(sub_path(root, "conv_up1"), cfg.feat, cfg.feat),
            conv_up2: Conv::new(sub_path(root, "conv_up2"), cfg.feat, cfg.feat),
            conv_hr: Conv::new(sub_path(root, "conv_hr"), cfg.feat, cfg.feat),
            conv_last: Conv::new(sub_path(root, "conv_last"), cfg.feat, cfg.out_ch),
            cfg: cfg.clone(),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let size = x.size();
        let h = size[2];
        let w = size[3];
        let pad_h = (self.cfg.shuffle - h % self.cfg.shuffle) % self.cfg.shuffle;
        let pad_w = (self.cfg.shuffle - w % self.cfg.shuffle) % self.cfg.shuffle;
        let padded = if pad_h != 0 || pad_w != 0 {
            x.pad([0, pad_w, 0, pad_h], "reflect", None)
        } else {
            x.shallow_clone()
        };

        let mut feat = {
            let mut input = padded.pixel_unshuffle(self.cfg.shuffle);
            if self.cfg.channels_last {
                input = input
                    .permute([0, 2, 3, 1])
                    .contiguous()
                    .permute([0, 3, 1, 2]);
            }
            self.conv_first.forward(&input)
        };
        let mut body = feat.shallow_clone();
        for block in &self.body {
            body = block.forward(&body);
        }
        body = self.conv_body.forward(&body);
        feat = feat + body;

        let mut y = upsample2(&feat);
        y = leaky_relu(self.conv_up1.forward(&y));
        y = upsample2(&y);
        y = leaky_relu(self.conv_up2.forward(&y));
        y = leaky_relu(self.conv_hr.forward(&y));
        let out = self.conv_last.forward(&y);
        out.narrow(2, 0, h * self.cfg.scale)
            .narrow(3, 0, w * self.cfg.scale)
    }
}

fn sub_path<'a>(root: &nn::Path<'a>, dotted: &str) -> nn::Path<'a> {
    dotted
        .split('.')
        .fold(root.clone(), |path, part| path.sub(part))
}

extern "C" {
    fn ee_leaky_relu_02_(tensor: *mut c_void);
    fn ee_inference_begin() -> *mut c_void;
    fn ee_inference_end(guard: *mut c_void);
}

fn leaky_relu(mut x: Tensor) -> Tensor {
    unsafe { ee_leaky_relu_02_(x.as_mut_ptr() as *mut c_void) };
    x
}

struct InferenceGuard(*mut c_void);

impl Drop for InferenceGuard {
    fn drop(&mut self) {
        unsafe { ee_inference_end(self.0) };
    }
}

fn upsample2(x: &Tensor) -> Tensor {
    let size = x.size();
    x.upsample_nearest2d([size[2] * 2, size[3] * 2], None::<f64>, None::<f64>)
}

#[derive(Debug)]
struct Args {
    input: String,
    width: i64,
    height: i64,
    frames: i64,
    model: String,
    per_batch: i64,
    channels_last: bool,
    precision: String,
    gpu: usize,
    nvml_index: u32,
    repeat: usize,
    json: Option<String>,
    dump_f32: Option<String>,
    label: String,
    num_blocks: usize,
    num_feat: i64,
    num_grow_ch: i64,
    scale: i64,
    shuffle: i64,
    in_ch: i64,
    out_ch: i64,
    cudnn_benchmark: bool,
    warmup: bool,
}

struct RunReport {
    run: usize,
    seconds: f64,
    frames: i64,
    values: u64,
    rss_after_mb: f64,
    rss_peak_mb: f64,
    gpu_baseline_mb: f64,
    gpu_peak_mb: f64,
    gpu_delta_mb: f64,
    input_seconds: f64,
    forward_seconds: f64,
    output_seconds: f64,
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv)?;
    let input = read_f32(&args.input)?;
    let expected = (args.frames * args.height * args.width * 3) as usize;
    if input.len() != expected {
        return Err(format!(
            "input size mismatch: {} f32 values, expected {}",
            input.len(),
            expected
        ));
    }

    let device = Device::Cuda(args.gpu);
    let dtype = match args.precision.as_str() {
        "half" | "float16" => Kind::Half,
        "float" | "float32" => Kind::Float,
        other => return Err(format!("invalid precision {other:?}")),
    };
    let cfg = NetConfig {
        in_ch: args.in_ch,
        out_ch: args.out_ch,
        feat: args.num_feat,
        blocks: args.num_blocks,
        grow: args.num_grow_ch,
        scale: args.scale,
        shuffle: args.shuffle,
        channels_last: args.channels_last,
    };

    let load_started = Instant::now();
    let mut vs = nn::VarStore::new(device);
    let model = {
        let root = vs.root();
        RrdbNet::new(&root, &cfg)
    };
    vs.load(&args.model)
        .map_err(|e| format!("loading {}: {e}", args.model))?;
    if dtype == Kind::Half {
        vs.set_kind(Kind::Half);
    }
    let load_seconds = load_started.elapsed().as_secs_f64();
    if args.cudnn_benchmark {
        tch::Cuda::cudnn_set_benchmark(true);
    }
    if args.warmup {
        let dummy = Tensor::zeros([1, args.in_ch, args.height, args.width], (dtype, device));
        let _ = no_grad(|| model.forward(&dummy));
        tch::Cuda::synchronize(args.gpu as i64);
    }

    let out_h = args.height * args.scale;
    let out_w = args.width * args.scale;
    let baseline_rss = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);

    for run in 1..=args.repeat {
        let sampler = GpuSampler::start(args.nvml_index)
            .map_err(|e| format!("GPU memory sampler unavailable: {e} (set --nvml-index)"))?;
        metrics::reset_peak_rss();
        tch::Cuda::synchronize(args.gpu as i64);
        let started = Instant::now();
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });

        let input_started = Instant::now();
        let input_t = Tensor::from_slice(&input)
            .reshape([args.frames, args.height, args.width, 3])
            .permute([0, 3, 1, 2])
            .to_kind(dtype);
        let input_seconds = input_started.elapsed().as_secs_f64();
        let mut out_frames = vec![0f32; (args.frames * out_h * out_w * 3) as usize];
        let mut start = 0i64;
        let mut forward_seconds = 0.0f64;
        let mut output_seconds = 0.0f64;
        while start < args.frames {
            let batch = (args.frames - start).min(args.per_batch);
            let sub = input_t.narrow(0, start, batch).to_device(device);
            let forward_started = Instant::now();
            let y = no_grad(|| model.forward(&sub));
            forward_seconds += forward_started.elapsed().as_secs_f64();
            let output_started = Instant::now();
            let y = y.to_kind(Kind::Float).permute([0, 2, 3, 1]).contiguous();
            let count = (batch * out_h * out_w * 3) as usize;
            let offset = (start * out_h * out_w * 3) as usize;
            y.copy_data(&mut out_frames[offset..], count);
            output_seconds += output_started.elapsed().as_secs_f64();
            start += batch;
        }
        tch::Cuda::synchronize(args.gpu as i64);
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        let (gpu_baseline_mb, gpu_peak_mb, gpu_delta_mb) = sampler.finish();

        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                write_f32(path, &out_frames)?;
            }
        }

        runs.push(RunReport {
            run,
            seconds,
            frames: args.frames,
            values: out_frames.len() as u64,
            rss_after_mb,
            rss_peak_mb,
            gpu_baseline_mb,
            gpu_peak_mb,
            gpu_delta_mb,
            input_seconds,
            forward_seconds,
            output_seconds,
        });
        println!(
            "run {run}: {:.4}s {} frames peak_rss={:.1} MB gpu_peak={:.1} MB delta={:.1} MB [input {:.3} forward {:.3} output {:.3}]",
            seconds,
            args.frames,
            rss_peak_mb,
            gpu_peak_mb,
            gpu_delta_mb,
            input_seconds,
            forward_seconds,
            output_seconds
        );
    }

    let json = report_json(&args, &cfg, out_w, out_h, load_seconds, baseline_rss, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

pub struct UpscaleRunner {
    _vs: nn::VarStore,
    model: RrdbNet,
    cfg: NetConfig,
    device: Device,
    dtype: Kind,
    gpu: usize,
}

impl UpscaleRunner {
    pub fn new(
        model_path: &str,
        precision: &str,
        gpu: usize,
        channels_last: bool,
    ) -> Result<Self, String> {
        let device = Device::Cuda(gpu);
        let dtype = match precision {
            "half" | "float16" => Kind::Half,
            "float" | "float32" => Kind::Float,
            other => return Err(format!("invalid precision {other:?}")),
        };
        let cfg = NetConfig {
            in_ch: 3,
            out_ch: 3,
            feat: 64,
            blocks: 23,
            grow: 32,
            scale: 2,
            shuffle: 2,
            channels_last,
        };
        let mut vs = nn::VarStore::new(device);
        let model = {
            let root = vs.root();
            RrdbNet::new(&root, &cfg)
        };
        vs.load(model_path)
            .map_err(|e| format!("loading {model_path}: {e}"))?;
        if dtype == Kind::Half {
            vs.set_kind(Kind::Half);
        }
        Ok(Self {
            _vs: vs,
            model,
            cfg,
            device,
            dtype,
            gpu,
        })
    }

    pub fn warmup(&self, width: i64, height: i64) -> Result<(), String> {
        let dummy = Tensor::zeros([1, 3, height, width], (self.dtype, self.device));
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });
        let _ = no_grad(|| self.model.forward(&dummy));
        tch::Cuda::synchronize(self.gpu as i64);
        Ok(())
    }

    pub fn run_rgb24(
        &self,
        input: &[u8],
        width: i64,
        height: i64,
        frames: i64,
        per_batch: i64,
    ) -> Result<(Vec<u8>, i64, i64), String> {
        let expected = (frames * height * width * 3) as usize;
        if input.len() != expected {
            return Err(format!(
                "upscale RGB24 input size mismatch: {} bytes, expected {expected}",
                input.len()
            ));
        }
        let out_h = height * self.cfg.scale;
        let out_w = width * self.cfg.scale;
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });
        let frame_len = (height * width * 3) as usize;
        let mut out = vec![0u8; (frames * out_h * out_w * 3) as usize];
        let mut start = 0i64;
        let mut out_off = 0usize;
        let batch_limit = per_batch.max(1);
        while start < frames {
            let batch = (frames - start).min(batch_limit);
            let rgb = &input[start as usize * frame_len..(start + batch) as usize * frame_len];
            let sub = (Tensor::from_slice(rgb)
                .reshape([batch, height, width, 3])
                .to_device(self.device)
                .permute([0, 3, 1, 2])
                .to_kind(Kind::Float)
                / 255.0)
                .to_kind(self.dtype)
                .contiguous();
            let y = no_grad(|| self.model.forward(&sub));
            let y = (y.to_kind(Kind::Float).permute([0, 2, 3, 1]).contiguous() * 255.0)
                .clamp(0.0, 255.0)
                .to_kind(Kind::Uint8)
                .contiguous();
            let count = (batch * out_h * out_w * 3) as usize;
            y.copy_data(&mut out[out_off..out_off + count], count);
            out_off += count;
            start += batch;
        }
        tch::Cuda::synchronize(self.gpu as i64);
        Ok((out, out_w, out_h))
    }
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        width: 0,
        height: 0,
        frames: 0,
        model: String::new(),
        per_batch: 1,
        channels_last: false,
        precision: "half".to_string(),
        gpu: 0,
        nvml_index: 0,
        repeat: 1,
        json: None,
        dump_f32: None,
        label: String::new(),
        num_blocks: 23,
        num_feat: 64,
        num_grow_ch: 32,
        scale: 2,
        shuffle: 2,
        in_ch: 3,
        out_ch: 3,
        cudnn_benchmark: false,
        warmup: false,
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
            "--model" => args.model = next()?,
            "--per-batch" => args.per_batch = parse_i64(&next()?, flag)?.max(1),
            "--upscale-channels-last" => args.channels_last = true,
            "--precision" => args.precision = next()?,
            "--gpu" => args.gpu = parse_usize(&next()?, flag)?,
            "--nvml-index" => args.nvml_index = parse_usize(&next()?, flag)? as u32,
            "--repeat" => args.repeat = parse_usize(&next()?, flag)?.max(1),
            "--json" => args.json = Some(next()?),
            "--dump-f32" => args.dump_f32 = Some(next()?),
            "--label" => args.label = next()?,
            "--num-blocks" => args.num_blocks = parse_usize(&next()?, flag)?,
            "--num-feat" => args.num_feat = parse_i64(&next()?, flag)?,
            "--num-grow-ch" => args.num_grow_ch = parse_i64(&next()?, flag)?,
            "--scale" => args.scale = parse_i64(&next()?, flag)?,
            "--shuffle" => args.shuffle = parse_i64(&next()?, flag)?,
            "--in-ch" => args.in_ch = parse_i64(&next()?, flag)?,
            "--out-ch" => args.out_ch = parse_i64(&next()?, flag)?,
            "--cudnn-benchmark" => args.cudnn_benchmark = true,
            "--warmup" => args.warmup = true,
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }

    if args.input.is_empty() || args.model.is_empty() {
        return Err("--input-f32 and --model are required".to_string());
    }
    if args.width <= 0 || args.height <= 0 || args.frames <= 0 {
        return Err("--width, --height and --frames must be positive".to_string());
    }
    if args.scale * args.shuffle != 4 {
        return Err(format!(
            "this implementation expects scale*shuffle=4, got {}*{}",
            args.scale, args.shuffle
        ));
    }
    Ok(args)
}

fn print_usage() {
    println!(
        "enhance-engine upscale --input-f32 FILE --width W --height H --frames N --model WEIGHTS.pt\n\
         \n\
         Options:\n\
           --per-batch N        default 1\n\
           --upscale-channels-last  use channels-last storage for super-resolution convolutions\n\
           --precision half|float  default half\n\
           --gpu N              CUDA device index, default 0\n\
           --nvml-index N       NVML GPU index for memory sampling, default 0\n\
           --repeat N           default 1\n\
           --json FILE\n\
           --dump-f32 FILE\n\
           --cudnn-benchmark    enable cuDNN autotuning\n\
           --warmup             warm up one forward before timing\n\
           --label STR"
    );
}

fn parse_i64(value: &str, flag: &str) -> Result<i64, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn read_f32(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{path}: size is not a multiple of 4"));
    }
    let mut values = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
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

fn report_json(
    args: &Args,
    cfg: &NetConfig,
    out_w: i64,
    out_h: i64,
    load_seconds: f64,
    baseline_rss_mb: f64,
    runs: &[RunReport],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"implementation\": \"rust-tch\",\n");
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}}},\n",
        json_string(&args.input),
        args.width,
        args.height,
        args.frames
    ));
    out.push_str(&format!(
        "  \"model\": {{\"path\": {}, \"num_blocks\": {}, \"num_feat\": {}, \"num_grow_ch\": {}, \"scale\": {}, \"shuffle\": {}, \"precision\": {}, \"per_batch\": {}, \"upscale_channels_last\": {}}},\n",
        json_string(&args.model),
        cfg.blocks,
        cfg.feat,
        cfg.grow,
        cfg.scale,
        cfg.shuffle,
        json_string(&args.precision),
        args.per_batch,
        cfg.channels_last
    ));
    out.push_str(&format!(
        "  \"output\": {{\"width\": {out_w}, \"height\": {out_h}}},\n"
    ));
    out.push_str(&format!("  \"model_load_seconds\": {load_seconds:.6},\n"));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    out.push_str("  \"runs\": [\n");
    for (idx, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"run\": {}, \"seconds\": {:.6}, \"frames\": {}, \"values\": {}, \"rss_after_mb\": {:.1}, \"rss_peak_mb\": {:.1}, \"gpu_nvml_baseline_mb\": {:.1}, \"gpu_nvml_peak_mb\": {:.1}, \"gpu_nvml_delta_mb\": {:.1}, \"input_seconds\": {:.6}, \"forward_seconds\": {:.6}, \"output_seconds\": {:.6}}}",
            run.run,
            run.seconds,
            run.frames,
            run.values,
            run.rss_after_mb,
            run.rss_peak_mb,
            run.gpu_baseline_mb,
            run.gpu_peak_mb,
            run.gpu_delta_mb,
            run.input_seconds,
            run.forward_seconds,
            run.output_seconds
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

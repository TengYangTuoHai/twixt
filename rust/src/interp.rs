use std::fs;
use std::io::{self, Write};
use std::os::raw::c_void;
use std::time::Instant;

use tch::nn::Module;
use tch::{nn, no_grad, CModule, Device, Kind, Tensor};

use crate::gpu_stats::GpuSampler;
use crate::metrics;

extern "C" {
    fn ee_leaky_relu_02_(tensor: *mut c_void);
    fn ee_inference_begin() -> *mut c_void;
    fn ee_inference_end(guard: *mut c_void);
    fn ee_disable_texpr_fuser();
    fn ee_enable_jit_optimizations();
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

fn sub_path<'a>(root: &nn::Path<'a>, dotted: &str) -> nn::Path<'a> {
    dotted
        .split('.')
        .fold(root.clone(), |path, part| path.sub(part))
}

struct Conv2d {
    inner: nn::Conv2D,
}

impl Conv2d {
    fn new(path: nn::Path, in_ch: i64, out_ch: i64, stride: i64) -> Self {
        let config = nn::ConvConfig {
            padding: 1,
            stride,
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

struct ConvTranspose2d {
    inner: nn::ConvTranspose2D,
}

impl ConvTranspose2d {
    fn new(path: nn::Path, in_ch: i64, out_ch: i64, kernel: i64) -> Self {
        let config = nn::ConvTransposeConfig {
            stride: 2,
            padding: 1,
            output_padding: 0,
            bias: true,
            ..Default::default()
        };
        Self {
            inner: nn::conv_transpose2d(path, in_ch, out_ch, kernel, config),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.inner.forward(x)
    }
}

struct Head {
    cnn0: Conv2d,
    cnn1: Conv2d,
    cnn2: Conv2d,
    cnn3: ConvTranspose2d,
}

impl Head {
    fn new(root: &nn::Path, out_ch: i64) -> Self {
        Self {
            cnn0: Conv2d::new(sub_path(root, "encode.cnn0"), 3, 16, 2),
            cnn1: Conv2d::new(sub_path(root, "encode.cnn1"), 16, 16, 1),
            cnn2: Conv2d::new(sub_path(root, "encode.cnn2"), 16, 16, 1),
            cnn3: ConvTranspose2d::new(sub_path(root, "encode.cnn3"), 16, out_ch, 4),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let x = leaky_relu(self.cnn0.forward(x));
        let x = leaky_relu(self.cnn1.forward(&x));
        let x = leaky_relu(self.cnn2.forward(&x));
        self.cnn3.forward(&x)
    }
}

struct ResConv {
    conv: Conv2d,
    beta: Tensor,
}

impl ResConv {
    fn new(root: &nn::Path, prefix: &str, c: i64) -> Self {
        let path = sub_path(root, prefix);
        Self {
            conv: Conv2d::new(path.sub("conv"), c, c, 1),
            beta: path.var("beta", &[1, c, 1, 1], nn::Init::Const(1.0)),
        }
    }

    fn forward(&self, mut x: Tensor) -> Tensor {
        let conv = self.conv.forward(&x);
        let y = x.addcmul_(&conv, &self.beta);
        leaky_relu(y)
    }
}

struct IFBlock {
    conv0a: Conv2d,
    conv0b: Conv2d,
    convblocks: Vec<ResConv>,
    lastconv: ConvTranspose2d,
}

impl IFBlock {
    fn new(root: &nn::Path, index: usize, in_planes: i64, c: i64) -> Self {
        let base = format!("blocks.{index}");
        let mut convblocks = Vec::with_capacity(8);
        for j in 0..8 {
            convblocks.push(ResConv::new(root, &format!("{base}.convblock.{j}"), c));
        }
        Self {
            conv0a: Conv2d::new(
                sub_path(root, &format!("{base}.conv0.0.0")),
                in_planes,
                c / 2,
                2,
            ),
            conv0b: Conv2d::new(sub_path(root, &format!("{base}.conv0.1.0")), c / 2, c, 2),
            convblocks,
            lastconv: ConvTranspose2d::new(
                sub_path(root, &format!("{base}.lastconv.0")),
                c,
                4 * 13,
                4,
            ),
        }
    }

    fn forward(&self, x: &Tensor, flow: Option<&Tensor>, scale: i64) -> (Tensor, Tensor, Tensor) {
        let size = x.size();
        let h = size[2];
        let w = size[3];
        let inv = 1.0 / scale as f64;
        let oh = h / scale;
        let ow = w / scale;
        let mut x = x.upsample_bilinear2d([oh, ow], false, Some(inv), Some(inv));
        if let Some(flow) = flow {
            let flow =
                flow.upsample_bilinear2d([oh, ow], false, Some(inv), Some(inv)) / (scale as f64);
            x = Tensor::cat(&[&x, &flow], 1);
        }
        let x = leaky_relu(self.conv0a.forward(&x));
        let mut x = leaky_relu(self.conv0b.forward(&x));
        for block in &self.convblocks {
            x = block.forward(x);
        }
        let tmp = self.lastconv.forward(&x).pixel_shuffle(2);
        let tmp = tmp.upsample_bilinear2d([h, w], false, Some(scale as f64), Some(scale as f64));
        let mut fd = tmp.narrow(1, 0, 4);
        let _ = fd.g_mul_scalar_(scale as f64);
        (fd, tmp.narrow(1, 4, 1), tmp.narrow(1, 5, 8))
    }
}

struct RifeModel {
    head: Head,
    blocks: Vec<IFBlock>,
    base_grid: Tensor,
    flow_div: Tensor,
}

impl RifeModel {
    fn new(root: &nn::Path, device: Device, ph: i64, pw: i64) -> Self {
        let head_ch = 4;
        let channels = [192, 128, 96, 64, 32];
        let first_in = 7 + 2 * head_ch;
        let next_in = 8 + 4 + 8 + 2 * head_ch;
        let mut blocks = Vec::with_capacity(5);
        for i in 0..5 {
            let in_planes = if i == 0 { first_in } else { next_in };
            blocks.push(IFBlock::new(root, i, in_planes, channels[i]));
        }

        let gx = Tensor::linspace(-1.0, 1.0, pw, (Kind::Float, device))
            .reshape([1, pw])
            .expand([ph, pw], false);
        let gy = Tensor::linspace(-1.0, 1.0, ph, (Kind::Float, device))
            .reshape([ph, 1])
            .expand([ph, pw], false);
        let base_grid = Tensor::stack(&[gx, gy], 0).unsqueeze(0);
        let flow_div =
            Tensor::from_slice(&[(pw - 1) as f32 / 2.0, (ph - 1) as f32 / 2.0]).to_device(device);

        Self {
            head: Head::new(root, head_ch),
            blocks,
            base_grid,
            flow_div,
        }
    }

    fn extract_features(&self, x: &Tensor) -> Tensor {
        self.head.forward(x)
    }

    fn warp(&self, img: &Tensor, flow: &Tensor) -> Tensor {
        let b = img.size()[0];
        let fx = flow.narrow(1, 0, 1).to_kind(Kind::Float) / self.flow_div.select(0, 0);
        let fy = flow.narrow(1, 1, 1).to_kind(Kind::Float) / self.flow_div.select(0, 1);
        let flow_norm = Tensor::cat(&[fx, fy], 1);
        let grid =
            (self.base_grid.expand([b, -1, -1, -1], false) + flow_norm).permute([0, 2, 3, 1]);
        img.to_kind(Kind::Float)
            .grid_sampler_2d(&grid, 0, 1, true)
            .to_kind(img.kind())
    }

    fn forward(
        &self,
        img0: &Tensor,
        img1: &Tensor,
        timestep: &Tensor,
        f0_in: Option<&Tensor>,
        f1_in: Option<&Tensor>,
    ) -> Tensor {
        let b = img0.size()[0];
        let f0 = f0_in
            .map(|f| f.expand([b, -1, -1, -1], false))
            .unwrap_or_else(|| self.extract_features(img0));
        let f1 = f1_in
            .map(|f| f.expand([b, -1, -1, -1], false))
            .unwrap_or_else(|| self.extract_features(img1));
        let scale_list = [16i64, 8, 4, 2, 1];
        let mut flow: Option<Tensor> = None;
        let mut mask: Option<Tensor> = None;
        let mut feat: Option<Tensor> = None;
        let mut warped0 = img0.shallow_clone();
        let mut warped1 = img1.shallow_clone();

        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(mut current_flow) = flow.take() {
                let input = Tensor::cat(
                    &[
                        &warped0,
                        &warped1,
                        &self.warp(&f0, &current_flow.narrow(1, 0, 2)),
                        &self.warp(&f1, &current_flow.narrow(1, 2, 2)),
                        timestep,
                        mask.as_ref().unwrap(),
                        feat.as_ref().unwrap(),
                    ],
                    1,
                );
                let (fd, m, f) = block.forward(&input, Some(&current_flow), scale_list[i]);
                let _ = current_flow.g_add_(&fd);
                flow = Some(current_flow);
                mask = Some(m);
                feat = Some(f);
            } else {
                let input = Tensor::cat(&[img0, img1, &f0, &f1, timestep], 1);
                let (fd, m, f) = block.forward(&input, None, scale_list[i]);
                flow = Some(fd);
                mask = Some(m);
                feat = Some(f);
            }
            let current_flow = flow.as_ref().unwrap();
            warped0 = self.warp(img0, &current_flow.narrow(1, 0, 2));
            warped1 = self.warp(img1, &current_flow.narrow(1, 2, 2));
        }
        let mut weight = mask.unwrap();
        let _ = weight.sigmoid_();
        warped1.lerp_tensor_(&warped0, &weight)
    }
}

struct NativeBackend {
    _vs: nn::VarStore,
    model: RifeModel,
}

enum Backend {
    Native(NativeBackend),
    Jit(CModule),
}

impl Backend {
    fn extract_features(&self, img: &Tensor) -> Result<Tensor, String> {
        match self {
            Self::Native(native) => Ok(native.model.extract_features(img)),
            Self::Jit(module) => module
                .method_ts("extract_features", &[img])
                .map_err(|e| format!("TorchScript extract_features: {e}")),
        }
    }

    fn forward(
        &self,
        img0: &Tensor,
        img1: &Tensor,
        timestep: &Tensor,
        f0: &Tensor,
        f1: &Tensor,
    ) -> Result<Tensor, String> {
        match self {
            Self::Native(native) => {
                Ok(native
                    .model
                    .forward(img0, img1, timestep, Some(f0), Some(f1)))
            }
            Self::Jit(module) => module
                .forward_ts(&[img0, img1, timestep, f0, f1])
                .map_err(|e| format!("TorchScript forward: {e}")),
        }
    }
}

#[derive(Debug)]
struct Args {
    input: String,
    width: i64,
    height: i64,
    frames: i64,
    multiplier: i64,
    model: String,
    jit: Option<String>,
    jit_fuse: bool,
    precision: String,
    gpu: usize,
    nvml_index: u32,
    batch: Option<i64>,
    repeat: usize,
    warmup: bool,
    json: Option<String>,
    dump_f32: Option<String>,
    label: String,
    debug_dir: Option<String>,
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
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv)?;
    let input_len = args.frames * args.height * args.width * 3;
    let input = read_f32(&args.input, input_len as usize)?;
    let device = Device::Cuda(args.gpu);
    let dtype = match args.precision.as_str() {
        "half" | "float16" => Kind::Half,
        "float" | "float32" => Kind::Float,
        other => return Err(format!("invalid precision {other:?}")),
    };

    let pad_h = (64 - args.height % 64) % 64;
    let pad_w = (64 - args.width % 64) % 64;
    let ph = args.height + pad_h;
    let pw = args.width + pad_w;

    let load_started = Instant::now();
    let backend = if let Some(jit) = args.jit.as_deref() {
        if dtype != Kind::Half {
            return Err("TorchScript RIFE export is fp16; use --precision half".into());
        }
        Backend::Jit(
            CModule::load_on_device(jit, device)
                .map_err(|e| format!("loading TorchScript {jit}: {e}"))?,
        )
    } else {
        let mut vs = nn::VarStore::new(device);
        let model = {
            let root = vs.root();
            RifeModel::new(&root, device, ph, pw)
        };
        vs.load(&args.model)
            .map_err(|e| format!("loading {}: {e}", args.model))?;
        if dtype == Kind::Half {
            vs.set_kind(Kind::Half);
        }
        Backend::Native(NativeBackend { _vs: vs, model })
    };
    let load_seconds = load_started.elapsed().as_secs_f64();
    if args.jit.is_some() {
        unsafe { ee_enable_jit_optimizations() };
        if !args.jit_fuse {
            unsafe { ee_disable_texpr_fuser() };
        }
    }

    let num_interp = args.multiplier - 1;
    let batch = args.batch.unwrap_or(num_interp).clamp(1, num_interp);
    let total_out = (args.frames - 1) * args.multiplier + 1;
    let baseline_rss = metrics::read_status().0;
    let mut runs = Vec::with_capacity(args.repeat);
    let out_t = Tensor::zeros(
        [total_out, args.height, args.width, 3],
        (Kind::Float, Device::Cpu),
    );
    let t_values: Vec<f32> = (1..args.multiplier)
        .map(|k| k as f32 / args.multiplier as f32)
        .collect();

    let warmup_runs = usize::from(args.warmup);
    for pass in 0..(warmup_runs + args.repeat) {
        let timed_run = pass >= warmup_runs;
        let run = if timed_run { pass - warmup_runs + 1 } else { 0 };
        let sampler =
            if timed_run {
                Some(GpuSampler::start(args.nvml_index).map_err(|e| {
                    format!("GPU memory sampler unavailable: {e} (set --nvml-index)")
                })?)
            } else {
                None
            };
        if timed_run {
            metrics::reset_peak_rss();
        }
        tch::Cuda::synchronize(args.gpu as i64);
        let started = Instant::now();
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });

        out_t
            .narrow(0, 0, 1)
            .copy_(&input_frame_tensor(&input, 0, &args));
        let mut out_idx = 1usize;
        let mut prev: Option<Tensor> = None;
        let mut cache: Option<Tensor> = None;
        for i in 0..args.frames - 1 {
            let img0 = match prev.take() {
                Some(frame) => frame,
                None => prepare_frame(&input, i, &args, dtype, device, pad_h, pad_w)?,
            };
            let img1 = prepare_frame(&input, i + 1, &args, dtype, device, pad_h, pad_w)?;
            prev = Some(img1.shallow_clone());

            let f0 = match cache.take() {
                Some(tensor) => tensor.contiguous(),
                None => backend.extract_features(&img0)?,
            };
            let f1 = backend.extract_features(&img1)?.contiguous();
            cache = Some(f1.shallow_clone());

            if i == 0 && timed_run && run == 1 {
                if let Some(dir) = args.debug_dir.as_deref() {
                    fs::create_dir_all(dir).map_err(|e| format!("create {dir}: {e}"))?;
                    dump_tensor(dir, "rs_img0", &img0)?;
                    dump_tensor(dir, "rs_img1", &img1)?;
                    dump_tensor(dir, "rs_f0", &f0)?;
                    dump_tensor(dir, "rs_f1", &f1)?;
                    if let Backend::Native(native) = &backend {
                        let ts = build_ts(&t_values[..1], dtype, device, ph, pw);
                        let input = Tensor::cat(&[&img0, &img1, &f0, &f1, &ts], 1);
                        let (fd, mask, feat) = native.model.blocks[0].forward(&input, None, 16);
                        dump_tensor(dir, "rs_fd0", &fd)?;
                        dump_tensor(dir, "rs_mask0", &mask)?;
                        dump_tensor(dir, "rs_feat0", &feat)?;
                    } else {
                        if let Backend::Jit(module) = &backend {
                            let no_args: [Tensor; 0] = [];
                            if let Ok(grid) = module.method_ts("base_grid_out", &no_args) {
                                eprintln!(
                                    "base_grid kind={:?} device={:?} size={:?} contiguous={}",
                                    grid.kind(),
                                    grid.device(),
                                    grid.size(),
                                    grid.is_contiguous()
                                );
                                dump_tensor(dir, "rs_base_grid", &grid)?;
                            }
                            if let Ok(div) = module.method_ts("flow_div_out", &no_args) {
                                eprintln!(
                                    "flow_div kind={:?} device={:?} size={:?}",
                                    div.kind(),
                                    div.device(),
                                    div.size()
                                );
                            }
                            let flow = f0.narrow(1, 0, 2);
                            if let Ok(warped) = module.method_ts("warp_out", &[&img0, &flow]) {
                                dump_tensor(dir, "rs_warp0", &warped)?;
                            }
                            let ts = build_ts(&t_values[..1], dtype, device, ph, pw);
                            let block_input = Tensor::cat(&[&img0, &img1, &f0, &f1, &ts], 1);
                            for (method, name) in [
                                ("block0_fd", "rs_block0_fd"),
                                ("block0_mask", "rs_block0_mask"),
                                ("block0_feat", "rs_block0_feat"),
                            ] {
                                if let Ok(tensor) = module.method_ts(method, &[&block_input]) {
                                    dump_tensor(dir, name, &tensor)?;
                                }
                            }
                        }
                        let ts = build_ts(&t_values[..1], dtype, device, ph, pw);
                        let mids = no_grad(|| backend.forward(&img0, &img1, &ts, &f0, &f1))?;
                        dump_tensor(dir, "rs_mid", &mids)?;
                    }
                }
            }

            let mut j = 0i64;
            while j < num_interp {
                let b = batch.min(num_interp - j);
                let ts_values = &t_values[j as usize..(j + b) as usize];
                let ts = Tensor::from_slice(ts_values)
                    .to_kind(dtype)
                    .to_device(device)
                    .reshape([b, 1, 1, 1])
                    .expand([b, 1, ph, pw], false);
                let img0b = img0.expand([b, -1, -1, -1], false);
                let img1b = img1.expand([b, -1, -1, -1], false);
                let f0b = f0.expand([b, -1, -1, -1], false);
                let f1b = f1.expand([b, -1, -1, -1], false);
                let mids = no_grad(|| backend.forward(&img0b, &img1b, &ts, &f0b, &f1b))?;
                let mids = mids
                    .narrow(2, 0, args.height)
                    .narrow(3, 0, args.width)
                    .clamp_min(0.0)
                    .clamp_max(1.0)
                    .to_kind(Kind::Float)
                    .permute([0, 2, 3, 1])
                    .contiguous();
                out_t.narrow(0, out_idx as i64, b).copy_(&mids);
                out_idx += b as usize;
                j += b;
            }

            out_t
                .narrow(0, out_idx as i64, 1)
                .copy_(&input_frame_tensor(&input, i + 1, &args));
            out_idx += 1;
        }
        tch::Cuda::synchronize(args.gpu as i64);
        if !timed_run {
            continue;
        }
        let seconds = started.elapsed().as_secs_f64();
        let (rss_after_mb, rss_peak_mb) = metrics::read_status();
        let (gpu_baseline_mb, gpu_peak_mb, gpu_delta_mb) = sampler.unwrap().finish();
        if run == 1 {
            if let Some(path) = args.dump_f32.as_deref() {
                let mut out = vec![0f32; out_t.numel()];
                let len = out.len();
                out_t.copy_data(&mut out, len);
                write_f32(path, &out)?;
            }
        }
        runs.push(RunReport {
            run,
            seconds,
            frames: total_out,
            values: out_t.numel() as u64,
            rss_after_mb,
            rss_peak_mb,
            gpu_baseline_mb,
            gpu_peak_mb,
            gpu_delta_mb,
        });
        println!(
            "run {run}: {:.4}s {} frames peak_rss={:.1} MB gpu_peak={:.1} MB delta={:.1} MB",
            seconds, total_out, rss_peak_mb, gpu_peak_mb, gpu_delta_mb
        );
    }

    let json = report_json(&args, total_out, load_seconds, baseline_rss, &runs);
    if let Some(path) = args.json.as_deref() {
        fs::write(path, &json).map_err(|e| format!("write {path}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn interpolate_native(
    input: &[f32],
    width: i64,
    height: i64,
    frames: i64,
    multiplier: i64,
    batch: i64,
    model_path: &str,
    precision: &str,
    gpu: usize,
    include_first: bool,
) -> Result<Vec<f32>, String> {
    let expected = (frames * height * width * 3) as usize;
    if input.len() != expected {
        return Err(format!(
            "interp input size mismatch: {} f32 values, expected {expected}",
            input.len()
        ));
    }
    let frame_len = (height * width * 3) as usize;
    if multiplier < 2 {
        return Ok(if include_first {
            input.to_vec()
        } else {
            input[frame_len..].to_vec()
        });
    }
    let args = Args {
        input: String::new(),
        width,
        height,
        frames,
        multiplier,
        model: model_path.to_string(),
        jit: None,
        jit_fuse: true,
        precision: precision.to_string(),
        gpu,
        nvml_index: 0,
        batch: Some(batch),
        repeat: 1,
        warmup: false,
        json: None,
        dump_f32: None,
        label: String::new(),
        debug_dir: None,
    };
    let device = Device::Cuda(gpu);
    let dtype = match precision {
        "half" | "float16" => Kind::Half,
        "float" | "float32" => Kind::Float,
        other => return Err(format!("invalid precision {other:?}")),
    };
    let pad_h = (64 - height % 64) % 64;
    let pad_w = (64 - width % 64) % 64;
    let ph = height + pad_h;
    let pw = width + pad_w;
    let mut vs = nn::VarStore::new(device);
    let model = {
        let root = vs.root();
        RifeModel::new(&root, device, ph, pw)
    };
    vs.load(model_path)
        .map_err(|e| format!("loading {model_path}: {e}"))?;
    if dtype == Kind::Half {
        vs.set_kind(Kind::Half);
    }

    let num_interp = multiplier - 1;
    let batch = batch.clamp(1, num_interp);
    let total_out = (frames - 1) * multiplier + i64::from(include_first);
    let t_values: Vec<f32> = (1..multiplier)
        .map(|k| k as f32 / multiplier as f32)
        .collect();
    let mut out = vec![0f32; total_out as usize * frame_len];
    let mut out_idx = 0usize;
    if include_first {
        out[..frame_len].copy_from_slice(&input[..frame_len]);
        out_idx = 1;
    }
    let _inference = InferenceGuard(unsafe { ee_inference_begin() });
    let mut prev: Option<Tensor> = None;
    let mut cache: Option<Tensor> = None;
    for i in 0..frames - 1 {
        let img0 = match prev.take() {
            Some(frame) => frame,
            None => prepare_frame(input, i, &args, dtype, device, pad_h, pad_w)?,
        };
        let img1 = prepare_frame(input, i + 1, &args, dtype, device, pad_h, pad_w)?;
        prev = Some(img1.shallow_clone());
        let f0 = match cache.take() {
            Some(tensor) => tensor.contiguous(),
            None => model.extract_features(&img0),
        };
        let f1 = model.extract_features(&img1).contiguous();
        cache = Some(f1.shallow_clone());

        let mut j = 0i64;
        while j < num_interp {
            let b = batch.min(num_interp - j);
            let ts = build_ts(
                &t_values[j as usize..(j + b) as usize],
                dtype,
                device,
                ph,
                pw,
            );
            let img0b = img0.expand([b, -1, -1, -1], false);
            let img1b = img1.expand([b, -1, -1, -1], false);
            let f0b = f0.expand([b, -1, -1, -1], false);
            let f1b = f1.expand([b, -1, -1, -1], false);
            let mids = no_grad(|| model.forward(&img0b, &img1b, &ts, Some(&f0b), Some(&f1b)));
            let mids = mids
                .narrow(2, 0, height)
                .narrow(3, 0, width)
                .clamp_min(0.0)
                .clamp_max(1.0)
                .to_kind(Kind::Float)
                .permute([0, 2, 3, 1])
                .contiguous();
            let mut cpu = Tensor::empty([b, height, width, 3], (Kind::Float, Device::Cpu));
            cpu.copy_(&mids);
            let count = (b * height * width * 3) as usize;
            cpu.copy_data(
                &mut out[out_idx * frame_len..out_idx * frame_len + count],
                count,
            );
            out_idx += b as usize;
            j += b;
        }
        let src = (i + 1) as usize * frame_len;
        out[out_idx * frame_len..out_idx * frame_len + frame_len]
            .copy_from_slice(&input[src..src + frame_len]);
        out_idx += 1;
    }
    tch::Cuda::synchronize(gpu as i64);
    Ok(out)
}

pub struct InterpRunner {
    _vs: nn::VarStore,
    model: RifeModel,
    args: Args,
    device: Device,
    dtype: Kind,
    ph: i64,
    pw: i64,
    gpu: usize,
}

impl InterpRunner {
    pub fn new(
        width: i64,
        height: i64,
        model_path: &str,
        precision: &str,
        gpu: usize,
    ) -> Result<Self, String> {
        let device = Device::Cuda(gpu);
        let dtype = match precision {
            "half" | "float16" => Kind::Half,
            "float" | "float32" => Kind::Float,
            other => return Err(format!("invalid precision {other:?}")),
        };
        let pad_h = (64 - height % 64) % 64;
        let pad_w = (64 - width % 64) % 64;
        let ph = height + pad_h;
        let pw = width + pad_w;
        let mut vs = nn::VarStore::new(device);
        let model = {
            let root = vs.root();
            RifeModel::new(&root, device, ph, pw)
        };
        vs.load(model_path)
            .map_err(|e| format!("loading {model_path}: {e}"))?;
        if dtype == Kind::Half {
            vs.set_kind(Kind::Half);
        }
        let args = Args {
            input: String::new(),
            width,
            height,
            frames: 0,
            multiplier: 2,
            model: model_path.to_string(),
            jit: None,
            jit_fuse: true,
            precision: precision.to_string(),
            gpu,
            nvml_index: 0,
            batch: None,
            repeat: 1,
            warmup: false,
            json: None,
            dump_f32: None,
            label: String::new(),
            debug_dir: None,
        };
        Ok(Self {
            _vs: vs,
            model,
            args,
            device,
            dtype,
            ph,
            pw,
            gpu,
        })
    }

    #[allow(dead_code)]
    pub fn warmup(&self, batch: i64) -> Result<(), String> {
        let b = batch.max(1);
        let img0 = Tensor::zeros([b, 3, self.ph, self.pw], (self.dtype, self.device));
        let f0 = Tensor::zeros([b, 4, self.ph, self.pw], (self.dtype, self.device));
        let ts = Tensor::from(0.5f64)
            .to_kind(self.dtype)
            .to_device(self.device)
            .expand([b, 1, self.ph, self.pw], false);
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });
        let _ = no_grad(|| self.model.forward(&img0, &img0, &ts, Some(&f0), Some(&f0)));
        tch::Cuda::synchronize(self.gpu as i64);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_with_prefix_to<F, K>(
        &self,
        prefix: Option<&[f32]>,
        input: &[f32],
        frames: i64,
        multiplier: i64,
        batch: i64,
        include_first: bool,
        keep_frame: K,
        mut emit: F,
    ) -> Result<usize, String>
    where
        F: FnMut(&[u8], usize) -> Result<(), String>,
        K: Fn(usize) -> bool,
    {
        let expected = (frames * self.args.height * self.args.width * 3) as usize;
        if input.len() != expected {
            return Err(format!(
                "interp input size mismatch: {} f32 values, expected {expected}",
                input.len()
            ));
        }
        let frame_len = (self.args.height * self.args.width * 3) as usize;
        if prefix.is_some_and(|frame| frame.len() != frame_len) {
            return Err(format!(
                "interp prefix has wrong size, expected {frame_len} f32 values"
            ));
        }
        let source_frames = frames as usize + usize::from(prefix.is_some());
        let frame = |index: usize| -> &[f32] {
            if let Some(prefix) = prefix {
                if index == 0 {
                    return prefix;
                }
                let start = (index - 1) * frame_len;
                return &input[start..start + frame_len];
            }
            let start = index * frame_len;
            &input[start..start + frame_len]
        };
        let mut source_rgb = vec![0u8; frame_len];
        if multiplier < 2 {
            let first = usize::from(!include_first);
            for frame_index in first..source_frames {
                let local_index = frame_index - first;
                if keep_frame(local_index) {
                    crate::encode::f32_to_rgb24_into(frame(frame_index), &mut source_rgb);
                    emit(&source_rgb, local_index)?;
                }
            }
            return Ok(source_frames - first);
        }
        let num_interp = multiplier - 1;
        let batch = batch.clamp(1, num_interp);
        let total_out = ((source_frames as i64 - 1) * multiplier + i64::from(include_first))
            .max(i64::from(include_first));
        let t_values: Vec<f32> = (1..multiplier)
            .map(|k| k as f32 / multiplier as f32)
            .collect();
        if include_first && keep_frame(0) {
            crate::encode::f32_to_rgb24_into(frame(0), &mut source_rgb);
            emit(&source_rgb, 0)?;
        }
        let mut output_batch = Vec::new();
        let _inference = InferenceGuard(unsafe { ee_inference_begin() });
        let prepare = |index| {
            prepare_frame_slice(
                frame(index),
                &self.args,
                self.dtype,
                self.device,
                self.ph - self.args.height,
                self.pw - self.args.width,
            )
        };
        let mut cached_endpoint = None;
        let mut selected = Vec::with_capacity(num_interp as usize);
        for i in 0..source_frames - 1 {
            let pair_start = usize::from(include_first) + i * multiplier as usize;
            selected.clear();
            selected.extend((0..num_interp).filter(|&j| keep_frame(pair_start + j as usize)));
            if selected.is_empty() {
                cached_endpoint = None;
            } else {
                let (img0, f0) = match cached_endpoint.take() {
                    Some(endpoint) => endpoint,
                    None => {
                        let img = prepare(i)?;
                        let features = self.model.extract_features(&img);
                        (img, features)
                    }
                };
                let img1 = prepare(i + 1)?;
                let f1 = self.model.extract_features(&img1).contiguous();
                for selected_batch in selected.chunks(batch as usize) {
                    let b = selected_batch.len() as i64;
                    let timestep_values: Vec<f32> = selected_batch
                        .iter()
                        .map(|&j| t_values[j as usize])
                        .collect();
                    let ts = build_ts(&timestep_values, self.dtype, self.device, self.ph, self.pw);
                    let img0b = img0.expand([b, -1, -1, -1], false);
                    let img1b = img1.expand([b, -1, -1, -1], false);
                    let f0b = f0.expand([b, -1, -1, -1], false);
                    let f1b = f1.expand([b, -1, -1, -1], false);
                    let mids = no_grad(|| {
                        self.model
                            .forward(&img0b, &img1b, &ts, Some(&f0b), Some(&f1b))
                    });
                    let mids = mids
                        .narrow(2, 0, self.args.height)
                        .narrow(3, 0, self.args.width)
                        .clamp_min(0.0)
                        .clamp_max(1.0)
                        .permute([0, 2, 3, 1])
                        .to_kind(Kind::Float)
                        * 255.0;
                    let mids = mids.clamp(0.0, 255.0).to_kind(Kind::Uint8).contiguous();
                    let count = (b * self.args.height * self.args.width * 3) as usize;
                    if output_batch.len() < count {
                        output_batch.resize(count, 0u8);
                    }
                    mids.copy_data(&mut output_batch[..count], count);
                    for (frame_index, &j) in selected_batch.iter().enumerate() {
                        let start = frame_index * frame_len;
                        emit(
                            &output_batch[start..start + frame_len],
                            pair_start + j as usize,
                        )?;
                    }
                }
                cached_endpoint = Some((img1, f1));
            }
            let source_index = pair_start + num_interp as usize;
            if keep_frame(source_index) {
                crate::encode::f32_to_rgb24_into(frame(i + 1), &mut source_rgb);
                emit(&source_rgb, source_index)?;
            }
        }
        tch::Cuda::synchronize(self.gpu as i64);
        Ok(total_out as usize)
    }
}

fn prepare_frame(
    input: &[f32],
    index: i64,
    args: &Args,
    dtype: Kind,
    device: Device,
    pad_h: i64,
    pad_w: i64,
) -> Result<Tensor, String> {
    let frame_len = (args.height * args.width * 3) as usize;
    let start = index as usize * frame_len;
    prepare_frame_slice(
        &input[start..start + frame_len],
        args,
        dtype,
        device,
        pad_h,
        pad_w,
    )
}

fn prepare_frame_slice(
    input: &[f32],
    args: &Args,
    dtype: Kind,
    device: Device,
    pad_h: i64,
    pad_w: i64,
) -> Result<Tensor, String> {
    let frame_len = (args.height * args.width * 3) as usize;
    if input.len() != frame_len {
        return Err(format!(
            "frame has {} f32 values, expected {frame_len}",
            input.len()
        ));
    }
    let frame = unsafe {
        Tensor::from_blob(
            input.as_ptr() as *const u8,
            &[1, args.height, args.width, 3],
            &[args.height * args.width * 3, args.width * 3, 3, 1],
            Kind::Float,
            Device::Cpu,
        )
    }
    .to_device(device)
    .permute([0, 3, 1, 2])
    .to_kind(dtype)
    .contiguous();
    if pad_h != 0 || pad_w != 0 {
        Ok(frame.pad([0, pad_w, 0, pad_h], "reflect", None))
    } else {
        Ok(frame)
    }
}

fn input_frame_tensor(input: &[f32], index: i64, args: &Args) -> Tensor {
    let frame_len = (args.height * args.width * 3) as usize;
    let start = index as usize * frame_len;
    unsafe {
        Tensor::from_blob(
            input[start..].as_ptr() as *const u8,
            &[1, args.height, args.width, 3],
            &[frame_len as i64, args.width * 3, 3, 1],
            Kind::Float,
            Device::Cpu,
        )
    }
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        input: String::new(),
        width: 0,
        height: 0,
        frames: 0,
        multiplier: 2,
        model: String::new(),
        jit: None,
        jit_fuse: true,
        precision: "half".to_string(),
        gpu: 0,
        nvml_index: 0,
        batch: None,
        repeat: 1,
        warmup: false,
        json: None,
        dump_f32: None,
        label: String::new(),
        debug_dir: None,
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
            "--multiplier" => args.multiplier = parse_i64(&next()?, flag)?.clamp(2, 16),
            "--model" => args.model = next()?,
            "--jit" => args.jit = Some(next()?),
            "--no-jit-fuse" => args.jit_fuse = false,
            "--precision" => args.precision = next()?,
            "--gpu" => args.gpu = parse_i64(&next()?, flag)? as usize,
            "--nvml-index" => args.nvml_index = parse_i64(&next()?, flag)? as u32,
            "--batch" => args.batch = Some(parse_i64(&next()?, flag)?.max(1)),
            "--repeat" => args.repeat = parse_i64(&next()?, flag)?.max(1) as usize,
            "--warmup" => args.warmup = true,
            "--json" => args.json = Some(next()?),
            "--dump-f32" => args.dump_f32 = Some(next()?),
            "--label" => args.label = next()?,
            "--debug-dir" => args.debug_dir = Some(next()?),
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if args.input.is_empty() || (args.model.is_empty() && args.jit.is_none()) || args.frames < 2 {
        return Err("--input-f32 (--model or --jit) --frames (>=2) required".into());
    }
    if args.width <= 0 || args.height <= 0 {
        return Err("--width/--height required".into());
    }
    Ok(args)
}

fn parse_i64(value: &str, flag: &str) -> Result<i64, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn print_usage() {
    println!(
        "enhance-engine interp --input-f32 FILE --width W --height H --frames N \
         --multiplier M (--model WEIGHTS.pt | --jit MODULE.pt) [--batch N] \
         [--no-jit-fuse] [--precision half|float] [--gpu N] [--nvml-index N] \
         [--repeat N] [--warmup] [--json FILE] [--dump-f32 FILE]"
    );
}

fn build_ts(values: &[f32], dtype: Kind, device: Device, ph: i64, pw: i64) -> Tensor {
    let b = values.len() as i64;
    Tensor::from_slice(values)
        .to_kind(dtype)
        .to_device(device)
        .reshape([b, 1, 1, 1])
        .expand([b, 1, ph, pw], false)
}

fn dump_tensor(dir: &str, name: &str, tensor: &Tensor) -> Result<(), String> {
    let t = tensor
        .to_kind(Kind::Float)
        .to_device(Device::Cpu)
        .contiguous();
    let shape = t.size();
    let values = t.numel() as usize;
    let mut data = vec![0f32; values];
    t.copy_data(&mut data, values);
    let path = format!("{dir}/{name}.f32");
    write_f32(&path, &data)?;
    let shape_path = format!("{dir}/{name}.shape");
    fs::write(
        shape_path,
        format!("{} {} {}\n", shape[1], shape[2], shape[3]),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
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

fn report_json(
    args: &Args,
    total_out: i64,
    load_seconds: f64,
    baseline_rss_mb: f64,
    runs: &[RunReport],
) -> String {
    let implementation = if args.jit.is_some() {
        "rust-rife-torchscript"
    } else {
        "rust-rife"
    };
    let model_path = args.jit.as_deref().unwrap_or(&args.model);
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"implementation\": {},\n",
        json_string(implementation)
    ));
    out.push_str(&format!("  \"label\": {},\n", json_string(&args.label)));
    out.push_str(&format!(
        "  \"input\": {{\"path\": {}, \"width\": {}, \"height\": {}, \"frames\": {}}},\n",
        json_string(&args.input),
        args.width,
        args.height,
        args.frames
    ));
    out.push_str(&format!(
        "  \"model\": {{\"path\": {}, \"multiplier\": {}, \"precision\": {}, \"batch\": {}, \"jit_fuse\": {}}},\n",
        json_string(model_path),
        args.multiplier,
        json_string(&args.precision),
        args.batch.unwrap_or(args.multiplier - 1),
        args.jit_fuse
    ));
    out.push_str(&format!(
        "  \"output\": {{\"frames\": {total_out}, \"width\": {}, \"height\": {}}},\n",
        args.width, args.height
    ));
    out.push_str(&format!("  \"model_load_seconds\": {load_seconds:.6},\n"));
    out.push_str(&format!("  \"baseline_rss_mb\": {baseline_rss_mb:.1},\n"));
    let mut seconds: Vec<f64> = runs.iter().map(|run| run.seconds).collect();
    seconds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if seconds.is_empty() {
        0.0
    } else if seconds.len() % 2 == 1 {
        seconds[seconds.len() / 2]
    } else {
        (seconds[seconds.len() / 2 - 1] + seconds[seconds.len() / 2]) / 2.0
    };
    out.push_str(&format!("  \"median_seconds\": {median:.6},\n"));
    out.push_str("  \"runs\": [\n");
    for (idx, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"run\": {}, \"seconds\": {:.6}, \"frames\": {}, \"values\": {}, \"rss_after_mb\": {:.1}, \"rss_peak_mb\": {:.1}, \"gpu_nvml_baseline_mb\": {:.1}, \"gpu_nvml_peak_mb\": {:.1}, \"gpu_nvml_delta_mb\": {:.1}}}",
            run.run,
            run.seconds,
            run.frames,
            run.values,
            run.rss_after_mb,
            run.rss_peak_mb,
            run.gpu_baseline_mb,
            run.gpu_peak_mb,
            run.gpu_delta_mb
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

use std::os::raw::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const NVML_SUCCESS: i32 = 0;

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

extern "C" {
    fn nvmlInit_v2() -> i32;
    fn nvmlShutdown() -> i32;
    fn nvmlDeviceGetHandleByIndex_v2(index: u32, device: *mut *mut c_void) -> i32;
    fn nvmlDeviceGetMemoryInfo(device: *mut c_void, memory: *mut NvmlMemory) -> i32;
}

pub(crate) struct GpuSampler {
    stop: Arc<AtomicBool>,
    peak_bytes: Arc<AtomicU64>,
    handle: Option<thread::JoinHandle<()>>,
    nvml_device: usize,
    baseline_bytes: u64,
}

impl GpuSampler {
    pub(crate) fn start(index: u32) -> Result<Self, String> {
        unsafe {
            if nvmlInit_v2() != NVML_SUCCESS {
                return Err("nvmlInit_v2 failed".to_string());
            }
        }

        let mut device = ptr::null_mut();
        let rc = unsafe { nvmlDeviceGetHandleByIndex_v2(index, &mut device) };
        if rc != NVML_SUCCESS || device.is_null() {
            unsafe {
                nvmlShutdown();
            }
            return Err(format!(
                "nvmlDeviceGetHandleByIndex_v2({index}) failed: {rc}"
            ));
        }

        let mut memory = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        let rc = unsafe { nvmlDeviceGetMemoryInfo(device, &mut memory) };
        if rc != NVML_SUCCESS {
            unsafe {
                nvmlShutdown();
            }
            return Err(format!("nvmlDeviceGetMemoryInfo failed: {rc}"));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let peak_bytes = Arc::new(AtomicU64::new(memory.used));
        let stop_thread = Arc::clone(&stop);
        let peak_thread = Arc::clone(&peak_bytes);
        let device_addr = device as usize;
        let handle = thread::spawn(move || {
            let device = device_addr as *mut c_void;
            loop {
                let mut memory = NvmlMemory {
                    total: 0,
                    free: 0,
                    used: 0,
                };
                if unsafe { nvmlDeviceGetMemoryInfo(device, &mut memory) } == NVML_SUCCESS {
                    peak_thread.fetch_max(memory.used, Ordering::Relaxed);
                }
                if stop_thread.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        });

        Ok(Self {
            stop,
            peak_bytes,
            handle: Some(handle),
            nvml_device: device as usize,
            baseline_bytes: memory.used,
        })
    }

    pub(crate) fn finish(mut self) -> (f64, f64, f64) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let device = self.nvml_device as *mut c_void;
        let mut memory = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        if unsafe { nvmlDeviceGetMemoryInfo(device, &mut memory) } == NVML_SUCCESS {
            self.peak_bytes.fetch_max(memory.used, Ordering::Relaxed);
        }
        unsafe {
            nvmlShutdown();
        }
        let baseline = bytes_to_mb(self.baseline_bytes);
        let peak = bytes_to_mb(self.peak_bytes.load(Ordering::Relaxed));
        (baseline, peak, peak - baseline)
    }
}

fn bytes_to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub fn read_status() -> (f64, f64) {
    let text = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss_kb = 0u64;
    let mut hwm_kb = 0u64;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("VmRSS:") {
            rss_kb = first_number(v);
        } else if let Some(v) = line.strip_prefix("VmHWM:") {
            hwm_kb = first_number(v);
        }
    }
    (kb_to_mb(rss_kb), kb_to_mb(hwm_kb))
}

pub fn reset_peak_rss() {
    let _ = fs::write("/proc/self/clear_refs", "5");
}

fn first_number(text: &str) -> u64 {
    text.split_whitespace()
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

pub fn kb_to_mb(kb: u64) -> f64 {
    (kb as f64) / 1024.0
}

fn vm_hwm_kb(pid: u32) -> Option<u64> {
    let text = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            return Some(first_number(v));
        }
    }
    None
}

pub struct ChildMonitor {
    stop: Arc<AtomicBool>,
    peak_kb: Arc<AtomicU64>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ChildMonitor {
    pub fn start(pid: u32) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak_kb = Arc::new(AtomicU64::new(0));
        let stop_thread = Arc::clone(&stop);
        let peak_thread = Arc::clone(&peak_kb);
        let handle = thread::spawn(move || loop {
            if let Some(kb) = vm_hwm_kb(pid) {
                peak_thread.fetch_max(kb, Ordering::Relaxed);
            }
            if stop_thread.load(Ordering::Relaxed) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        });
        Self {
            stop,
            peak_kb,
            handle: Some(handle),
        }
    }

    pub fn finish(mut self) -> f64 {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        kb_to_mb(self.peak_kb.load(Ordering::Relaxed))
    }
}

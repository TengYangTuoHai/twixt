use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{rejection::QueryRejection, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio_util::io::ReaderStream;

const USAGE: &str = "twixt serve --upscale-model WEIGHTS.pt --interp-model WEIGHTS.pt \
    [--bind 127.0.0.1:8080] [--gpu 0|0,1,...]\n\
    Environment: ENHANCE_GPUS (default 0), ENHANCE_NVENC_CQ (1..51, default x264), ENHANCE_WORKERS (default 1), ENHANCE_QUEUE_SIZE (default 4)";
const MAX_UPLOAD: u64 = 1024 * 1024 * 1024;

struct Server {
    executable: PathBuf,
    upscale_model: PathBuf,
    interp_model: PathBuf,
    gpus: String,
    nvenc_cq: Option<u8>,
    admission: Semaphore,
    workers: Semaphore,
    downloads: Arc<Semaphore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    width: u32,
    height: u32,
    target_fps: Option<f64>,
    blend: Option<f64>,
    crf: Option<u8>,
}

#[derive(Serialize)]
struct Message {
    error: &'static str,
}

type ApiError = (StatusCode, Json<Message>);

fn error(status: StatusCode, message: &'static str) -> ApiError {
    (status, Json(Message { error: message }))
}

fn internal(cause: impl std::fmt::Display) -> ApiError {
    eprintln!("enhance request failed: {cause}");
    error(StatusCode::INTERNAL_SERVER_ERROR, "video processing failed")
}

fn env_count(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(s) => s.parse().map_err(|_| format!("invalid {name}: {s}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(format!("invalid {name}: {e}")),
    }
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let mut bind: SocketAddr = ([127, 0, 0, 1], 8080).into();
    let mut upscale_model = None;
    let mut interp_model = None;
    let mut gpus = std::env::var("ENHANCE_GPUS").unwrap_or_else(|_| "0".into());
    let mut args = argv.iter();
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--bind" => {
                bind = value()?
                    .parse()
                    .map_err(|e| format!("invalid --bind: {e}"))?
            }
            "--gpu" => gpus = value()?.to_owned(),
            "--upscale-model" => upscale_model = Some(PathBuf::from(value()?)),
            "--interp-model" => interp_model = Some(PathBuf::from(value()?)),
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown option {flag}\n{USAGE}")),
        }
    }
    crate::pipeline::parse_gpu_list(&gpus)?;
    let nvenc_cq = std::env::var("ENHANCE_NVENC_CQ")
        .ok()
        .map(|value| crate::encode::parse_nvenc_cq(&value))
        .transpose()?;
    let workers = env_count("ENHANCE_WORKERS", 1)?;
    let queue_size = env_count("ENHANCE_QUEUE_SIZE", 4)?;
    if workers == 0 {
        return Err("ENHANCE_WORKERS must be at least 1".into());
    }
    let capacity = workers
        .checked_add(queue_size)
        .filter(|&n| n <= Semaphore::MAX_PERMITS)
        .ok_or("ENHANCE_WORKERS + ENHANCE_QUEUE_SIZE is too large")?;
    let server = Server {
        executable: std::env::current_exe().map_err(|e| e.to_string())?,
        upscale_model: upscale_model.ok_or(USAGE)?,
        interp_model: interp_model.ok_or(USAGE)?,
        gpus,
        nvenc_cq,
        admission: Semaphore::new(capacity),
        workers: Semaphore::new(workers),
        downloads: Arc::new(Semaphore::new(capacity)),
    };
    for path in [&server.upscale_model, &server.interp_model] {
        if !path.is_file() {
            return Err(format!("model file not found: {}", path.display()));
        }
    }
    for program in ["ffprobe", "ffmpeg"] {
        let status = std::process::Command::new(program)
            .arg("-version")
            .stdout(Stdio::null())
            .status()
            .map_err(|e| format!("cannot start {program}: {e}"))?;
        if !status.success() {
            return Err(format!("{program} -version failed: {status}"));
        }
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(async {
            let app = Router::new()
                .route("/health", get(|| async { "ok\n" }))
                .route("/v1/enhance", post(enhance))
                .with_state(Arc::new(server));
            let listener = tokio::net::TcpListener::bind(bind).await?;
            eprintln!(
                "twixt listening on http://{} (workers={workers}, queue_size={queue_size})",
                listener.local_addr()?
            );
            axum::serve(listener, app).await
        })
        .map_err(|e| e.to_string())
}

async fn enhance(
    State(server): State<Arc<Server>>,
    query: Result<Query<Options>, QueryRejection>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ApiError> {
    let Query(options) = query.map_err(|_| {
        error(
            StatusCode::BAD_REQUEST,
            "expected width and height, with optional target_fps, blend and crf",
        )
    })?;
    let target_fps = options.target_fps.unwrap_or(120.0);
    if ![options.width, options.height]
        .iter()
        .all(|n| (2..=4096).contains(n) && n % 2 == 0)
        || !(1.0..=240.0).contains(&target_fps)
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "width and height must be even (2..4096), target_fps must be 1..240",
        ));
    }
    if options.blend.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
        return Err(error(StatusCode::BAD_REQUEST, "blend must be 0..1"));
    }
    if options.crf.is_some_and(|v| v > 51) {
        return Err(error(StatusCode::BAD_REQUEST, "crf must be 0..51"));
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .unwrap_or("")
        .trim();
    if !content_type.eq_ignore_ascii_case("video/mp4")
        && !content_type.eq_ignore_ascii_case("application/octet-stream")
    {
        return Err(error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "send the MP4 body as video/mp4 or application/octet-stream",
        ));
    }
    if headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .is_some_and(|n| n > MAX_UPLOAD)
    {
        return Err(upload_too_large());
    }
    let admission = server.admission.try_acquire().map_err(|_| {
        error(
            StatusCode::TOO_MANY_REQUESTS,
            "enhancement queue is full, retry later",
        )
    })?;
    let dir = tempfile::tempdir().map_err(internal)?;
    let input = dir.path().join("input.mp4");
    let output = dir.path().join("output.mp4");
    save_upload(body, &input, MAX_UPLOAD).await?;

    let probe_input = input.clone();
    let info = tokio::task::spawn_blocking(move || {
        crate::decode::probe_uploaded_mp4(&probe_input.to_string_lossy())
    })
    .await
    .map_err(internal)?
    .map_err(|cause| {
        eprintln!("upload probe failed: {cause}");
        error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "expected an MP4 with a readable video stream",
        )
    })?;
    if !info.fps.is_finite() || info.fps <= 0.0 || info.nb_frames.is_some_and(|n| n < 2) {
        return Err(error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "video requires a positive frame rate and at least two frames",
        ));
    }

    // Ready uploads wait FIFO. Each worker runs libtorch in a separate process.
    let worker = server.workers.acquire().await.map_err(internal)?;
    let fps = target_fps.to_string();
    let mut command = Command::new(&server.executable);
    command
        .arg("chain")
        .arg("--input")
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .arg("--upscale-model")
        .arg(&server.upscale_model)
        .arg("--interp-model")
        .arg(&server.interp_model)
        .arg("--gpu")
        .arg(&server.gpus)
        .arg("--width")
        .arg(options.width.to_string())
        .arg("--height")
        .arg(options.height.to_string())
        .args(["--target-fps", &fps, "--output-fps", &fps]);
    if let Some(blend) = options.blend {
        command.arg("--blend").arg(blend.to_string());
    }
    if let Some(crf) = options.crf {
        command.arg("--crf").arg(crf.to_string());
    } else if let Some(cq) = server.nvenc_cq {
        command.arg("--nvenc-cq").arg(cq.to_string());
    }
    let status = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .map_err(internal)?;
    drop(worker);
    if !status.success() {
        return Err(internal(status));
    }
    let file = File::open(&output).await.map_err(internal)?;
    let length = file.metadata().await.map_err(internal)?.len();
    // Linux keeps the open output readable after the temporary directory is removed.
    drop(dir);
    // Bound open output files for slow clients independently of GPU workers.
    let download = server
        .downloads
        .clone()
        .acquire_owned()
        .await
        .map_err(internal)?;
    drop(admission);
    let stream = ReaderStream::with_capacity(file, 64 * 1024).map(move |chunk| {
        let _ = &download;
        chunk
    });
    Ok((
        [
            (header::CONTENT_TYPE, "video/mp4".to_owned()),
            (header::CONTENT_LENGTH, length.to_string()),
        ],
        Body::from_stream(stream),
    )
        .into_response())
}

fn upload_too_large() -> ApiError {
    error(StatusCode::PAYLOAD_TOO_LARGE, "upload exceeds 1 GiB")
}

async fn save_upload(body: Body, path: &Path, limit: u64) -> Result<(), ApiError> {
    let mut file = File::create(path).await.map_err(internal)?;
    let mut chunks = body.into_data_stream();
    let mut size = 0;
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(60), chunks.next())
        .await
        .map_err(|_| error(StatusCode::REQUEST_TIMEOUT, "upload timed out"))?
    {
        let chunk = chunk.map_err(|_| error(StatusCode::BAD_REQUEST, "incomplete upload"))?;
        size += chunk.len() as u64;
        if size > limit {
            return Err(upload_too_large());
        }
        file.write_all(&chunk).await.map_err(internal)?;
    }
    if size == 0 {
        return Err(error(StatusCode::BAD_REQUEST, "empty upload"));
    }
    file.flush().await.map_err(internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Bytes;
    use futures_util::FutureExt;
    use std::convert::Infallible;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn queued_request_survives_busy_worker_and_download_frees_admission() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("sample.mp4");
        assert!(std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=2:d=1"])
            .arg(&input)
            .status()
            .unwrap()
            .success());
        let bytes = std::fs::read(input).unwrap();
        let executable = dir.path().join("copy-video");
        std::fs::write(
            &executable,
            r#"#!/bin/sh
[ "${10}" = "--gpu" ] && [ "${11}" = "0,1" ] || exit 1
cp "$3" "$5"
"#,
        )
        .unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let server = Arc::new(Server {
            executable,
            upscale_model: PathBuf::new(),
            interp_model: PathBuf::new(),
            nvenc_cq: None,
            gpus: "0,1".into(),
            admission: Semaphore::new(2),
            workers: Semaphore::new(1),
            downloads: Arc::new(Semaphore::new(2)),
        });
        let request = || {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, "video/mp4".parse().unwrap());
            enhance(
                State(server.clone()),
                Ok(Query(Options {
                    width: 32,
                    height: 32,
                    target_fps: None,
                    blend: None,
                    crf: None,
                })),
                headers,
                Body::from(bytes.clone()),
            )
        };

        let active = server.admission.try_acquire().unwrap();
        let worker = server.workers.try_acquire().unwrap();
        let mut waiting = Box::pin(request());
        assert!(waiting.as_mut().now_or_never().is_none());
        assert_eq!(
            request().await.unwrap_err().0,
            StatusCode::TOO_MANY_REQUESTS
        );
        drop(waiting);
        assert_eq!(server.admission.available_permits(), 1);
        let mut next = Box::pin(request());
        assert!(next.as_mut().now_or_never().is_none());
        drop(worker);
        drop(active);
        let first = next.await.map_err(|e| e.0).unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        assert_eq!(server.workers.available_permits(), 1);
        assert_eq!(server.admission.available_permits(), 2);
        assert_eq!(server.downloads.available_permits(), 1);
        let second = request().await.map_err(|e| e.0).unwrap();
        assert_eq!(second.status(), StatusCode::OK);
        assert_eq!(server.downloads.available_permits(), 0);
        drop((first, second));
        assert_eq!(server.downloads.available_permits(), 2);
    }

    #[tokio::test]
    async fn chunked_upload_enforces_total_size_without_content_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.mp4");
        for (limit, expected) in [(5, Some(StatusCode::PAYLOAD_TOO_LARGE)), (6, None)] {
            let chunks =
                ["abc", "def"].map(|s| Ok::<_, Infallible>(Bytes::from_static(s.as_bytes())));
            let result = save_upload(
                Body::from_stream(futures_util::stream::iter(chunks)),
                &path,
                limit,
            )
            .await;
            assert_eq!(result.err().map(|e| e.0), expected);
        }
        assert_eq!(std::fs::read(path).unwrap(), b"abcdef");
    }
}

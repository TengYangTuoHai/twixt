FROM rust:1.99.1-slim-bookworm AS rust
FROM pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime AS pytorch

FROM pytorch AS build
COPY --from=rust /usr/local/rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu /opt/rust
ENV PATH="/opt/rust/bin:${PATH}"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Link against the SDK stub during the build. Docker supplies the host NVML at runtime.
ADD --checksum=sha256:0eb68443bd183c530eec44246e6e09b4305222c256a205742a3ca304ccb12431 \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-nvml-dev-13-0_13.0.39-1_amd64.deb /tmp/nvml.deb
RUN dpkg-deb -x /tmp/nvml.deb /opt/nvml \
    && ln -s /opt/nvml/usr/local/cuda-13.0/targets/x86_64-linux/lib/stubs/libnvidia-ml.so \
        /lib/x86_64-linux-gnu/libnvidia-ml.so.1

WORKDIR /src
COPY rust/Cargo.toml rust/Cargo.lock rust/build.rs ./
COPY rust/src ./src
RUN --mount=type=cache,target=/root/.cargo/registry \
    export LIBTORCH="$(python3 -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')" \
    && cargo build --locked --release --features server

FROM pytorch AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/enhance-engine /usr/local/bin/enhance-engine
LABEL org.opencontainers.image.version="0.1.1"
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/local/bin/enhance-engine"]
CMD ["serve", "--bind", "0.0.0.0:8080", "--upscale-model", "/models/real_esrgan_x2.pt", "--interp-model", "/models/rife_v4.26.pt"]

# 贡献指南

欢迎提交 issue 和 PR。改动涉及推理链路时，请附上可复现的对照数据。

## 开发环境

| 依赖 | 版本 | 说明 |
|---|---|---|
| Rust | 1.99.1 或更新 | 与 Dockerfile 中的工具链一致 |
| NVIDIA 驱动 | 支持 CUDA 13.0 | 只有 GPU 相关 feature 才需要 |
| PyTorch | 2.13.0 | 提供 libtorch 头文件与库 |
| FFmpeg | 含 ffprobe | 编解码阶段以子进程方式调用 |

默认 feature 不依赖上述任何本地库，可以只装 Rust 就构建和跑测试。

GPU 相关构建需要让 `build.rs` 找到 libtorch，二选一：

```sh
# 1) 显式指定 PyTorch 安装根目录
export LIBTORCH=$(python3 -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')

# 2) 不设置 LIBTORCH，由 build.rs 通过 python 探测（需要能 import torch）
```

## 构建

```sh
# 只做语法与正确性检查
cargo build --manifest-path rust/Cargo.toml

# 常用组合：resize + upscale（链路的超分与后处理）
cargo build --release --manifest-path rust/Cargo.toml --features "resize upscale"

# 含 HTTP 服务
cargo build --release --manifest-path rust/Cargo.toml --features server
```

## 提交前检查

在 `rust/` 目录下执行，CI 会跑同样三条：

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

`cargo test` 中的编解码用例会调用系统 `ffmpeg`/`ffprobe`。涉及 GPU 的 feature（`upscale`、`server`）无法在公网 runner 上构建，改由 `.github/workflows/gpu.yml` 在自托管 runner 上验证：该工作流手动触发，runner 需带 `gpu` 标签，注册方式见文件头注释。提交前仍应在本地 GPU 机器上跑一次完整链路。

## 提交信息

沿用仓库现有风格，使用 Conventional Commits 前缀：

- `feat:` 新能力
- `fix:` 缺陷修复
- `perf:` 性能改动
- `chore:` 依赖、忽略规则等杂项
- `docs:` 文档
- `release:` 版本发布

正文可以写中文。一次提交只做一件事，避免把格式化与逻辑改动混在一起。

## PR 流程

1. 从 `main` 切分支，命名如 `feat/nvenc-cq`、`fix/stream-decode-block`。
2. 改动公开行为（命令行参数、HTTP 参数、输出格式）时同步更新 `README.md`。
3. 涉及性能或成片质量时，附上前后对照：耗时、主机峰值 RSS、PSNR 或 `--json` 报告片段。
4. 按模板填写 PR 说明，确认分支上只包含本次改动的提交。

## 基准复现

`bench/` 下是 Python 参考实现与对照脚本，依赖见 `bench/requirements.txt`。参考实现的输出用于与 Rust 结果逐字节或逐元素比对，脚本命名规则是 `compare_<stage>.py` 与 `run_<stage>_compare.sh`。结果归档在 `docs/results/`，说明文字在 `docs/`。

## 发布

版本号与镜像标签的同步规则见 `README.md` 的「版本管理」，变更记录写入 `CHANGELOG.md`。

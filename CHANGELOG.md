# 变更日志

格式参考 [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/)。

## [Unreleased]

## [0.1.3] - 2026-12-03

### 新增

- `chain` 与 `serve` 支持逗号分隔的多卡设备列表，单条视频按帧块并行处理，相邻块共享插帧边界帧。
- NVENC 编码路径，用 `--nvenc-cq` 或 `ENHANCE_NVENC_CQ` 控制质量（1–51）。
- `compose.multigpu.yaml` 与 `compose.fourgpu.yaml` 覆盖文件。
- 四卡 4K60 与双卡 1080p/4K 的测量结果，归档在 `docs/results/chain-stage/`。

### 变更

- 项目更名为 `twixt`，Cargo 包名、二进制名、Docker 镜像标签和 Compose 项目名一并更新。
- 补齐开源仓库基础设施：MIT 许可证、CI、issue/PR 模板、贡献与安全说明、变更日志。
- 新增英文 `README.md`，中文版保留为 `README.zh-CN.md`。
- `models/` 目录随仓库提供说明文件，克隆后即可直接 `docker compose up`。

## [0.1.2] - 2026-12-02

### 新增

- `POST /v1/enhance` 支持 `blend` 与 `crf` 查询参数。

### 变更

- 忽略生成的 UAV 4K60 报告，避免测试产物进入版本库。

## [0.1.1] - 2026-12-02

### 变更

- 流式路径改为同步读取，并以 RGB24 帧通过异步链路传递，去掉之前的阻塞。

### 修复

- 保留已编码输出，避免中途失败时丢失成片。
- 精简帧处理路径中的重复拷贝。

## [0.1.0] - 2026-12-01

### 新增

- 首个版本：`decode` / `upscale` / `post` / `interp` / `encode` / `chain` 子命令，以及基于 axum 的 HTTP 服务。
- Python 参考实现与逐阶段对照脚本。

[Unreleased]: https://github.com/TengYangTuoHai/twixt/compare/0.1.3...HEAD
[0.1.3]: https://github.com/TengYangTuoHai/twixt/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/TengYangTuoHai/twixt/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/TengYangTuoHai/twixt/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/TengYangTuoHai/twixt/commit/148109f3b8f9dbf19d7db3816951e01c34d6fd65

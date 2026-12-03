## 变更内容

<!-- 一两句话说清做了什么、为什么 -->

## 关联 issue

<!-- Fixes #123 -->

## 验证方式

- [ ] `cargo fmt --all -- --check`（在 `rust/` 下）
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test --all-targets`
- [ ] 涉及 GPU 链路时，在真实 GPU 机器上跑过 `chain` 或 `serve`

<!-- 贴关键命令和结果，例如耗时/内存对比、PSNR、JSON 报告片段 -->

## 影响面

- [ ] 公开接口或命令行参数有变化（已更新 README）
- [ ] 输出结果或性能有变化（已附对照数据）
- [ ] 不涉及

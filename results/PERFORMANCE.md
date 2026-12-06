# NVFP4 网关在 ShareGPT V3 混合负载上的性能

模型为 NVIDIA DeepSeek-V4-Flash-NVFP4（revision `e3cd60e7de98e9867116860d522499a728de1cf9`），vLLM revision `4ba787ec9959e566d3b587a796dff07673324da5`。同一台 8 × H20-3e 上部署 2 个 Prefill、2 个 Decode 副本，每实例 TP=2。各组均开启原生 prefix cache、Chunked Prefill、纯 Decode CUDA Graph 和 NIXL，KV Cache 为 FP8，MoE 使用 Marlin W4A16。上下文上限为 4,096 token，Prefill 每批预算为 512 token，性能实验均关闭 Hadamard。

固定 300 条 ShareGPT V3 请求，以 6 req/s 回放。20 个四轮会话占 80 条请求，其余 220 条为独立请求。按工作负载分类，共 159 条短请求、71 条长输入和 70 条长输出，每轮共 159,492 个输入 token、18,590 个预算输出 token。各阶段使用相同的 prompt、到达时间与输出预算，分别先预热一轮，再计时两轮。每轮使用独立 cache salt。

| 阶段 | 本阶段的比较条件 | 达标数 / 600 | Goodput (req/s) | 短请求 TTFT P95 (ms) | 每请求 TPOT P95 (ms) | 全体 E2E P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rr | 两阶段轮询，原生 FlashMLA | 502 | 4.872 | 459.5 | 10.302 | 1,791.7 |
| li | 两阶段各自选择在途请求数最少的副本 | 511 | 4.983 | 388.8 | 10.241 | 1,818.1 |
| prefix | Prefill 再按待处理输入量和可复用前缀选副本 | 536 | 5.222 | 345.3 | 10.194 | 1,683.2 |
| protected | 在 prefix 基础上开启长输入并发限制 | 534 | 5.117 | 373.3 | 9.866 | 1,803.9 |
| shared | 在 protected 基础上让 Prefill 共享 CPU LMCache | 516 | 4.908 | 408.5 | 9.858 | 1,961.6 |
| triton | 在 shared 基础上为 Decode 启用 Triton 稀疏注意力 | 519 | 4.946 | 406.4 | 9.202 | 1,877.6 |
| prefix-triton | 单独回到 prefix，只启用 Triton Decode | 542 | 5.285 | 353.5 | 9.446 | 1,598.0 |

各配置都成功完成 600 次计时请求。达标条件随类别确定，短请求首个非空白文本 ≤300 ms，长输入 E2E ≤4.5 s，长输出 E2E ≤12 s。Goodput 为两轮达标总数除以两轮有效时长之和，每轮时长取名义回放时长与末请求完成时间的较大值。每请求 TPOT 为首末输出 token 之间的时间除以输出 token 数减一，表中展示请求级 P95。

- 前缀路由与 Triton 配合，将 goodput 从轮询基线的 4.872 提高至 5.285 req/s（+8.5%）。与只启用前缀路由的 5.222 req/s 相比，goodput 提高 1.2%，TPOT P95 降低 7.3%，短请求 TTFT P95 从 345.3 升至 353.5 ms。
- 单独开启长输入限流后，70 条长输出请求（输入 5–408 token，输出预算 82–128 token）的 E2E P95 从 1,516 降至 1,394 ms。共享 CPU LMCache 后，20 个四轮会话的输入 token 复用率从 55.20% 升至 57.47%。在两组均首次换副本的 3 条相同请求上，两轮命中由 0/6 升至 6/6，共复用 3,072 个 token。这两项改动在此次混合负载上的整体 goodput 均下降。
- 这些是历史归档的计时结果。两轮计时复用同一批 300 条输入，达标吞吐适用于本次到达率与输入分布。该实验没有测量饱和吞吐，也没有比较 MXFP4 与 NVFP4。

每轮数据、计时分母、缓存命中分子分母及原始收据 SHA-256 见 [performance.json](performance.json)。重建冻结清单、运行七种配置并重新统计的命令见 [ShareGPT 回放说明](../benchmarks/sharegpt/README.md)。

## 使用本地 Python 核验

[逐请求计时表](request-timings.json.gz) 收录七种配置各两轮的全部 4,200 行，只保存请求类别、成功标记、TTFT、E2E、每请求 TPOT 及各轮整体有效时长。行按类别和时长排序。下列命令仅使用 Python 标准库，从中重算每轮及两轮合并的达标数、Goodput 和延迟分位数，并与 JSON 和上表逐项核对。

```bash
python3 benchmarks/sharegpt/public_timings.py check
```

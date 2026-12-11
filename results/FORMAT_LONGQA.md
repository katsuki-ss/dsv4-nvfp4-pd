# MXFP4 与 NVFP4 的专家 H16 长文检索对照

在同一批 540 份合成登记表中，启用 MoE H16 后，官方 MXFP4 从 520 题答对变为 521 题。逐题比较有 7 题由错变对，6 题由对变错。精确匹配率变化为 +0.19 个百分点，精确 McNemar 双侧检验 p = 1.00。NVIDIA NVFP4 在本次配对中有 7 题由错变对，4 题由对变错。两种权重的 H16 组各答对 521 题，其中 12 题的对错不同。

| 权重与配置 | 答对 / 540 | 精确匹配率 | TTFT P95 (ms) | TPOT P95 (ms) | E2E P95 (ms) |
|---|---:|---:|---:|---:|---:|
| 官方 MXFP4 (`mx`) | 520 | 96.30% | 1214.12 | 7.33 | 1234.33 |
| 官方 MXFP4 + MoE H16 (`mxh16`) | 521 | 96.48% | 1236.30 | 7.31 | 1256.69 |
| NVIDIA NVFP4 (`nv`) | 518 | 95.93% | 1262.83 | 7.25 | 1284.06 |
| NVIDIA NVFP4 + MoE H16 (`h16`) | 521 | 96.48% | 1283.38 | 7.30 | 1302.35 |

## 控制条件

- 官方 DeepSeek-V4-Flash revision 为 `6976c7ff1b30a1b2cb7805021b8ba4684041f136`，NVIDIA DeepSeek-V4-Flash-NVFP4 为 `e3cd60e7de98e9867116860d522499a728de1cf9`，vLLM 为 `4ba787ec9959e566d3b587a796dff07673324da5`。
- 8 张 H20-3e，2 个 Prefill 和 2 个 Decode 实例，每实例 TP=2。四组均使用 Marlin W4A16、FP8 KV Cache、原生 FlashMLA、Chunked Prefill、纯 Decode CUDA Graph 和 NIXL。关闭共享 CPU LMCache。H16 组仅在路由专家下投影前旋转激活，按 16 通道做 FP8 量化、反量化，并在加载时把下投影权重配对旋转、重新量化到原权重格式。
- 每道题按资产名和版本号查找九位发布码，只忽略首尾空白，按整串匹配给分。目标正文长度 2,500、3,000、3,800 token，检索位置约在 10%、50%、90%，九种组合各 60 题。每次独立加载后先按三个长度各预热一道独立锚点题。正式题顺序固定，并发 1，temperature=0，seed=0，关闭 thinking，输出上限 32 token，每题独立 cache salt。四组逐题核对了实际输入 token 摘要，每道回答均产生 4 个输出 token。
- 每组测量一次，MXFP4 + H16 在前三组之后补测。四组均完成 540 个串行请求且无重试。这组时延对应长输入、短回答负载，适用范围限于本次服务加载与回放条件。七配置 ShareGPT 的 NVFP4 历史 goodput 对应另一批请求。[NVFP4 历史性能实验](PERFORMANCE.md)

TTFT 计至首个含生成 token ID 的流事件，TPOT 为单个请求中首末 token 事件间隔除以输出 token 数减一，E2E 计至流结束。表内 P95 使用逐请求指标做线性插值。

## 复核

四组精确匹配与 P95 可直接从合成回答、实际输入 token 摘要及逐题计时复算。客户端与冻结题集也已保留，复测命令见实验说明。[公开答题记录](longqa-four.csv.gz) · [复现实验](../benchmarks/retrieval/README.md)

```bash
python benchmarks/retrieval/format_report.py
```

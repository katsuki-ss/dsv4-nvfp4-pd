# 基于 vLLM 的 DeepSeek-V4-Flash 推理网关与短请求 TTFT 优化

在 **8 张 NVLink 互联的 NVIDIA H20-3e** 上运行 DeepSeek-V4-Flash（MXFP4）。Python / asyncio 网关分别调度 2 个 Prefill 和 2 个 Decode 实例，每实例双卡张量并行（TP=2）。Prefill 通过 NIXL 把 FP8 KV Cache 传给 Decode，网关用 SSE 流式返回结果。

以 **8 req/s** 回放同一批 **300 条 ShareGPT V3 混合请求**。双阶段轮询下，长输入与长输出全部满足延迟目标，短请求却有 571/954 次未能在 300 ms 内返回首段文本。优化目标是减少短请求等待，同时跟踪整体吞吐和两类长请求的端到端延迟。

**短请求达标率从 40.15% 升至 89.94%，TTFT P95 从 770.6 降至 358.2 ms（−53.5%）。** 整体完成吞吐提升 2.0%，每秒达标请求数提升 41.4%。五个阶段的长请求全部达标，最终仍有 96 次短请求超标。

[分步实验与 EP 选型](results/SHORT_TTFT.md) · [脱敏数据与复算](results/short-ttft-8rps/README.md) · [测试脚本与命令](benchmarks/sharegpt/TTFT_TESTS.md) · [环境与权重](#环境与权重)

## 五阶段实测

每行只改动上一行的一项配置。每个阶段独立加载 3 次，每次预热 1 轮、计时 2 轮。159 条短请求共回放 954 次。延迟均为 **P95（ms）**，吞吐单位为 **req/s**。短 TTFT 只统计短请求，其他延迟列统计全部请求。各项 P95 和吞吐先按单次加载的两轮合算，再取三次均值。

| 阶段与本步改动 | 短请求达标 | 短 TTFT ↓ | 全体 TTFT ↓ | TPOT ↓ | E2E ↓ | 完成吞吐 ↑ | 达标吞吐 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ① 双阶段轮询，Prefill 预算 512，FlashMLA | 383/954 | 770.6 | 1,021.1 | 10.747 | 2,152.4 | 7.539 | 5.150 |
| ② Prefill 单步预算增至 2,048 token | 750/954 | 481.7 | 697.6 | 10.659 | 1,892.5 | 7.647 | 6.780 |
| ③ Prefill 按预计完成时间选副本 | 784/954 | 400.2 | 589.7 | 10.756 | 1,705.7 | 7.638 | 6.916 |
| ④ Decode 选在途请求最少的副本 | 854/954 | 360.5 | 566.9 | 10.684 | 1,676.7 | 7.661 | 7.236 |
| ⑤ Decode 换用 Triton 稀疏注意力内核 | **858/954** | **358.2** | **522.5** | **10.098** | **1,571.1** | **7.690** | **7.279** |

- **Prefill 分块与路由**　基线中 403 次仅 Prefill 就超过 300 ms。增大单步预算后，每轮扣除缓存仍超出预算的长输入从 55 条减至 12 条，净增 367 次短请求达标。再用[前缀索引](prefix_index.py)和[耗时估计](prefill_eta.py)选择预计最早完成的副本，净增 34 次。
- **Decode 排队与生成**　[最少在途路由](pd_gateway.py)将短请求 Decode 排队 P95 从 88.3 降至 29.5 ms，净增 70 次达标。[Triton 内核](kernels/README.md)将页号映射融合进压缩 KV 读取，TPOT P95 下降 5.48%，长输出 E2E P95 下降 5.93%。短请求达标数在三批中变化 +6、0、−2 次，首段文本延迟收益不稳定。
- **并行策略选型**　另做两组同期对照。[共激活布局](benchmarks/prefill_ep/README.md)将 48 条留出样本的两卡专家命中数平均偏差估值从 13.18% 降至 8.73%，混合请求达标率未稳定提高。固定该布局后，Decode 开启 EP 使 TPOT P95 上升 8.42%。本负载下两阶段均保留 TP=2。

| 请求类型 | 每轮数量 | 达标条件 | ① → ⑤ 的考核延迟 P95 | ⑤ 达标数 |
| --- | ---: | --- | ---: | ---: |
| 短请求 | 159 | TTFT ≤ 300 ms | 770.6 → 358.2 ms | 858/954 |
| 长输入 | 71 | E2E ≤ 4.5 s | 2,471.6 → 1,839.6 ms | 426/426 |
| 长输出 | 70 | E2E ≤ 12 s | 2,262.8 → 1,506.3 ms | 420/420 |

## 测试脚本

在仓库根目录用 Python 3.10+ 运行第一条命令即可离线验证 18,000 次正式计时和 2,064 组布局估算。第二条命令只输出第五阶段的启动计划。两条命令均不占用 GPU。

```bash
python3 results/short-ttft-8rps/recompute.py
python3 benchmarks/sharegpt/ttft.py --stage 5 --dry-run
```

| 目的 | 入口 |
| --- | --- |
| 核对归档数字与原始计时 | [复算脚本](results/short-ttft-8rps/recompute.py) · [阶段汇总](results/short-ttft-8rps/summary.csv) · [逐次加载](results/short-ttft-8rps/loads.csv) |
| 重建 300 条请求并回放 | [生成清单](benchmarks/sharegpt/from_sharegpt.py) · [单轮回放](benchmarks/sharegpt/seq_replay.py) · [客户端计时](benchmarks/sharegpt/replay_bench.py) |
| 重跑五阶段和两组 EP 对照 | [八卡启动与回放](benchmarks/sharegpt/ttft.py) · [汇总新结果](benchmarks/sharegpt/ttft_summary.py) |
| 校验路由、批量与 CUDA Graph | [CPU 测试目录](tools/) · [逐项运行命令](benchmarks/sharegpt/TTFT_TESTS.md) |
| 验证算子与专家布局 | [内核数值](kernels/check_kernel.py) · [图捕获](kernels/check_hits.py) · [布局生成](benchmarks/prefill_ep/build_layout.py) · [布局单测](benchmarks/prefill_ep/test_layout.py) |

## 其他负载与历史对照

[早期 6 req/s 八阶段实验](results/MXFP4.md)使用不同的路由、专家布局和缓存组合，每组计时两轮。该实验单独统计，阶段编号与上面的 8 req/s 主线相互独立。

| 实验 | 条件与结果 |
| --- | --- |
| [共享缓存与十轮会话](results/MXFP4.md#十轮会话的尾延迟) | 另选 30 个 ShareGPT V3 十轮会话，每组 300 条请求回放两轮。相比仅用本地缓存，按需查询使全体 TTFT P95 从 463.20 降至 **310.43 ms（−33.0%）**，Prefill P95 从 401.69 降至 **251.83 ms（−37.3%）**。相比全量查询，查询次数从 600 降至 **29（−95.2%）**，输入 token 复用率保持 66.67%。 |
| [专家重排与出字停顿](results/MXFP4_EP.md) | 固定 EP=2 和每层两个冗余槽位，只在启动时搬迁专家权重。两组各计时 600 次请求，超过 250 ms 的出字间隔从 **37 次降至 0 次**。 |
| [MXFP4 与 NVFP4 量化验证](results/FORMAT_LONGQA.md) | 在 540 道合成登记表检索题中，按资产编号和版本号查找九位发布码。对 MXFP4 路由专家下投影引入 Hadamard 旋转（H16）和配套量化，整串完全匹配由 **520 题变为 521 题**。7 题改对、6 题改错，尚无稳定提升的证据。 |

[6 req/s 八阶段计时与四种缓存负载](results/MXFP4.md) · [复现实验](benchmarks/sharegpt/README.md) · [脱敏计时记录](results/mxfp4/)

在仓库根目录用 Python 3.10+ 即可从 **10,200 条脱敏计时记录**复算上述历史 ShareGPT 结果，无需 GPU、权重或对话原文。

```bash
python3 benchmarks/sharegpt/verify_mxfp4_results.py
```

## 请求路径

```text
                                     ┌─ Prefill 1 (TP=2) ─┐
客户端 ── HTTP/SSE ── 网关 ── 选择 ──┤                    ├── NIXL / FP8 KV ── 选定的 Decode 1 或 2 (TP=2)
                                     └─ Prefill 2 (TP=2) ─┘
                                            ↕ 可选共享 CPU LMCache
```

[网关与调度](pd_gateway.py) · [前缀索引](prefix_index.py) · [Triton 内核](kernels/README.md) · [固定专家布局](eplb/frozen_worker.py) · [共享缓存查询](selective_lmcache.py)

## 环境与权重

在 Linux x86_64 上使用固定版本的 vLLM 源码和对应的 CUDA 扩展。已有下述环境时，可直接从第 2 步开始。首次迁移在已有的 vLLM 基础环境上验证。其他机器上从零构建 vLLM 的流程依上游指南执行。

| 项目 | 实测配置 |
| --- | --- |
| GPU / 系统 | NVIDIA H20-3e（SM90），Ubuntu 22.04，驱动 580.82.07 |
| Python / Torch / Triton | 3.12.15 / 2.14.0+cu130 / 3.8.0 |
| vLLM | `4ba787ec9959e566d3b587a796dff07673324da5`，已编译 CUDA 扩展的源码 checkout |
| FlashInfer / Transformers | 0.7.2.post1 / 5.20.2 |
| NIXL / LMCache | 1.5.0（nixl-cu13） / 0.5.7.post1 |
| 模型 | `deepseek-ai/DeepSeek-V4-Flash@6976c7ff1b30a1b2cb7805021b8ba4684041f136` |

1. **准备 vLLM 基础环境。** 以下命令从本仓库根目录执行，将 vLLM 放在本仓库的同级目录。已有该版本的 checkout 和可用虚拟环境时，直接设置下文的变量。新安装须准备 CUDA 13 工具链及上游要求的编译器，再按固定提交的说明安装与 CUDA 配套的 vLLM 和 Torch。[上游安装说明](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/docs/getting_started/installation/gpu.cuda.inc.md)

```bash
git clone https://github.com/vllm-project/vllm.git ../vllm
git -C ../vllm checkout --detach 4ba787ec9959e566d3b587a796dff07673324da5
export DSV4_VLLM_ROOT="$(cd ../vllm && pwd)"
uv venv --python 3.12 "$DSV4_VLLM_ROOT/.venv"
export DSV4_PYTHON="$DSV4_VLLM_ROOT/.venv/bin/python"
(cd "$DSV4_VLLM_ROOT" && uv pip install --python "$DSV4_PYTHON" -e . --torch-backend=cu130)
```

2. **安装网关附加依赖。** 启动器默认查找同级的 `vllm/.venv` 以及本仓库的 `deps/site`。使用其他目录时设置 `DSV4_VLLM_ROOT`、`DSV4_PYTHON` 与 `DSV4_EXTRA_SITE`。下面的增量锁文件针对上表中的基础环境。新克隆的仓库应重新执行安装。LMCache 的命令入口会引用安装时选定的 Python。

```bash
export DSV4_VLLM_ROOT="${DSV4_VLLM_ROOT:-$(cd ../vllm && pwd)}"
export DSV4_PYTHON="${DSV4_PYTHON:-$DSV4_VLLM_ROOT/.venv/bin/python}"
export DSV4_EXTRA_SITE="${DSV4_EXTRA_SITE:-$PWD/deps/site}"
uv pip install --python "$DSV4_PYTHON" --target "$DSV4_EXTRA_SITE" --no-deps \
  --only-binary :all: --require-hashes -r requirements-extra.lock
```

3. **准备官方权重。** 启动器默认查找 `../models/DeepSeek-V4-Flash`。已有完整 checkpoint 时，将 `DSV4_MXFP4_WEIGHTS` 指向该目录即可。首次下载按下方命令固定版本。46 个权重分片共约 159.6 GB，另需 tokenizer 和配置文件。摘要校验命令会读取全部分片。

```bash
export DSV4_MXFP4_WEIGHTS="${DSV4_MXFP4_WEIGHTS:-$PWD/../models/DeepSeek-V4-Flash}"
"$(dirname "$DSV4_PYTHON")/hf" download deepseek-ai/DeepSeek-V4-Flash \
  --revision 6976c7ff1b30a1b2cb7805021b8ba4684041f136 --local-dir "$DSV4_MXFP4_WEIGHTS"
digest_file="$PWD/tools/weights.sha256"
(cd "$DSV4_MXFP4_WEIGHTS" && sha256sum --check "$digest_file")
```

## 运行推理

在仓库根目录执行。第一行展示进程和启动参数，第二行启动八卡 MXFP4 服务。服务在前台运行，默认网关端口为 18780，仅监听本机。第一次使用新仓库会生成项目独立的 JIT 缓存，需等待各副本依次就绪。

```bash
"$DSV4_PYTHON" launch.py --dry-run
"$DSV4_PYTHON" launch.py
```

只有四张空闲卡时可运行 `"$DSV4_PYTHON" launch.py --smoke --gpus 0,1,2,3 --lmcache`，启动 1P+1D。按实际分配替换物理卡号，可用 `--port` 调整整套端口。每次启动会检查占用并写入独立的 `runs/` 子目录。Ctrl+C 停止本次服务。

看到 `Serving deepseek-v4-flash-mxfp4` 后在另一终端执行。八卡验收会发两条短问答和一条长文检索，验证真实 SSE 回答、路由覆盖和两套 Decode 的 NIXL 接收量。四卡将 `--expect-pairs` 改为 `1`。另有独立入口 `python3 accept_release.py runs/accept-01`，自动选择 4 或 8 张空闲 GPU，启动、验证并释放服务。

```bash
python3 verify.py --expect-pairs 2
curl -iN http://127.0.0.1:18780/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash-mxfp4","messages":[{"role":"user","content":"What is 8 + 7?"}],"max_tokens":32,"temperature":0,"stream":true}'
```

## 路由、内核与量化开关

直接运行 `launch.py` 时，Prefill 单步预算默认为 512 token，默认不启用 ETA 或 Triton。复测首页完整配置请使用 [8 req/s 专用入口](benchmarks/sharegpt/TTFT_TESTS.md)。默认启用原生前缀缓存、Chunked Prefill、Prefill 前缀感知与长输入并发控制。Decode 按在途请求数选副本，启用纯 Decode CUDA Graph。H20 的路由专家使用 Marlin W4A16，MXFP4 权重每 32 个值共享一个 E8M0 缩放因子，激活为 BF16。KV Cache 另设为 FP8。

| 要运行的配置 | 启动参数或操作 |
| --- | --- |
| 调整 Prefill 预算与预计完成时间路由 | `--prefill-budget 2048 --eta-prefill --no-short-protection`，Decode 仍为 512 token |
| 调整 Decode 并发 | `--decode-max-num-seqs 4`，可选 4、8、16、32，图捕获尺寸随上限更新 |
| 双阶段轮询基线 | `--routing-policy round_robin --no-short-protection` |
| 双阶段最少在途 | `--no-prefill-prefix-aware --no-short-protection` |
| Prefill 按排队 token 和可复用前缀选副本 | `--prefill-prefix-aware --no-short-protection` |
| 在前缀路由上单独启用 Triton Decode | 先运行 `"$DSV4_PYTHON" kernels/build.py`，再用 `--prefill-prefix-aware --no-short-protection --triton-decode` |
| 两个 Prefill 独立运行时共享 CPU 缓存 | `--lmcache`，与路由选项可组合 |
| 按需查询共享 CPU 缓存 | `--lmcache --selective-lmcache`，需开启双副本 Prefill 前缀感知 |
| 在 Decode 使用预先学习的固定专家布局 | `--decode-eplb-layout-dir <目录>`，在启动阶段恢复专家布局 |
| 只在 MoE 专家下投影前使用 H16 | `--hadamard-moe`。对激活施加 H16 和 FP8 量化/反量化，加载时配对变换、重新量化下投影权重 |
| 在稀疏索引器或注意力输出投影实验 | `--hadamard-indexer` 对 Q/K 使用 H128，`--hadamard-attn-out` 跨头使用 H8，可独立选择或组合 |

三个 Hadamard 开关默认关闭。实验使用临时的 vLLM 源码覆盖目录，启动时校验对应上游文件的哈希。Triton 内核和 C 派发来自本项目的稀疏注意力实验，对支持的 Decode 形状生效。其他形状使用 vLLM 提供的原生 FlashMLA。精确复现历史时，使用对应实验脚本设置全部参数和负载。

### 选择性查询 CPU LMCache

默认的 `--lmcache` 仍对每个请求查询共享缓存。增加 `--selective-lmcache` 后，网关根据两个 Prefill 副本已验证的前缀块，估算可复用的最长前缀。Prefill 调度器将估计值与 vLLM 实际命中的本地完整块比较。预计多复用至少一个 256 token 块时发起共享查询，否则直接调度本地计算。两条路径都会继续写入新增的完整块。无法获得可信提示时保留常规查询。

前缀估计只用于决定是否查询。索引过期、网关重启或缓存淘汰都可能降低预测准确性。响应头 `X-LMCache-Prefix-Tokens` 表示预测长度，实际查询数需查看两套 Prefill 的 `vllm:lmcache_mp_lookup_duration_seconds_count` 增量。该策略依赖 LMCache MP 0.5.7.post1 的请求状态机。升级依赖时可先在仓库根目录执行以下 CPU 测试。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/deps/site:$PWD/../vllm:$PWD" \
  "$DSV4_PYTHON" tools/test_selective_lmcache.py
```

### 固定 Decode 专家布局

仓库的 [eplb/layouts/](eplb/layouts/) 已附实测时的两份 MXFP4 布局。自定义时将离线学习或测试期间导出的布局保存为 `decode1.json` 和 `decode2.json`，四卡验收只需 `decode1.json`。每个文件的 `physical_to_logical_map` 包含 43 行，每行按物理槽位顺序列出专家 ID，覆盖 0–255。每行可用 256 或 258 个槽位。258 个槽位适用于每张 Decode GPU 增加一个冗余槽位的布局。

```bash
EXPERT_LAYOUT_DIR=eplb/layouts
"$DSV4_PYTHON" launch.py --decode-eplb-layout-dir "$EXPERT_LAYOUT_DIR" --dry-run
"$DSV4_PYTHON" launch.py --decode-eplb-layout-dir "$EXPERT_LAYOUT_DIR"
```

该选项使用 MXFP4、双卡 EP 和 Marlin。Decode 的两张卡在 CUDA Graph 捕获前核对布局摘要并搬迁一次权重，之后禁用在线统计和专家搬迁。需要更新布局时，替换布局文件并重启服务。

## 代码和复现实验

| 入口 | 内容 |
| --- | --- |
| `launch.py`、`pd_gateway.py`、`prefix_index.py` | 实例编排、流式网关、路由和前缀索引 |
| `verify.py`、`accept_release.py` | 已运行网关验收、包含启停的完整验收 |
| [kernels/](kernels/README.md) | Triton 稀疏注意力、C 派发构建、六组数值对照、CUDA Graph 捕获核验 |
| `hadamard/` | 三处 Hadamard 变换、权重补偿及独立验证工具 |
| [benchmarks/sharegpt/](benchmarks/sharegpt/README.md) | 重建 300 条混合请求，回放 [8 req/s 五阶段与 EP 对照](benchmarks/sharegpt/TTFT_TESTS.md)、历史 6 req/s 八个阶段，另附[多轮会话对照](benchmarks/sharegpt/MULTITURN.md) |
| [benchmarks/retrieval/](benchmarks/retrieval/README.md) | 内置 540 道合成长文检索题及 54 道早期题，独立加载模型并做逐题配对分析 |
| [results/](results/) | 按模型标注的实验结果，含 [NVFP4 迁移验收记录](results/validation.json) |

权重、ShareGPT 对话原文、可还原对话的 token 序列、服务日志和编译产物均由运行环境本地保存。vLLM 上游授权见[第三方说明](third_party/vllm/README.md)。

### NVFP4 历史实验

`main` 默认使用 DeepSeek 官方 MXFP4。使用 NVIDIA 权重请切换到 [nvfp4 分支](https://github.com/katsuki-ss/dsv4-pd/tree/nvfp4)。[历史七配置实验](results/PERFORMANCE.md)和[迁移验收](results/validation.json)使用 NVFP4，单独归档。运行 `python3 benchmarks/sharegpt/public_timings.py check` 可从 4,200 条计时记录复算历史结果。

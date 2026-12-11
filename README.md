# DeepSeek-V4-Flash 多副本推理网关（MXFP4）

`main` 默认运行 DeepSeek 官方 MXFP4 权重。单机 8 张 NVIDIA H20-3e 上，异步网关管理 2 个 Prefill 和 2 个 Decode 实例，每实例采用双卡张量并行（TP=2）。网关为每条请求分别选择两个阶段的副本，NIXL 在实例间传输 FP8 KV Cache，网关流式返回生成结果。使用 NVIDIA NVFP4 权重时，请切换到 [`nvfp4` 分支](https://github.com/katsuki-ss/dsv4-nvfp4-pd/tree/nvfp4)。

```text
                                     ┌─ Prefill 1 (TP=2) ─┐
客户端 ── HTTP/SSE ── 网关 ── 选择 ──┤                    ├── NIXL / FP8 KV ── 选定的 Decode 1 或 2 (TP=2)
                                     └─ Prefill 2 (TP=2) ─┘
                                            ↕ 可选共享 CPU LMCache
```

**MXFP4 长文检索。** 固定 540 道合成登记表检索题、并发 1、相同输入与解码参数，在八卡 2P+2D 上分别加载原版 MXFP4 和开启 MoE H16 的配置。完全匹配数为 **520/540 → 521/540**，其中 7 题由错变对、6 题由对变错。首 token 延迟 P95 为 1214.12 → 1236.30 ms。该结果来自每组一次加载，适用于这批长输入、短回答的请求。[四组实测结果](results/FORMAT_LONGQA.md) · [题集与复现说明](benchmarks/retrieval/README.md)

**NVFP4 性能归档。** 此前的 ShareGPT 路由与 Triton Decode 优化使用 NVIDIA NVFP4 权重。同一批 300 条请求以 6 req/s 回放，两轮计时，达标吞吐由 4.872 升至 5.285 req/s（+8.5%）。四卡和八卡迁移验收也使用 NVFP4。[历史性能记录](results/PERFORMANCE.md) · [NVFP4 验收记录](results/validation.json)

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

2. **安装网关附加依赖。** 启动器默认查找同级的 `vllm/.venv` 以及本仓库的 `deps/site`。使用其他目录时设置 `DSV4_VLLM_ROOT`、`DSV4_PYTHON` 与 `DSV4_EXTRA_SITE`。下面的增量锁文件针对上表中的基础环境。新克隆的仓库应重新执行安装；LMCache 的命令入口会引用安装时选定的 Python。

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

默认启用原生前缀缓存、Chunked Prefill、Prefill 前缀感知与长输入并发控制。Decode 按在途请求数选副本，启用纯 Decode CUDA Graph。H20 的路由专家使用 Marlin W4A16，MXFP4 权重每 32 个值共享一个 E8M0 缩放因子，激活为 BF16。KV Cache 另设为 FP8。

| 要运行的配置 | 启动参数或操作 |
| --- | --- |
| 双阶段轮询基线 | `--routing-policy round_robin --no-short-protection` |
| 双阶段最少在途 | `--no-prefill-prefix-aware --no-short-protection` |
| Prefill 按排队 token 和可复用前缀选副本 | `--prefill-prefix-aware --no-short-protection` |
| 在前缀路由上单独启用 Triton Decode | 先运行 `"$DSV4_PYTHON" kernels/build.py`，再用 `--prefill-prefix-aware --no-short-protection --triton-decode` |
| 两个 Prefill 独立运行时共享 CPU 缓存 | `--lmcache`，与路由选项可组合 |
| 在 Decode 使用预先学习的固定专家布局 | `--decode-eplb-layout-dir <目录>`，在启动阶段恢复专家布局 |
| 只在 MoE 专家下投影前使用 H16 | `--hadamard-moe`。对激活施加 H16 和 FP8 量化/反量化，加载时配对变换、重新量化下投影权重 |
| 在稀疏索引器或注意力输出投影实验 | `--hadamard-indexer` 对 Q/K 使用 H128，`--hadamard-attn-out` 跨头使用 H8，可独立选择或组合 |

三个 Hadamard 开关默认关闭。实验使用临时的 vLLM 源码覆盖目录，启动时校验对应上游文件的哈希。Triton 内核和 C 派发来自本项目的稀疏注意力实验，对支持的 Decode 形状生效；其他形状使用 vLLM 提供的原生 FlashMLA。精确复现历史时，使用对应实验脚本设置全部参数和负载。

### 固定 Decode 专家布局

将离线学习或测试期间导出的布局保存为 `decode1.json` 和 `decode2.json`，四卡验收只需 `decode1.json`。每个文件的 `physical_to_logical_map` 包含 43 行，每行按物理槽位顺序列出专家 ID，覆盖 0–255。每行可用 256 或 258 个槽位。258 个槽位适用于每张 Decode GPU 增加一个冗余槽位的布局。

```bash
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
| [benchmarks/sharegpt/](benchmarks/sharegpt/README.md) | 重建冻结的 300 条请求，回放七种配置并复算达标吞吐和延迟 |
| [benchmarks/retrieval/](benchmarks/retrieval/README.md) | 内置 540 道合成长文检索题及 54 道早期题，独立加载模型并做逐题配对分析 |
| [results/](results/) | 按模型标注的实验结果，含 [NVFP4 迁移验收记录](results/validation.json) |

仓库收录源码、合成题集和去敏汇总。MXFP4 权重由 DeepSeek 发布，ShareGPT 原始语料按回放说明另行准备。模型权重、真实会话原文、服务日志、JIT 缓存及编译产物由各运行环境本地保存。运行 `python3 benchmarks/sharegpt/public_timings.py check` 可从 4,200 条去敏计时记录重算 NVFP4 七种配置的历史结果，无需 GPU 或 ShareGPT 原文。vLLM 的上游授权文本及适用范围见[第三方说明](third_party/vllm/README.md)。

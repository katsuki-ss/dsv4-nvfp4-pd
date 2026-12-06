# DeepSeek-V4-Flash-NVFP4 多副本推理网关

在单机 8 张 NVIDIA H20-3e 上运行 DeepSeek-V4-Flash-NVFP4。一个异步网关管理 4 个 vLLM 实例，每个实例用双卡张量并行（TP=2）加载模型。一次请求经过一个 Prefill 和一个 Decode。网关选择副本、交接 KV 描述符并流式返回生成结果，KV 数据由 NIXL 在模型实例间传输。

```text
                                     ┌─ Prefill 1 (TP=2) ─┐
客户端 ── HTTP/SSE ── 网关 ── 选择 ──┤                    ├── NIXL / FP8 KV ── 选定的 Decode 1 或 2 (TP=2)
                                     └─ Prefill 2 (TP=2) ─┘
                                            ↕ 可选共享 CPU LMCache
```

在同一批 300 条 ShareGPT V3 请求上，以 6 req/s 为每种配置预热一轮、计时两轮。两阶段轮询的达标吞吐为 4.872 req/s；改为最少在途路由、加入 Prefill 前缀感知，再给 Decode 接入 Triton 稀疏注意力后达到 5.285 req/s（+8.5%）。量化实验使用独立的长文检索题。540 道题各测两轮，MoE H16 的准确率从 96.20% 升至 97.13%，四项比较校正后的差值区间跨零。各阶段结果、判定条件及对照组见[性能记录](results/PERFORMANCE.md)和[质量记录](results/QUALITY.md)。

本仓库在 H20-3e 上通过四卡和八卡端到端验收。八卡同时启用共享 CPU LMCache、Triton Decode 与 MoE H16 后，固定的 300 条请求连续回放两轮，600 次均按输出预算完成。首轮迁移测试曾出现一次上游 HTTP 502，随后将网关空闲连接保留时间从 15 秒缩短到 2 秒并整轮复测。上方的性能对照取自历史归档，本次回放用于验证可运行性。[迁移验收记录](results/validation.json)

## 环境与权重

在 Linux x86_64 上使用固定版本的 vLLM 源码和对应的 CUDA 扩展。已有下述环境时，可直接从第 2 步开始。首次迁移在已有的 vLLM 基础环境上验证。其他机器上从零构建 vLLM 的流程依上游指南执行。

| 项目 | 实测配置 |
| --- | --- |
| GPU / 系统 | NVIDIA H20-3e（SM90），Ubuntu 22.04，驱动 580.82.07 |
| Python / Torch / Triton | 3.12.15 / 2.14.0+cu130 / 3.8.0 |
| vLLM | `4ba787ec9959e566d3b587a796dff07673324da5`，已编译 CUDA 扩展的源码 checkout |
| FlashInfer / Transformers | 0.7.2.post1 / 5.20.2 |
| NIXL / LMCache | 1.5.0（nixl-cu13） / 0.5.7.post1 |
| 模型 | `nvidia/DeepSeek-V4-Flash-NVFP4@e3cd60e7de98e9867116860d522499a728de1cf9` |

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

3. **准备官方权重。** 启动器默认查找 `../models/DeepSeek-V4-Flash-NVFP4`。也可将 `DSV4_NVFP4_WEIGHTS` 指向已有完整 checkpoint。46 个权重分片共约 168.3 GB，另需 tokenizer 和配置文件。下面的摘要校验命令读取所有分片，适用于首次下载或迁移后。

```bash
export DSV4_NVFP4_WEIGHTS="${DSV4_NVFP4_WEIGHTS:-$PWD/../models/DeepSeek-V4-Flash-NVFP4}"
"$(dirname "$DSV4_PYTHON")/hf" download nvidia/DeepSeek-V4-Flash-NVFP4 \
  --revision e3cd60e7de98e9867116860d522499a728de1cf9 --local-dir "$DSV4_NVFP4_WEIGHTS"
digest_file="$PWD/tools/weights.sha256"
(cd "$DSV4_NVFP4_WEIGHTS" && sha256sum --check "$digest_file")
```

## 运行推理

在仓库根目录执行。第一行只展示进程和参数；第二行启动原项目的八卡配置。服务在前台运行，默认网关端口为 18780，仅监听本机。第一次使用新仓库会生成项目独立的 JIT 缓存，需等待各副本依次就绪。

```bash
"$DSV4_PYTHON" launch.py --lmcache --dry-run
"$DSV4_PYTHON" launch.py --lmcache
```

只有四张空闲卡时可运行 `"$DSV4_PYTHON" launch.py --smoke --gpus 0,1,2,3 --lmcache`，启动 1P+1D。按实际分配替换物理卡号，可用 `--port` 调整整套端口。每次启动会检查占用并写入独立的 `runs/` 子目录。Ctrl+C 停止本次服务。

看到 `Serving deepseek-v4-flash-nvfp4` 后在另一终端执行。八卡验收会发两条短问答和一条长文检索，验证真实 SSE 回答、路由覆盖和两套 Decode 的 NIXL 接收量。四卡将 `--expect-pairs` 改为 `1`。另有独立入口 `python3 accept_release.py runs/accept-01`，自动选择 4 或 8 张空闲 GPU，启动、验证并释放服务。

```bash
python3 verify.py --expect-pairs 2
curl -iN http://127.0.0.1:18780/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash-nvfp4","messages":[{"role":"user","content":"What is 8 + 7?"}],"max_tokens":32,"temperature":0,"stream":true}'
```

## 路由、内核与量化开关

默认启用原生前缀缓存、Chunked Prefill、Prefill 前缀感知与长输入并发控制。Decode 按在途请求数选副本，启用纯 Decode CUDA Graph。H20 的路由专家使用 Marlin W4A16，即 NVFP4 权重和 BF16 激活。KV Cache 另设为 FP8。

| 要运行的配置 | 启动参数或操作 |
| --- | --- |
| 双阶段轮询基线 | `--routing-policy round_robin --no-short-protection` |
| 双阶段最少在途 | `--no-prefill-prefix-aware --no-short-protection` |
| Prefill 按排队 token 和可复用前缀选副本 | `--prefill-prefix-aware --no-short-protection` |
| 在前缀路由上单独启用 Triton Decode | 先运行 `"$DSV4_PYTHON" kernels/build.py`，再用 `--prefill-prefix-aware --no-short-protection --triton-decode` |
| 两个 Prefill 独立运行时共享 CPU 缓存 | `--lmcache`，与路由选项可组合 |
| 只在 MoE 专家下投影前使用 H16 | `--hadamard-moe`。对激活施加 H16 和 FP8 量化/反量化，加载时配对变换、重新量化下投影权重 |
| 在稀疏索引器或注意力输出投影实验 | `--hadamard-indexer` 对 Q/K 使用 H128，`--hadamard-attn-out` 跨头使用 H8，可独立选择或组合 |

三个 Hadamard 开关默认关闭。实验使用临时的 vLLM 源码覆盖目录，启动时校验对应上游文件的哈希。Triton 内核和 C 派发来自本项目的稀疏注意力实验，对支持的 Decode 形状生效；其他形状使用 vLLM 提供的原生 FlashMLA。精确复现历史时，使用对应实验脚本设置全部参数和负载。

## 代码和复现实验

| 入口 | 内容 |
| --- | --- |
| `launch.py`、`pd_gateway.py`、`prefix_index.py` | 实例编排、流式网关、路由和前缀索引 |
| `verify.py`、`accept_release.py` | 已运行网关验收、包含启停的完整验收 |
| [kernels/](kernels/README.md) | Triton 稀疏注意力、C 派发构建、六组数值对照、CUDA Graph 捕获核验 |
| `hadamard/` | 三处 Hadamard 变换、权重补偿及独立验证工具 |
| [benchmarks/sharegpt/](benchmarks/sharegpt/README.md) | 重建冻结的 300 条请求，回放七种配置并复算达标吞吐和延迟 |
| [benchmarks/retrieval/](benchmarks/retrieval/README.md) | 内置 540 道合成长文检索题及 54 道早期题，独立加载模型并做逐题配对分析 |
| [results/](results/) | 归档性能、量化质量统计与[迁移验收记录](results/validation.json) |

仓库收录源码、合成题集和去敏汇总。模型从 NVIDIA 获取，ShareGPT 原始语料按回放说明另行准备。模型权重、真实会话原文、服务日志、JIT 缓存及编译产物由各运行环境本地保存。只想核对历史性能时，运行 `python3 benchmarks/sharegpt/public_timings.py check` 即可从 4,200 条去敏计时记录重算七种配置的结果，无需 GPU 或 ShareGPT 原文。vLLM 的上游授权文本及适用范围见[第三方说明](third_party/vllm/README.md)。

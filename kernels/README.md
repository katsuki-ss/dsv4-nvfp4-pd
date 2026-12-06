# Triton Decode 稀疏注意力

这套可选后端用于 DeepSeek-V4-Flash 的 Decode 阶段。网关和 Prefill 保持原有模型流程。内核消费模型已经选出的稀疏位置，从按页存储的 FP8 KV Cache 中读取数据，计算注意力分数、softmax 和加权输出。C4 路径将压缩 KV 的逻辑页号映射融合进读取。C 扩展在当前 CUDA 流上派发 Triton 编译的内核，Python 端管理编译计划和图捕获工作区。

## 构建和启用

在仓库根目录、用运行 vLLM 的同一个 Linux Python 环境执行。需要可用的 C 编译器、Python 开发头文件、CUDA Driver 开发头文件以及可链接的 `libcuda`。默认使用 PATH 中的 `nvcc` 对应的工具包或 `/usr/local/cuda`，可以通过 `CUDA_HOME`、`CC` 指定工具包和编译器。

```bash
python kernels/build.py
python launch.py --triton-decode --dry-run
python launch.py --triton-decode --gpus 0,1,2,3,4,5,6,7
```

第三条命令使用八张空闲卡。若需启动四卡 1P+1D，追加 `--smoke`，并只指定四张空闲卡。启动器将 `SequenceWorker` 接入 Decode 副本。此实现针对 SM90、TP=2、32 个本地注意力头、最大上下文 4,096 与 Decode batch 1–4；worker 根据权重布局、张量步幅等检查选择执行路径，其他形状沿用原生 FlashMLA。构建产物按当前 CPython ABI 生成，更换 Python 环境后应重新构建。

## 单卡数值校验

选择一张空闲 SM90 GPU。下面的默认模式在 CPU 上确定性生成 FP8 缓存、BF16 RoPE 分量、查询、页表、索引和长度，使用 FP64 参考实现生成期望输出，再与真实 GPU 上的原生 FlashMLA 和 Triton 路径比较。无需模型权重或请求数据。

```bash
mkdir -p runs/kernel-check
CUDA_VISIBLE_DEVICES=0 python kernels/check_kernel.py --output runs/kernel-check/synthetic.json
```

程序覆盖 batch 1 与 4、滑动窗口、C4 与 C128 路径，共六组。检查项包括重新映射页、空输入、哨兵索引、CUDA Graph 对动态输入的响应；具体项目依层类型而定。输出包含逐项误差与候选实现对 CPU FP64 参考的误差。该检查不衡量网关吞吐。

要复验历史张量，请持有原本地实验归档时通过 `--fixtures /path/to/fixtures.zip` 传入文件，或设置 `DSV4_KERNEL_FIXTURES`。该归档包含六组模型执行中采集的 Q、KV 缓存与参考输出。历史夹具归档 SHA-256 为 `f0bc690df0113e9c688bac4d9ff80f1a90d1428c6c2fd8e5e95fd75b82e540a4`。公开版本用合成张量替代。归档文件名需保留其 `-c4.pt` 等原始后缀，保证选择对应的检查器。

## 代码与运行记录

| 路径 | 用途 |
| --- | --- |
| `opt_attention.py`、`v2_attention.py` | 滑动窗口与 C128 分块注意力、C4 页映射融合、softmax 分块合并 |
| `opt_runtime.py`、`v2_runtime.py` | 编译与复用 launch plan、工作区和 CUDA Graph 执行 |
| `opt_dispatch.c`、`v2_dispatch.c`、`build.py` | 与 CUDA Driver API 连接的 CPython 扩展及构建 |
| `opt_worker.py`、`v2_worker.py`、`sequence_worker.py`、`kernel_stage.py` | vLLM Decode 接入、形状选择与捕获记录 |
| `opt_reference.py`、`synthetic_fixtures.py`、`check_kernel.py` | CPU FP64 参考、合成样本生成和单卡校验 |
| `opt_bench.py`、`v2_bench.py`、`check_hits.py` | 可选 GPU event 微基准及捕获记录汇总 |

服务启动后可在本次运行目录找到 `decode*-kernel-hits/`。对两套 TP=2 的 Decode 实例，可执行 `python kernels/check_hits.py <decode1-kernel-hits目录> <decode2-kernel-hits目录> --output <报告.json>`。在 batch 1–4、43 层下，完整捕获覆盖为 2 个副本 × 2 个 rank × 4 种 batch × 43 层 = 688 份组合。四卡验收只需传入一个 Decode 目录，对应 344 份组合。报告中的 `native_fallbacks` 是捕获阶段的回退次数，真实请求的 TPOT 与 goodput 由网关回放单独测量。


## 实现来源

核心 Triton 函数与 C 派发源码取自本项目 `flashopt-evidence.zip` 对应的 Decode 优化实验。复现时通过 vLLM 调用上游 FlashMLA 进行数值对照。Triton、PyTorch、vLLM、FlashMLA 和 CUDA Driver 均由使用者的运行环境提供。可在上游项目查看实现与许可。[vLLM](https://github.com/vllm-project/vllm) · [FlashMLA](https://github.com/deepseek-ai/FlashMLA) · [Triton](https://github.com/triton-lang/triton) · [PyTorch](https://github.com/pytorch/pytorch) · [CUDA](https://developer.nvidia.com/cuda-toolkit)

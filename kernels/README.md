# Triton Decode 稀疏注意力

这套可选后端用于 DeepSeek-V4-Flash 的 Decode 阶段。网关和 Prefill 保持原有模型流程。内核消费模型已经选出的稀疏位置，从按页存储的 FP8 KV Cache 中读取数据，计算注意力分数、softmax 和加权输出。C4 路径将压缩 KV 的逻辑页号映射融合进读取。C 扩展在当前 CUDA 流上派发 Triton 编译的内核，Python 端管理编译计划和图捕获工作区。

## 构建和启用

在仓库根目录、用运行 vLLM 的同一个 Linux Python 环境执行。需要可用的 C 编译器、Python 开发头文件、CUDA Driver 开发头文件以及可链接的 `libcuda`。默认使用 PATH 中的 `nvcc` 对应的工具包或 `/usr/local/cuda`，可以通过 `CUDA_HOME`、`CC` 指定工具包和编译器。

```bash
python kernels/build.py
python launch.py --triton-decode --dry-run
python launch.py --triton-decode --gpus 0,1,2,3,4,5,6,7
```

第三条命令使用八张空闲卡。若需启动四卡 1P+1D，追加 `--smoke`，并只指定四张空闲卡。启动器仅为 Decode 副本启用 `SequenceWorker`。此实现面向 SM90、TP=2、32 个本地注意力头、最大上下文 4,096，支持 Decode batch 1–32。worker 检查张量形状、布局和步幅，未覆盖的输入交给原生 FlashMLA。升级旧版本或更换 Python 环境后，请用 `python kernels/build.py` 重新编译两个 C 扩展。运行时会拒绝加载批大小上限不匹配的旧扩展。

## 调整 Decode 并发

`--decode-max-num-seqs` 分别设置每个 Decode 实例允许同时调度的最大序列数。默认 4。Prefill 保持原来的序列上限，Decode 每步 token 预算仍为 512。要预览 16 并发的计划，可以运行以下命令。

```bash
python launch.py --triton-decode --decode-max-num-seqs 16 --dry-run
```

| 每个 Decode 实例的序列上限 | CUDA Graph 捕获的批大小 | 两个双卡副本应记录的组合数 |
| ---: | --- | ---: |
| 4 | 1、2、3、4 | 688 |
| 8 | 1 到 8 | 1,376 |
| 16 | 1 到 8、12、16 | 1,720 |
| 32 | 1 到 8、12、16、24、32 | 2,064 |

内核接受 1 到 32 的整数批大小。上表只列 CUDA Graph 预捕获的尺寸。vLLM 可以对实际批次做填充，例如将 9 条序列填充到 12，再复用对应图。Eager 模式按设备和 CUDA 流复用工作区，容量不足时向上取整到下一个 2 的幂。图捕获期间按图的批大小分配，不共享 Eager 缓冲区。

## 单卡数值校验

选择一张空闲 SM90 GPU。下面的默认模式在 CPU 上确定性生成 FP8 缓存、BF16 RoPE 分量、查询、页表、索引和长度，使用 FP64 参考实现生成期望输出，再与真实 GPU 上的原生 FlashMLA 和 Triton 路径比较。无需模型权重或请求数据。

```bash
mkdir -p runs/kernel-check
CUDA_VISIBLE_DEVICES=0 python kernels/check_kernel.py --output runs/kernel-check/synthetic.json
```

默认覆盖 batch 1 与 4、滑动窗口、C4 与 C128 路径，共六组。下面的命令覆盖所有 32 个批大小，共 96 组。检查包括原生 FlashMLA、CPU FP64 参考结果、图重放时更换数据和部分路径上的空索引或页表变化。该检查仅验证算子数值。

```bash
CUDA_VISIBLE_DEVICES=0 python kernels/check_kernel.py --batches $(seq 1 32) --output runs/kernel-check/batch1-32.json
```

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

服务启动后，捕获记录位于运行目录的 `decode*-kernel-hits/`。以下示例检查两个 Decode 实例并发上限为 16 时的完整记录。在四卡模式下只传一个 Decode 实例的目录。

```bash
python kernels/check_hits.py "$RUN/decode1-kernel-hits" "$RUN/decode2-kernel-hits" \
  --batches 1 2 3 4 5 6 7 8 12 16 --output "$RUN/kernel-capture.json"
```

每个批大小应覆盖每个 rank 上相同的 43 层。核验器检查缺失、重复、未知后端和原生回退。省略 `--batches` 时，核验器根据第一份记录中的最大批大小推断捕获计划。显式传入计划可以检查最大批大小是否丢失。捕获组合数记录图覆盖范围，实际运行时的批大小分布与吞吐需要单独测量。

## 实现来源

核心 Triton 函数与 C 派发源码取自本项目 `flashopt-evidence.zip` 对应的 Decode 优化实验。复现时通过 vLLM 调用上游 FlashMLA 进行数值对照。Triton、PyTorch、vLLM、FlashMLA 和 CUDA Driver 均由使用者的运行环境提供。可在上游项目查看实现与许可。[vLLM](https://github.com/vllm-project/vllm) · [FlashMLA](https://github.com/deepseek-ai/FlashMLA) · [Triton](https://github.com/triton-lang/triton) · [PyTorch](https://github.com/pytorch/pytorch) · [CUDA](https://developer.nvidia.com/cuda-toolkit)

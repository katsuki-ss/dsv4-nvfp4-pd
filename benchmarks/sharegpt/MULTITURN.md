# ShareGPT 多轮会话与跨副本缓存实验

同一会话的后续请求交给另一个 Prefill 副本时，共享 CPU LMCache 能否缩短等待时间？先在同一负载下比较三种缓存配置，再对照 C、D 观察切换副本的影响。

| 负载 | 每轮 300 条请求 | 输入长度（token） | 每轮输入总数（token） | Prefill 选副本 |
| --- | --- | ---: | ---: | --- |
| A | 220 条独立请求和 20 个四轮会话 | 4–2,864 | 159,492 | 前缀感知 |
| B | 30 个十轮会话 | 11–1,866 | 235,747 | 前缀感知 |
| C | B 的每个会话各增加一段固定的 2,048 token 前缀 | 2,059–3,914 | 850,147 | 前缀感知 |
| D | 与 C 逐字节相同 | 2,059–3,914 | 850,147 | 每次续问强制换副本 |

B 从同一份 ShareGPT V3 语料中排除 A 的来源行，以固定种子 `20261212` 选出 30 个会话，分两批交错发送，每批 15 个。C 的附加片段来自其他 ShareGPT 提问，插在起始 token 之后，仅用于增加可复用历史长度。D 每轮强制切换 270 次，用来观察极端情况下的缓存收益。所有组的 Decode 都选择在途请求最少的副本。

四种负载沿用 A 的到达时间和逐条输出预算，按 **6 req/s** 开环发送，每条生成 **4–128 token**，每轮共 **18,590 token**。请求使用语料中的既有历史，后续轮次按计划发出，前一轮生成的回答不写回输入。实验只测服务性能。

仅核对已发布的结果时，可在仓库根目录运行 `python3 benchmarks/sharegpt/verify_mxfp4_results.py`，从[匿名计时记录](../../results/mxfp4/)重新计算各组指标。无需下载语料、权重或启动推理。

## 重建请求清单

从仓库根目录执行。先按 [ShareGPT 数据准备](README.md) 下载语料并重建 A，再用同一 tokenizer 生成 B、C、D。此步骤无需 GPU。脚本逐条核对 A 的输入，并校验三份压缩清单的 SHA-256。清单中的 token ID 可还原原文，请保留在本地。

```bash
RUN_DIR=runs/sharegpt-run
"$DSV4_PYTHON" benchmarks/sharegpt/multiturn.py freeze \
  --corpus "$RUN_DIR/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --original "$RUN_DIR/manifest.json.gz" \
  --tokenizer "$DSV4_MXFP4_WEIGHTS/tokenizer.json" \
  --output "$RUN_DIR/multiturn"
```

## 逐组启动和回放

按[项目说明](../../README.md)准备官方 MXFP4 权重、八张空闲 GPU 和 [Triton 内核](../../kernels/README.md)。三组均使用前缀感知路由、Triton Decode 和固定的 Decode 专家布局。实测使用的 [decode1.json](../../eplb/layouts/decode1.json) 和 [decode2.json](../../eplb/layouts/decode2.json) 已随仓库提供。

| 配置 | 缓存策略 | 启动器附加参数 | 回放器附加参数 |
| --- | --- | --- | --- |
| ⑥ | 仅 vLLM 本地前缀缓存 | 无 | 无 |
| ⑦ | 共享 4 GB CPU LMCache，逐请求查询 | `--lmcache` | 无 |
| ⑧ | 预计共享缓存能复用更多完整块时才查询 | `--lmcache --selective-lmcache` | `--selective-lmcache` |

在终端一启动一组服务。下例运行 ⑧。按表切换配置时，先用 Ctrl+C 停止上一组，再重新启动。

```bash
EXPERT_LAYOUT_DIR=eplb/layouts
"$DSV4_PYTHON" launch.py --port 25320 --gpus 0,1,2,3,4,5,6,7 \
  --prefill-prefix-aware --no-short-protection --triton-decode \
  --decode-eplb-layout-dir "$EXPERT_LAYOUT_DIR" \
  --lmcache --selective-lmcache
```

服务就绪后，在同机终端二从仓库根目录执行。每组将 `STAGE` 设为对应的 `6`、`7` 或 `8`。脚本为每轮创建临时网关并使用独立的缓存盐值，D 的强制路由只在该轮生效。

```bash
RUN_DIR=runs/sharegpt-run
STAGE=8
FLAGS=()
if [[ "$STAGE" == 8 ]]; then
  FLAGS+=(--selective-lmcache)
fi
for workload in B C D; do
  for repeat in 0 1 2; do
    "$DSV4_PYTHON" benchmarks/sharegpt/multiturn.py replay \
      --workload "$workload" --repeat "$repeat" --base-port 25320 \
      --manifest-dir "$RUN_DIR/multiturn" --output "$RUN_DIR/mix-$STAGE" \
      "${FLAGS[@]}" || break 2
  done
done
```

每种配置的每种负载先预热一次（`r0`），再合并两轮计时（`r1`、`r2`）。例如，⑧ 的 D 负载首轮计时保存在 `runs/sharegpt-run/mix-8/D/r1/repeat-1.json.gz`。回放器核验 300 条请求、发送时间和两个 Decode 的 NIXL 传输，并逐条校验 D 的 Prefill 端口。

**如何解读数据**　两轮达标请求总数除以两轮耗时之和即 Goodput。每轮耗时取 50 秒和末请求完成时间两者中的较大值。C、D 均为长输入，达标条件是端到端延迟 ≤4.5 秒。若大部分请求已经达标，继续比较 TTFT P95 和缓存复用率。复用率按 Prefill 报告的缓存命中 token 总数除以输入 token 总数计算，包含本地与共享命中。

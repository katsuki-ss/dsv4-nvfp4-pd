# ShareGPT V3 性能回放

本仓库首页的 **8 req/s 五阶段与 EP 对照**使用[独立测试入口](TTFT_TESTS.md)。参见[逐步结果](../../results/SHORT_TTFT.md)和[脱敏记录](../../results/short-ttft-8rps/README.md)。两组实验都使用下面的 300 条冻结清单，8 req/s 回放会将计划到达偏移乘 0.75。

[早期 6 req/s MXFP4 实验](../../results/MXFP4.md)使用同一批混合请求逐步比较八个阶段。另有[十轮会话和强制换副本对照](MULTITURN.md)。复算已发布的 10,200 条记录只需 Python 3.9+ 标准库，无需下载语料或模型。

```bash
python3 benchmarks/sharegpt/verify_mxfp4_results.py
```

要重新运行推理，请在 Linux 上按[根目录说明](../../README.md)配置 Python 3.12、vLLM 与官方 MXFP4 权重，按[内核说明](../../kernels/README.md)构建 Triton 所需的 C 扩展。以下命令均从仓库根目录执行。八个阶段使用 8 张空闲 H20-3e，2P+2D，每实例两张 GPU。

## 准备同一份 300 条请求

固定的公开语料文件为 ShareGPT V3 cleaned split（672,837,942 字节），SHA-256 为 35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4。以下命令在本地重建请求，生成文件中的 token ID 可还原对话内容，默认输出位于 Git 忽略的目录。版本固定的来源见 [数据集页面](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)。

```bash
BENCH=benchmarks/sharegpt
PYTHON_BIN="$DSV4_PYTHON"
RUN_DIR=runs/sharegpt-run
mkdir -p "$RUN_DIR"
curl -fL 'https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json' \
  -o "$RUN_DIR/ShareGPT_V3_unfiltered_cleaned_split.json"
"$PYTHON_BIN" "$BENCH/from_sharegpt.py" \
  --corpus "$RUN_DIR/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --tokenizer "$DSV4_MXFP4_WEIGHTS/tokenizer.json" \
  --output "$RUN_DIR/manifest.json.gz"
```

`selection.json` 仅保存公开语料行号、轮次、请求预算、到达时间及校验所需的元数据。生成器校验语料与 tokenizer 的散列，对 300 条输入逐条校验 token 序列的散列，再校验完整压缩清单。最终 SHA-256 为 `dbbe6d5aba2fa23afc5958d1f8367604e3a4734ddb306e7cfb156c6177ef56d3`。每轮有 220 条独立请求和 20 个四轮会话。会话使用冻结的历史回答作为下一轮输入，同轮允许复用前缀。

如已有当时归档的两份冻结清单，可直接使用 `seq_trace.py` 重建。单请求源 `manifest.json.gz` 的散列为 `f1687079ee805e2166e7a2ef380ec57de4962c29b11fcefd4a27a884221945a2`，多轮源 `sharegpt-v3-prefix-holdout.json.gz` 的散列为 `932d92f544f00ed6ddfec6166323ad962db068f2a57a4ddca53e9ed09dbee46b`。

```bash
"$PYTHON_BIN" "$BENCH/seq_trace.py" \
  --single-manifest "$PRIVATE_INPUTS/manifest.json.gz" \
  --session-manifest "$PRIVATE_INPUTS/sharegpt-v3-prefix-holdout.json.gz" \
  --output "$RUN_DIR/manifest.json.gz"
```

## 回放 MXFP4 八个阶段

以下命令仅用于 6 req/s 历史对照。

可先用 `python3 tools/test_mxfp4_stages.py` 在 CPU 上核对八组计划与无效参数处理。下方第一条命令只查看⑧的启动计划，无需权重或 GPU。第二条命令会依次启动八组服务，共 24 轮，每组先预热一轮再计时两轮。请使用空闲 GPU 和端口。将 `--mxfp4` 替换为 `--stages ep-fixed-triton ep-fixed-triton-selective` 可只测⑥和⑧。

```bash
"$PYTHON_BIN" "$BENCH/stage.py" ep-fixed-triton-selective --dry-run
"$PYTHON_BIN" "$BENCH/campaign.py" --mxfp4 --run-dir "$RUN_DIR/mx" \
  --manifest "$RUN_DIR/manifest.json.gz" --port 25320 --gpus 0,1,2,3,4,5,6,7
```

| 阶段 | 参数名 | 相对上一步的改动 |
| --- | --- | --- |
| ① | `rr` | 双阶段轮询、TP=2、FlashMLA，仅本地缓存 |
| ② | `li` | 两阶段各自选择在途请求最少的副本 |
| ③ | `prefix` | Prefill 结合前缀与排队输入量，Decode 继续最少在途 |
| ④ | `prefix-triton` | 仅 Decode 开启 Triton 稀疏注意力 |
| ⑤ | `ep-triton` | 仅 Decode 路由专家启用 EP=2 |
| ⑥ | `ep-fixed-triton` | 启动时加载固定布局，每层增加两个冗余槽位 |
| ⑦ | `ep-fixed-triton-lmcache` | 两个 Prefill 共享 CPU LMCache，每个请求都查询 |
| ⑧ | `ep-fixed-triton-selective` | 增加网关前缀提示，结合实际本地命中决定是否查询 |

全程关闭长输入并发限制和 Hadamard。⑥ 至 ⑧ 读取 [eplb/layouts/](../../eplb/layouts/) 中实测的两份布局，在图捕获前校验两个 rank 的摘要，运行结束检查重排日志。每个阶段目录包含 `fleet.json` 和 `r0`、`r1`、`r2` 三份回放目录，仅合并 `r1` 与 `r2`。复用同一实验目录时可加 `--resume` 跳过已完成的阶段。多轮回放另见 [MULTITURN.md](MULTITURN.md)。

使用同一版本的代码完成八个阶段后，可用以下 Bash 命令核对本次回执并汇总每一组的结果。脚本会核对模型、客户端源码摘要、专家并行、路由、缓存策略、NIXL 传输、输入和输出长度。不同版本的历史回执应分别校验。

```bash
stages=(rr li prefix prefix-triton ep-triton ep-fixed-triton ep-fixed-triton-lmcache ep-fixed-triton-selective)
args=()
for name in "${stages[@]}"; do
  args+=("$name=$RUN_DIR/mx/$name")
done
"$PYTHON_BIN" "$BENCH/seq_summary.py" --manifest "$RUN_DIR/manifest.json.gz" \
  --output "$RUN_DIR/mx/summary.json" "${args[@]}"
```

## 历史七配置流程

以下保留早期长输入限流与共享缓存的对照设计。为兼容已有命令，省略 `--mxfp4` 和 `--stages` 时仍选择此流程。它们选择的是回放步骤，权重版本由所在分支和启动环境决定。已公开的[历史七组记录](../../results/PERFORMANCE.md)使用 NVIDIA NVFP4，本分支默认加载 MXFP4。

以下为整套测试，一共 21 轮，每轮 300 条请求。脚本启动前检查指定 GPU 和端口，按阶段独占资源。每阶段使用独立的服务进程，运行一轮预热和两轮计时，释放服务后进入下一阶段。可先用 `stage.py prefix-triton --dry-run` 查看启动计划，该命令无需权重或 GPU。Triton 两种配置都会先进行数值校验，准备所需样例和原生扩展的方法见 [内核说明](../../kernels/README.md)。

```bash
"$PYTHON_BIN" "$BENCH/campaign.py" --run-dir "$RUN_DIR" \
  --manifest "$RUN_DIR/manifest.json.gz" --port 25320 --gpus 0,1,2,3,4,5,6,7
```

| 配置 | Prefill / Decode 调度 | 长输入并发限制 | 共享 CPU LMCache | Decode 注意力 |
| --- | --- | --- | --- | --- |
| rr | 两阶段各自轮询 | 关 | 关 | 原生 |
| li | 两阶段各自最少在途 | 关 | 关 | 原生 |
| prefix | Prefill 使用待处理输入量及可复用前缀，Decode 最少在途 | 关 | 关 | 原生 |
| protected | 同 prefix | 开 | 关 | 原生 |
| shared | 同 prefix | 开 | 开 | 原生 |
| triton | 同 prefix | 开 | 开 | Triton，形状不匹配时回退 |
| prefix-triton | 同 prefix | 关 | 关 | Triton，形状不匹配时回退 |

`--stages rr li prefix` 可运行选定子集。`--resume` 跳过同一实验目录中已完成并释放资源的阶段，出现中断时保留现场；应将失败阶段的目录移出本轮实验目录，或更换输出目录，再启动重试。每轮回放创建临时的本机网关，为该轮设置独立 cache salt，使用 `--port` 的 +1/+2 端口作为 Prefill，+3/+4 端口作为 Decode。阶段服务和每轮回放均可记录明确的调度设置。

对已经就绪的同一拓扑，只回放一次时使用以下命令。`--arm` 单独控制这一轮的网关策略，LMCache 与注意力内核由已运行的后端决定。客户端在发请求前拒绝 SHA-256 不同的清单；300 条请求全部成功、生成器按时发送且 NIXL 核验通过后才返回退出码 0。

```bash
"$PYTHON_BIN" "$BENCH/seq_replay.py" --base-port 25320 \
  --manifest "$RUN_DIR/manifest.json.gz" --arm prefix --repeat 1 \
  --output "$RUN_DIR/smoke"
```

## 无 GPU 核验 NVFP4 历史结果

仓库附带七种配置、两轮计时的全部 4,200 行请求时长。以下命令只需 Python 标准库，按类别重新计算达标数、Goodput、TTFT P95、TPOT P95 和 E2E P95，并校验 JSON 中的逐轮/合并结果与 Markdown 主表。

```bash
python3 benchmarks/sharegpt/public_timings.py check
```

## 历史七配置的审计与汇总

`seq_summary.py` 校验请求、模型、GPU 服务配置、缓存隔离、调度条件和 NIXL 计数，并在两轮计时中按请求身份配对。下面两条命令分别生成六阶段累加结果，以及轮询、前缀路由与单独加入 Triton 的分支结果。两组汇总均使用同一份冻结输入，且排除预热轮。

```bash
"$PYTHON_BIN" "$BENCH/seq_summary.py" --manifest "$RUN_DIR/manifest.json.gz" \
  --output "$RUN_DIR/summary.json" rr="$RUN_DIR/rr" li="$RUN_DIR/li" \
  prefix="$RUN_DIR/prefix" protected="$RUN_DIR/protected" shared="$RUN_DIR/shared" \
  triton="$RUN_DIR/triton"
"$PYTHON_BIN" "$BENCH/seq_summary.py" --manifest "$RUN_DIR/manifest.json.gz" \
  --output "$RUN_DIR/candidate.json" rr="$RUN_DIR/rr" prefix="$RUN_DIR/prefix" \
  prefix-triton="$RUN_DIR/prefix-triton"
"$PYTHON_BIN" "$BENCH/export_results.py" --summary "$RUN_DIR/summary.json" \
  --candidate "$RUN_DIR/candidate.json" --model-revision "$MODEL_REVISION" \
  --vllm-revision "$VLLM_REVISION" --gpu '8 × NVIDIA H20-3e' \
  --output "$RUN_DIR/performance.json"
```

最后一条命令使用实际运行的模型和 vLLM revision，导出可公开的指标、各轮分子分母、配对换卡结果和收据散列。按类别使用不同的达标条件，短请求 TTFT ≤300 ms，长输入和长输出分别为 E2E ≤4,500 ms 和 ≤12,000 ms。Goodput 的分母包括末请求排空时间。

### 可选的历史质量抽查

若另有历史单请求源，可用以下命令生成含 54 道合成长文检索题和 24 份 teacher-forcing 评分输入的独立清单。在 `campaign.py` 的命令追加 `--quality-manifest "$RUN_DIR/quality-manifest.json"` 时，protected、shared、triton 与 prefix-triton 四组在完成吞吐回放后额外运行这套抽查。54 道题与 300 条性能请求使用独立的样本和指标。历史 prefix-triton 辅助质量抽查的持久网关启用了长输入保护；同配置的所有 ShareGPT 性能回放均明确关闭保护。当前脚本仅在指定该质量清单时保留此差异。540 道新题与 54 道早期题的独立 Hadamard 对照见 [量化验证说明](../retrieval/README.md)。

```bash
"$PYTHON_BIN" "$BENCH/aux_quality.py" prepare \
  --source-manifest "$PRIVATE_INPUTS/manifest.json.gz" \
  --tokenizer "$DSV4_MXFP4_WEIGHTS/tokenizer.json" --output "$RUN_DIR/quality-manifest.json"
"$PYTHON_BIN" "$BENCH/aux_quality.py" compare \
  --manifest "$RUN_DIR/quality-manifest.json" --baseline "$RUN_DIR/protected/quality" \
  --candidate "$RUN_DIR/shared/quality" --output "$RUN_DIR/quality-contrast.json"
```

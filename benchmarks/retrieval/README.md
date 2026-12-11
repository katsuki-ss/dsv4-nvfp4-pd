# 长文检索与 Hadamard 量化对照

每道题提供一份合成发布记录表，要求按资产名和版本号找到唯一的九位发布码。表中包含同一资产的其他版本及名称近似的资产，回答去掉首尾空白后必须与九位标准答案完全相同。下面的命令从仓库根目录执行，用项目的 Python 环境运行。

## 题集与口径

| 文件 | 用途 | 设计 |
|---|---|---|
| `data/large-manifest.json` | 540 道新题，作为主要对照 | 文本目标长度 2,500、3,000、3,800 token，目标记录位于文本约 10%、50%、90% 处，9 种组合各 60 题 |
| `data/anchors.json` | 早期 54 道检索题，用来复核历史现象 | 同样的 9 种组合，各 6 题，单独统计 |

两份清单都只含合成题。各配置以相同顺序、相同模型和 tokenizer 回放，固定 temperature=0、seed=0、关闭 thinking、输出上限 32 token、并发 1。每个请求使用独立 cache salt，记录服务实际接收的输入 token 序列摘要、输出 token ID 和文本。题目中的目标长度按正文计算，服务实际接收的 token 数包含聊天模板。这里的正确率只衡量这一类精确检索，与 ShareGPT 延迟评测分开计算。

## 复现 MXFP4 专家 H16 实验

本次四组对照使用原生 FlashMLA，每次独立加载后以三道锚点题预热，每个长度各一道，继而按冻结顺序串行回放 540 题。用两个终端，先在第一个终端从仓库根目录运行 `python launch.py`；等网关就绪，再在第二个终端执行以下命令。

```bash
ARM=mx
python benchmarks/retrieval/format_client.py \
  --manifest benchmarks/retrieval/data/large-manifest.json \
  --anchors benchmarks/retrieval/data/anchors.json \
  --base-url http://127.0.0.1:18780 --model deepseek-v4-flash-mxfp4 \
  --arm "$ARM" --output "runs/format-longqa/$ARM"
```

完成后在第一个终端按 Ctrl+C，等待服务释放 GPU，再运行 `python launch.py --hadamard-moe`。将第二个终端的 `ARM` 改为 `mxh16` 并重复回放。两个输出目录都应为新目录。按题核对输入、整串正确率与流式延迟：

```bash
python benchmarks/retrieval/format_report.py --captures runs/format-longqa/mx runs/format-longqa/mxh16
```

四组实测附逐题合成答案及请求时延，可在 CPU 上重算。 [模型与结果](../../results/FORMAT_LONGQA.md)

## 对已经运行的网关发请求

启动方式、模型路径和依赖见仓库根目录说明。将下例的端口换为本次网关端口。首次验证可只取固定顺序的前两题，输出目录必须是新的。

```bash
python benchmarks/retrieval/large_retrieval.py capture --base-url http://127.0.0.1:18780 \
  --arm smoke --limit 2 --output runs/retrieval-smoke/quality
```

在两个配置上各运行一次完整回放，其间重启网关并切换 Hadamard 开关。下面以关闭时的 `off` 为例，另一次将命令中的 `off` 换成 `moe`，启动时加入 `--hadamard-moe`。

```bash
python benchmarks/retrieval/anchor_check.py --base-url http://127.0.0.1:18780 \
  --arm off --output runs/paired/off/anchor
python benchmarks/retrieval/large_retrieval.py capture --base-url http://127.0.0.1:18780 \
  --arm off --output runs/paired/off/quality
python benchmarks/retrieval/compare_pair.py --baseline runs/paired/off/quality \
  --candidate runs/paired/moe/quality --output runs/paired/paired.json
```

配对报告列出两组正确数、净变化、由错变对和由对变错的题目 ID，以及精确 McNemar 检验结果。两次使用相同的 `--limit` 也可配对，只能作为小样本联通性验证。

## 使用历史三位置实验的加载顺序

`study.py` 默认只打印计划。确认有可用的 8 张 GPU 和端口后，用 `--execute` 启动。每轮独立加载 2 个 Prefill 和 2 个 Decode 实例，每实例 TP=2。所有轮次保持前缀感知路由、长输入并发控制和 Triton Decode 开启，关闭共享 CPU LMCache。先串行回放 54 道原题，再串行回放 540 道新题，释放整组服务后再加载下一轮。

```bash
python benchmarks/retrieval/study.py --schedule full --run runs/quality-full
python benchmarks/retrieval/study.py --schedule full --run runs/quality-full \
  --port 18780 --gpus 0,1,2,3,4,5,6,7 --execute
```

- `indexer-abba` 依次为 off1、on1、on2、off2，用 4 次独立加载检验索引器 H128。
- `full` 在上述 4 次之后依次增加 moe1、out1、all1、all2、out2、moe2、off3，共 11 次。moe 表示路由专家下投影前，out 表示注意力输出投影前，all 同时启用三处变换。
- 完整回放后会自动分析。已有回执可单独运行 `analyze.py --run runs/quality-full`（前四次）或 `multi_analysis.py --run runs/quality-full`（全部十一次），脚本路径均位于 `benchmarks/retrieval/`。全量报告包含两个时期的配对差值、按长度和位置分层的 bootstrap 区间，以及四项主要比较的多重比较校正区间。已归档的 NVFP4 版本在 11 次加载中取得 6,534 份答题回执，涉及 594 道不同题目。不同服务加载仍可能产生不同答案。

## 在 CPU 重建 540 道题

需要与模型配套的 `tokenizer.json` 及 Python 的 `tokenizers` 包。重建器校验 tokenizer 摘要、干扰项和题目间重复情况。下面的两个输出文件应具有同一 SHA-256 值 `8f9a60e1f2c9183f7d0257e8927a5e99b9af7e718400ff9cd598fed5a9335294`。

```bash
python benchmarks/retrieval/large_retrieval.py build \
  --tokenizer "$DSV4_MXFP4_WEIGHTS/tokenizer.json" --output runs/quality-generated.json
sha256sum benchmarks/retrieval/data/large-manifest.json runs/quality-generated.json
```

# ZoomRL · 让 Qwen3-VL 学会放大图表

一张图表里有十几个年份，模型知道最高的柱子在哪，却把相邻年份读成了答案。给它一个可以自己调用的 `zoom` 工具，再分别训练如何使用工具、如何答对问题、如何选准放大区域，哪一步最有用？

本项目基于 **Qwen3-VL-4B-Instruct**，用 ChartQA 研究多轮视觉问答。模型先看最长边 384 像素的预览图，可以直接回答，也可以输出 `zoom(bbox_2d=[x1, y1, x2, y2])`。环境按照 0–1000 的归一化坐标从原图裁剪，把高清局部图交回模型。每条轨迹最多生成 128 个 token，工具调用次数由模型在预算内决定。

**主要发现**　混合 SFT 大幅提高了混合题准确率。接着用 ChartQA 原题做在线 GRPO，原题验证准确率从 51.39% 提高到 55.89%，混合题则从 88.34% 降到 86.50%。在年份题上进一步训练首次选框，暂时没有观察到稳定收益。

## 先在 CPU 上运行

在 Linux 或 macOS 上使用 Python 3.12，从仓库根目录运行。下面的检查和示例无需 GPU、模型权重或 ChartQA 原始压缩包。

```bash
git clone https://github.com/yyygit-lw/agentic-rl.git
cd agentic-rl
conda create -n agentic python=3.12 -y
conda activate agentic
python -m pip install -r requirements.txt
python -m zoomrl.check_data
python -m zoomrl.zoom_example
python -m unittest discover -s tests
```

[定位示例](zoomrl/zoom_example.py) 回放了同一道验证题的两次实际动作。目标年份是 **2010**，两个框都覆盖了年份文字。

| 模型 | 框中心沿坐标轴的偏差 | 完整覆盖目标 | 精准命中 | 回答 |
|---|---:|:---:|:---:|---:|
| SFT | 19.5 px | 是 | 否 | 2009 |
| 动作级 DPO | 4.0 px | 是 | 是 | 2010 |

[精准命中](zoomrl/loc_reward.py) 要求完整覆盖目标，且沿标签排列方向，裁剪框中心距离目标标签中心比距离其他标签中心都近。可以自己把框改成整张图，观察覆盖率、偏差与奖励怎样变化。

```bash
python -m zoomrl.zoom_example --box 0 0 1000 1000
```

想手动体验工具，可以运行 `python demo/build.py`，用浏览器打开生成的 `demo/practice.html`。这组练习使用随仓库提供的合成图片，点选九宫格区域即可查看高清细节。命令行也能回放一道题。

```bash
python -m zoomrl.replay 2 --zoom 3 1 --answer 225
```

## 数据集

| 数据 | 训练 | 验证 | 保留测试 | 内容 |
|---|---:|---:|---:|---|
| [Chart SFT V1](data/public-cache/chart_sft_v1/) | 15,445 | 888 | 851 | 读数、计数、求和、求差的工具轨迹 |
| [Chart Mix V2](data/public-cache/chart_mix_v2/) | 25,707 | 1,252 | 1,323 | 14 类混合任务，训练示范含 0–2 次放大 |
| [V2 ChartQA 原题](data/public-cache/chart_mix_v2/rl.jsonl) | 5,502 | 467 | 461 | 每图一道原题，含人工与增强题 |
| [定位训练](data/public-cache/loc-v1/) | 2,048 | 273 | — | 1,024 道有定位标注的年份题与 1,024 道原题 |
| [首次放大偏好对](data/public-cache/zoom-dpo-v1/pairs.json) | 311 对 | 沿用年份题 | — | 同一问题和预览下的 chosen 与 rejected 动作 |
| [合成练习](data/pilot-v1/) | 80 道练习 | — | — | 原图、预览图、问题、目标格与答案 |

V2 按图划分，共 10,979 张训练图、899 张验证图、895 张保留测试图。混合题与原题可能来自同一张图，273 道年份题是混合验证集的子集。各行样本量有重叠，不能直接相加。V1 使用独立的历史划分，请分开评测。

- `train.jsonl` 保存多轮消息、工具定义和图片的相对路径。`rl.jsonl`、`dev.jsonl` 等文件提供无答案的模型输入。
- `private/` 和 `loc-v1/private.json` 保存评分所需的答案、证据或坐标。采样时模型只能看到问题、预览图和自己请求的回图。V2 测试题只随仓库提供题面，重建时会在本地生成评分文件。
- [划分表](splits/chart_mix_v2.tsv) 记录 16,259 张候选图的顺序和分组。[离线检查](zoomrl/check_data.py) 核对数据摘要、训练与验证的图像隔离、合成图像素及 DPO 配对。

### 恢复 ChartQA 图片

仓库提供加工后的数据集、划分和重建代码。训练时需要从 [ChartQA 数据源](https://huggingface.co/datasets/ahmed-masry/ChartQA) 下载约 875 MB 的固定版本压缩包。下载脚本验证 SHA-256，构建脚本从原图生成预览和工具回图。请预留数 GB 磁盘空间。

```bash
python -m pip install requests
python -m zoomrl.sft_fetch
python -m zoomrl.mix_build
python -m zoomrl.mix_pipeline check
```

如需独立核验候选图划分，运行 `python -m zoomrl.public_index --check`。如需使用 V1，下载同一压缩包后运行 `python -m zoomrl.restore_v1`，恢复原图、表格与标注并回放全部 V1 轨迹。V2 训练可直接使用仓库中的定位标注与偏好对。

## 训练方法

1. **[混合 SFT](zoomrl/mix_train.py)**。用 25,707 条示范训练一轮，只更新语言侧注意力投影的 LoRA 参数，秩为 16。交叉熵只计算助手生成的动作和答案。两者同时存在时，工具和答案各占一半权重。
2. **[在线 GRPO](zoomrl/mix_policy.py)**。每道原题由当前策略采样 4 条完整轨迹，逐步执行工具，再用组内相对优势更新策略。答对得 1 分，答错得 0 分，异常终止得 −0.25 分，每次实际调用扣 0.01 分。
3. **[定位奖励对照](zoomrl/loc_train.py)**。三组从相同 SFT 权重出发，使用相同的 2,048 道题。A 只用答题奖励与成本，B 加首次裁剪的目标覆盖奖励，C 再考虑中心偏差。定位奖励最高 0.20，框面积超过原图 12% 时按面积折减。
4. **[动作级 DPO](zoomrl/dpo_train.py)**。从三组在线训练轨迹中筛选 311 对首次放大动作。以 SFT 为初始策略和参考策略，只比较首个工具动作的对数概率，β 为 0.1，每批 4 对，一轮共 78 次更新。

### GPU 训练入口

先完成 V2 图片恢复。在带 CUDA 的 Linux 环境中安装[训练依赖](env/agentic.in)，原实验的版本清单见 [agentic-freeze.txt](env/agentic-freeze.txt)。首次训练需单独下载 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。

```bash
python -m pip install -r env/agentic.in -r env/data-requirements.txt
python scripts/fetch_model.py
python scripts/check_index.py
export MODEL_PATH="$PWD/models/Qwen3-VL-4B-Instruct"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m zoomrl.mix_check --encode-only
python -m zoomrl.mix_ready
```

原实验用摘要锁定输入和训练起点。不同 GPU 或依赖版本可能改变梯度检查结果。新实验请先核对 `preflight.jsonl` 中的损失、梯度和零更新记录，在独立分支将 [PREFLIGHT](zoomrl/mix_train.py) 设为本次核验后的文件摘要，再启动训练。保留 Python 断言，避免使用 `python -O`。

```bash
python -m zoomrl.mix_train
python -m zoomrl.mix_pipeline queue
```

第二条命令依次执行 SFT 与基座验证、GRPO 训练、轨迹审计和末步验证。定位对照与 DPO 是两项独立实验，都从 V2 SFT 出发。重新训练后，请核对 `runs/mix-v2/sft/complete.json` 的 `hash` 与 [SFT_SHA](zoomrl/loc_train.py)，为新实验记录实际的 SFT 摘要。

```bash
python -m zoomrl.loc_train queue
python -m zoomrl.dpo_train queue
```

## 验证结果

在相同工具、贪心解码和短答评分规则下比较。后两列分别统计 273 道年份题的正确答案数和首次精准定位数。

| 策略 | 混合题准确率 | 原题准确率 | 年份答对 | 首次命中 |
|---|---:|---:|---:|---:|
| Qwen3-VL-4B-Instruct | 62.06% | 46.25% | — | — |
| 混合 SFT | 88.34% | 51.39% | 214 | 214 |
| 原题 GRPO | 86.50% | **55.89%** | 195 | 194 |
| A · 答案与成本 | 88.18% | 52.89% | 212 | 214 |
| B · 加覆盖奖励 | **88.42%** | 52.46% | 214 | **215** |
| C · 加覆盖和中心奖励 | 87.62% | 52.25% | 205 | 210 |
| 动作级 DPO | 88.18% | 51.18% | **216** | **215** |

原题 GRPO 相对 SFT 多答对 21 道原题，同时少答对 23 道混合题。DPO 在年份题上多答对 2 道、首次精准命中多 1 道，按图配对重采样得到的 95% 区间均包含零。这是单种子验证结果，V2 保留测试集尚未评测。

## 数据来源与发布范围

ChartQA 原始数据来自 Masry 等人的 [ChartQA 项目](https://github.com/vis-nlp/ChartQA)。本项目对样本进行了筛选和划分，并生成问题、工具示范、定位标注与偏好对。ChartQA 衍生数据沿用上游的 [GPL-3.0 许可](data/public-cache/LICENSE-ChartQA)。合成图片使用 [DejaVu Sans Bold](data/fonts/README.md)。

本仓库发布源码、测试、环境配置、数据集与使用说明。模型权重、LoRA 适配器、优化器状态、训练日志和原始图表缓存均保留在仓库之外。

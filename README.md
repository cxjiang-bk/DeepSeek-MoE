# DeepSeek-MoE Expert Load Analysis

基于 [DeepSeek-MoE 16B](https://arxiv.org/abs/2401.06066) 的 **MoE 专家负载分析工具**，用于研究不同任务类型对专家（Expert）路由分布的影响。

> 本项目 fork 自 [deepseek-ai/DeepSeek-MoE](https://github.com/deepseek-ai/DeepSeek-MoE)，在原始推理代码基础上增加了专家负载监控、可视化分析和标准数据集支持。

---

## 功能概览

1. **模型推理** — 加载 DeepSeek-MoE 16B (Base/Chat) 并执行文本生成
2. **专家监控** — 通过 PyTorch Hook 机制捕获每层 MoE Gate 的路由决策
3. **多任务测试** — 支持 6 种任务类型：code / math / translation / qa / summarization / reasoning
4. **标准数据集** — 支持从 HumanEval、GSM8K、ARC、TriviaQA 等标准 benchmark 加载 prompt
5. **可视化分析** — 自动生成专家负载热力图、CV 曲线、逐层专家激活对比图、模型架构图

---

## 项目结构

```
DeepSeek-MoE/
├── run_expert_analysis.py      # 主分析脚本（专家监控 + 推理 + 报告生成）
├── visualize_architecture.py   # 模型架构可视化脚本
├── inference.py                # 基础推理脚本
├── requirements.txt            # Python 依赖
├── datasets/                   # 标准数据集（本地 JSON 文件）
│   ├── code.json               #   HumanEval
│   ├── math.json               #   GSM8K
│   ├── reasoning.json          #   ARC-Challenge
│   ├── qa.json                 #   TriviaQA
│   ├── translation.json        #   FLORES (en→zh)
│   └── summarization.json      #   XSum
├── models/                     # 模型权重目录（需自行下载，不纳入 git）
│   └── deepseek-moe-16b-base/
├── finetune/                   # 微调脚本（来自上游）
├── images/                     # 文档图片
├── LICENSE-CODE                # 代码许可证 (MIT)
├── LICENSE-MODEL               # 模型许可证
└── DeepSeekMoE.pdf             # 论文 PDF
```

---

## 快速开始

### 1. 环境配置

```bash
# 创建 conda 环境
conda create -n deepseek-moe python=3.10 -y
conda activate deepseek-moe

# 安装依赖
pip install -r requirements.txt
```

### 2. 下载模型

模型权重不包含在仓库中，需要单独下载到 `models/` 目录：

```bash
# 方式一：从 HuggingFace 下载
# huggingface-cli download deepseek-ai/deepseek-moe-16b-base --local-dir models/deepseek-moe-16b-base

# 方式二：使用 modelscope（国内推荐）
# modelscope download deepseek-ai/deepseek-moe-16b-base --local_dir models/deepseek-moe-16b-base
```

### 3. 基础推理（验证模型可用）

```bash
# Base 模型 - 文本续写
python inference.py --model_name models/deepseek-moe-16b-base \
    --prompt "The Mixture of Experts architecture"

# 手动启用 CPU offload（适用于 <40GB 显存）
python inference.py --model_name models/deepseek-moe-16b-base \
    --offload --prompt "Hello"
```

### 4. 运行专家负载分析

```bash
# 使用内置 prompt 分析所有任务
python run_expert_analysis.py \
    --model_name models/deepseek-moe-16b-base \
    --task all

# 仅分析特定任务
python run_expert_analysis.py \
    --model_name models/deepseek-moe-16b-base \
    --task code

# 使用标准 benchmark 数据集（每任务 20 条）
python run_expert_analysis.py \
    --model_name models/deepseek-moe-16b-base \
    --dataset standard --task all --num_samples 20
```

### 5. 生成模型架构图

```bash
python visualize_architecture.py --output_dir expert_analysis_results
```

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | `models/deepseek-moe-16b-base` | 模型路径（本地或 HuggingFace） |
| `--task` | `all` | 任务类型：`all` / `code` / `math` / `translation` / `qa` / `summarization` / `reasoning` |
| `--dataset` | `builtin` | Prompt 来源：`builtin`（内置）/ `standard`（标准数据集） |
| `--num_samples` | `20` | 使用标准数据集时每个任务的样本数 |
| `--max_new_tokens` | `128` | 每个 prompt 最大生成 token 数 |
| `--output_dir` | `expert_analysis_results` | 输出目录 |
| `--chat` | `false` | 使用 Chat 模型的对话模式 |
| `--offload` | `false` | 强制启用 CPU offload |

---

## 数据集配置

支持两种 prompt 来源：

### 内置 Prompt（`--dataset builtin`）

每个任务包含 5 条手写的代表性 prompt，无需外部数据，适合快速测试。

### 标准数据集（`--dataset standard`）

从本地 `datasets/` 目录加载标准 benchmark 数据：

| 任务 | 数据集 | 本地文件 | 样本数 |
|------|--------|----------|--------|
| code | HumanEval | `datasets/code.json` | 20 |
| math | GSM8K | `datasets/math.json` | 20 |
| reasoning | ARC-Challenge | `datasets/reasoning.json` | 20 |
| qa | TriviaQA | `datasets/qa.json` | 20 |
| translation | FLORES (en→zh) | `datasets/translation.json` | 20 |
| summarization | XSum | `datasets/summarization.json` | 20 |

每个 JSON 文件格式为 `[{"source": "...", "prompt": "..."}]`。
如需自定义数据集，在 `datasets/` 下创建同格式的 JSON 文件，并在 `run_expert_analysis.py` 的 `STANDARD_DATASETS` 字典中添加配置。

---

## 输出文件

分析完成后，`expert_analysis_results/` 目录包含：

| 文件 | 说明 |
|------|------|
| `expert_analysis_data.json` | 原始数据（逐层专家激活统计 + 推理结果） |
| `expert_load_cv_per_layer.csv` | 逐层 CV（变异系数）汇总 CSV |
| `expert_load_per_layer_*.csv` | 各任务的逐层专家激活次数 CSV |
| `expert_load_summary.txt` | 纯文本分析摘要（含每层 top/bottom 专家） |
| `expert_load_cv_by_layer.png` | 逐层 CV 曲线对比图 |
| `expert_load_heatmap_*.png` | 各任务的 Layer × Expert 激活热力图 |
| `load_balance_comparison.png` | 任务间负载均衡度（mean CV）对比柱状图 |
| `per_layer_experts/` | 逐层专家激活对比图（每层一张，多任务曲线叠加） |
| `model_architecture.png` | 模型架构可视化图 |

> **注意**: 即使未安装 matplotlib，JSON / CSV / TXT 报告也会正常生成。

---

## DeepSeek-MoE 架构要点

| 项目 | 值 |
|------|-----|
| 总参数 | 16.4B |
| 激活参数 | ~2.8B（约 40% 计算量） |
| 隐藏维度 | 2048 |
| 层数 | 28（1 Dense + 27 MoE） |
| 路由专家数 | 64 per layer |
| 共享专家数 | 2 per layer（始终激活） |
| Top-K 路由 | 6 |

**两大核心策略**:
1. **细粒度专家分割** — 将传统的少量大专家拆分为大量小专家，提升专业化程度
2. **共享专家隔离** — 部分专家始终激活以捕获通用知识，其余按需路由

---

## 分析指标

- **激活频次 (Activation Count)** — 每个专家被选入 top-k 的总次数
- **变异系数 (CV = std / mean)** — 衡量每层专家激活的均衡程度，CV 越大越不均衡
- **Mean CV** — 所有 MoE 层 CV 的平均值，反映整体负载均衡度
- **逐层分布** — 不同 Transformer 层中专家的激活模式差异
- **跨任务对比** — 不同任务类型间专家选择偏好的差异

---

## 硬件要求

- **推荐**: 单张 40GB+ GPU（如 A100），可直接以 bf16 加载
- **16GB GPU**（如 RTX 4080/5080）: 自动启用 CPU offload，推理速度降低但功能完整
  - 建议系统 RAM >= 32GB
- **无 GPU**: 全部加载到 CPU（非常慢，仅供测试）

---

## License

- 代码部分遵循 [MIT License](LICENSE-CODE)
- 模型权重使用遵循 [Model License](LICENSE-MODEL)

## Citation

```bibtex
@article{dai2024deepseekmoe,
  author  = {Damai Dai and Chengqi Deng and Chenggang Zhao and R. X. Xu and Huazuo Gao and Deli Chen and Jiashi Li and Wangding Zeng and Xingkai Yu and Y. Wu and Zhenda Xie and Y. K. Li and Panpan Huang and Fuli Luo and Chong Ruan and Zhifang Sui and Wenfeng Liang},
  title   = {DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models},
  journal = {CoRR},
  volume  = {abs/2401.06066},
  year    = {2024},
  url     = {https://arxiv.org/abs/2401.06066},
}
```

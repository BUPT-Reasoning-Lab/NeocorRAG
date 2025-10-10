# NeocorRAG: Less Irrelevant Information, More Explicit Evidence and More Effective Recall via Evidence Chains

[English](#english) | [中文](#chinese)

---

## English

### Abstract

While precise recall is a core objective in Retrieval-Augmented Generation (RAG), a critical oversight persists in the field: improvements in retrieval performance do not consistently translate to commensurate gains in downstream reasoning. To diagnose this gap, we propose the **Recall Conversion Rate (RCR)**, the first metric to quantify the contribution of retrieval to reasoning accuracy. Our quantitative analysis of mainstream RAG methods reveals that as Recall@5 improves, the RCR exhibits a near-linear decay. We identify the neglect of retrieval quality in these methods as the underlying cause. Conversely, approaches focusing solely on quality optimization often suffer from inferior recall performance. Both categories lack a comprehensive understanding of retrieval quality optimization, resulting in a trade-off dilemma. 

To address these challenges, we propose comprehensive retrieval quality optimization criteria and introduce the **NeocorRAG** framework. This framework achieves holistic retrieval quality optimization by systematically mining and utilizing **Evidence Chains**. Specifically, NeocorRAG first employs an innovative activated search algorithm to obtain a refined candidate space. It then ensures precise evidence chain generation via constrained decoding. Finally, the retrieved set of evidence chains guides the retrieval optimization process. Evaluated on benchmarks including HotpotQA, 2WikiMultiHopQA, Musique, and NQ, NeocorRAG achieves SOTA performance on both 3B and 70B parameter models, while consuming less than 20% of the tokens used by comparable methods. This study presents an efficient, training-free paradigm for RAG enhancement that effectively optimizes retrieval quality while maintaining high recall.


### Installation

```bash
# Create conda environment
conda create -n neocorrag python=3.10
conda activate neocorrag

# Install dependencies
pip install -r requirements.txt
```

### Environment Setup

```bash
# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3
conda activate neocorrag
```

### Quick Start

#### Basic Usage

```bash
# Run with default configuration
python main.py

# Specify dataset
python main.py --dataset hotpotqa

# Specify generation mode and path count
python main.py --dataset hotpotqa --generation_mode beam --k 3
```

#### Parameter Description

**Required Parameters:**
- `--dataset`: Dataset name (default: nq_rear)
- `--llm_name`: Generation LLM model name (default: llama-3.2-3b-instruct)
- `--graph_llm_name`: Graph construction LLM model name for HippoRAG2-style initial retrieval (default: llama-3.3-70b-instruct)
- `--embedding_name`: Embedding model name for HippoRAG2-style initial document retrieval (default: NV-Embed-v2)
- `--Reretrieval_llm_name`: Reretrieval LLM model name for evidence chain mining (default: llama-3.2-3b-instruct)
- `--Reretrieval_embedding_name`: Reretrieval embedding model name for evidence chain mining (default: bge-large-en-v1.5)

**Optional Parameters:**
- `--generation_mode`: Generation mode (greedy/beam/sampling/group-beam/beam-early-stopping/group-beam-early-stopping, default: beam)
- `--k`: Number of paths to generate (default: 5)
- `--openie_mode`: OpenIE mode (online/offline, default: online)
- `--generate_mode`: Generation mode (online/offline, default: online)
- `--output_method_name`: Output method name for organizing output files in subfolders
- `--reflection_top_n`: Number of top documents to keep directly in path reflection (default: 2)
- `--reflection_qa_strategy`: QA strategy after path reflection (default_qa/gcd_qa, default: default_qa)

**Important Notes:**
- For experimental accuracy, please ensure `--generate_mode` is set to `offline`
- `--reflection_qa_strategy` determines whether to repeat retrieval quality optimization. The paper results use the default setting (default_qa), which does not repeat the process. This is an additional parameter for advanced usage.

**API Configuration Parameters:**
- `--llm_base_url`: Generation LLM base URL
- `--llm_api_key`: Generation LLM API key
- `--graph_llm_base_url`: Graph construction LLM base URL
- `--graph_llm_api_key`: Graph construction LLM API key

**Note:** `--embedding_name` is used for initial document retrieval, while `--Reretrieval_embedding_name` is used for evidence chain mining and path generation. Both are essential for the Reretrieval functionality.

### Parameter Details

**Reretrieval-Specific Parameters:**
- `--Reretrieval_llm_name`: This LLM is specifically used for evidence chain mining and constrained decoding during the retrieval process
- `--Reretrieval_embedding_name`: This embedding model is used for semantic similarity calculations during evidence chain mining and path generation

### Usage Examples

#### 1. Using OpenAI Models

```bash
python main.py \
    --dataset hotpotqa \
    --llm_base_url https://api.openai.com/v1 \
    --llm_name gpt-4o-mini \
    --graph_llm_name gpt-4o-mini \
    --Reretrieval_llm_name gpt-4o-mini \
    --embedding_name nvidia/NV-Embed-v2 \
    --Reretrieval_embedding_name bge-large-en-v1.5 \
    --generation_mode beam \
    --k 3
```

#### 2. Using Local vLLM Deployment

First, start the vLLM server:

```bash
# Terminal 1: Start vLLM server
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve meta-llama/Llama-3.3-70B-Instruct \
    --tensor-parallel-size 2 \
    --max_model_len 4096 \
    --gpu-memory-utilization 0.95
```

Then run NeocorRAG:

```bash
# Terminal 2: Run NeocorRAG
export CUDA_VISIBLE_DEVICES=2,3
python main.py \
    --dataset hotpotqa \
    --llm_base_url http://localhost:8000/v1 \
    --llm_name meta-llama/Llama-3.3-70B-Instruct \
    --graph_llm_base_url http://localhost:8000/v1 \
    --graph_llm_name meta-llama/Llama-3.3-70B-Instruct \
    --Reretrieval_llm_name meta-llama/Llama-3.2-3B-Instruct \
    --embedding_name nvidia/NV-Embed-v2 \
    --Reretrieval_embedding_name bge-large-en-v1.5 \
    --generation_mode beam \
    --k 3
```

#### 3. Using Offline vLLM Mode

```bash
# Use all GPUs for offline indexing
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python main.py \
    --dataset hotpotqa \
    --llm_name meta-llama/Llama-3.3-70B-Instruct \
    --graph_llm_name meta-llama/Llama-3.3-70B-Instruct \
    --Reretrieval_llm_name meta-llama/Llama-3.2-3B-Instruct \
    --openie_mode offline \
    --generate_mode offline
```

#### 4. Custom Output Directory

```bash
python main.py \
    --dataset hotpotqa \
    --output_method_name "experiment_v1_beam_search" \
    --generation_mode beam \
    --k 3 \
    --Reretrieval_embedding_name bge-large-en-v1.5
```

#### 5. Adjust Path Reflection Parameters

```bash
python main.py \
    --dataset hotpotqa \
    --reflection_top_n 5 \
    --generation_mode beam \
    --k 3 \
    --Reretrieval_embedding_name bge-large-en-v1.5
```

### Project Structure

```
📦 NeocorRAG
├── 📂 src/neocorrag
│   ├── 📂 NeocorRAG.py          # Main class
│   ├── 📂 utils/                 # Utility functions
│   │   ├── config_utils.py       # Configuration class
│   │   └── misc_utils.py         # Miscellaneous utilities
│   └── 📂 prompts/               # Prompt templates
├── 📂 reproduce/dataset/         # Datasets
├── 📂 outputs/                   # Output directory
├── 📜 main.py                    # Main program
├── 📜 requirements.txt           # Dependencies
└── 📜 README.md                  # Documentation
```

### Citation

If you use NeocorRAG in your research, please cite our paper:

```bibtex
@misc{neocorrag2024,
  title={NeocorRAG: Less Irrelevant Information, More Explicit Evidence and More Effective Recall via Evidence Chains},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/NeocorRAG}
}
```

### License

This project is licensed under the MIT License.

### Contact

For questions or suggestions, please submit an Issue or contact the maintainers.

---

## Chinese

### 摘要

精准召回是当前检索增强生成（RAG）领域的核心优化目标，但该领域存在一个关键疏忽：检索性能的持续提升并未带来与之匹配的推理性能提升。为了诊断这一差距，我们提出了**召回转化率（RCR）**——首个量化检索对推理贡献的评估指标。我们对主流RAG方法的定量分析显示，随着Recall@5的提升，RCR呈现近线性衰减。我们识别出这些方法中检索质量优化的忽视是根本原因。相反，仅专注于质量优化的方法往往存在召回性能不足的问题。这两类方法都缺乏对检索质量优化的全面理解，导致了权衡困境。

为了解决这些挑战，我们提出了全面的检索质量优化标准，并引入了**NeocorRAG**框架。该框架通过系统性地挖掘和利用**证据链**来实现整体检索质量优化。具体而言，NeocorRAG首先采用创新的激活搜索算法获得精炼的候选空间，然后通过约束解码确保精确的证据链生成，最后利用检索到的证据链集合指导检索优化过程。在HotpotQA、2WikiMultiHopQA、Musique和NQ等基准测试中，NeocorRAG在3B和70B参数模型上均实现了SOTA性能，同时消耗的token数量不到同类方法的20%。本研究提出了一个高效、免训练的RAG增强范式，在保持高召回的同时有效优化检索质量。



### 安装

```bash
# 创建conda环境
conda create -n neocorrag python=3.10
conda activate neocorrag

# 安装依赖
pip install -r requirements.txt
```

### 环境配置

```bash
# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3
conda activate neocorrag
```

### 快速开始

#### 基本使用

```bash
# 使用默认配置运行
python main.py

# 指定数据集
python main.py --dataset hotpotqa

# 指定生成模式和路径数量
python main.py --dataset hotpotqa --generation_mode beam --k 3
```

#### 参数说明

**必需参数:**
- `--dataset`: 数据集名称 (默认: nq_rear)
- `--llm_name`: 生成LLM模型名称 (默认: llama-3.2-3b-instruct)
- `--graph_llm_name`: 图构建LLM模型名称，用于HippoRAG2风格的前置检索 (默认: llama-3.3-70b-instruct)
- `--embedding_name`: 初始文档检索嵌入模型名称，用于HippoRAG2风格的前置检索 (默认: NV-Embed-v2)
- `--Reretrieval_llm_name`: 重检索LLM模型名称，用于证据链挖掘 (默认: llama-3.2-3b-instruct)
- `--Reretrieval_embedding_name`: 重检索嵌入模型名称，用于证据链挖掘 (默认: bge-large-en-v1.5)

**可选参数:**
- `--generation_mode`: 生成模式 (greedy/beam/sampling/group-beam/beam-early-stopping/group-beam-early-stopping, 默认: beam)
- `--k`: 生成路径数量 (默认: 5)
- `--openie_mode`: OpenIE模式 (online/offline, 默认: online)
- `--generate_mode`: 生成模式 (online/offline, 默认: online)
- `--output_method_name`: 输出方法名称，用于组织输出文件到子文件夹
- `--reflection_top_n`: 路径反射时前n个文档直接保留 (默认: 2)
- `--reflection_qa_strategy`: 路径反射后的QA策略 (default_qa/gcd_qa, 默认: default_qa)

**重要说明:**
- 为了保证试验的准确性，请确保 `--generate_mode` 设置为 `offline`
- `--reflection_qa_strategy` 决定是否重复进行检索质量优化。论文中的结果是默认不重复（default_qa），这是额外追加的参数，用于高级用法。

**API配置参数:**
- `--llm_base_url`: 生成LLM基础URL
- `--llm_api_key`: 生成LLM API密钥
- `--graph_llm_base_url`: 图构建LLM基础URL
- `--graph_llm_api_key`: 图构建LLM API密钥

**注意:** `--embedding_name` 用于初始文档检索，而 `--Reretrieval_embedding_name` 用于证据链挖掘和路径生成。这两个参数都是重检索功能所必需的。

### 参数详细说明

**重检索专用参数:**
- `--Reretrieval_llm_name`: 此LLM专门用于检索过程中的证据链挖掘和约束解码
- `--Reretrieval_embedding_name`: 此嵌入模型用于证据链挖掘和路径生成过程中的语义相似度计算

### 使用示例

#### 1. 使用OpenAI模型

```bash
python main.py \
    --dataset hotpotqa \
    --llm_base_url https://api.openai.com/v1 \
    --llm_name gpt-4o-mini \
    --graph_llm_name gpt-4o-mini \
    --Reretrieval_llm_name gpt-4o-mini \
    --embedding_name nvidia/NV-Embed-v2 \
    --Reretrieval_embedding_name bge-large-en-v1.5 \
    --generation_mode beam \
    --k 3
```

#### 2. 使用本地vLLM部署

首先启动vLLM服务器：

```bash
# 终端1: 启动vLLM服务器
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve meta-llama/Llama-3.3-70B-Instruct \
    --tensor-parallel-size 2 \
    --max_model_len 4096 \
    --gpu-memory-utilization 0.95
```

然后运行NeocorRAG：

```bash
# 终端2: 运行NeocorRAG
export CUDA_VISIBLE_DEVICES=2,3
python main.py \
    --dataset hotpotqa \
    --llm_base_url http://localhost:8000/v1 \
    --llm_name meta-llama/Llama-3.3-70B-Instruct \
    --graph_llm_base_url http://localhost:8000/v1 \
    --graph_llm_name meta-llama/Llama-3.3-70B-Instruct \
    --Reretrieval_llm_name meta-llama/Llama-3.2-3B-Instruct \
    --embedding_name nvidia/NV-Embed-v2 \
    --Reretrieval_embedding_name bge-large-en-v1.5 \
    --generation_mode beam \
    --k 3
```

#### 3. 使用离线vLLM模式

```bash
# 使用所有GPU进行离线索引
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python main.py \
    --dataset hotpotqa \
    --llm_name meta-llama/Llama-3.3-70B-Instruct \
    --graph_llm_name meta-llama/Llama-3.3-70B-Instruct \
    --Reretrieval_llm_name meta-llama/Llama-3.2-3B-Instruct \
    --openie_mode offline \
    --generate_mode offline
```

#### 4. 自定义输出目录

```bash
python main.py \
    --dataset hotpotqa \
    --output_method_name "experiment_v1_beam_search" \
    --generation_mode beam \
    --k 3 \
    --Reretrieval_embedding_name bge-large-en-v1.5
```

#### 5. 调整路径反射参数

```bash
python main.py \
    --dataset hotpotqa \
    --reflection_top_n 5 \
    --generation_mode beam \
    --k 3 \
    --Reretrieval_embedding_name bge-large-en-v1.5
```

### 项目结构

```
📦 NeocorRAG
├── 📂 src/neocorrag
│   ├── 📂 NeocorRAG.py          # 主类
│   ├── 📂 utils/                 # 工具函数
│   │   ├── config_utils.py       # 配置类
│   │   └── misc_utils.py         # 杂项工具
│   └── 📂 prompts/               # 提示模板
├── 📂 reproduce/dataset/         # 数据集
├── 📂 outputs/                   # 输出目录
├── 📜 main.py                    # 主程序
├── 📜 requirements.txt           # 依赖
└── 📜 README.md                  # 说明文档
```

### 引用

如果您使用了NeocorRAG，请引用我们的工作：

```bibtex
@misc{neocorrag2024,
  title={NeocorRAG: Less Irrelevant Information, More Explicit Evidence and More Effective Recall via Evidence Chains},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/NeocorRAG}
}
```

### 许可证

本项目采用MIT许可证。

### 联系方式

如有问题或建议，请提交Issue或联系维护者。

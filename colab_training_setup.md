# Colab 训练配置指南

在 Google Colab 上训练 TreeAgent 的完整配置步骤。

## 前置要求

- Google Colab Pro/Pro+ (推荐 A100 GPU)
- DeepSeek API Key 或 OpenAI API Key
- Hugging Face Token (用于下载模型)

---

## Step 1: 环境配置

### 1.1 安装依赖

```bash
# 安装 agent-lightning (包含 VERL 支持)
!pip install agentlightning[verl] --upgrade

# 安装 smolagents
!pip install smolagents --upgrade

# 安装其他依赖
!pip install python-dotenv datasets transformers accelerate
```

### 1.2 配置 API Keys

```python
import os

# 设置 API Keys
os.environ["DEEPSEEK_API_KEY"] = "your-deepseek-api-key"  # 或使用 OpenAI
os.environ["OPENAI_API_KEY"] = "your-openai-key"
os.environ["HF_TOKEN"] = "your-huggingface-token"

# 可选: 配置 WandB 用于实验跟踪
os.environ["WANDB_API_KEY"] = "your-wandb-key"
```

### 1.3 克隆代码

```bash
# 克隆你的仓库
!git clone https://github.com/your-username/your-repo.git
%cd your-repo/smolagents-tree
```

---

## Step 2: 准备数据集

### 2.1 创建简单数学数据集

```python
import pandas as pd
from datasets import Dataset

# 创建训练数据
train_data = [
    {"id": "train_1", "question": "计算 5 + 3", "result": "8"},
    {"id": "train_2", "question": "计算 12 * 4", "result": "48"},
    {"id": "train_3", "question": "计算 sqrt(64)", "result": "8"},
    {"id": "train_4", "question": "计算 2^5", "result": "32"},
    {"id": "train_5", "question": "计算 (10 + 5) * 2", "result": "30"},
]

# 创建验证数据
val_data = [
    {"id": "val_1", "question": "计算 7 + 8", "result": "15"},
    {"id": "val_2", "question": "计算 9 * 6", "result": "54"},
]

# 保存为 parquet
train_df = pd.DataFrame(train_data)
val_df = pd.DataFrame(val_data)

train_df.to_parquet("train.parquet")
val_df.to_parquet("val.parquet")

print(f"✅ 训练集: {len(train_data)} 样本")
print(f"✅ 验证集: {len(val_data)} 样本")
```

### 2.2 使用真实数据集（可选）

```python
from datasets import load_dataset

# 使用 GSM8K 数据集
dataset = load_dataset("gsm8k", "main")

# 格式转换
def format_gsm8k(example):
    return {
        "id": str(example["idx"]),
        "question": example["question"],
        "result": example["answer"].split("####")[-1].strip(),
    }

train_dataset = dataset["train"].map(format_gsm8k)
val_dataset = dataset["test"].map(format_gsm8k)

# 保存
train_dataset.to_parquet("train.parquet")
val_dataset.to_parquet("val.parquet")
```

---

## Step 3: 修复 tree_lit_agent.py 的兼容性问题

```python
# 在 tree_lit_agent.py 的 training_rollout_async 方法中修复：

async def training_rollout_async(self, task, resources, rollout):
    # 1. 动态查找 LLM resource（修复）
    llm = None
    for key, value in resources.items():
        # 检查是否是 LLM 类型
        if hasattr(value, 'model') and hasattr(value, 'endpoint'):
            llm = value
            break

    if llm is None:
        raise ValueError("No LLM resource found in resources")

    # 2. 初始化 LiteLLMModel（修复）
    import os
    model = LiteLLMModel(
        model_id=llm.model,
        api_base=llm.endpoint,
        api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY", "dummy-key"),
    )

    # 3. 获取 data_id（修复）
    data_id = getattr(rollout, 'uid', None) or rollout.rollout_id

    # ... 其余代码不变
```

---

## Step 4: 创建训练脚本

### 4.1 简化版训练脚本（推荐）

```python
"""
train_tree_agent_simple.py - 简化版训练脚本
"""

import asyncio
import os
from typing import Any

import agentlightning as agl
from datasets import Dataset as HFDataset

from tree_lit_agent import TreeLitAgent


# 1. 定义 reward 计算函数
def compute_reward(answer: str, ground_truth: str) -> float:
    """简单的奖励函数：精确匹配"""
    answer_clean = str(answer).strip().lower()
    gt_clean = str(ground_truth).strip().lower()
    return 1.0 if answer_clean == gt_clean else 0.0


# 2. 创建 TreeLitAgent
agent = TreeLitAgent(
    temperature=1.0,
    enable_step_level_branching=False,  # 禁用 step-level 分支（加快速度）
    min_reward_threshold=0.3,
    min_branches_to_keep=1,
    prune_enabled=True,
    tokenizer=None,  # 暂时不使用 tokenizer（vLLM 会自动返回 token IDs）
)


# 3. VERL 配置（针对 Colab 优化）
verl_config = {
    "algorithm": {
        "adv_estimator": "grpo",  # 使用 GRPO 算法
        "use_kl_in_reward": False,
    },
    "data": {
        "train_batch_size": 4,  # 小批量（Colab GPU 内存有限）
        "max_prompt_length": 2048,
        "max_response_length": 1024,
    },
    "actor_rollout_ref": {
        "rollout": {
            "tensor_model_parallel_size": 1,
            "n": 2,  # 每个任务生成 2 个 rollout（配合树分支）
            "log_prob_micro_batch_size_per_gpu": 2,
            "name": "vllm",
            "gpu_memory_utilization": 0.7,  # Colab GPU 可以用更高
        },
        "actor": {
            "ppo_mini_batch_size": 4,
            "ppo_micro_batch_size_per_gpu": 2,
            "optim": {"lr": 5e-6},  # 较小的学习率
            "use_kl_loss": False,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.3,
            "fsdp_config": {
                "param_offload": True,
                "optimizer_offload": True,
            },
        },
        "ref": {
            "log_prob_micro_batch_size_per_gpu": 4,
            "fsdp_config": {"param_offload": True},
        },
        "model": {
            "path": "Qwen/Qwen2.5-0.5B-Instruct",  # 小模型（快速测试）
            # "path": "Qwen/Qwen2.5-1.5B-Instruct",  # 中等模型（更好效果）
            "use_remove_padding": True,
            "enable_gradient_checkpointing": True,
        },
    },
    "trainer": {
        "n_gpus_per_node": 1,  # Colab 单 GPU
        "val_before_train": True,
        "critic_warmup": 0,
        "logger": ["console"],  # 只用 console（可选添加 "wandb"）
        "project_name": "TreeAgent",
        "experiment_name": "colab_test",
        "nnodes": 1,
        "save_freq": 10,
        "test_freq": 5,
        "total_epochs": 1,
        "total_training_steps": 10,  # 快速测试（可增加到 50-100）
    },
}


# 4. 主训练函数
def main():
    # 加载数据
    train_dataset = HFDataset.from_parquet("train.parquet").to_list()
    val_dataset = HFDataset.from_parquet("val.parquet").to_list()

    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")

    # 创建算法
    algorithm = agl.VERL(verl_config)

    # 创建 Trainer（不使用 tracer，让 VERL 自己处理）
    trainer = agl.Trainer(
        algorithm=algorithm,
        n_runners=2,  # 并行执行的 runner 数量
        store=None,   # 使用默认 in-memory store
    )

    # 开始训练
    trainer.fit(agent, train_dataset, val_dataset=val_dataset)

    print("\n✅ 训练完成!")


if __name__ == "__main__":
    main()
```

### 4.2 在 Colab 中运行

```python
# 直接在 Colab cell 中运行
!python train_tree_agent_simple.py
```

---

## Step 5: 监控和调试

### 5.1 查看日志

```python
# 实时查看训练日志
!tail -f logs/training.log
```

### 5.2 检查 GPU 使用

```bash
# 监控 GPU
!watch -n 1 nvidia-smi
```

### 5.3 WandB 集成（可选）

```python
# 在 verl_config 中启用 wandb
verl_config["trainer"]["logger"] = ["console", "wandb"]

# 确保设置了 WANDB_API_KEY
os.environ["WANDB_API_KEY"] = "your-key"
```

---

## Step 6: 常见问题和解决方案

### 问题 1: CUDA Out of Memory

**症状**：训练时报 `CUDA out of memory` 错误

**解决方案**：
```python
# 减小 batch size
verl_config["data"]["train_batch_size"] = 2
verl_config["actor_rollout_ref"]["actor"]["ppo_micro_batch_size_per_gpu"] = 1

# 减小模型大小
verl_config["actor_rollout_ref"]["model"]["path"] = "Qwen/Qwen2.5-0.5B-Instruct"

# 减小 GPU 内存使用
verl_config["actor_rollout_ref"]["rollout"]["gpu_memory_utilization"] = 0.5
```

### 问题 2: vLLM 启动失败

**症状**：`RuntimeError: vLLM engine failed to start`

**解决方案**：
```python
# 确保 GPU 可用
import torch
print(torch.cuda.is_available())  # 应该输出 True

# 检查 CUDA 版本
!nvcc --version

# 重新安装 vLLM
!pip install vllm --upgrade --no-cache-dir
```

### 问题 3: API Key 错误

**症状**：`AuthenticationError: Invalid API key`

**解决方案**：
```python
# 方式 1: 使用 vLLM 本地推理（不需要 API key）
# 在 tree_lit_agent.py 中修改 model 初始化：
model = LiteLLMModel(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    api_base="http://localhost:8000/v1",  # vLLM 本地端点
    api_key="dummy-key",
)

# 方式 2: 启动 vLLM server
!python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --port 8000 \
    --gpu-memory-utilization 0.5
```

### 问题 4: 训练速度慢

**优化建议**：
```python
# 1. 减少分支数
agent = TreeLitAgent(
    enable_step_level_branching=False,  # 禁用 step-level 分支
    ...
)

# 2. 减少 max_steps
main_agent = TreeAgent(
    max_steps=1,  # 只执行 1 步（加快速度）
    ...
)

# 3. 增加 n_runners
trainer = agl.Trainer(
    algorithm=algorithm,
    n_runners=4,  # 增加并行度
)

# 4. 禁用 stream_outputs
main_agent = TreeAgent(
    stream_outputs=False,  # 不要流式输出
    ...
)
```

---

## Step 7: 检查点和模型保存

```python
# 训练后检查保存的模型
import os
checkpoint_dir = "checkpoints/TreeAgent_colab_test"

if os.path.exists(checkpoint_dir):
    print(f"✅ Checkpoint 保存在: {checkpoint_dir}")
    print(f"   文件列表:")
    for f in os.listdir(checkpoint_dir):
        print(f"   - {f}")
else:
    print("⚠️  没有找到 checkpoint")
```

---

## Step 8: 推理测试

```python
"""
测试训练后的模型
"""

from tree_lit_agent import TreeLitAgent
import asyncio

async def test_inference():
    # 加载 checkpoint（如果有）
    # model_path = "checkpoints/TreeAgent_colab_test/final"

    # 创建 agent
    agent = TreeLitAgent(
        temperature=0.0,  # 推理时使用确定性采样
        enable_step_level_branching=False,
        prune_enabled=False,
    )

    # 测试任务
    test_task = "计算 15 + 27"

    # Mock rollout
    class MockRollout:
        rollout_id = "test_001"
        uid = "test_001"
        attempt_id = 0
        sequence_id = 0

    # 执行推理
    spans = await agent.training_rollout_async(
        task=test_task,
        resources={},  # 空 resources（使用默认配置）
        rollout=MockRollout(),
    )

    if spans:
        root = [s for s in spans if s.name == "tree_agent.rollout"][0]
        final_reward = root.attributes.get('final_reward')
        print(f"\n任务: {test_task}")
        print(f"最终 reward: {final_reward}")
    else:
        print("推理失败")

# 运行测试
asyncio.run(test_inference())
```

---

## 完整的 Colab Notebook 结构

```
1. [Setup] 安装依赖和配置
2. [Data] 准备数据集
3. [Fix] 修复 tree_lit_agent.py
4. [Train] 运行训练
5. [Monitor] 监控训练进度
6. [Test] 推理测试
```

---

## 建议的实验配置

### 快速测试（5-10 分钟）
```python
{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "train_batch_size": 2,
    "total_training_steps": 10,
    "max_steps": 1,
    "enable_step_level_branching": False,
}
```

### 中等规模（30-60 分钟）
```python
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "train_batch_size": 4,
    "total_training_steps": 50,
    "max_steps": 2,
    "enable_step_level_branching": True,
}
```

### 完整训练（2-4 小时）
```python
{
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "train_batch_size": 8,
    "total_epochs": 3,
    "max_steps": 3,
    "enable_step_level_branching": True,
}
```

---

## 下一步

1. ✅ 运行快速测试验证配置
2. 📊 观察 reward 曲线（WandB）
3. 🔧 根据结果调整超参数
4. 📈 扩展到更大数据集

# TreeLitAgent 使用指南

## 概述

`TreeLitAgent` 是 TreeAgent 的 Agent-Lightning 适配器，将树状 rollout 转换为 Agent-Lightning 的训练数据格式。

## 核心功能

### 1. Span 格式转换

将 TreeAgent 的 triplet 格式转换为 Agent-Lightning 的 Span 格式：

```
Triplet Format (TreeAgent)          Span Format (Agent-Lightning)
├─ prompt: {messages, token_ids}    ├─ Root Span (tree_agent.rollout)
├─ response: {content, token_ids}   │  └─ attributes: {uid, final_reward, ...}
├─ reward: float                    └─ LLM Spans (openai.chat.completion)
└─ metadata: {...}                     └─ attributes: {prompt_token_ids, response_token_ids, ...}
```

### 2. 样本剪枝

根据子树质量自动剪除表现不佳的分支：

- **剪枝阈值**: `min_reward_threshold` (默认 0.3)
- **最小保留**: `min_branches_to_keep` (默认 1)
- **质量计算**: 基于 `final_reward` + 路径长度 + 复杂度

示例：
```
原始分支:
├─ Branch 0: reward=0.8 ✅ 保留
├─ Branch 1: reward=0.5 ✅ 保留
├─ Branch 2: reward=0.2 ❌ 剪除
└─ Branch 3: reward=0.1 ❌ 剪除

剪枝后: 保留 Branch 0, 1
```

### 3. 奖励回传

通过 GRPO 算法自动计算优势：

```
相同 uid 的多个 rollouts:
├─ Rollout A: reward=0.8 → advantage=+0.2
├─ Rollout B: reward=0.6 → advantage=0.0
└─ Rollout C: reward=0.4 → advantage=-0.2

GRPO 通过对比学习，让高奖励的 rollout 被强化
```

### 4. 完整轨迹

从根节点到叶子节点作为一个完整训练样本：

```
Root Node (task)
├─ Step 1: 分析任务
├─ Step 2: 调用 sympy_agent
│  ├─ Sub Step 1: 导入 sympy
│  └─ Sub Step 2: 计算结果
└─ Step 3: 返回答案 ✅ 叶子节点

完整轨迹 = [Step 1, Step 2, Sub Step 1, Sub Step 2, Step 3]
```

---

## 快速开始

### 安装依赖

```bash
cd smolagents-tree

# 安装 Agent-Lightning
pip install agentlightning

# 安装 VERL (可选，用于 GPU 训练)
pip install agentlightning[verl]

# 安装其他依赖
pip install smolagents litellm python-dotenv
```

### 基本使用

```python
import asyncio
from tree_lit_agent import TreeLitAgent
from agentlightning.types import Rollout, NamedResources

async def main():
    # 1. 创建 agent
    agent = TreeLitAgent(
        model_id="deepseek/deepseek-chat",
        temperature=1.0,
        enable_step_level_branching=True,
        min_reward_threshold=0.3,
        prune_enabled=True,
    )

    # 2. 创建 rollout
    rollout = Rollout(
        uid="my_rollout",
        attempt_id=0,
        sequence_id="my_rollout_0_0",
    )

    # 3. 执行 rollout
    spans = await agent.training_rollout_async(
        task="计算 (5+3)*2",
        resources=NamedResources(),
        rollout=rollout,
    )

    # 4. 查看结果
    print(f"生成了 {len(spans)} 个 spans")
    for span in spans:
        print(f"  - {span.name}: {span.attributes}")

asyncio.run(main())
```

### 与 Agent-Lightning Trainer 集成

```python
from agentlightning import Trainer
from agentlightning.types import Task, NamedResources
from tree_lit_agent import TreeLitAgent

# 创建 agent
agent = TreeLitAgent(
    temperature=1.0,
    enable_step_level_branching=True,
    min_reward_threshold=0.5,
    prune_enabled=True,
)

# 创建任务
task = Task(
    name="math_problems",
    dataset=[
        "计算 sqrt(144) + 3^2",
        "使用 sympy 求解 x^2 + 2x + 1 = 0",
        "分析质数 17 的性质",
    ]
)

# 创建 trainer
trainer = Trainer(
    agent=agent,
    task=task,
    algorithm="grpo",  # 使用 GRPO 算法
    resources=NamedResources(),
    num_rollouts_per_sample=4,  # 每个样本生成 4 个 rollouts
)

# 训练
await trainer.train()
```

---

## API 参考

### TreeLitAgent 构造参数

```python
TreeLitAgent(
    model_id: str = "deepseek/deepseek-chat",
    temperature: float = 1.0,
    enable_step_level_branching: bool = False,
    min_reward_threshold: float = 0.3,
    min_branches_to_keep: int = 1,
    prune_enabled: bool = True,
)
```

**参数说明**:

- `model_id`: LLM 模型 ID（支持 LiteLLM 的所有模型）
- `temperature`: 采样温度（建议 0.7-1.5，更高温度 = 更多探索）
- `enable_step_level_branching`: 是否启用 step-level 分支
  - `False`: 单路径（类似标准 agent）
  - `True`: 树状探索（多分支）
- `min_reward_threshold`: 剪枝阈值（0.0-1.0）
  - 低于此奖励的分支会被剪除
  - 建议值: 0.3-0.5
- `min_branches_to_keep`: 最小保留分支数
  - 即使低于阈值，也保留的分支数
  - 建议值: 1-3
- `prune_enabled`: 是否启用剪枝
  - `True`: 启用剪枝（减少低质量样本）
  - `False`: 保留所有分支（用于调试）

### training_rollout_async()

```python
async def training_rollout_async(
    task: Any,
    resources: NamedResources,
    rollout: Rollout,
) -> RolloutRawResult
```

**参数**:

- `task`: 任务描述（字符串）
- `resources`: 命名资源（prompts, model weights）
- `rollout`: Rollout 元数据
  - `uid`: Rollout ID（用于 GRPO 分组）
  - `attempt_id`: 尝试次数
  - `sequence_id`: 序列 ID

**返回**:

- `List[Span]`: Agent-Lightning 格式的 trace spans
- `None`: 如果没有结果

### Span 结构

#### Root Span

```python
Span(
    name="tree_agent.rollout",
    attributes={
        "uid": "rollout_id",           # GRPO 分组
        "attempt_id": 0,                # 尝试次数
        "sequence_id": "rollout_0_0",   # 序列 ID
        "final_reward": 0.8,            # 最终奖励
        "branch_index": 0,              # 分支索引
        "total_branches": 3,            # 总分支数
        "has_sub_agents": True,         # 是否有 sub agents
        "total_steps": 5,               # 总步数
        "sub_agent_calls": [2, 4],      # Sub agent 调用的 step
    }
)
```

#### LLM Span

```python
Span(
    name="openai.chat.completion",
    attributes={
        "uid": "rollout_id",
        "sequence_id": "rollout_0_0",
        "agent_name": "TreeAgent",
        "step_number": 1,
        "is_final": False,
        "has_error": False,
        "is_sub_agent": False,
        "prompt_token_ids": [101, 202, ...],
        "response_token_ids": [303, 404, ...],
        "messages": [...],
        "response_content": "...",
    }
)
```

---

## 配置指南

### 场景 1: 快速原型开发

```python
agent = TreeLitAgent(
    temperature=0.7,               # 较低温度 = 更稳定
    enable_step_level_branching=False,  # 单路径
    prune_enabled=False,           # 不剪枝
)
```

### 场景 2: 探索性训练

```python
agent = TreeLitAgent(
    temperature=1.2,               # 较高温度 = 更多探索
    enable_step_level_branching=True,   # 多分支
    min_reward_threshold=0.3,      # 宽松剪枝
    min_branches_to_keep=3,        # 保留更多分支
    prune_enabled=True,
)
```

### 场景 3: 高质量训练

```python
agent = TreeLitAgent(
    temperature=1.0,
    enable_step_level_branching=True,
    min_reward_threshold=0.6,      # 严格剪枝
    min_branches_to_keep=1,        # 只保留最佳
    prune_enabled=True,
)
```

### 场景 4: 调试模式

```python
agent = TreeLitAgent(
    temperature=1.0,
    enable_step_level_branching=True,
    prune_enabled=False,           # 不剪枝，查看所有分支
)
```

---

## GRPO 集成

### GRPO 如何工作

GRPO (Group Relative Policy Optimization) 通过对比学习训练 agent：

1. **分组**: 相同 `uid` 的多个 rollouts 分为一组
2. **计算优势**: 在组内比较每个 rollout 的 reward
3. **更新策略**: 强化高 reward 的 action，抑制低 reward 的 action

### 使用 GRPO 训练

```python
from agentlightning import Trainer
from agentlightning.algorithm.grpo import GRPOConfig

# GRPO 配置
grpo_config = GRPOConfig(
    num_rollouts_per_sample=4,   # 每个样本 4 个 rollouts
    advantage_estimator="gae",    # 使用 GAE 估计优势
    gamma=0.99,                   # 折扣因子
    gae_lambda=0.95,              # GAE lambda
)

# 创建 trainer
trainer = Trainer(
    agent=agent,
    task=task,
    algorithm="grpo",
    algorithm_config=grpo_config,
    resources=NamedResources(),
)

# 训练
await trainer.train()
```

### GRPO 与剪枝的关系

- **剪枝**: 在 rollout 生成阶段移除低质量分支
- **GRPO**: 在训练阶段通过对比学习强化高质量 action

两者配合使用：
1. 剪枝减少低质量样本，提高训练效率
2. GRPO 通过对比学习，进一步优化策略

---

## 高级用法

### 自定义质量评估

```python
class MyTreeLitAgent(TreeLitAgent):
    def _calculate_subtree_quality(self, result: dict) -> float:
        """自定义质量评估"""
        reward = result["final_reward"]
        metadata = result["metadata"]

        # 自定义逻辑
        if metadata.get("has_error"):
            return 0.0  # 有错误的分支质量为 0

        # 考虑路径长度
        steps = metadata.get("total_steps", 0)
        if steps < 3:
            reward *= 0.8  # 惩罚太短的路径

        # 考虑 sub agent 使用
        if metadata.get("has_sub_agents"):
            reward *= 1.2  # 奖励使用 sub agent

        return max(0.0, min(1.0, reward))
```

### 自定义剪枝策略

```python
class MyTreeLitAgent(TreeLitAgent):
    def _prune_bad_branches(self, all_results: List[dict]) -> List[dict]:
        """自定义剪枝策略"""
        # 策略 1: 只保留 top-k
        sorted_results = sorted(
            all_results,
            key=lambda x: x["final_reward"],
            reverse=True
        )
        return sorted_results[:3]  # 只保留 top-3

        # 策略 2: 基于标准差剪枝
        import numpy as np
        rewards = [r["final_reward"] for r in all_results]
        mean = np.mean(rewards)
        std = np.std(rewards)
        threshold = mean - std  # 低于均值 1 个标准差的剪除

        return [r for r in all_results if r["final_reward"] >= threshold]
```

### 多任务训练

```python
# 创建多个任务
tasks = [
    Task(name="math", dataset=["计算 1+1", "计算 2+2"]),
    Task(name="code", dataset=["写一个函数", "修复 bug"]),
    Task(name="reasoning", dataset=["分析问题", "推理结论"]),
]

# 为每个任务训练
for task in tasks:
    trainer = Trainer(
        agent=agent,
        task=task,
        algorithm="grpo",
        resources=NamedResources(),
    )
    await trainer.train()
```

---

## 故障排查

### 问题 1: Spans 为空

**症状**: `training_rollout_async()` 返回 `None` 或空列表

**可能原因**:
- TreeAgent rollout 失败
- 所有分支被剪枝

**解决**:
```python
# 调试模式：禁用剪枝
agent = TreeLitAgent(prune_enabled=False)

# 检查 rollout 是否成功
results = await training_rollout_async(...)
print(f"Rollout results: {results}")
```

### 问题 2: Token IDs 为空

**症状**: `prompt_token_ids` 和 `response_token_ids` 都是空列表

**原因**: API 不支持返回 token_ids

**解决**:
- 使用 vLLM v0.10.2+ 并启用 `return_token_ids=True`
- 或使用 Agent-Lightning 的 vLLM instrumentation
- 如果 API 不支持，token_ids 为空是正常的（不影响训练）

### 问题 3: 所有分支都被剪枝

**症状**: 剪枝后没有分支保留

**解决**:
```python
# 降低剪枝阈值
agent = TreeLitAgent(
    min_reward_threshold=0.1,  # 更宽松
    min_branches_to_keep=2,    # 保证至少 2 个
)
```

### 问题 4: GRPO 训练不收敛

**可能原因**:
- `num_rollouts_per_sample` 太少（GRPO 需要多个 rollouts 对比）
- 剪枝太严格（移除了多样性）

**解决**:
```python
# 增加 rollouts 数量
trainer = Trainer(
    agent=agent,
    task=task,
    algorithm="grpo",
    num_rollouts_per_sample=8,  # 增加到 8
)

# 放宽剪枝
agent = TreeLitAgent(
    min_reward_threshold=0.3,
    min_branches_to_keep=3,
)
```

---

## 性能优化

### 1. 并行 Rollout

```python
import asyncio

# 并行生成多个 rollouts
tasks_to_run = []
for i in range(10):
    rollout = Rollout(uid=f"rollout_{i}", attempt_id=0, sequence_id=f"rollout_{i}_0_0")
    tasks_to_run.append(
        agent.training_rollout_async(task="...", resources=..., rollout=rollout)
    )

results = await asyncio.gather(*tasks_to_run)
```

### 2. 调整分支数量

```python
# 减少分支数量（更快）
agent = TreeLitAgent(
    enable_step_level_branching=True,
    min_reward_threshold=0.5,  # 严格剪枝
    min_branches_to_keep=1,
)

# 增加分支数量（更多探索）
agent = TreeLitAgent(
    enable_step_level_branching=True,
    min_reward_threshold=0.2,  # 宽松剪枝
    min_branches_to_keep=5,
)
```

### 3. GPU 加速（VERL）

```bash
# 安装 VERL
pip install agentlightning[verl]
```

```python
from agentlightning.algorithm.verl import VERLConfig

# VERL 配置（多 GPU）
verl_config = VERLConfig(
    num_gpus=4,
    vllm_backend=True,
)

trainer = Trainer(
    agent=agent,
    task=task,
    algorithm="verl",
    algorithm_config=verl_config,
)
```

---

## 下一步

1. **运行测试**: `python test_tree_lit_agent.py`
2. **调整配置**: 根据任务特点调整剪枝和温度参数
3. **集成 Trainer**: 使用 Agent-Lightning Trainer 进行完整训练
4. **评估结果**: 比较不同配置下的训练效果
5. **生产部署**: 使用训练好的模型进行推理

---

## 参考资料

- [Agent-Lightning 文档](https://microsoft.github.io/agent-lightning/)
- [GRPO 论文](https://arxiv.org/abs/2508.03680)
- [vLLM Token IDs 支持](https://blog.vllm.ai/2025/10/22/agent-lightning.html)
- [TreeAgent 实现](tree_agent.py)

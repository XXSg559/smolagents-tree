"""
TreeLitAgent: Agent-Lightning 适配器

将 TreeAgent 的树状 rollout 与 Agent-Lightning 训练框架集成。

核心功能:
1. 继承 LitAgent 并实现 training_rollout_async()
2. 将 triplet 格式转换为 Span 格式
3. 样本剪枝: 移除所有叶子节点都表现不佳的分支
4. 奖励回传: 通过 GRPO 算法自动计算优势
5. 完整轨迹: 从根节点到叶子节点作为一个完整训练样本
"""

import asyncio
import uuid
from typing import Any, Optional, List
from datetime import datetime

from agentlightning.litagent import LitAgent
from agentlightning.types import (
    RolloutRawResult,
    Rollout,
    Span,
)
from typing import Dict, Any

from tree_agent import (
    tree_training_rollout_async,
    TreeAgent,
)

from smolagents import LiteLLMModel

class TreeLitAgent(LitAgent):
    """
    TreeAgent 的 Agent-Lightning 适配器

    将树状 rollout 转换为 Agent-Lightning 的 Span 格式。
    """
    def __init__(
        self,
        temperature: float = 1.0,
        enable_step_level_branching: bool = False,
        tokenizer: Any = None,
    ):
        """
        初始化 TreeLitAgent

        Args:
            temperature: 采样温度
            enable_step_level_branching: 是否启用 step-level 分支
            tokenizer: Hugging Face tokenizer 实例，用于将 messages 转换为 token_ids

        Token IDs 说明:
            采用混合模式获取 token IDs:

            Priority 1: vLLM API 自动返回（推荐）
            - 当 LLM 后端支持 return_token_ids=True 时（如 vLLM v0.10.2+）
            - 避免 retokenization drift，确保训推一致性
            - TreeAgent 会自动从 API 响应提取 token IDs

            Priority 2: 手动 tokenization（fallback）
            - 通过 tokenizer 参数提供 Hugging Face tokenizer
            - 适用于不支持 return_token_ids 的 LLM 后端
            - 向后兼容，通用性强

            Priority 3: 无 token IDs（会警告）
            - 当既没有 API token IDs 也没有 tokenizer 时
            - VERL 训练时会警告但不会失败

            为什么树状 rollout 需要手动构造 spans？
            - MCTS 树结构特殊（一个 rollout → 多条 branch）
            - Step 细粒度 reward 需要 backpropagate_tree_rewards
            - Tracer 无法理解树状结构和多路径分支
        """
        super().__init__()
        self.temperature = temperature
        self.enable_step_level_branching = enable_step_level_branching
        self.tokenizer = tokenizer

    async def training_rollout_async(
        self,
        task: Any,
        resources: Dict[str, Any],  # NamedResources = Dict[str, ResourceUnion]
        rollout: Rollout,
    ) -> RolloutRawResult:
        """
        执行树状 rollout 并返回 Span 格式的训练数据

        Args:
            task: 任务描述（通常是字符串）
            resources: 命名资源（prompts, model weights 等）
            rollout: Rollout 元数据（包含 uid, attempt_id, trajectory_id）

        Returns:
            List[Span]: Agent-Lightning 格式的 trace spans
        """
        # 0. 从 resources 获取 model (Trainer 自动通过 LLMProxy 提供)
        llm = resources.get("main_llm", None)
        if llm:
            # agent-lightning v1 模式（使用 VERL ProxyLLM）
            model = LiteLLMModel(
                model_id=llm.model,
                api_base=llm.get_base_url(rollout.rollout_id, rollout.attempt.attempt_id)
            )
        else:
            # 如果没有 resources，报错
            raise ValueError(
                "resources['llm'] not found. "
                "Make sure Trainer is configured with llm_config."
            )

        # 1. 初始化 agent
        main_agent = TreeAgent(
            tools=[],
            model=model,
            managed_agents=[],
            max_steps=2,
            stream_outputs=True,
            instructions="你作为planner,将问题拆分成子步骤,对于细粒度问题分配给子代理来解决",
            verbosity_level=0,
        )  
        # 1. 运行树状 rollout，生成多个分支
        # TODO： 实现自己的 training_rollout_async 方法，而非调用 tree_agent 的case,具体来说，在外部声明model，agent等，然后传入，所以修改 raining_rollout_async
        results = await tree_training_rollout_async(
            agent = main_agent,
            task=task,
            resources=None,  # 暂时不使用 resources
            rollout=None,    # 暂时不使用 rollout
            temperature=self.temperature,
            enable_step_level_branching=self.enable_step_level_branching,
            tokenizer=self.tokenizer,
        )

        if not results:
            # 没有结果，返回 None（依赖 tracer）
            return None

        # 2. 转换所有分支为 Span 格式
        all_spans = []

        # 获取 rollout 信息
        rollout_id = rollout.rollout_id

        # 从 metadata 中提取 data_id (用于 GRPO 分组)
        # data_id 是任务级别的 ID，同一任务的多个 rollout 共享相同 data_id
        metadata = getattr(rollout, 'metadata', {}) or {}
        data_id = metadata.get('data_id', rollout_id)  # 如果没有 data_id，fallback 到 rollout_id

        for branch_idx, result in enumerate(results):
            # 每个分支有独立的 trajectory_id (整数类型)
            trajectory_id = branch_idx

            # 转换当前分支为 spans
            branch_spans = self._convert_to_spans(
                result=result,
                rollout_id=rollout_id,
                data_id=data_id,  # 传递 data_id 用于 GRPO 分组
                trajectory_id=trajectory_id,
                branch_index=branch_idx,
            )

            all_spans.extend(branch_spans)

        # 4. 返回所有 spans（包含剪枝标记）
        # should_prune 标记已经在 tree_agent.py 的 reward backpropagation 阶段设置
        # tree_trainer 会根据 should_prune 标记来过滤样本
        return all_spans

    def _convert_to_spans(
        self,
        result: dict,
        rollout_id: str,
        data_id: str,
        trajectory_id: int,
        branch_index: int,
    ) -> List[Span]:
        """
        将 triplet 格式转换为 Span 格式

        Agent-Lightning 需要的 Span 结构:
        - Root span: 代表整个 rollout
        - LLM call spans: 代表每个 triplet (prompt + response)

        重要属性:
        - uid: 用于 GRPO 分组（data_id，同一任务的多个 rollout 共享）
        - trajectory_id: 序列 ID（整数，用于排序）
        - prompt_token_ids: Prompt token IDs（训推一致性）
        - response_token_ids: Response token IDs
        - final_reward: 最终奖励（叶子节点）

        Args:
            result: 单个分支的 rollout 结果
            rollout_id: Rollout ID（用于 trace_id）
            data_id: Data ID（用于 GRPO 分组的 uid）
            trajectory_id: 序列 ID（整数）
            branch_index: 分支索引

        Returns:
            Span 对象列表
        """
        spans = []

        # agent = result["agent"]
        triplets = result["triplets"]
        final_reward = result["final_reward"]
        metadata = result["metadata"]

        # 生成 span IDs
        root_span_id = self._generate_span_id()

        # 1. 创建 root span (代表整个 rollout)
        root_span = Span.from_attributes(
            name="tree_agent.rollout",
            span_id=root_span_id,
            trace_id=rollout_id,
            parent_id=None,
            start_time=datetime.now().timestamp(),
            end_time=datetime.now().timestamp(),
            attributes={
                # Agent-Lightning 核心属性
                "uid": data_id,  # 用于 GRPO 分组（data_id，不是 rollout_id！）
                "trajectory_id": trajectory_id,
                "final_reward": final_reward,

                # TreeAgent 特定元数据
                "branch_index": branch_index,
                "total_branches": metadata.get("total_branches", 1),
                "has_sub_agents": metadata.get("has_sub_agents", False),
                "total_steps": metadata.get("total_steps", 0),
                "sub_agent_calls": metadata.get("sub_agent_calls", []),
            }
        )
        spans.append(root_span)

        # 2. 为每个 triplet 创建 LLM call span
        for idx, triplet in enumerate(triplets):
            llm_span = self._create_llm_span(
                triplet=triplet,
                triplet_index=idx,
                parent_span_id=root_span_id,
                trace_id=rollout_id,
                data_id=data_id,  # 传递 data_id
                trajectory_id=trajectory_id,
            )
            spans.append(llm_span)

        return spans

    def _create_llm_span(
        self,
        triplet: dict,
        triplet_index: int,
        parent_span_id: str,
        trace_id: str,
        data_id: str,
        trajectory_id: int,
    ) -> Span:
        """
        从 triplet 创建 LLM call span

        Args:
            triplet: Triplet 字典
            triplet_index: Triplet 索引
            parent_span_id: 父 span ID
            trace_id: Trace ID
            data_id: Data ID（用于 uid）
            trajectory_id: Sequence ID（整数）

        Returns:
            LLM call span
        """
        import json

        metadata = triplet.get("metadata", {})
        prompt = triplet.get("prompt", {})
        response = triplet.get("response", {})

        # 将 messages 转换为 JSON 字符串（Span attributes 只接受基本类型）
        messages = prompt.get("messages", [])
        messages_json = json.dumps([self._message_to_dict(msg) for msg in messages])

        # LLM span 的属性
        attributes = {
            # Agent-Lightning 核心属性
            "uid": data_id,  # 用于 GRPO 分组（data_id，不是 trace_id！）
            "trajectory_id": trajectory_id,

            # OpenTelemetry 标准属性
            "gen_ai.response.id": str(uuid.uuid4()),  # 用于去重

            # Triplet 元数据
            "agent_name": metadata.get("agent_name", "unknown"),
            "step_number": metadata.get("step_number", triplet_index),
            "is_final": metadata.get("is_final", False),
            "has_error": metadata.get("has_error", False),
            "is_sub_agent": metadata.get("is_sub_agent", False),

            # 树结构元数据（用于剪枝）
            "tree_node_id": metadata.get("tree_node_id", None),
            "parent_tree_node_id": metadata.get("parent_tree_node_id", None),

            # 剪枝标记（从 tree_agent.py 的 reward backpropagation 阶段读取）
            "should_prune": metadata.get("should_prune", False),

            # Token IDs (训推一致性)
            "prompt_token_ids": prompt.get("token_ids", []),
            "response_token_ids": response.get("token_ids", []),

            # Messages (序列化为 JSON 字符串)
            "messages": messages_json,
            "response_content": response.get("content", ""),

            # Reward (树内回传后的奖励)
            "reward": triplet.get("reward", None),
        }

        # 如果是 sub agent，添加父节点信息
        if metadata.get("is_sub_agent"):
            attributes["parent_agent"] = metadata.get("parent_agent", "")
            attributes["parent_step"] = metadata.get("parent_step", -1)

        # 创建 span
        llm_span = Span.from_attributes(
            name="openai.chat.completion",  # Agent-Lightning 识别的名称
            span_id=self._generate_span_id(),
            trace_id=trace_id,
            parent_id=parent_span_id,
            start_time=datetime.now().timestamp(),
            end_time=datetime.now().timestamp(),
            attributes=attributes,
        )

        return llm_span

    def _generate_span_id(self) -> str:
        """生成唯一的 span ID"""
        return str(uuid.uuid4())

    def _message_to_dict(self, message) -> dict:
        """
        将 ChatMessage 对象转换为字典（可序列化）

        使用 smolagents 标准的转换方法
        """
        if isinstance(message, dict):
            return message

        # smolagents 的 ChatMessage 对象通常有 to_dict() 或类似方法
        if hasattr(message, 'to_dict'):
            return message.to_dict()

        # 如果没有 to_dict()，手动提取属性
        result = {}
        if hasattr(message, 'role'):
            # MessageRole enum 需要转换为字符串
            role = message.role
            result['role'] = role.value if hasattr(role, 'value') else str(role)

        if hasattr(message, 'content'):
            result['content'] = message.content

        # 保留其他可能的属性（如 name, tool_calls 等）
        for attr in ['name', 'tool_calls', 'tool_call_id']:
            if hasattr(message, attr):
                val = getattr(message, attr)
                if val is not None:
                    result[attr] = val

        return result


# =============================================================================
# 辅助函数
# =============================================================================

async def example_usage():
    """示例: 如何使用 TreeLitAgent"""
    from agentlightning import Trainer
    from agentlightning.types import Task, Rollout

    # 1. 创建 TreeLitAgent
    agent = TreeLitAgent(
        model_id="deepseek/deepseek-chat",
        temperature=1.0,
        enable_step_level_branching=True,  # 启用分支
        min_reward_threshold=0.3,  # 剪枝阈值
        min_branches_to_keep=2,    # 至少保留 2 个分支
        prune_enabled=True,        # 启用剪枝
    )

    # 2. 创建任务
    task = Task(
        name="math_problem",
        dataset=[
            "计算 (5+3)*2 的值",
            "使用 sympy 求解 x^2 + 2x + 1 = 0",
            "计算 sqrt(144) + 3^2",
        ]
    )

    # 3. 创建资源 (NamedResources 就是 Dict[str, ResourceUnion])
    resources = {}

    # 4. 手动调用 rollout (不使用 Trainer)
    # Mock rollout 对象
    class MockRollout:
        def __init__(self):
            self.rollout_id = "test_rollout_1"
            self.input = task.dataset[0]
            self.start_time = datetime.now().timestamp()
            self.attempt_id = 0
            self.trajectory_id = 0

    rollout = MockRollout()

    spans = await agent.training_rollout_async(
        task=task.dataset[0],
        resources=resources,
        rollout=rollout,
    )

    print(f"\n生成了 {len(spans)} 个 spans")
    for span in spans[:3]:  # 只显示前 3 个
        print(f"  - {span.name}: {span.attributes.get('agent_name', 'N/A')}")

    # 5. (可选) 使用 Trainer 进行完整训练
    # trainer = Trainer(
    #     agent=agent,
    #     task=task,
    #     algorithm="grpo",  # 使用 GRPO 算法
    #     resources=resources,
    # )
    # await trainer.train()


if __name__ == "__main__":
    # 运行示例
    asyncio.run(example_usage())

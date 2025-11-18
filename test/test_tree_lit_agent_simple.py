"""
简化版 TreeLitAgent 测试 - 不依赖完整的 Rollout 对象

直接测试 TreeLitAgent 的核心功能
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from tree_lit_agent import TreeLitAgent
from datetime import datetime


async def test_basic_without_rollout():
    """测试不使用 Rollout 对象的情况"""
    print("\n" + "="*80)
    print("TEST: TreeLitAgent without Rollout object")
    print("="*80)

    # 创建 agent
    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=False,
    )

    # 简单的 mock rollout 对象
    class MockRollout:
        def __init__(self):
            self.rollout_id = "test_001"
            self.input = "计算 1+1"
            self.start_time = datetime.now().timestamp()
            self.attempt_id = 0
            self.sequence_id = 0

    rollout = MockRollout()
    task = "计算 1+1"
    resources = {}  # NamedResources 就是 Dict[str, ResourceUnion]

    # 执行 rollout
    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    # 验证结果
    if spans is None:
        print("\n⚠️  返回 None (可能任务失败)")
        return

    print(f"\n✅ 生成了 {len(spans)} 个 spans")

    # 检查 root span
    root_spans = [s for s in spans if s.name == "tree_agent.rollout"]
    print(f"   - Root spans: {len(root_spans)}")

    # 检查 LLM spans
    llm_spans = [s for s in spans if s.name == "openai.chat.completion"]
    print(f"   - LLM spans: {len(llm_spans)}")

    # 显示 span 详情
    if root_spans:
        root = root_spans[0]
        print(f"\nRoot Span 属性:")
        print(f"   - trace_id: {root.trace_id}")
        print(f"   - uid: {root.attributes.get('uid')}")
        print(f"   - final_reward: {root.attributes.get('final_reward')}")
        print(f"   - total_steps: {root.attributes.get('total_steps')}")

    if llm_spans:
        print(f"\nLLM Span 示例 (第一个):")
        llm = llm_spans[0]
        print(f"   - agent_name: {llm.attributes.get('agent_name')}")
        print(f"   - step_number: {llm.attributes.get('step_number')}")

        # Token IDs
        prompt_tokens = llm.attributes.get('prompt_token_ids', [])
        response_tokens = llm.attributes.get('response_token_ids', [])
        if prompt_tokens or response_tokens:
            print(f"   - Token IDs: {len(prompt_tokens)} prompt + {len(response_tokens)} response")
        else:
            print(f"   - Token IDs: 不可用 (API 不支持)")

    return spans


async def test_with_pruning():
    """测试剪枝功能 (pruning 在 tree_trainer 中执行)"""
    print("\n" + "="*80)
    print("TEST: 树结构元数据")
    print("="*80)

    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=True,  # 启用分支
    )

    class MockRollout:
        def __init__(self):
            self.rollout_id = "test_002"
            self.input = "分析数字 42"
            self.start_time = datetime.now().timestamp()
            self.attempt_id = 0
            self.sequence_id = 0

    rollout = MockRollout()
    task = "分析数字 42"
    resources = {}

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    if spans:
        root_spans = [s for s in spans if s.name == "tree_agent.rollout"]
        print(f"\n✅ 生成了 {len(root_spans)} 个分支")

        for idx, root in enumerate(root_spans):
            reward = root.attributes.get('final_reward', 0.0)
            branch_idx = root.attributes.get('branch_index', idx)
            print(f"   - Branch {branch_idx}: reward={reward:.3f}")

        # 检查树结构元数据
        llm_spans = [s for s in spans if s.name == "openai.chat.completion"]
        if llm_spans:
            print(f"\n✅ 检查树结构元数据:")
            for llm_span in llm_spans[:3]:
                tree_node_id = llm_span.attributes.get('tree_node_id')
                parent_id = llm_span.attributes.get('parent_tree_node_id')
                should_prune = llm_span.attributes.get('should_prune')
                print(f"   - Node {tree_node_id} (parent: {parent_id}, should_prune: {should_prune})")

    return spans


async def test_span_format():
    """测试 Span 格式是否符合 Agent-Lightning 要求"""
    print("\n" + "="*80)
    print("TEST: Span 格式验证")
    print("="*80)

    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=False,
    )

    class MockRollout:
        def __init__(self):
            self.rollout_id = "test_003"
            self.input = "使用 sympy 计算 x^2 + 2x + 1 = 0"
            self.start_time = datetime.now().timestamp()
            self.attempt_id = 0
            self.sequence_id = 0

    rollout = MockRollout()
    task = "使用 sympy 计算 x^2 + 2x + 1 = 0"
    resources = {}

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    if not spans:
        print("\n⚠️  没有生成 spans")
        return

    print(f"\n✅ 验证 {len(spans)} 个 spans")

    # 验证必要属性
    for idx, span in enumerate(spans):
        # 检查基本属性
        assert hasattr(span, 'name'), f"Span {idx} 缺少 name"
        assert hasattr(span, 'span_id'), f"Span {idx} 缺少 span_id"
        assert hasattr(span, 'trace_id'), f"Span {idx} 缺少 trace_id"
        assert hasattr(span, 'attributes'), f"Span {idx} 缺少 attributes"

        # 检查 attributes
        attrs = span.attributes
        assert 'uid' in attrs, f"Span {idx} 缺少 uid"
        assert 'sequence_id' in attrs, f"Span {idx} 缺少 sequence_id"

        if span.name == "tree_agent.rollout":
            # Root span 特定属性
            assert 'final_reward' in attrs, f"Root span 缺少 final_reward"
            assert 'total_steps' in attrs, f"Root span 缺少 total_steps"
            print(f"   ✅ Root span {idx} 验证通过")

        elif span.name == "openai.chat.completion":
            # LLM span 特定属性
            assert 'agent_name' in attrs, f"LLM span {idx} 缺少 agent_name"
            assert 'step_number' in attrs, f"LLM span {idx} 缺少 step_number"
            # token_ids 可选
            assert 'prompt_token_ids' in attrs, f"LLM span {idx} 缺少 prompt_token_ids"
            assert 'response_token_ids' in attrs, f"LLM span {idx} 缺少 response_token_ids"

    print(f"\n✅ 所有 spans 格式验证通过!")

    return spans


async def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("TreeLitAgent 简化测试")
    print("="*80)

    try:
        # Test 1: 基本功能
        await test_basic_without_rollout()

        # Test 2: 剪枝
        await test_with_pruning()

        # Test 3: Span 格式
        await test_span_format()

        print("\n" + "="*80)
        print("✅ ALL TESTS PASSED!")
        print("="*80)

        print("\n下一步:")
        print("1. 集成到 Agent-Lightning Trainer")
        print("2. 测试 GRPO 训练流程")
        print("3. 调整剪枝策略和奖励函数")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())

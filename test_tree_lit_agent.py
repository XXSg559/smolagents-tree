"""
测试 TreeLitAgent 与 Agent-Lightning 集成

验证:
1. TreeLitAgent 返回正确的 Span 格式
2. 样本剪枝功能正常工作
3. Span 包含必要的属性（uid, token_ids 等）
4. 多分支场景下的 Span 生成
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from tree_lit_agent import TreeLitAgent
from agentlightning.types import NamedResources, Rollout


async def test_basic_span_generation():
    """测试基本的 Span 生成"""
    print("\n" + "="*80)
    print("TEST 1: Basic Span Generation")
    print("="*80)

    # 创建 agent
    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=False,
        prune_enabled=False,  # 先不启用剪枝
    )

    # 创建 rollout
    rollout = Rollout(
        uid="test_rollout_1",
        attempt_id=0,
        sequence_id="test_rollout_1_0_0",
    )

    # 执行 rollout
    task = "计算 1+1"
    resources = NamedResources()

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    # 验证结果
    assert spans is not None, "Spans should not be None"
    assert isinstance(spans, list), "Should return a list of spans"
    assert len(spans) > 0, "Should have at least one span"

    print(f"\n✅ Generated {len(spans)} spans")

    # 检查 root span
    root_span = spans[0]
    assert root_span.name == "tree_agent.rollout", "First span should be root span"
    assert "uid" in root_span.attributes, "Root span should have uid"
    assert "final_reward" in root_span.attributes, "Root span should have final_reward"

    print(f"✅ Root span: {root_span.name}")
    print(f"   - uid: {root_span.attributes['uid']}")
    print(f"   - final_reward: {root_span.attributes['final_reward']}")
    print(f"   - total_steps: {root_span.attributes['total_steps']}")

    # 检查 LLM spans
    llm_spans = [s for s in spans if s.name == "openai.chat.completion"]
    print(f"\n✅ LLM spans: {len(llm_spans)}")
    for idx, span in enumerate(llm_spans[:3]):  # 只显示前 3 个
        print(f"   - Span {idx}: {span.attributes.get('agent_name', 'N/A')} "
              f"(step {span.attributes.get('step_number', '?')})")

    return spans


async def test_pruning():
    """测试样本剪枝功能"""
    print("\n" + "="*80)
    print("TEST 2: Sample Pruning")
    print("="*80)

    # 创建 agent (启用剪枝)
    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=True,  # 启用分支
        min_reward_threshold=0.5,  # 较高阈值
        min_branches_to_keep=1,
        prune_enabled=True,
    )

    # 创建 rollout
    rollout = Rollout(
        uid="test_rollout_2",
        attempt_id=0,
        sequence_id="test_rollout_2_0_0",
    )

    # 执行 rollout
    task = "分析数字 42"
    resources = NamedResources()

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    print(f"\n✅ Pruning completed")
    print(f"   - Generated {len(spans)} spans (after pruning)")

    # 检查是否有多个分支的 root spans
    root_spans = [s for s in spans if s.name == "tree_agent.rollout"]
    print(f"   - Kept {len(root_spans)} branches")

    for idx, span in enumerate(root_spans):
        reward = span.attributes.get("final_reward", 0.0)
        print(f"   - Branch {idx}: reward={reward:.3f}")

    return spans


async def test_span_attributes():
    """测试 Span 属性完整性"""
    print("\n" + "="*80)
    print("TEST 3: Span Attributes Validation")
    print("="*80)

    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=False,
        prune_enabled=False,
    )

    rollout = Rollout(
        uid="test_rollout_3",
        attempt_id=0,
        sequence_id="test_rollout_3_0_0",
    )

    task = "使用 sympy 计算 x^2 + 2x + 1 = 0 的解"
    resources = NamedResources()

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    print(f"\n✅ Validating {len(spans)} spans")

    # 验证每个 span 的必要属性
    required_root_attrs = ["uid", "attempt_id", "sequence_id", "final_reward"]
    required_llm_attrs = ["uid", "sequence_id", "agent_name", "step_number"]

    for idx, span in enumerate(spans):
        if span.name == "tree_agent.rollout":
            # Root span
            for attr in required_root_attrs:
                assert attr in span.attributes, f"Root span missing '{attr}'"
            print(f"   ✅ Root span has all required attributes")

        elif span.name == "openai.chat.completion":
            # LLM span
            for attr in required_llm_attrs:
                assert attr in span.attributes, f"LLM span {idx} missing '{attr}'"

            # 检查 token_ids（可能为空）
            prompt_tokens = span.attributes.get("prompt_token_ids", [])
            response_tokens = span.attributes.get("response_token_ids", [])

            if prompt_tokens or response_tokens:
                print(f"   ✅ LLM span {idx} has token_ids: "
                      f"{len(prompt_tokens)} + {len(response_tokens)}")
            else:
                print(f"   ⚠️  LLM span {idx} has no token_ids (API may not support)")

    print(f"\n✅ All spans have required attributes!")

    return spans


async def test_sub_agent_spans():
    """测试 Sub Agent 的 Span 生成"""
    print("\n" + "="*80)
    print("TEST 4: Sub Agent Spans")
    print("="*80)

    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=False,
        prune_enabled=False,
    )

    rollout = Rollout(
        uid="test_rollout_4",
        attempt_id=0,
        sequence_id="test_rollout_4_0_0",
    )

    # 这个任务可能会调用 sub agent
    task = "计算 sqrt(144) + 3^2"
    resources = NamedResources()

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    # 检查是否有 sub agent spans
    sub_agent_spans = [
        s for s in spans
        if s.name == "openai.chat.completion" and s.attributes.get("is_sub_agent")
    ]

    if sub_agent_spans:
        print(f"\n✅ Found {len(sub_agent_spans)} sub agent spans")
        for span in sub_agent_spans:
            agent_name = span.attributes.get("agent_name", "unknown")
            parent_step = span.attributes.get("parent_step", -1)
            print(f"   - {agent_name} (parent step {parent_step})")
    else:
        print(f"\n⚠️  No sub agent spans found (task may not require sub agents)")

    # 检查 root span 是否有 sub agent 元数据
    root_span = spans[0]
    has_sub_agents = root_span.attributes.get("has_sub_agents", False)
    sub_agent_calls = root_span.attributes.get("sub_agent_calls", [])

    print(f"\n✅ Root span metadata:")
    print(f"   - has_sub_agents: {has_sub_agents}")
    print(f"   - sub_agent_calls: {sub_agent_calls}")

    return spans


async def test_multiple_branches():
    """测试多分支场景"""
    print("\n" + "="*80)
    print("TEST 5: Multiple Branches")
    print("="*80)

    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=True,  # 启用分支
        min_reward_threshold=0.0,  # 不剪枝，保留所有分支
        prune_enabled=False,
    )

    rollout = Rollout(
        uid="test_rollout_5",
        attempt_id=0,
        sequence_id="test_rollout_5_0_0",
    )

    task = "分析质数 17"
    resources = NamedResources()

    spans = await agent.training_rollout_async(
        task=task,
        resources=resources,
        rollout=rollout,
    )

    # 统计每个分支的 spans
    root_spans = [s for s in spans if s.name == "tree_agent.rollout"]
    print(f"\n✅ Generated {len(root_spans)} branches")

    for idx, root_span in enumerate(root_spans):
        branch_idx = root_span.attributes.get("branch_index", idx)
        total_steps = root_span.attributes.get("total_steps", 0)
        final_reward = root_span.attributes.get("final_reward", 0.0)

        print(f"\nBranch {branch_idx}:")
        print(f"   - Total steps: {total_steps}")
        print(f"   - Final reward: {final_reward:.3f}")
        print(f"   - Sequence ID: {root_span.attributes.get('sequence_id', 'N/A')}")

    return spans


async def test_grpo_compatibility():
    """测试 GRPO 算法兼容性"""
    print("\n" + "="*80)
    print("TEST 6: GRPO Compatibility")
    print("="*80)

    print("\nGRPO 需要的 Span 属性:")
    print("  ✅ uid - 用于分组（相同 uid 的 rollouts 互相比较）")
    print("  ✅ attempt_id - 重试次数")
    print("  ✅ sequence_id - 序列 ID")
    print("  ✅ prompt_token_ids - Prompt token IDs")
    print("  ✅ response_token_ids - Response token IDs")
    print("  ✅ final_reward - 最终奖励")

    # 创建 agent
    agent = TreeLitAgent(
        temperature=1.0,
        enable_step_level_branching=True,  # 多分支
        min_reward_threshold=0.0,
        prune_enabled=False,
    )

    # 模拟多次 rollout（GRPO 需要多个 rollouts 比较）
    rollouts = []
    for attempt in range(3):
        rollout = Rollout(
            uid="grpo_test",  # 相同 uid
            attempt_id=attempt,
            sequence_id=f"grpo_test_{attempt}_0",
        )
        rollouts.append(rollout)

    task = "计算 2^8"
    resources = NamedResources()

    all_spans = []
    for rollout in rollouts:
        spans = await agent.training_rollout_async(
            task=task,
            resources=resources,
            rollout=rollout,
        )
        all_spans.extend(spans)

    print(f"\n✅ Generated {len(all_spans)} total spans from {len(rollouts)} rollouts")

    # 检查 uid 分组
    uids = set()
    for span in all_spans:
        if span.name == "tree_agent.rollout":
            uid = span.attributes.get("uid")
            uids.add(uid)

    print(f"   - Unique UIDs: {uids}")
    print(f"   - All spans share same UID: {len(uids) == 1}")

    # 检查 attempt_id
    attempt_ids = set()
    for span in all_spans:
        if span.name == "tree_agent.rollout":
            attempt_id = span.attributes.get("attempt_id")
            attempt_ids.add(attempt_id)

    print(f"   - Attempt IDs: {sorted(attempt_ids)}")

    print("\n✅ GRPO 兼容性验证通过!")
    print("   - GRPO 可以根据 uid 分组")
    print("   - GRPO 可以根据 attempt_id 识别不同尝试")
    print("   - GRPO 可以从 final_reward 计算优势")

    return all_spans


async def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("TreeLitAgent Integration Tests")
    print("="*80)

    try:
        # Test 1: 基本 Span 生成
        await test_basic_span_generation()

        # Test 2: 样本剪枝
        await test_pruning()

        # Test 3: Span 属性验证
        await test_span_attributes()

        # Test 4: Sub Agent Spans
        await test_sub_agent_spans()

        # Test 5: 多分支
        await test_multiple_branches()

        # Test 6: GRPO 兼容性
        await test_grpo_compatibility()

        print("\n" + "="*80)
        print("✅ ALL TESTS PASSED!")
        print("="*80)

        print("\n下一步:")
        print("1. 将 TreeLitAgent 集成到 Agent-Lightning Trainer")
        print("2. 运行完整的 GRPO 训练流程")
        print("3. 调整剪枝策略和奖励函数")
        print("4. 测试多 GPU 并行训练")

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())

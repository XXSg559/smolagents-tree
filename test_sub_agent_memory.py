"""
测试 Sub Agent Memory 捕获和 Triplet 构建功能

这个脚本演示：
1. Sub agent memory 被正确捕获
2. Triplets 格式符合 Agent-Lightning 要求
3. Token IDs 被正确提取（如果模型支持）
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from tree_agent import (
    TreeAgent,
    training_rollout_async,
    build_triplets_from_agent,
    print_agent_trajectory,
    print_triplets_summary
)
from smolagents import LiteLLMModel


async def test_basic_sub_agent_memory():
    """测试基本的 sub agent memory 捕获"""
    print("\n" + "="*80)
    print("TEST 1: Basic Sub Agent Memory Capture")
    print("="*80)

    # 运行 rollout
    task = "计算 (5+3)*2 的值"
    results = await training_rollout_async(
        task=task,
        resources=None,
        rollout=None,
        enable_step_level_branching=False
    )

    # 验证结果
    assert len(results) > 0, "Should have at least one result"
    result = results[0]

    agent = result["agent"]
    triplets = result["triplets"]
    final_reward = result["final_reward"]

    print(f"\n✅ Rollout completed successfully!")
    print(f"   - Total branches: {len(results)}")
    print(f"   - Main agent steps: {len(agent.memory.steps)}")
    print(f"   - Sub agent calls: {len(agent._sub_agent_memories)}")
    print(f"   - Total triplets: {len(triplets)}")
    print(f"   - Final reward: {final_reward}")

    # 打印轨迹
    print_agent_trajectory(agent, verbose=True)

    # 验证 sub agent memories 被捕获
    if agent._sub_agent_memories:
        print("\n✅ Sub agent memories captured:")
        for step_num, subs in agent._sub_agent_memories.items():
            for name, data in subs.items():
                print(f"   - Step {step_num}, Agent {name}: {len(data['steps'])} steps")
                assert len(data['steps']) > 0, f"Sub agent {name} should have steps"
                assert 'messages' in data, "Should have messages"
                assert 'full_memory' in data, "Should have full_memory"
    else:
        print("\n⚠️  No sub agent calls detected (task may not require sub agents)")

    return result


async def test_triplet_format():
    """测试 Triplet 格式是否符合 Agent-Lightning 要求"""
    print("\n" + "="*80)
    print("TEST 2: Triplet Format Validation")
    print("="*80)

    task = "使用 sympy 计算 x^2 + 2x + 1 = 0 的解"
    results = await training_rollout_async(
        task=task,
        resources=None,
        rollout=None,
        enable_step_level_branching=False
    )

    result = results[0]
    triplets = result["triplets"]

    print(f"\n Generated {len(triplets)} triplets")

    # 验证每个 triplet 的格式
    for idx, t in enumerate(triplets):
        # 必须字段
        assert "prompt" in t, f"Triplet {idx} missing 'prompt'"
        assert "response" in t, f"Triplet {idx} missing 'response'"
        assert "metadata" in t, f"Triplet {idx} missing 'metadata'"

        # prompt 格式
        prompt = t["prompt"]
        assert isinstance(prompt, dict), f"Triplet {idx} prompt should be dict"
        assert "messages" in prompt, f"Triplet {idx} prompt missing 'messages'"
        assert "token_ids" in prompt, f"Triplet {idx} prompt missing 'token_ids'"

        # response 格式
        response = t["response"]
        assert isinstance(response, dict), f"Triplet {idx} response should be dict"
        assert "content" in response, f"Triplet {idx} response missing 'content'"
        assert "token_ids" in response, f"Triplet {idx} response missing 'token_ids'"

        # metadata
        metadata = t["metadata"]
        assert "agent_name" in metadata, f"Triplet {idx} metadata missing 'agent_name'"
        assert "step_number" in metadata, f"Triplet {idx} metadata missing 'step_number'"

    print("✅ All triplets have correct format!")

    # 打印 triplets 摘要
    print_triplets_summary(triplets)

    # 检查是否有 sub agent triplets
    sub_agent_triplets = [t for t in triplets if t["metadata"].get("is_sub_agent")]
    if sub_agent_triplets:
        print(f"\n✅ Found {len(sub_agent_triplets)} sub agent triplets")
        for t in sub_agent_triplets:
            m = t["metadata"]
            print(f"   - {m['agent_name']} (parent step {m['parent_step']})")
    else:
        print("\n⚠️  No sub agent triplets found")

    return result


async def test_token_ids():
    """测试 Token IDs 捕获（需要支持 vLLM 的模型）"""
    print("\n" + "="*80)
    print("TEST 3: Token IDs Capture")
    print("="*80)

    task = "计算 1+1"
    results = await training_rollout_async(
        task=task,
        resources=None,
        rollout=None,
        enable_step_level_branching=False
    )

    result = results[0]
    triplets = result["triplets"]

    # 检查是否有 token_ids
    has_token_ids = False
    for t in triplets:
        prompt_token_ids = t["prompt"]["token_ids"]
        response_token_ids = t["response"]["token_ids"]

        if prompt_token_ids or response_token_ids:
            has_token_ids = True
            print(f"\n✅ Found token IDs:")
            print(f"   - Prompt tokens: {len(prompt_token_ids)}")
            print(f"   - Response tokens: {len(response_token_ids)}")
            if prompt_token_ids:
                print(f"   - Sample prompt IDs: {prompt_token_ids[:10]}...")
            break

    if not has_token_ids:
        print("\n⚠️  No token IDs found")
        print("   This is expected if using models that don't return token_ids")
        print("   To enable token_ids, use vLLM v0.10.2+ with return_token_ids=True")

    return result


async def test_multiple_branches():
    """测试多分支场景"""
    print("\n" + "="*80)
    print("TEST 4: Multiple Branches (Step-level branching)")
    print("="*80)

    task = "分析数字 42"
    results = await training_rollout_async(
        task=task,
        resources=None,
        rollout=None,
        enable_step_level_branching=True  # 启用 step-level 分支
    )

    print(f"\n✅ Generated {len(results)} branches")

    for idx, result in enumerate(results):
        agent = result["agent"]
        triplets = result["triplets"]
        metadata = result["metadata"]

        print(f"\nBranch {idx}:")
        print(f"   - Steps: {len(agent.memory.steps)}")
        print(f"   - Triplets: {len(triplets)}")
        print(f"   - Final reward: {result['final_reward']}")
        print(f"   - Has sub agents: {metadata['has_sub_agents']}")

    return results


async def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("Sub Agent Memory & Triplet Tests")
    print("="*80)

    try:
        # Test 1: 基本功能
        await test_basic_sub_agent_memory()

        # Test 2: Triplet 格式
        await test_triplet_format()

        # Test 3: Token IDs
        await test_token_ids()

        # Test 4: 多分支
        await test_multiple_branches()

        print("\n" + "="*80)
        print("✅ ALL TESTS PASSED!")
        print("="*80)

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())

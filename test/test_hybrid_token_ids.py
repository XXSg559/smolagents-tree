# -*- coding: utf-8 -*-
"""
测试混合 token ID 提取

验证:
1. Priority 1: 从 API 响应提取 token IDs (当 step 有 prompt_token_ids/response_token_ids 属性时)
2. Priority 2: 手动 tokenization fallback (当 tokenizer 提供但 API 不返回 token IDs 时)
3. Priority 3: 空列表 (当既没有 API token IDs 也没有 tokenizer 时)
4. vLLM List[List[int]] 格式处理
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tree_agent import build_triplets_from_agent, TreeAgent
from smolagents.memory import ActionStep, MessageRole
from unittest.mock import MagicMock


def test_priority1_api_token_ids():
    """测试 Priority 1: 从 API 响应提取 token IDs"""
    print("\n" + "="*80)
    print("TEST 1: Priority 1 - API token IDs")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step，包含 API 返回的 token IDs
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    # 模拟 API 返回的 token IDs
    step.prompt_token_ids = [1, 2, 3, 4, 5]
    step.response_token_ids = [10, 11, 12]

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 调用 build_triplets_from_agent，不传 tokenizer
    # 应该使用 API token IDs，而不是 manual tokenization
    triplets = build_triplets_from_agent(agent, tokenizer=None)

    # 验证
    assert len(triplets) == 1, f"Expected 1 triplet, got {len(triplets)}"
    triplet = triplets[0]

    print(f"\nTriplet structure:")
    print(f"  prompt.token_ids: {triplet['prompt']['token_ids']}")
    print(f"  response.token_ids: {triplet['response']['token_ids']}")

    assert triplet['prompt']['token_ids'] == [1, 2, 3, 4, 5], \
        f"Expected API prompt token IDs, got {triplet['prompt']['token_ids']}"
    assert triplet['response']['token_ids'] == [10, 11, 12], \
        f"Expected API response token IDs, got {triplet['response']['token_ids']}"

    print("\n✓ PASS: API token IDs are used when available")
    return True


def test_priority1_vllm_list_format():
    """测试 vLLM 的 List[List[int]] 格式处理"""
    print("\n" + "="*80)
    print("TEST 2: vLLM List[List[int]] format handling")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step，response_token_ids 是 List[List[int]] 格式
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    step.prompt_token_ids = [1, 2, 3, 4, 5]
    # vLLM 格式: List[List[int]] (多个 choices)
    step.response_token_ids = [[10, 11, 12], [20, 21, 22]]

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    triplets = build_triplets_from_agent(agent, tokenizer=None)

    # 验证
    assert len(triplets) == 1
    triplet = triplets[0]

    print(f"\nvLLM format: {step.response_token_ids}")
    print(f"Flattened to: {triplet['response']['token_ids']}")

    # 应该自动提取第一个 choice
    assert triplet['response']['token_ids'] == [10, 11, 12], \
        f"Expected first choice, got {triplet['response']['token_ids']}"

    print("\n✓ PASS: vLLM List[List[int]] format is correctly handled")
    return True


def test_priority2_manual_tokenization():
    """测试 Priority 2: 手动 tokenization fallback"""
    print("\n" + "="*80)
    print("TEST 3: Priority 2 - Manual tokenization fallback")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step，没有 API token IDs
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    # 没有 API token IDs
    # (不设置 prompt_token_ids / response_token_ids 属性)

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 创建 mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.apply_chat_template.return_value = [100, 101, 102, 103, 104]
    mock_tokenizer.encode.return_value = [200, 201, 202]

    # 调用 build_triplets_from_agent，传入 tokenizer
    triplets = build_triplets_from_agent(agent, tokenizer=mock_tokenizer)

    # 验证
    assert len(triplets) == 1
    triplet = triplets[0]

    print(f"\nTriplet structure (manual tokenization):")
    print(f"  prompt.token_ids: {triplet['prompt']['token_ids']}")
    print(f"  response.token_ids: {triplet['response']['token_ids']}")

    assert triplet['prompt']['token_ids'] == [100, 101, 102, 103, 104], \
        f"Expected manual tokenization prompt IDs, got {triplet['prompt']['token_ids']}"
    assert triplet['response']['token_ids'] == [200, 201, 202], \
        f"Expected manual tokenization response IDs, got {triplet['response']['token_ids']}"

    # 验证 tokenizer 被调用
    mock_tokenizer.apply_chat_template.assert_called_once()
    mock_tokenizer.encode.assert_called_once_with("Hi there!", add_special_tokens=False)

    print("\n✓ PASS: Manual tokenization is used when API token IDs are not available")
    return True


def test_priority1_overrides_priority2():
    """测试 Priority 1 (API) 优先于 Priority 2 (manual tokenization)"""
    print("\n" + "="*80)
    print("TEST 4: Priority 1 overrides Priority 2")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step，同时有 API token IDs
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    # API token IDs (应该被使用)
    step.prompt_token_ids = [1, 2, 3]
    step.response_token_ids = [10, 11]

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 创建 mock tokenizer (应该不被调用)
    mock_tokenizer = MagicMock()
    mock_tokenizer.apply_chat_template.return_value = [100, 101, 102]
    mock_tokenizer.encode.return_value = [200, 201]

    triplets = build_triplets_from_agent(agent, tokenizer=mock_tokenizer)

    # 验证
    assert len(triplets) == 1
    triplet = triplets[0]

    print(f"\nWith both API and tokenizer:")
    print(f"  API prompt token IDs: {step.prompt_token_ids}")
    print(f"  Used prompt token IDs: {triplet['prompt']['token_ids']}")

    # 应该使用 API token IDs，不使用 manual tokenization
    assert triplet['prompt']['token_ids'] == [1, 2, 3]
    assert triplet['response']['token_ids'] == [10, 11]

    # tokenizer 不应该被调用
    mock_tokenizer.apply_chat_template.assert_not_called()
    mock_tokenizer.encode.assert_not_called()

    print("\n✓ PASS: API token IDs take priority over manual tokenization")
    return True


def test_priority3_empty_lists():
    """测试 Priority 3: 空列表 (没有 API token IDs，也没有 tokenizer)"""
    print("\n" + "="*80)
    print("TEST 5: Priority 3 - Empty lists")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step，没有 API token IDs
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 不传 tokenizer
    triplets = build_triplets_from_agent(agent, tokenizer=None)

    # 验证
    assert len(triplets) == 1
    triplet = triplets[0]

    print(f"\nTriplet structure (no token IDs):")
    print(f"  prompt.token_ids: {triplet['prompt']['token_ids']}")
    print(f"  response.token_ids: {triplet['response']['token_ids']}")

    assert triplet['prompt']['token_ids'] == [], \
        f"Expected empty prompt token IDs, got {triplet['prompt']['token_ids']}"
    assert triplet['response']['token_ids'] == [], \
        f"Expected empty response token IDs, got {triplet['response']['token_ids']}"

    print("\n✓ PASS: Empty lists are returned when no token IDs are available")
    return True


if __name__ == "__main__":
    all_passed = True

    tests = [
        ("Priority 1 - API token IDs", test_priority1_api_token_ids),
        ("vLLM List[List[int]] format", test_priority1_vllm_list_format),
        ("Priority 2 - Manual tokenization", test_priority2_manual_tokenization),
        ("Priority 1 overrides Priority 2", test_priority1_overrides_priority2),
        ("Priority 3 - Empty lists", test_priority3_empty_lists),
    ]

    for test_name, test_func in tests:
        try:
            passed = test_func()
            all_passed &= passed
        except Exception as e:
            print(f"\n✗ TEST FAILED: {test_name}")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False

    print("\n" + "="*80)
    if all_passed:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("="*80)

    sys.exit(0 if all_passed else 1)

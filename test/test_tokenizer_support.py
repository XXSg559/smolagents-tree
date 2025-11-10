# -*- coding: utf-8 -*-
"""
测试 tokenizer 支持

验证:
1. build_triplets_from_agent 接受 tokenizer 参数
2. 当 tokenizer 为 None 时，token_ids 为空列表
3. 当提供 tokenizer 时，token_ids 被正确填充
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tree_agent import build_triplets_from_agent, TreeAgent
from smolagents.memory import ActionStep, MessageRole
from unittest.mock import MagicMock


def test_tokenizer_none():
    """测试当 tokenizer=None 时，token_ids 为空列表"""
    print("\n" + "="*80)
    print("TEST 1: tokenizer=None")
    print("="*80)

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 调用 build_triplets_from_agent，不传 tokenizer
    triplets = build_triplets_from_agent(agent, tokenizer=None)

    # 验证
    assert len(triplets) == 1, f"Expected 1 triplet, got {len(triplets)}"
    triplet = triplets[0]

    print(f"\nTriplet structure:")
    print(f"  prompt.token_ids: {triplet['prompt']['token_ids']}")
    print(f"  response.token_ids: {triplet['response']['token_ids']}")

    assert triplet['prompt']['token_ids'] == [], f"Expected empty token_ids, got {triplet['prompt']['token_ids']}"
    assert triplet['response']['token_ids'] == [], f"Expected empty token_ids, got {triplet['response']['token_ids']}"

    print("\n✓ PASS: token_ids are empty when tokenizer=None")
    return True


def test_tokenizer_mock():
    """测试当提供 mock tokenizer 时，token_ids 被填充"""
    print("\n" + "="*80)
    print("TEST 2: tokenizer with mock")
    print("="*80)

    # 创建 mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.apply_chat_template.return_value = [1, 2, 3, 4, 5]  # mock token_ids for messages
    mock_tokenizer.encode.return_value = [10, 11, 12]  # mock token_ids for response

    # 创建 mock agent
    agent = MagicMock(spec=TreeAgent)
    agent.name = "test_agent"
    agent._sub_agent_memories = {}

    # 创建一个 step
    step = MagicMock(spec=ActionStep)
    step.step_number = 0
    step.model_input_messages = [{"role": "user", "content": "Hello"}]
    step.model_output_message = MagicMock()
    step.model_output = "Hi there!"
    step.computed_reward = 1.0
    step.error = None

    agent.memory = MagicMock()
    agent.memory.steps = [step]

    # 调用 build_triplets_from_agent，传入 mock tokenizer
    triplets = build_triplets_from_agent(agent, tokenizer=mock_tokenizer)

    # 验证
    assert len(triplets) == 1, f"Expected 1 triplet, got {len(triplets)}"
    triplet = triplets[0]

    print(f"\nTriplet structure:")
    print(f"  prompt.token_ids: {triplet['prompt']['token_ids']}")
    print(f"  response.token_ids: {triplet['response']['token_ids']}")

    assert triplet['prompt']['token_ids'] == [1, 2, 3, 4, 5], \
        f"Expected [1, 2, 3, 4, 5], got {triplet['prompt']['token_ids']}"
    assert triplet['response']['token_ids'] == [10, 11, 12], \
        f"Expected [10, 11, 12], got {triplet['response']['token_ids']}"

    # 验证 tokenizer 被正确调用
    mock_tokenizer.apply_chat_template.assert_called_once()
    mock_tokenizer.encode.assert_called_once_with("Hi there!", add_special_tokens=False)

    print("\n✓ PASS: token_ids are populated when tokenizer is provided")
    return True


if __name__ == "__main__":
    all_passed = True

    try:
        all_passed &= test_tokenizer_none()
    except Exception as e:
        print(f"\n✗ TEST 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False

    try:
        all_passed &= test_tokenizer_mock()
    except Exception as e:
        print(f"\n✗ TEST 2 FAILED: {e}")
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

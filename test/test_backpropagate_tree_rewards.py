# -*- coding: utf-8 -*-
"""
ONE SIMPLE TEST CASE

Tree: 0 -> 1, 2 -> 3

Branches (each is a complete path from root to leaf):
- Branch 1: agent_0 -> agent_1  (steps [0, 1, 2])       final_reward = 0.1
- Branch 2: agent_0 -> agent_2  (steps [0, 1, 2])       final_reward = 0.2
- Branch 3: agent_0 -> agent_2 -> agent_3 (steps [0, 1, 2, 3]) final_reward = 0.3

Expected:
- agent_0 is shared by all 3 branches -> reward = mean(0.1, 0.2, 0.3) = 0.2
- agent_2 is shared by branches 2, 3 -> reward = mean(0.2, 0.3) = 0.25
- agent_1 only in branch 1 -> reward = 0.1
- agent_3 only in branch 3 -> reward = 0.3

Step rewards:
- Branch 1: [0.2, 0.2, 0.1]      (step 0-1 from agent_0, step 2 from agent_1)
- Branch 2: [0.2, 0.2, 0.25]     (step 0-1 from agent_0, step 2 from agent_2)
- Branch 3: [0.2, 0.2, 0.25, 0.3] (step 0-1 from agent_0, step 2 from agent_2, step 3 from agent_3)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tree_agent import identify_shared_nodes, backpropagate_tree_rewards, TreeAgent
from smolagents.memory import ActionStep
from unittest.mock import MagicMock


def create_mock_agent(agent_id, total_steps, step_tree_node_ids, step_parent_tree_node_ids):
    """
    Create mock TreeAgent with FULL path from root to leaf

    Args:
        agent_id: unique ID
        parent_agent: parent TreeAgent (None for root)
        branch_point_step: where this agent branches from parent (None for root)
        total_steps: total number of steps from root to this leaf
        step_tree_node_ids: list of tree_node_id for each step
        step_parent_tree_node_ids: list of parent_tree_node_id for each step
    """
    agent = MagicMock(spec=TreeAgent)
    agent._agent_id = agent_id


    # Create mock steps (full path from root)
    agent.memory = MagicMock()
    agent.memory.steps = []
    for i in range(total_steps):
        step = MagicMock(spec=ActionStep)
        step.step_number = i
        step.computed_reward = None
        step.tree_node_id = step_tree_node_ids[i]  # 添加 tree_node_id
        step.parent_tree_node_id = step_parent_tree_node_ids[i]  # 添加 parent_tree_node_id
        step.should_prune = False  # 初始化 should_prune
        agent.memory.steps.append(step)

    return agent


def test_one_case():
    """
    ONE SIMPLE CASE: 0 -> 1, 2 -> 3

    Tree:
        agent_0 (root, adds step 0, 1)
        ├─ agent_1 (branches at step 2, adds step 2) -> Branch 1
        └─ agent_2 (branches at step 2, adds step 2) -> Branch 2
            └─ agent_3 (branches at step 3, adds step 3) -> Branch 3
    """
    print("\n" + "="*80)
    print("TEST CASE: 0 -> 1, 2 -> 3")
    print("="*80)

    # Root agent (steps 0-1, total 2 steps so far)
    # tree_node_ids: [0, 1] (两个根节点步骤)
    # parent_tree_node_ids: [None, 0] (node 0 is root, node 1's parent is 0)
    agent_0 = create_mock_agent("agent_0", total_steps=2,
                                 step_tree_node_ids=[0, 1],
                                 step_parent_tree_node_ids=[None, 0])

    # Branch 1: agent_0 -> agent_1 (adds step 2, total 3 steps)
    # tree_node_ids: [0, 1, 2] (继承0,1，新增2)
    # parent_tree_node_ids: [None, 0, 1] (node 2's parent is 1)
    agent_1 = create_mock_agent("agent_1", total_steps=3,
                                 step_tree_node_ids=[0, 1, 2],
                                 step_parent_tree_node_ids=[None, 0, 1])

    # Branch 2: agent_0 -> agent_2 (adds step 2, total 4 steps)
    # tree_node_ids: [0, 1, 3, 4] (继承0,1，新增3,4)
    # parent_tree_node_ids: [None, 0, 1, 3] (node 3's parent is 1, node 4's parent is 3)
    agent_2 = create_mock_agent("agent_2", total_steps=4,
                                 step_tree_node_ids=[0, 1, 3, 4],
                                 step_parent_tree_node_ids=[None, 0, 1, 3])

    # Branch 3: agent_0 -> agent_2 -> agent_3 (adds step 3, total 4 steps)
    # tree_node_ids: [0, 1, 3, 5] (继承0,1,3，新增5)
    # parent_tree_node_ids: [None, 0, 1, 3] (node 5's parent is 3)
    agent_3 = create_mock_agent("agent_3", total_steps=4,
                                 step_tree_node_ids=[0, 1, 3, 5],
                                 step_parent_tree_node_ids=[None, 0, 1, 3])

    # Only leaf agents in all_results
    all_results = [
        {"agent": agent_1, "final_reward": 0.1, "metadata": {}},
        {"agent": agent_2, "final_reward": 0.2, "metadata": {}},
        {"agent": agent_3, "final_reward": 0.3, "metadata": {}},
    ]

    print("\nTree structure:")
    print("  agent_0 (root) -> steps [0, 1]")
    print("    ├─ agent_1 -> adds step [2] -> Branch 1 (reward=0.1)")
    print("    └─ agent_2 -> adds step [2] -> Branch 2 (reward=0.2)")
    print("        └─ agent_3 -> adds step [3] -> Branch 3 (reward=0.3)")

    # Execute
    print("\n" + "-"*40)
    print("Executing reward backpropagation...")
    shared_map = identify_shared_nodes(all_results)
    backpropagate_tree_rewards(all_results, shared_map)

    # Expected step rewards (based on tree_node_id)
    # tree_node_id 0,1: shared by all 3 branches -> reward = mean(0.1, 0.2, 0.3) = 0.2
    # tree_node_id 2: only in branch 1 -> reward = 0.1
    # tree_node_id 3: shared by branch 2,3 -> reward = mean(0.2, 0.3) = 0.25
    # tree_node_id 4: only in branch 3 -> reward = 0.3
    expected = {
        "Branch 1": [0.2, 0.2, 0.1],       # tree_node_ids: [0, 1, 2]
        "Branch 2": [0.2, 0.2, 0.25],      # tree_node_ids: [0, 1, 3]
        "Branch 3": [0.2, 0.2, 0.25, 0.3], # tree_node_ids: [0, 1, 3, 4]
    }

    print("\n" + "-"*40)
    print("详细的每个 Agent 每一步的 Reward:")
    print("-"*40)

    # 为每个 agent 显示详细信息
    all_agents = {
        "agent_0 (root, not in results)": agent_0,
        "agent_1 (Branch 1 leaf)": agent_1,
        "agent_2 (Branch 2 leaf)": agent_2,
        "agent_3 (Branch 3 leaf)": agent_3,
    }

    for agent_name, agent in all_agents.items():
        print(f"\n{agent_name}:")
        for step_idx, step in enumerate(agent.memory.steps):
            tree_node_id = step.tree_node_id
            reward = getattr(step, 'computed_reward', None)
            reward_str = f"{reward:.2f}" if reward is not None else "None"
            print(f"  Step {step_idx} (tree_node_id={tree_node_id}): reward={reward_str}")

    print("\n" + "-"*40)
    print("Verification:")
    print("-"*40)

    branches = [
        ("Branch 1", agent_1, expected["Branch 1"]),
        ("Branch 2", agent_2, expected["Branch 2"]),
        ("Branch 3", agent_3, expected["Branch 3"]),
    ]

    all_passed = True
    for name, agent, exp_rewards in branches:
        actual = [step.computed_reward for step in agent.memory.steps]
        actual_rounded = [round(r, 2) for r in actual]

        print(f"\n{name}:")
        print(f"  Expected: {exp_rewards}")
        print(f"  Actual:   {actual_rounded}")

        match = all(abs(a - e) < 0.01 for a, e in zip(actual, exp_rewards))
        if match:
            print(f"  ✓ PASS")
        else:
            print(f"  ✗ FAIL")
            all_passed = False

    print("\n" + "="*80)
    if all_passed:
        print("✓ TEST PASSED")
    else:
        print("✗ TEST FAILED")
    print("="*80)

    return all_passed


def test_pruning_logic():
    """
    Test pruning logic with min_reward_threshold

    Tree:
        node_0 (root)
        ├─ node_1 -> node_2 (Branch 1, reward=0.1)
        └─ node_3 -> node_4 (Branch 2, reward=0.2)
               └─ node_5 (Branch 3, reward=0.3)

    With threshold=0.15:
    - node_1: subtree_max = 0.1 < 0.15 -> should_prune=True
    - node_3: subtree_max = 0.3 >= 0.15 -> should_prune=False
    """
    print("\n" + "="*80)
    print("TEST PRUNING LOGIC (min_reward_threshold=0.15)")
    print("="*80)

    # Branch 1: reward=0.1 (should be pruned)
    agent_1 = create_mock_agent("agent_1", total_steps=3,
                                 step_tree_node_ids=[0, 1, 2],
                                 step_parent_tree_node_ids=[None, 0, 1])

    # Branch 2: reward=0.2
    agent_2 = create_mock_agent("agent_2", total_steps=4,
                                 step_tree_node_ids=[0, 3, 4],
                                 step_parent_tree_node_ids=[None, 0, 3])

    # Branch 3: reward=0.3
    agent_3 = create_mock_agent("agent_3", total_steps=4,
                                 step_tree_node_ids=[0, 3, 5],
                                 step_parent_tree_node_ids=[None, 0, 3])

    all_results = [
        {"agent": agent_1, "final_reward": 0.1, "metadata": {}},
        {"agent": agent_2, "final_reward": 0.2, "metadata": {}},
        {"agent": agent_3, "final_reward": 0.3, "metadata": {}},
    ]

    print("\nTree structure:")
    print("  node_0 (root)")
    print("    ├─ node_1 -> node_2 (Branch 1, reward=0.1)")
    print("    └─ node_3 -> node_4 (Branch 2, reward=0.2)")
    print("             └─ node_5 (Branch 3, reward=0.3)")

    print("\n" + "-"*40)
    print("Executing reward backpropagation with threshold=0.15...")
    shared_map = identify_shared_nodes(all_results)
    backpropagate_tree_rewards(all_results, shared_map, min_reward_threshold=0.15)

    print("\n" + "-"*40)
    print("Pruning results:")
    print("-"*40)

    # Check node_1 (Branch 1): subtree_max = 0.1 < 0.15 -> should_prune=True
    print("\nBranch 1 (reward=0.1, should be pruned):")
    for step_idx, step in enumerate(agent_1.memory.steps):
        print(f"  Step {step_idx} (node {step.tree_node_id}): should_prune={step.should_prune}")

    # Check node_3 (Branch 2,3): subtree_max = 0.3 >= 0.15 -> should_prune=False
    print("\nBranch 2 (reward=0.2, should NOT be pruned):")
    for step_idx, step in enumerate(agent_2.memory.steps):
        print(f"  Step {step_idx} (node {step.tree_node_id}): should_prune={step.should_prune}")

    print("\nBranch 3 (reward=0.3, should NOT be pruned):")
    for step_idx, step in enumerate(agent_3.memory.steps):
        print(f"  Step {step_idx} (node {step.tree_node_id}): should_prune={step.should_prune}")

    # Verify expectations
    print("\n" + "-"*40)
    print("Verification:")
    print("-"*40)

    # node_1: subtree_max = 0.1 < 0.15 -> should_prune=True
    # node_2: subtree_max = 0.1 < 0.15 -> should_prune=True
    node_1_should_prune = agent_1.memory.steps[1].should_prune
    node_2_should_prune = agent_1.memory.steps[2].should_prune

    # node_3: subtree_max = 0.3 >= 0.15 -> should_prune=False
    # node_4, node_5: children of node_3, should not be pruned
    node_3_should_prune = agent_2.memory.steps[1].should_prune
    node_4_should_prune = agent_2.memory.steps[2].should_prune
    node_5_should_prune = agent_3.memory.steps[2].should_prune

    all_passed = True

    if node_1_should_prune and node_2_should_prune:
        print("✓ Branch 1 (node_1, node_2) correctly marked as should_prune=True")
    else:
        print("✗ Branch 1 should be pruned but isn't")
        all_passed = False

    if not node_3_should_prune and not node_4_should_prune and not node_5_should_prune:
        print("✓ Branch 2,3 (node_3, node_4, node_5) correctly NOT pruned")
    else:
        print("✗ Branch 2,3 should NOT be pruned but some are")
        all_passed = False

    print("\n" + "="*80)
    if all_passed:
        print("✓ PRUNING TEST PASSED")
    else:
        print("✗ PRUNING TEST FAILED")
    print("="*80)

    return all_passed


if __name__ == "__main__":
    passed1 = test_one_case()
    passed2 = test_pruning_logic()
    sys.exit(0 if (passed1 and passed2) else 1)

"""
Reward 计算函数模板

用户需要根据具体任务实现 compute_reward 函数
"""

from typing import Any


def compute_reward_placeholder(answer: Any, task: Any) -> float:
    """
    Reward 计算占位函数

    TODO: 实现你的 reward 逻辑

    Args:
        answer: Agent 的输出结果
        task: 原始任务

    Returns:
        float: Reward 分数 (0.0 到 1.0)

    Raises:
        NotImplementedError: 提醒用户实现具体逻辑
    """
    raise NotImplementedError(
        "Please implement your compute_reward function. "
        "Example:\n"
        "def compute_reward(answer, task):\n"
        "    # 提取答案中的数字\n"
        "    # 与 ground truth 比较\n"
        "    # 返回 reward\n"
        "    return 1.0 if correct else 0.0"
    )


# ============================================================================
# 示例实现
# ============================================================================

def compute_reward_exact_match(answer: Any, task: dict) -> float:
    """
    示例 1: 精确匹配 reward

    适用于答案可以精确字符串匹配的任务。

    Args:
        answer: Agent 的输出
        task: 任务字典，需包含 'result' 字段作为 ground truth

    Returns:
        1.0 如果匹配，否则 0.0
    """
    answer_str = str(answer).strip().lower()
    ground_truth = str(task.get("result", "")).strip().lower()
    return 1.0 if answer_str == ground_truth else 0.0


def compute_reward_math(answer: Any, task: dict) -> float:
    """
    示例 2: 数学任务 reward

    从答案中提取数字，与 ground truth 比较（支持浮点数近似匹配）。

    Args:
        answer: Agent 的输出（可能包含多余文字）
        task: 任务字典，需包含 'result' 字段作为数值答案

    Returns:
        1.0 如果数值匹配（误差 < 0.01），否则 0.0
    """
    import re

    # 从答案中提取数字（取最后一个，通常是最终答案）
    answer_numbers = re.findall(r'-?\d+\.?\d*', str(answer))
    gt_numbers = re.findall(r'-?\d+\.?\d*', str(task.get("result", "")))

    if not answer_numbers or not gt_numbers:
        return 0.0

    try:
        answer_val = float(answer_numbers[-1])
        gt_val = float(gt_numbers[-1])
        # 浮点数近似匹配
        return 1.0 if abs(answer_val - gt_val) < 0.01 else 0.0
    except:
        return 0.0


def compute_reward_partial_credit(answer: Any, task: dict) -> float:
    """
    示例 3: 部分分数 reward

    根据答案质量给予部分分数（而非全对/全错）。

    Args:
        answer: Agent 的输出
        task: 任务字典

    Returns:
        0.0 到 1.0 之间的分数
    """
    answer_str = str(answer).strip().lower()
    ground_truth = str(task.get("result", "")).strip().lower()

    # 完全匹配: 1.0
    if answer_str == ground_truth:
        return 1.0

    # 包含正确答案: 0.5
    if ground_truth in answer_str:
        return 0.5

    # 提取数字比较
    import re
    answer_numbers = re.findall(r'-?\d+\.?\d*', answer_str)
    gt_numbers = re.findall(r'-?\d+\.?\d*', ground_truth)

    if answer_numbers and gt_numbers:
        try:
            answer_val = float(answer_numbers[-1])
            gt_val = float(gt_numbers[-1])
            error_rate = abs(answer_val - gt_val) / (abs(gt_val) + 1e-6)

            # 根据误差率给分
            if error_rate < 0.01:
                return 1.0  # < 1% 误差
            elif error_rate < 0.1:
                return 0.7  # < 10% 误差
            elif error_rate < 0.5:
                return 0.3  # < 50% 误差
            else:
                return 0.1  # 有尝试但错误较大
        except:
            pass

    # 至少有输出: 0.1
    return 0.1 if answer_str else 0.0


def compute_reward_with_llm(answer: Any, task: dict, llm_evaluator=None) -> float:
    """
    示例 4: 使用 LLM 作为评估器

    适用于开放式任务，难以用规则判断正确性。

    Args:
        answer: Agent 的输出
        task: 任务字典
        llm_evaluator: LLM 评估器（可选）

    Returns:
        LLM 评分（0.0 到 1.0）
    """
    if llm_evaluator is None:
        # 如果没有 LLM 评估器，fallback 到简单匹配
        return compute_reward_exact_match(answer, task)

    # 构建评估 prompt
    prompt = f"""
请评估以下答案的质量（0-10 分）：

任务: {task.get('question', task)}
正确答案: {task.get('result', 'N/A')}
Agent 回答: {answer}

评分标准:
- 10 分: 完全正确
- 7-9 分: 基本正确，有小瑕疵
- 4-6 分: 部分正确
- 1-3 分: 大部分错误
- 0 分: 完全错误

请只输出 0-10 的整数分数，不要其他内容。
"""

    try:
        # 调用 LLM 评估
        response = llm_evaluator(prompt)
        score = int(response.strip())
        return max(0.0, min(1.0, score / 10.0))
    except:
        # LLM 评估失败，fallback
        return compute_reward_exact_match(answer, task)


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    # 测试数据
    test_tasks = [
        {"question": "计算 5 + 3", "result": "8"},
        {"question": "计算 12 * 4", "result": "48"},
        {"question": "计算 sqrt(64)", "result": "8"},
    ]

    test_answers = [
        "8",
        "答案是 48",
        "结果: 8.0",
    ]

    print("="*60)
    print("Reward Functions 测试")
    print("="*60 + "\n")

    for task, answer in zip(test_tasks, test_answers):
        print(f"任务: {task['question']}")
        print(f"答案: {answer}")
        print(f"Ground Truth: {task['result']}")

        # 测试不同的 reward 函数
        r1 = compute_reward_exact_match(answer, task)
        r2 = compute_reward_math(answer, task)
        r3 = compute_reward_partial_credit(answer, task)

        print(f"  - Exact Match: {r1:.2f}")
        print(f"  - Math: {r2:.2f}")
        print(f"  - Partial Credit: {r3:.2f}")
        print()

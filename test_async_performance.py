"""
测试树状 rollout 的异步性能

对比场景:
1. 短路径 (1 step) vs 长路径 (max_steps)
2. 多个长路径 (检查是否并行)
"""
import asyncio
import time
from tree_agent import tree_training_rollout_async, TreeAgent
from smolagents import LiteLLMModel
import os
from dotenv import load_dotenv

load_dotenv()


async def test_async_speedup():
    """
    测试异步加速效果

    场景 1: 一个短任务 + 一个长任务
    - 预期: 短任务应该很快完成，不等待长任务

    场景 2: 两个长任务
    - 预期: 应该并行执行（总时间 < 串行时间）
    """
    model = LiteLLMModel(
        model_id="deepseek/deepseek-chat",
        api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("deepseek"),
        api_base="https://api.deepseek.com",
    )

    # 场景 1: 短任务 (应该快速完成)
    print("=" * 60)
    print("场景 1: 短任务 (max_steps=1)")
    print("=" * 60)

    short_agent = TreeAgent(
        tools=[],
        model=model,
        max_steps=1,
        verbosity_level=0,
    )

    start = time.time()
    results = await tree_training_rollout_async(
        main_agent=short_agent,
        task="计算 1+1",
        resources=None,
        rollout=None,
        enable_step_level_branching=False,  # 关闭 step 级别分支，减少复杂度
    )
    short_time = time.time() - start

    print(f"\n✅ 短任务完成时间: {short_time:.2f}s")
    print(f"   分支数: {len(results)}")

    # 场景 2: 长任务 (检查是否有空炮时间)
    print("\n" + "=" * 60)
    print("场景 2: 长任务 with sub-agent branching (max_steps=3)")
    print("=" * 60)

    sub_agent = TreeAgent(
        tools=[],
        model=model,
        max_steps=2,
        additional_authorized_imports=["sympy"],
        name="sympy_agent",
        description="使用 sympy 进行符号计算",
        verbosity_level=0,
    )

    long_agent = TreeAgent(
        tools=[],
        model=model,
        managed_agents=[sub_agent],
        max_steps=4,
        instructions="将问题拆分成子步骤",
        verbosity_level=0,
    )

    start = time.time()
    results = await tree_training_rollout_async(
        main_agent=long_agent,
        task="已知抛物线C : y^2 = 2px过点p(1,1).过点(0,1/2)作直线l与抛物线C交于不同的两点M,N,过点M作x轴的垂线分别与直线OP, ON交于点A,B,其中O为原点。\n(1)求抛物线C的方程,并求其焦点坐标和准线方程;\n(2)求证:A为线段BM的中点。",
        resources=None,
        rollout=None,
        enable_step_level_branching=True,  # 启用分支
    )
    long_time = time.time() - start

    print(f"\n✅ 长任务完成时间: {long_time:.2f}s")
    print(f"   分支数: {len(results)}")
    

    # 分析每个分支的完成时间（从 timing 元数据）
    print("\n分支详情:")
    for idx, result in enumerate(results):
        metadata = result.get("metadata", {})
        total_steps = metadata.get("total_steps", 0)
        print(f"  分支 {idx}: {total_steps} steps")

    # 场景 3: 对比 enable_step_level_branching 的影响
    print("\n" + "=" * 60)
    print("场景 3: 关闭 step-level branching (只有 sub-agent 分支)")
    print("=" * 60)

    long_agent_2 = TreeAgent(
        tools=[],
        model=model,
        managed_agents=[sub_agent],
        max_steps=4,
        instructions="将问题拆分成子步骤",
        verbosity_level=0,
    )

    start = time.time()
    results_no_branch = await tree_training_rollout_async(
        main_agent=long_agent_2,
        task="已知抛物线C : y^2 = 2px过点p(1,1).过点(0,1/2)作直线l与抛物线C交于不同的两点M,N,过点M作x轴的垂线分别与直线OP, ON交于点A,B,其中O为原点。\n(1)求抛物线C的方程,并求其焦点坐标和准线方程;\n(2)求证:A为线段BM的中点。",
        resources=None,
        rollout=None,
        enable_step_level_branching=False,  # 关闭额外分支
    )
    no_branch_time = time.time() - start

    print(f"\n✅ 无额外分支时间: {no_branch_time:.2f}s")
    print(f"   分支数: {len(results_no_branch)}")
    print("\n分支详情:")
    for idx, result in enumerate(results_no_branch):
        metadata = result.get("metadata", {})
        total_steps = metadata.get("total_steps", 0)
        print(f"  分支 {idx}: {total_steps} steps")
    # 4对比原始code agent
    code_agent = TreeAgent(
        tools=[],
        model=model,
        managed_agents=[sub_agent],
        max_steps=4,
        instructions="将问题拆分成子步骤",
        verbosity_level=0,
    )

    start = time.time()
    results_code = code_agent.run(
        task="已知抛物线C : y^2 = 2px过点p(1,1).过点(0,1/2)作直线l与抛物线C交于不同的两点M,N,过点M作x轴的垂线分别与直线OP, ON交于点A,B,其中O为原点。\n(1)求抛物线C的方程,并求其焦点坐标和准线方程;\n(2)求证:A为线段BM的中点。",
    )
    code_time = time.time() - start

    print(f"\n✅ 原始code agent时间: {code_time:.2f}s")
    print(f"   分支数: {len(code_agent.memory.steps)}")
    # print(len(code_agent.memory))
    # 性能总结
    print("\n" + "=" * 60)
    print("性能总结")
    print("=" * 60)
    print(f"短任务 (1 step):          {short_time:.2f}s")
    print(f"长任务 (3 steps, 分支):    {long_time:.2f}s")
    print(f"长任务 (3 steps, 无分支):  {no_branch_time:.2f}s")
    print(f"原始 code agent:          {code_time:.2f}s")
    if long_time > 0:
        overhead = (long_time - no_branch_time) / no_branch_time * 100
        print(f"\n分支开销: {overhead:+.1f}%")


if __name__ == "__main__":
    asyncio.run(test_async_speedup())

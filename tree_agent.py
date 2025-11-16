### copyform smolagents/code_agent.py ###
import importlib
import json
import os
import tempfile
import textwrap
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Type, TypeAlias, TypedDict, Union
import uuid

import yaml
from huggingface_hub import create_repo, metadata_update, snapshot_download, upload_folder
from jinja2 import StrictUndefined, Template
from rich.console import Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

import copy
import asyncio
from dotenv import load_dotenv
load_dotenv()
from smolagents import LiteLLMModel

if TYPE_CHECKING:
    import PIL.Image

from smolagents.agent_types import AgentAudio, AgentImage, handle_agent_output_types
from smolagents.default_tools import TOOL_MAPPING, FinalAnswerTool
from smolagents.local_python_executor import BASE_BUILTIN_MODULES, LocalPythonExecutor, PythonExecutor, fix_final_answer_code
from smolagents.memory import (
    ActionStep,
    AgentMemory,
    CallbackRegistry,
    FinalAnswerStep,
    MemoryStep,
    PlanningStep,
    SystemPromptStep,
    TaskStep,
    Timing,
    TokenUsage,
    ToolCall,
)
from smolagents.models import (
    CODEAGENT_RESPONSE_FORMAT,
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    MessageRole,
    Model,
    agglomerate_stream_deltas,
    parse_json_if_needed,
)
from smolagents.monitoring import (
    YELLOW_HEX,
    AgentLogger,
    LogLevel,
    Monitor,
)
from smolagents.remote_executors import DockerExecutor, E2BExecutor, ModalExecutor, WasmExecutor
from smolagents.tools import BaseTool, Tool, validate_tool_arguments
from smolagents.utils import (
    AgentError,
    AgentExecutionError,
    AgentGenerationError,
    AgentMaxStepsError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
    create_agent_gradio_app_template,
    extract_code_from_text,
    is_valid_name,
    make_init_file,
    parse_code_blobs,
    truncate_content,
)


logger = getLogger(__name__)


def populate_template(template: str, variables: dict[str, Any]) -> str:
    compiled_template = Template(template, undefined=StrictUndefined)
    try:
        return compiled_template.render(**variables)
    except Exception as e:
        raise Exception(f"Error during jinja template rendering: {type(e).__name__}: {e}")


@dataclass
class ActionOutput:
    output: Any
    is_final_answer: bool


@dataclass
class ToolOutput:
    id: str
    output: Any
    is_final_answer: bool
    observation: str
    tool_call: ToolCall


class PlanningPromptTemplate(TypedDict):
    """
    Prompt templates for the planning step.

    Args:
        plan (`str`): Initial plan prompt.
        update_plan_pre_messages (`str`): Update plan pre-messages prompt.
        update_plan_post_messages (`str`): Update plan post-messages prompt.
    """

    initial_plan: str
    update_plan_pre_messages: str
    update_plan_post_messages: str


class ManagedAgentPromptTemplate(TypedDict):
    """
    Prompt templates for the managed agent.

    Args:
        task (`str`): Task prompt.
        report (`str`): Report prompt.
    """

    task: str
    report: str


class FinalAnswerPromptTemplate(TypedDict):
    """
    Prompt templates for the final answer.

    Args:
        pre_messages (`str`): Pre-messages prompt.
        post_messages (`str`): Post-messages prompt.
    """

    pre_messages: str
    post_messages: str


class PromptTemplates(TypedDict):
    """
    Prompt templates for the agent.

    Args:
        system_prompt (`str`): System prompt.
        planning ([`~agents.PlanningPromptTemplate`]): Planning prompt templates.
        managed_agent ([`~agents.ManagedAgentPromptTemplate`]): Managed agent prompt templates.
        final_answer ([`~agents.FinalAnswerPromptTemplate`]): Final answer prompt templates.
    """

    system_prompt: str
    planning: PlanningPromptTemplate
    managed_agent: ManagedAgentPromptTemplate
    final_answer: FinalAnswerPromptTemplate


EMPTY_PROMPT_TEMPLATES = PromptTemplates(
    system_prompt="",
    planning=PlanningPromptTemplate(
        initial_plan="",
        update_plan_pre_messages="",
        update_plan_post_messages="",
    ),
    managed_agent=ManagedAgentPromptTemplate(task="", report=""),
    final_answer=FinalAnswerPromptTemplate(pre_messages="", post_messages=""),
)


@dataclass
class RunResult:
    """Holds extended information about an agent run.

    Attributes:
        output (Any | None): The final output of the agent run, if available.
        state (Literal["success", "max_steps_error"]): The final state of the agent after the run.
        steps (list[dict]): The agent's memory, as a list of steps.
        token_usage (TokenUsage | None): Count of tokens used during the run.
        timing (Timing): Timing details of the agent run: start time, end time, duration.
        messages (list[dict]): The agent's memory, as a list of messages.
            <Deprecated version="1.22.0">
            Parameter 'messages' is deprecated and will be removed in version 1.25. Please use 'steps' instead.
            </Deprecated>
    """

    output: Any | None
    state: Literal["success", "max_steps_error"]
    steps: list[dict]
    token_usage: TokenUsage | None
    timing: Timing

    def __init__(self, output=None, state=None, steps=None, token_usage=None, timing=None, messages=None):
        # Handle deprecated 'messages' parameter
        if messages is not None:
            if steps is not None:
                raise ValueError("Cannot specify both 'messages' and 'steps' parameters. Use 'steps' instead.")
            warnings.warn(
                "Parameter 'messages' is deprecated and will be removed in version 1.25. Please use 'steps' instead.",
                FutureWarning,
                stacklevel=2,
            )
            steps = messages

        # Initialize with dataclass fields
        self.output = output
        self.state = state
        self.steps = steps
        self.token_usage = token_usage
        self.timing = timing

    @property
    def messages(self):
        """Backward compatibility property that returns steps."""
        warnings.warn(
            "Parameter 'messages' is deprecated and will be removed in version 1.25. Please use 'steps' instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.steps

    def dict(self):
        return {
            "output": self.output,
            "state": self.state,
            "steps": self.steps,
            "token_usage": self.token_usage.dict() if self.token_usage is not None else None,
            "timing": self.timing.dict(),
        }


StreamEvent: TypeAlias = Union[
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    ActionOutput,
    ToolCall,
    ToolOutput,
    PlanningStep,
    ActionStep,
    FinalAnswerStep,
]


### Custom TreeAgent class, inherited from CodeAgent ###
from smolagents import CodeAgent

class TreeAgent(CodeAgent):

    # 为了实现树状结构的agent，需要拆开_step_stream函数，以便在外部控制流程
    # 这里应该只实现 agent_level
    # 默认需要 VLLM 引擎？

    def __init__(self, *args, enable_vllm_token_ids: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        # 用于存储每个 step 的 sub agent memories
        # 格式: {step_number: {agent_name: {"memory": AgentMemory, "messages": list, "steps": list}}}
        self._sub_agent_memories = {}

        # 树结构追踪: 父子关系
        self._parent_agent: Optional['TreeAgent'] = None  # 父 agent (分支来源)
        self._branch_point_step: Optional[int] = None     # 从父 agent 的哪个 step 分支出来的
        self._agent_id: str = str(uuid.uuid4())           # 唯一标识

        # vLLM token ID 支持
        self.enable_vllm_token_ids = enable_vllm_token_ids

    def _generate_model_output(self, memory_step: ActionStep) -> ActionStep:
        memory_step.model_input_messages = self.write_memory_to_messages()
        
        input_messages = memory_step.model_input_messages
        ### Generate model output ###
        stop_sequences = ["Observation:", "Calling tools:"]
        if self.code_block_tags[1] not in self.code_block_tags[0]:
            # If the closing tag is contained in the opening tag, adding it as a stop sequence would cut short any code generation
            stop_sequences.append(self.code_block_tags[1])
        try:
            additional_args: dict[str, Any] = {}
            if self._use_structured_outputs_internally:
                additional_args["response_format"] = CODEAGENT_RESPONSE_FORMAT
            # 添加 return_token_ids 参数 (用于 vLLM)
            if self.enable_vllm_token_ids:
                additional_args["return_token_ids"] = True
            chat_message: ChatMessage = self.model.generate(
                input_messages,
                stop_sequences=stop_sequences,
                **additional_args,
            )
            memory_step.model_output_message = chat_message
            output_text = chat_message.content

            # 捕获 token_ids (从 raw response 中提取，vLLM v0.10.2+ 格式)
            if chat_message.raw is not None:
                # prompt_token_ids: 输入部分的 token IDs (经过 chat 模板处理后)
                if hasattr(chat_message.raw, 'prompt_token_ids'):
                    memory_step.prompt_token_ids = chat_message.raw.prompt_token_ids
                # token_ids: 生成部分的 token IDs (位于 choices 中)
                if hasattr(chat_message.raw, 'choices') and chat_message.raw.choices:
                    choice = chat_message.raw.choices[0] if isinstance(chat_message.raw.choices, list) else chat_message.raw.choices
                    if hasattr(choice, 'token_ids'):
                        memory_step.response_token_ids = choice.token_ids

            self.logger.log_markdown(
                content=output_text or "",
                title="Output message of the LLM:",
                level=LogLevel.DEBUG,
            )

            if not self._use_structured_outputs_internally:
                # This adds the end code sequence (i.e. the closing code block tag) to the history.
                # This will nudge subsequent LLM calls to finish with this end code sequence, thus efficiently stopping generation.
                if output_text and not output_text.strip().endswith(self.code_block_tags[1]):
                    output_text += self.code_block_tags[1]
                    memory_step.model_output_message.content = output_text

            memory_step.token_usage = chat_message.token_usage
            memory_step.model_output = output_text
        except Exception as e:
            raise AgentGenerationError(f"Error in generating model output:\n{e}", self.logger) from e

        return memory_step

    def _parse_output(self, memory_step: ActionStep) -> ActionStep:
        
        ### Parse output ###
        try:
            if self._use_structured_outputs_internally:
                code_action = json.loads(memory_step.model_output)["code"]
                code_action = extract_code_from_text(code_action, self.code_block_tags) or code_action
            else:
                code_action = parse_code_blobs(memory_step.model_output, self.code_block_tags)
            code_action = fix_final_answer_code(code_action)
            memory_step.code_action = code_action
        except Exception as e:
            error_msg = f"Error in code parsing:\n{e}\nMake sure to provide correct code blobs."
            raise AgentParsingError(error_msg, self.logger)

        tool_call = ToolCall(
            name="python_interpreter",
            arguments=code_action,
            id=f"call_{len(self.memory.steps)}",
        )
        memory_step.tool_calls = [tool_call]

        return memory_step

    def _find_sub_agent_calls(self, memory_step: ActionStep) -> bool:
        """
        use AST to find sub-agent calls in the code action
        """
        import ast

        code_action = memory_step.code_action
        try:
            tree = ast.parse(code_action.strip())
        except Exception:
            return False
        
        known_sub_agents = set(self.managed_agents.keys())

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_name = node.func.id
                    if called_name in known_sub_agents:
                        return True

        return False

    def _has_final_answer_call(self, memory_step: ActionStep) -> bool:
        """
        use AST to detect if code contains final_answer() function call
        """
        import ast

        code_action = memory_step.code_action
        try:
            tree = ast.parse(code_action.strip())
        except Exception:
            return False

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "final_answer":
                    return True

        return False

    def _execute_action(self, memory_step: ActionStep) -> Generator[ChatMessageStreamDelta | ToolCall | ToolOutput | ActionOutput]:
        ### Execute action ###
        self.logger.log_code(title="Executing parsed code:", content=memory_step.code_action, level=LogLevel.INFO)
        try:
            code_output = self.python_executor(memory_step.code_action)
            execution_outputs_console = []
            if len(code_output.logs) > 0:
                execution_outputs_console += [
                    Text("Execution logs:", style="bold"),
                    Text(code_output.logs),
                ]
            observation = "Execution logs:\n" + code_output.logs
        except Exception as e:
            if hasattr(self.python_executor, "state") and "_print_outputs" in self.python_executor.state:
                execution_logs = str(self.python_executor.state["_print_outputs"])
                if len(execution_logs) > 0:
                    execution_outputs_console = [
                        Text("Execution logs:", style="bold"),
                        Text(execution_logs),
                    ]
                    memory_step.observations = "Execution logs:\n" + execution_logs
                    self.logger.log(Group(*execution_outputs_console), level=LogLevel.INFO)
            error_msg = str(e)
            if "Import of " in error_msg and " is not allowed" in error_msg:
                self.logger.log(
                    "[bold red]Warning to user: Code execution failed due to an unauthorized import - Consider passing said import under `additional_authorized_imports` when initializing your CodeAgent.",
                    level=LogLevel.INFO,
                )
            raise AgentExecutionError(error_msg, self.logger)

        truncated_output = truncate_content(str(code_output.output))
        observation += "Last output from code snippet:\n" + truncated_output
        memory_step.observations = observation

        if not code_output.is_final_answer:
            execution_outputs_console += [
                Text(
                    f"Out: {truncated_output}",
                ),
            ]
        self.logger.log(Group(*execution_outputs_console), level=LogLevel.INFO)
        memory_step.action_output = code_output.output
        yield ActionOutput(output=code_output.output, is_final_answer=code_output.is_final_answer)

    

    def _step_stream(
        self, memory_step: ActionStep
    ) -> Generator[ChatMessageStreamDelta | ToolCall | ToolOutput | ActionOutput]:
        """
        Perform one step in the ReAct framework: the agent thinks, acts, and observes the result.
        Yields ChatMessageStreamDelta during the run if streaming is enabled.
        At the end, yields either None if the step is not final, or the final answer.
        """
        memory_messages = self.write_memory_to_messages()

        input_messages = memory_messages.copy()
        ### Generate model output ###
        memory_step.model_input_messages = input_messages
        stop_sequences = ["Observation:", "Calling tools:"]
        if self.code_block_tags[1] not in self.code_block_tags[0]:
            # If the closing tag is contained in the opening tag, adding it as a stop sequence would cut short any code generation
            stop_sequences.append(self.code_block_tags[1])
        try:
            additional_args: dict[str, Any] = {}
            if self._use_structured_outputs_internally:
                additional_args["response_format"] = CODEAGENT_RESPONSE_FORMAT
            if self.stream_outputs:
                output_stream = self.model.generate_stream(
                    input_messages,
                    stop_sequences=stop_sequences,
                    **additional_args,
                )
                chat_message_stream_deltas: list[ChatMessageStreamDelta] = []
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in output_stream:
                        chat_message_stream_deltas.append(event)
                        live.update(
                            Markdown(agglomerate_stream_deltas(chat_message_stream_deltas).render_as_markdown())
                        )
                        yield event
                chat_message = agglomerate_stream_deltas(chat_message_stream_deltas)
                memory_step.model_output_message = chat_message
                output_text = chat_message.content
            else:
                chat_message: ChatMessage = self.model.generate(
                    input_messages,
                    stop_sequences=stop_sequences,
                    **additional_args,
                )
                memory_step.model_output_message = chat_message
                output_text = chat_message.content
                self.logger.log_markdown(
                    content=output_text or "",
                    title="Output message of the LLM:",
                    level=LogLevel.DEBUG,
                )

            if not self._use_structured_outputs_internally:
                # This adds the end code sequence (i.e. the closing code block tag) to the history.
                # This will nudge subsequent LLM calls to finish with this end code sequence, thus efficiently stopping generation.
                if output_text and not output_text.strip().endswith(self.code_block_tags[1]):
                    output_text += self.code_block_tags[1]
                    memory_step.model_output_message.content = output_text

            memory_step.token_usage = chat_message.token_usage
            memory_step.model_output = output_text

            # 捕获 token_ids (从 raw response 中提取，vLLM v0.10.2+ 格式)
            if chat_message.raw is not None:
                # prompt_token_ids: 输入部分的 token IDs (经过 chat 模板处理后)
                if hasattr(chat_message.raw, 'prompt_token_ids'):
                    memory_step.prompt_token_ids = chat_message.raw.prompt_token_ids
                # token_ids: 生成部分的 token IDs (位于 choices 中)
                if hasattr(chat_message.raw, 'choices') and chat_message.raw.choices:
                    choice = chat_message.raw.choices[0] if isinstance(chat_message.raw.choices, list) else chat_message.raw.choices
                    if hasattr(choice, 'token_ids'):
                        memory_step.response_token_ids = choice.token_ids

        except Exception as e:
            raise AgentGenerationError(f"Error in generating model output:\n{e}", self.logger) from e

        ### Parse output ###
        try:
            if self._use_structured_outputs_internally:
                code_action = json.loads(output_text)["code"]
                code_action = extract_code_from_text(code_action, self.code_block_tags) or code_action
            else:
                code_action = parse_code_blobs(output_text, self.code_block_tags)
            code_action = fix_final_answer_code(code_action)
            memory_step.code_action = code_action
        except Exception as e:
            error_msg = f"Error in code parsing:\n{e}\nMake sure to provide correct code blobs."
            raise AgentParsingError(error_msg, self.logger)

        tool_call = ToolCall(
            name="python_interpreter",
            arguments=code_action,
            id=f"call_{len(self.memory.steps)}",
        )
        yield tool_call
        memory_step.tool_calls = [tool_call]

        ### Execute action ###
        self.logger.log_code(title="Executing parsed code:", content=code_action, level=LogLevel.INFO)
        try:
            code_output = self.python_executor(code_action)
            execution_outputs_console = []
            if len(code_output.logs) > 0:
                execution_outputs_console += [
                    Text("Execution logs:", style="bold"),
                    Text(code_output.logs),
                ]
            observation = "Execution logs:\n" + code_output.logs
        except Exception as e:
            if hasattr(self.python_executor, "state") and "_print_outputs" in self.python_executor.state:
                execution_logs = str(self.python_executor.state["_print_outputs"])
                if len(execution_logs) > 0:
                    execution_outputs_console = [
                        Text("Execution logs:", style="bold"),
                        Text(execution_logs),
                    ]
                    memory_step.observations = "Execution logs:\n" + execution_logs
                    self.logger.log(Group(*execution_outputs_console), level=LogLevel.INFO)
            error_msg = str(e)
            if "Import of " in error_msg and " is not allowed" in error_msg:
                self.logger.log(
                    "[bold red]Warning to user: Code execution failed due to an unauthorized import - Consider passing said import under `additional_authorized_imports` when initializing your CodeAgent.",
                    level=LogLevel.INFO,
                )
            raise AgentExecutionError(error_msg, self.logger)

        truncated_output = truncate_content(str(code_output.output))
        observation += "Last output from code snippet:\n" + truncated_output
        memory_step.observations = observation

        if not code_output.is_final_answer:
            execution_outputs_console += [
                Text(
                    f"Out: {truncated_output}",
                ),
            ]
        self.logger.log(Group(*execution_outputs_console), level=LogLevel.INFO)
        memory_step.action_output = code_output.output
        yield ActionOutput(output=code_output.output, is_final_answer=code_output.is_final_answer)

    def write_memory_to_messages(self, summary_mode: bool = False) -> list[ChatMessage]:
        messages = self.memory.system_prompt.to_messages(summary_mode=summary_mode)
        for step in self.memory.steps:
            if isinstance(step, FinalAnswerStep):
                continue
            messages.extend(step.to_messages(summary_mode=summary_mode))
        return messages
    
    @classmethod
    def from_dict(cls, agent_dict: dict[str, Any], **kwargs) -> "MultiStepAgent":
        """Create agent from a dictionary representation.

        Args:
            agent_dict (`dict[str, Any]`): Dictionary representation of the agent.
            **kwargs: Additional keyword arguments that will override agent_dict values.

        Returns:
            `MultiStepAgent`: Instance of the agent class.
        """

        ### CodeAgent-specific loading ###

        # Add CodeAgent-specific parameters to kwargs
        code_agent_kwargs = {
            "additional_authorized_imports": agent_dict.get("authorized_imports"),
            "executor_type": agent_dict.get("executor_type"),
            "executor_kwargs": agent_dict.get("executor_kwargs"),
            "max_print_outputs_length": agent_dict.get("max_print_outputs_length"),
            "code_block_tags": agent_dict.get("code_block_tags"),
        }
        # Filter out None values
        code_agent_kwargs = {k: v for k, v in code_agent_kwargs.items() if v is not None}
        # Update with any additional kwargs
        code_agent_kwargs.update(kwargs)
        # Call the parent class's from_dict method
        
        ### MultiStepAgent-specific loading ###

        # Load model
        model_info = agent_dict["model"]
        model_class = getattr(importlib.import_module("smolagents.models"), model_info["class"])
        model = model_class.from_dict(model_info["data"])
        # Load tools
        tools = []
        for tool_info in agent_dict["tools"]:
            tools.append(Tool.from_code(tool_info["code"]))
        # Load managed agents
        managed_agents = []
        for managed_agent_dict in agent_dict["managed_agents"]:
            agent_class = getattr(importlib.import_module("smolagents.agents"), managed_agent_dict["class"])
            managed_agent = agent_class.from_dict(managed_agent_dict)
            managed_agents.append(managed_agent)
        # Extract base agent parameters
        agent_args = {
            "model": model,
            "tools": tools,
            "managed_agents": managed_agents,
            "prompt_templates": agent_dict.get("prompt_templates"),
            "max_steps": agent_dict.get("max_steps"),
            "verbosity_level": agent_dict.get("verbosity_level"),
            "planning_interval": agent_dict.get("planning_interval"),
            "name": agent_dict.get("name"),
            "description": agent_dict.get("description"),
        }
        # Filter out None values to use defaults from __init__
        agent_args = {k: v for k, v in agent_args.items() if v is not None}
        # Update with any additional kwargs
        agent_args.update(code_agent_kwargs)
        agent_args.update(kwargs)
        # Create agent instance
        return cls(**agent_args)
    
import smolagents.agents as _smol_agents_module
setattr(_smol_agents_module, "TreeAgent", TreeAgent)

async def tree_training_rollout_async(
        main_agent: TreeAgent,
        compute_reward: Callable[[Any, Any], float],
        task: Any,
        resources:  None,
        rollout: Any,
        temperature: float = 1.0,
        enable_step_level_branching: bool = False,
        tokenizer: Any = None,
        min_reward_threshold: float = 0.0,
    ) -> Any:
    # This is a case specific training rollout function for TreeAgent 
    # 兼容以前的实现
    if main_agent is None:
        model = LiteLLMModel(
            model_id="deepseek/deepseek-chat",
            api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("deepseek"),
            api_base="https://api.deepseek.com",
        )

        sub_agent = TreeAgent(
            tools= [],
            model=model,
            max_steps=3,
            stream_outputs=True,
            additional_authorized_imports= ["sympy"],
            name = "sympy_agent",
            description = "能使用 sympy 库进行精确的符号计算，调用它来解决数学计算相关的子问题",
            instructions="快速完成数学计算相关的子任务",
            verbosity_level=0,
        )
        main_agent = TreeAgent(
            tools= [],
            model=model,
            managed_agents=[sub_agent],
            max_steps=2,
            stream_outputs=True,
            instructions= "你作为planner,将问题拆分成子步骤,对于细粒度问题分配给子代理来解决",
            verbosity_level=0,
        )  
    agent_dict = main_agent.to_dict()

    # print(agent_dict)
    # clone = agent_copy(main_agent.model, agent_dict, main_agent.memory, main_agent.state)
    # assert agent_dict is None
    ### init ###
    additional_args = None
    main_agent.task = task
    main_agent.memory.system_prompt = SystemPromptStep(system_prompt=main_agent.system_prompt)
    if additional_args:
            main_agent.state.update(additional_args)
            main_agent.task += f"""
You have been provided with these additional arguments, that you can access directly using the keys as variables:
{str(additional_args)}."""
    main_agent.memory.steps.append(TaskStep(task=main_agent.task))
    main_agent.python_executor.send_variables(variables=main_agent.state)
    main_agent.python_executor.send_tools({**main_agent.tools, **main_agent.managed_agents})
    ### main loop - 完全异步的树遍历 (每个分支独立运行) ###
    max_step = main_agent.max_steps
    tree_node_counter = [0]  # 使用 list 以便在嵌套函数中修改
    finished_agents: list[TreeAgent] = []
    pending_tasks = []  # 存储所有正在运行的分支 tasks

    async def run_single_branch(agent: TreeAgent, start_step: int = 1):
        """
        异步运行单个分支直到完成或达到 max_steps

        每个分支完全独立运行，不等待其他分支
        当遇到分叉点时，会递归启动新的分支 tasks
        """
        branch_id = agent._agent_id[:8]
        branch_start_time = time.time()
        print(f"[{branch_start_time:.2f}] 🚀 分支 {branch_id} 启动 (step {start_step})")

        step_number = start_step

        while step_number <= max_step:
            # 运行单步
            branch_results = await _training_rollout_async_stream(
                agent,
                step_number,
                agent_dict,
                tree_node_counter=tree_node_counter,
                enable_step_level_branching=enable_step_level_branching,
            )

            # 处理分支结果
            found_final = False
            new_branches = []

            for branch_agent, is_final in branch_results:
                if is_final:
                    # 第一个到达终点的分支完成，其他分支也标记为 final
                    finished_agents.append(branch_agent)
                    found_final = True
                else:
                    new_branches.append(branch_agent)

            # 如果到达终点，结束当前分支
            if found_final:
                # 注意: 如果 branch_results 有多个结果，部分可能未完成
                # 这些未完成的分支会在 new_branches 中
                break

            # 如果产生了多个新分支，启动子任务
            if len(new_branches) > 1:
                # 第一个分支继续当前 task
                agent = new_branches[0]

                # 其他分支启动新的独立 tasks
                for branch_agent in new_branches[1:]:
                    branch_task = asyncio.create_task(
                        run_single_branch(branch_agent, start_step=step_number + 1)
                    )
                    pending_tasks.append(branch_task)

            elif len(new_branches) == 1:
                # 只有一个分支，继续运行
                agent = new_branches[0]
            else:
                # 没有新分支（异常情况），结束
                break

            step_number += 1

        # 处理超时的分支（达到 max_steps 但未完成）
        if step_number > max_step and agent:
            agent._handle_max_steps_reached(task)
            if agent.memory.steps:
                last_step = agent.memory.steps[-1]
                last_step.is_final_answer = True
                if last_step.action_output and not last_step.observations:
                    last_step.observations = str(last_step.action_output)
            finished_agents.append(agent)

        branch_end_time = time.time()
        print(f"[{branch_end_time:.2f}] ✅ 分支 {branch_id} 完成 (耗时 {branch_end_time - branch_start_time:.2f}s)")

    # 启动初始分支
    initial_task = asyncio.create_task(run_single_branch(main_agent))
    pending_tasks.append(initial_task)

    # 等待所有分支完成
    await asyncio.gather(*pending_tasks, return_exceptions=True)

    ### output ###
    # 为每个 finished agent 构建完整的轨迹数据
    all_results = []

    for idx, agent in enumerate(finished_agents):
        # 1. 计算 final_reward (从最后一步的输出)
        final_reward = 0.0
        if agent.memory.steps:
            last_step = agent.memory.steps[-1]
            if hasattr(last_step, 'action_output') and last_step.action_output:
                final_reward = compute_reward(last_step.action_output, task)

        # 2. 构建结果字典 (先不构建 triplets,等 reward 回传后再构建)
        result = {
            "agent": agent,  # 保留 agent 对象用于调试
            "final_reward": final_reward,
            "metadata": {
                "branch_index": idx,
                "total_branches": len(finished_agents),
                "has_sub_agents": len(agent._sub_agent_memories) > 0,
                "sub_agent_calls": list(agent._sub_agent_memories.keys()),
                "total_steps": len(agent.memory.steps)
            }
        }
        all_results.append(result)

    # 3. 树内 reward 回传并标记剪枝 (新增)
    shared_map = identify_shared_nodes(all_results)
    backpropagate_tree_rewards(all_results, shared_map, min_reward_threshold)

    # 4. 构建 triplets (在 reward 回传之后)
    for result in all_results:
        triplets = build_triplets_from_agent(result["agent"], tokenizer=tokenizer)
        result["triplets"] = triplets
        result.pop("agent")  # 移除 agent 对象，减小内存占用

    # 返回所有分支的结果
    return all_results


async def _training_rollout_async_stream(
        agent: TreeAgent,
        step_number: int,
        agent_dict: dict[str, Any],
        tree_node_counter: list[int],
        enable_step_level_branching: bool = False,
    ) -> Any:
    ### init ####
    old_memory = agent.memory
    old_state = agent.state

    now_step = ActionStep(
        step_number=step_number,
        timing=Timing(start_time=time.time()),
        observations_images=None,
    )
    # 为这个新生成的 step 分配 tree_node_id
    now_step.tree_node_id = tree_node_counter[0]
    tree_node_counter[0] += 1

    # 使用 asyncio.to_thread 使 LLM 调用异步化，避免阻塞 event loop
    llm_start = time.time()
    now_step = await asyncio.to_thread(agent._generate_model_output, now_step)
    llm_time = time.time() - llm_start
    print(f"  └─ LLM 调用耗时: {llm_time:.2f}s (step {step_number})")

    # 解析输出，捕获解析错误
    try:
        now_step = agent._parse_output(now_step)
    except AgentGenerationError as e:
        # 生成错误是实现问题，直接抛出
        raise e
    except AgentError as e:
        # 解析错误（如 AgentParsingError）记录到 step，继续执行
        now_step.error = e

    branch_agents: list[TreeAgent] = [agent]

    ### branching ###
    # 如果代码中包含 final_answer() 调用,说明这是最终答案,不需要分支
    has_final_answer = agent._has_final_answer_call(now_step)
    has_sub_call = agent._find_sub_agent_calls(now_step)

    # 如果有 sub agent 调用,保存调用前的 memory 状态
    before_sub_memories = {}
    if has_sub_call and agent.managed_agents:
        for name, sub_agent in agent.managed_agents.items():
            before_sub_memories[name] = len(sub_agent.memory.steps)

    if not has_final_answer and (enable_step_level_branching or has_sub_call):
        cloned_agent = agent_copy(agent.model, agent_dict, old_memory, old_state)
        # 设置父子关系
        cloned_agent._parent_agent = agent
        cloned_agent._branch_point_step = step_number
        branch_agents.append(cloned_agent)

    async def _run_branch(branch_agent: TreeAgent, branch_idx: int) -> tuple[list[StreamEvent], bool]:
        branch_step = copy.deepcopy(now_step)

        # 如果是 sub-agent 调用 且 不是第一个分支，分配新的 tree_node_id
        # 因为不同分支可能执行不同的 sub-agent 代码，产生不同结果
        if has_sub_call and branch_idx > 0:
            branch_step.tree_node_id = tree_node_counter[0]
            tree_node_counter[0] += 1

        final_action: ActionOutput | None = None
        events: list[StreamEvent] = []
        is_final = False

        def _run_sync():
            nonlocal final_action
            for event in branch_agent._execute_action(branch_step):
                events.append(event)
                if isinstance(event, ActionOutput):
                    final_action = event

        try:
            await asyncio.to_thread(_run_sync)
        except AgentGenerationError as e:
            # 生成错误是实现问题，直接抛出
            raise e
        except AgentError as e:
            # 其他 AgentError（包括 AgentExecutionError, AgentParsingError 等）记录到 step
            branch_step.error = e

        branch_agent._finalize_step(branch_step)
        branch_agent.memory.steps.append(branch_step)

        # 执行完毕后,如果有 sub agent 调用,捕获新增的 memory
        if has_sub_call and branch_agent.managed_agents:
            if step_number not in branch_agent._sub_agent_memories:
                branch_agent._sub_agent_memories[step_number] = {}

            for name, sub_agent in branch_agent.managed_agents.items():
                before_len = before_sub_memories.get(name, 0)
                new_steps = sub_agent.memory.steps[before_len:]

                if new_steps:
                    # 保存完整轨迹
                    messages = sub_agent.write_memory_to_messages()

                    # 准备 token_ids (如果模型支持)
                    token_info = None
                    if hasattr(sub_agent.model, '_prepare_completion_kwargs'):
                        try:
                            prepared = sub_agent.model._prepare_completion_kwargs(messages)
                            token_info = prepared.get("messages", messages)
                        except Exception:
                            token_info = messages

                    # Create memo to avoid deepcopy issues with AgentError objects
                    memo = {
                        id(step.error): step.error
                        for step in new_steps
                        if getattr(step, "error", None) is not None
                    }
                    # Also add errors from full memory
                    for step in sub_agent.memory.steps:
                        if getattr(step, "error", None) is not None:
                            memo[id(step.error)] = step.error

                    # 为 sub-agent 的每个 step 分配 tree_node_id
                    # 使其成为树中的独立节点，参与 reward 回传
                    for sub_step in new_steps:
                        if isinstance(sub_step, ActionStep):
                            sub_step.tree_node_id = tree_node_counter[0]
                            sub_step.parent_tree_node_id = branch_step.tree_node_id
                            tree_node_counter[0] += 1

                    branch_agent._sub_agent_memories[step_number][name] = {
                        'steps': copy.deepcopy(new_steps, memo),
                        'full_memory': copy.deepcopy(sub_agent.memory, memo),
                        'messages': messages,
                        'token_info': token_info,
                    }

        # 标记是否为最终答案，但不追加 FinalAnswerStep
        if final_action and final_action.is_final_answer:
            if branch_agent.final_answer_checks:
                branch_agent._validate_final_answer(final_action.output)
            branch_step.is_final_answer = True
            is_final = True

        return events, is_final

    # 并行执行所有分支（不等待全部完成）
    # 返回 (agent, is_final) 列表
    tasks = [
        asyncio.create_task(_run_branch(branch_agent, idx))
        for idx, branch_agent in enumerate(branch_agents)
    ]

    # 使用 as_completed 逐个返回完成的分支，而不是等待全部完成
    # 但为了保持接口兼容，这里仍然用 gather
    # 如果要真正的流式返回，需要改 run_single_branch 的逻辑
    branch_results = await asyncio.gather(*tasks)

    return [(agent, is_final) for agent, (_, is_final) in zip(branch_agents, branch_results)]

def build_triplets_from_agent(agent: TreeAgent, tokenizer: Any = None) -> list:
    """
    从 agent 的 memory 和 sub_agent_memories 构建 Triplet 序列

    返回格式适配 Agent-Lightning:
    - 每个 Triplet 包含 prompt, response, reward
    - prompt/response 是字典，包含 token_ids (如果可用)

    Token IDs 获取方式说明:

    混合模式 (当前实现): API 优先 + 手动 tokenization 作为 fallback
        Priority 1: 从 API 响应提取 token IDs (vLLM with return_token_ids=True)
            - 优势: 避免 retokenization drift、与推理端完全一致
            - 要求: LLM API 支持返回 token IDs (如 vLLM v0.10.2+)

        Priority 2: 手动 tokenization (fallback)
            - 使用用户提供的 tokenizer 手动计算 token IDs
            - 优势: 通用性、不依赖特定 LLM 后端
            - 适用: 非 vLLM 后端或 API 不返回 token IDs 时

        Priority 3: 空列表 (无 token IDs 可用)
            - 当既没有 API token IDs 也没有 tokenizer 时
            - 训练时 VERL 会警告但不会失败

    为什么使用混合模式:
    1. 最佳实践: vLLM token IDs 避免 drift (vLLM blog post 推荐)
    2. 向后兼容: 保留 tokenizer 参数，支持非 vLLM 后端
    3. 树状结构: 手动构造 spans 表示 MCTS 树，不依赖 tracer
    4. 细粒度 reward: backpropagate_tree_rewards 在 triplet 生成前完成

    Args:
        agent: TreeAgent 实例
        tokenizer: Hugging Face tokenizer 实例，用于将 messages 转换为 token_ids
                  如果为 None，token_ids 将为空列表

    Returns:
        List of triplet dictionaries (not Pydantic models, for flexibility)
    """
    def get_token_ids_hybrid(
        step: ActionStep,
        messages: list,
        response_text: str,
        tokenizer: Any = None
    ) -> tuple[list, list]:
        """
        混合模式获取 token IDs:
        Priority 1: 从 step 属性提取 (API 返回)
        Priority 2: 手动 tokenization (tokenizer)
        Priority 3: 空列表

        Args:
            step: ActionStep，可能包含 prompt_token_ids/response_token_ids 属性
            messages: prompt messages (用于 fallback tokenization)
            response_text: response text (用于 fallback tokenization)
            tokenizer: Hugging Face tokenizer (可选)

        Returns:
            (prompt_token_ids, response_token_ids) tuple
        """
        # Priority 1: Try API-returned token IDs
        prompt_ids = getattr(step, 'prompt_token_ids', None)
        response_ids = getattr(step, 'response_token_ids', None)

        if prompt_ids is not None and response_ids is not None:
            # Handle vLLM's List[List[int]] format for response_token_ids
            if isinstance(response_ids, list) and response_ids and isinstance(response_ids[0], list):
                response_ids = response_ids[0]  # Take first choice
            return list(prompt_ids), list(response_ids)

        # Priority 2: Manual tokenization
        if tokenizer is not None:
            try:
                prompt_ids = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=False,
                    tokenize=True
                )
                response_ids = tokenizer.encode(response_text, add_special_tokens=False)
                return (
                    prompt_ids if isinstance(prompt_ids, list) else [],
                    response_ids if isinstance(response_ids, list) else []
                )
            except Exception:
                pass

        # Priority 3: Empty lists
        # Should RAISE
        raise ValueError("No token IDs available from API or tokenizer.")

    triplets = []

    # 遍历主 agent 的每个 step
    for step in agent.memory.steps:
        if not isinstance(step, ActionStep):
            continue

        step_num = step.step_number

        # 1. 构建主 agent 的 triplet
        if step.model_input_messages and step.model_output_message:
            # 构建 prompt (包含历史对话到当前 step)
            messages_until_step = step.model_input_messages

            # 使用混合模式获取 token_ids
            prompt_token_ids, response_token_ids = get_token_ids_hybrid(
                step=step,
                messages=messages_until_step,
                response_text=step.model_output,
                tokenizer=tokenizer
            )

            triplet = {
                "prompt": {
                    # "messages": messages_until_step,
                    "token_ids": prompt_token_ids
                },
                "response": {
                    # "content": step.model_output,
                    "token_ids": response_token_ids
                },
                "reward": getattr(step, 'computed_reward', None),  # 使用回传后的 reward
                "metadata": {
                    "agent_name": agent.name or "main_agent",
                    "step_number": step_num,
                    "tree_node_id": getattr(step, 'tree_node_id', None),  # 添加树节点 ID
                    "parent_tree_node_id": getattr(step, 'parent_tree_node_id', None),
                    "should_prune": getattr(step, 'should_prune', False),  # 添加剪枝标记
                    "is_final": getattr(step, 'is_final_answer', False),
                    "has_error": step.error is not None
                }
            }
            triplets.append(triplet)

        # 2. 添加 sub agent 的 triplets (如果这一步调用了 sub agent)
        if step_num in agent._sub_agent_memories:
            for sub_name, sub_data in agent._sub_agent_memories[step_num].items():
                sub_steps = sub_data['steps']

                for sub_step in sub_steps:
                    if not isinstance(sub_step, ActionStep):
                        continue

                    if sub_step.model_input_messages and sub_step.model_output_message:
                        # 使用混合模式获取 sub agent 的 token_ids
                        sub_prompt_token_ids, sub_response_token_ids = get_token_ids_hybrid(
                            step=sub_step,
                            messages=sub_step.model_input_messages,
                            response_text=sub_step.model_output,
                            tokenizer=tokenizer
                        )

                        sub_triplet = {
                            "prompt": {
                                # "messages": sub_step.model_input_messages,
                                "token_ids": sub_prompt_token_ids
                            },
                            "response": {
                                # "content": sub_step.model_output,
                                "token_ids": sub_response_token_ids
                            },
                            # Sub agent 使用自己的 computed_reward（通过 reward 回传获得）
                            "reward": getattr(sub_step, 'computed_reward', None),
                            "metadata": {
                                "agent_name": sub_name,
                                "parent_agent": agent.name or "main_agent",
                                "parent_step": step_num,
                                "parent_tree_node_id": getattr(step, 'tree_node_id', None),  # 父节点 ID
                                "step_number": sub_step.step_number,
                                "tree_node_id": getattr(sub_step, 'tree_node_id', None),  # Sub agent 的节点 ID
                                "should_prune": getattr(sub_step, 'should_prune', False),  # 添加剪枝标记
                                "is_sub_agent": True,
                                "has_error": sub_step.error is not None
                            }
                        }
                        triplets.append(sub_triplet)

    return triplets

def agent_copy(original_model, original_dict: dict[str, Any], memory, state) -> TreeAgent:
    # 检查序列化的数据
    # print("=== Checking serialized data ===")
    # for ma_dict in original_dict.get("managed_agents", []):
    #     print(f"Sub-agent '{ma_dict['name']}' authorized_imports in dict:")
    #     print(f"  {ma_dict.get('authorized_imports')}")
    
    # 通过 from_dict 创建新实例
    new_agent = TreeAgent.from_dict(original_dict)
    
    # 检查恢复后的数据
    # print("\n=== Checking restored agent ===")
    # for name, sub_agent in new_agent.managed_agents.items():
    #     print(f"Sub-agent '{name}' authorized_imports after restore:")
    #     print(f"  {sub_agent.authorized_imports}")
    #     print(f"  Has 'sympy': {'sympy' in sub_agent.authorized_imports}")
    
    # 直接复用原 agent 的 model 对象，避免重新初始化和 API key 问题
    new_agent.model = original_model
    
    # 递归复用子代理的 model，并确保它们的 python_executor 正确配置
    for sub_name, sub_agent in new_agent.managed_agents.items():
        sub_agent.model.api_key = original_model.api_key
        # 重新创建子代理的 python_executor，确保 additional_authorized_imports 生效
        # sub_agent.python_executor = sub_agent.create_python_executor()
    
    # 深拷贝 memory 和 state，避免引用污染
    memo = {
        id(step.error): step.error
        for step in getattr(memory, "steps", [])
        if getattr(step, "error", None) is not None
    }
    new_agent.memory = copy.deepcopy(memory, memo)
    new_agent.state = copy.deepcopy(state)

    # 同步执行器状态
    new_agent.python_executor.send_variables(variables=new_agent.state)
    new_agent.python_executor.send_tools({**new_agent.tools, **new_agent.managed_agents})
    
    # test_authorized_imports(new_agent)
    
    return new_agent
    
def test_authorized_imports(agent):
    print("=== Testing authorized_imports propagation ===\n")
    
    # 检查根 agent
    root_agent = agent
    print(f"Root agent authorized_imports: {root_agent.authorized_imports}")
    
    # 检查子代理
    for name, sub_agent in root_agent.managed_agents.items():
        print(f"\nSub-agent '{name}':")
        print(f"  - authorized_imports: {sub_agent.authorized_imports}")
        print(f"  - Has 'sympy': {'sympy' in sub_agent.authorized_imports}")
        
        # 断言检查
        assert 'sympy' in sub_agent.authorized_imports, \
            f"❌ Sub-agent '{name}' missing 'sympy' in authorized_imports!"
    
    print("\n✅ All assertions passed!")

def evaluate_final_answer(answer: Any, task: str) -> float:
    """
    评估最终答案的质量，返回 reward

    可以根据任务类型实现不同的评估逻辑:
    - 数学题: 检查答案正确性
    - 代码: 运行测试用例
    - 通用: 使用 LLM 评估

    Args:
        answer: 最终答案
        task: 原始任务

    Returns:
        float: reward 分数 (0.0 到 1.0)
    """
    # 简单实现: 返回固定 reward，后续可扩展
    if answer is None:
        return 0.0
    return 1.0

def print_agent_trajectory(agent: TreeAgent, verbose: bool = True):
    """
    打印 agent 的完整轨迹（包括 sub agents）

    Args:
        agent: TreeAgent 实例
        verbose: 是否打印详细信息
    """
    print(f"\n{'='*60}")
    print(f"Agent Trajectory: {agent.name or 'main'}")
    print(f"{'='*60}\n")

    # 打印主 agent 的 steps
    print(f"Main Agent Steps ({len(agent.memory.steps)} total):")
    for idx, step in enumerate(agent.memory.steps):
        step_type = type(step).__name__
        step_num = getattr(step, 'step_number', idx)
        print(f"  Step {step_num}: {step_type}")

        if verbose and isinstance(step, ActionStep):
            if hasattr(step, 'code_action') and step.code_action:
                code_preview = step.code_action[:100].replace('\n', ' ')
                print(f"    Code: {code_preview}...")
            if hasattr(step, 'action_output') and step.action_output:
                output_preview = str(step.action_output)[:100]
                print(f"    Output: {output_preview}...")

    # 打印 sub agent 调用
    if agent._sub_agent_memories:
        print(f"\n{'='*60}")
        print(f"Sub Agent Calls ({len(agent._sub_agent_memories)} total):")
        print(f"{'='*60}\n")

        for step_num, subs in agent._sub_agent_memories.items():
            print(f"At Main Step {step_num}:")
            for name, data in subs.items():
                print(f"  ├─ {name}: {len(data['steps'])} steps")
                if verbose:
                    for sub_step in data['steps']:
                        if isinstance(sub_step, ActionStep):
                            print(f"  │  Step {sub_step.step_number}: {type(sub_step).__name__}")

def print_triplets_summary(triplets: list):
    """
    打印 triplets 的摘要信息

    Args:
        triplets: triplet 字典列表
    """
    print(f"\n{'='*60}")
    print(f"Triplets Summary ({len(triplets)} total)")
    print(f"{'='*60}\n")

    for idx, t in enumerate(triplets):
        metadata = t.get('metadata', {})
        agent_name = metadata.get('agent_name', 'unknown')
        step_num = metadata.get('step_number', '?')
        is_sub = metadata.get('is_sub_agent', False)

        # 获取 token_ids 数量
        prompt_token_ids = t.get('prompt', {}).get('token_ids', [])
        response_token_ids = t.get('response', {}).get('token_ids', [])
        prompt_tokens = len(prompt_token_ids) if prompt_token_ids else 0
        response_tokens = len(response_token_ids) if response_token_ids else 0

        # 获取 messages 数量和 response 长度
        prompt_messages = t.get('prompt', {}).get('messages', [])
        response_content = t.get('response', {}).get('content', '')

        num_messages = len(prompt_messages) if isinstance(prompt_messages, list) else 0
        response_len = len(str(response_content)) if response_content else 0

        prefix = "  └─" if is_sub else "├─"
        print(f"{prefix} [{idx}] {agent_name} (step {step_num})")

        # 根据是否有 token_ids 显示不同信息
        if prompt_tokens > 0 or response_tokens > 0:
            print(f"     Messages: {num_messages} | Response: {response_len} chars | Tokens: {prompt_tokens} + {response_tokens}")
        else:
            # API 不支持 token_ids,只显示 messages 和字符数
            print(f"     Messages: {num_messages} | Response: {response_len} chars")

        if metadata.get('has_error'):
            print("     ⚠️ Has error")

def identify_shared_nodes(all_results: List[dict]) -> Dict[int, List[int]]:
    """
    基于 tree_node_id 识别共享节点

    策略:
    1. 遍历所有分支的所有 steps
    2. 记录每个 tree_node_id 出现在哪些分支中
    3. 返回被多个分支共享的节点

    Args:
        all_results: 所有分支的结果列表

    Returns:
        {tree_node_id: [branch_0, branch_1, ...]}
        表示每个树节点被哪些分支共享
    """
    if not all_results:
        return {}

    # 记录每个 tree_node_id 出现在哪些分支中
    node_to_branches = {}  # {tree_node_id: [branch_0, branch_1, ...]}

    for branch_idx, result in enumerate(all_results):
        agent = result["agent"]

        # 遍历该分支的所有 steps
        for step in agent.memory.steps:
            # 跳过没有 tree_node_id 的 step（如 TaskStep）
            if not hasattr(step, 'tree_node_id'):
                continue

            tree_node_id = step.tree_node_id

            if tree_node_id not in node_to_branches:
                node_to_branches[tree_node_id] = []

            node_to_branches[tree_node_id].append(branch_idx)

        # 遍历 sub-agent 的 steps（它们也是树中的独立节点）
        if hasattr(agent, '_sub_agent_memories'):
            for step_num, sub_agents in agent._sub_agent_memories.items():
                for sub_name, sub_data in sub_agents.items():
                    for sub_step in sub_data['steps']:
                        if not hasattr(sub_step, 'tree_node_id'):
                            continue

                        tree_node_id = sub_step.tree_node_id

                        if tree_node_id not in node_to_branches:
                            node_to_branches[tree_node_id] = []

                        node_to_branches[tree_node_id].append(branch_idx)

    # 只保留被多个分支共享的节点
    shared_map = {}
    for tree_node_id, branches in node_to_branches.items():
        # 去重（同一个分支可能多次引用同一个节点，虽然这不应该发生）
        unique_branches = list(set(branches))

        if len(unique_branches) > 1:
            shared_map[tree_node_id] = unique_branches

    return shared_map

def backpropagate_tree_rewards(
    all_results: List[dict],
    shared_map: Dict[int, List[int]],
    min_reward_threshold: float = 0.0
):
    """
    基于 tree_node_id 回传 reward 并标记需要剪枝的节点

    策略:
    1. 为每个 tree_node_id 计算 reward:
       - 非共享节点: 使用该分支的 final_reward
       - 共享节点: mean(所有包含该节点的分支的 final_rewards)
    2. 构建树结构并计算 subtree max reward:
       - 对每个节点，计算其所有后代叶子节点的最大 final_reward
    3. 为每个 step 分配 reward 和剪枝标记:
       - computed_reward: 根据 step.tree_node_id 查找对应的 reward
       - should_prune: 如果 subtree_max_reward < min_reward_threshold，标记为 True

    剪枝语义:
    - 如果一个节点的 should_prune=True，表示该节点之后的所有后代质量都很差
    - 在 tree_trainer.py 中，遇到第一个 should_prune=True 的节点时，
      该节点及其之后的所有节点都会被从训练集中丢弃

    Args:
        all_results: 所有分支的结果列表
        shared_map: 共享节点映射 {tree_node_id: [branch_0, branch_1, ...]}
        min_reward_threshold: 最小 reward 阈值，低于此值的节点会被标记为需要剪枝
    """
    # 1. 计算每个 tree_node_id 的 reward
    node_rewards = {}  # {tree_node_id: computed_reward}

    # 首先处理共享节点: 平均所有包含该节点的分支的 reward
    for tree_node_id, branch_ids in shared_map.items():
        # 收集所有包含该节点的分支的 final_reward
        rewards_for_this_node = []

        for branch_id in branch_ids:
            final_reward = all_results[branch_id]["final_reward"]
            rewards_for_this_node.append(final_reward)

        # 计算平均 reward
        if rewards_for_this_node:
            avg_reward = sum(rewards_for_this_node) / len(rewards_for_this_node)
            node_rewards[tree_node_id] = avg_reward

    # 然后处理非共享节点: 使用该分支的 final_reward
    for branch_idx, result in enumerate(all_results):
        agent = result["agent"]
        final_reward = result["final_reward"]

        for step in agent.memory.steps:
            if not hasattr(step, 'tree_node_id'):
                continue

            tree_node_id = step.tree_node_id

            # 如果这个节点不是共享节点（没有在 shared_map 中），使用分支的 final_reward
            if tree_node_id not in node_rewards:
                node_rewards[tree_node_id] = final_reward

        # 处理 sub-agent 的非共享节点
        if hasattr(agent, '_sub_agent_memories'):
            for step_num, sub_agents in agent._sub_agent_memories.items():
                for sub_name, sub_data in sub_agents.items():
                    for sub_step in sub_data['steps']:
                        if not hasattr(sub_step, 'tree_node_id'):
                            continue

                        tree_node_id = sub_step.tree_node_id

                        if tree_node_id not in node_rewards:
                            node_rewards[tree_node_id] = final_reward

    # 2. 计算每个节点的 subtree_max_reward（与 node_rewards 类似，但用 max 而非 mean）
    node_subtree_max = {}  # {tree_node_id: max_final_reward}

    # 首先处理共享节点: 取 max
    for tree_node_id, branch_ids in shared_map.items():
        rewards_for_this_node = [all_results[branch_id]["final_reward"] for branch_id in branch_ids]
        if rewards_for_this_node:
            node_subtree_max[tree_node_id] = max(rewards_for_this_node)

    # 然后处理非共享节点: 使用该分支的 final_reward
    for branch_idx, result in enumerate(all_results):
        agent = result["agent"]
        final_reward = result["final_reward"]

        for step in agent.memory.steps:
            if hasattr(step, 'tree_node_id'):
                tree_node_id = step.tree_node_id
                if tree_node_id not in node_subtree_max:
                    node_subtree_max[tree_node_id] = final_reward

        # 处理 sub-agent 的非共享节点
        if hasattr(agent, '_sub_agent_memories'):
            for step_num, sub_agents in agent._sub_agent_memories.items():
                for sub_name, sub_data in sub_agents.items():
                    for sub_step in sub_data['steps']:
                        if hasattr(sub_step, 'tree_node_id'):
                            tree_node_id = sub_step.tree_node_id
                            if tree_node_id not in node_subtree_max:
                                node_subtree_max[tree_node_id] = final_reward

    # 3. 为每个分支的每个 step 分配 reward 并标记是否需要剪枝
    def assign_reward_and_prune_flag(step, fallback_reward):
        """为一个 step 分配 reward 和剪枝标记"""
        if not hasattr(step, 'tree_node_id'):
            return

        tree_node_id = step.tree_node_id

        # 使用该节点的 computed_reward（平均或分支 reward）
        step.computed_reward = node_rewards.get(
            tree_node_id,
            fallback_reward  # fallback
        )

        # 设置 subtree_max_reward（该节点能达到的最大 final_reward）
        step.subtree_max_reward = node_subtree_max.get(tree_node_id, fallback_reward)

        # 标记是否需要剪枝（基于 subtree_max_reward）
        step.should_prune = step.subtree_max_reward < min_reward_threshold

    for result in all_results:
        agent = result["agent"]

        # 处理主 agent 的 steps
        for step in agent.memory.steps:
            assign_reward_and_prune_flag(step, result["final_reward"])

        # 处理 sub-agent 的 steps
        if hasattr(agent, '_sub_agent_memories'):
            for step_num, sub_agents in agent._sub_agent_memories.items():
                for sub_name, sub_data in sub_agents.items():
                    for sub_step in sub_data['steps']:
                        assign_reward_and_prune_flag(sub_step, result["final_reward"])

    # print(f"🌳 Reward backpropagation:")
    # print(f"   - Total branches: {len(all_results)}")
    # print(f"   - Shared nodes: {len(shared_map)}")
    # print(f"   - Total nodes: {len(node_rewards)}")
    # if shared_map:
        # print(f"   - Shared tree_node_ids: {sorted(list(shared_map.keys()))}")


if __name__ == "__main__":

    pass
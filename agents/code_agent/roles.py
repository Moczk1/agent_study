from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from model.model_1 import qwen3
from schema.prompt import EVALUATOR_PROMPT, EXECUTOR_PROMPT, PLANNER_PROMPT, RESPONDER_PROMPT

from .constants import MAX_OBSERVATION_CHARS
from .text import compact_text


class PlannerAgent:
    def __init__(
        self,
        model=qwen3,
        planner_prompt: str = PLANNER_PROMPT,
        tools=None,
    ):
        self.model = model
        self.planner_prompt = planner_prompt
        self.tools = tools or []
        self.agent = self.model.bind_tools(self.tools) if self.tools else self.model

    async def ainvoke(self, history_messages: list, user_message: HumanMessage):
        messages = [
            SystemMessage(content=self.planner_prompt),
            *history_messages,
            user_message,
        ]
        return await self.agent.ainvoke(messages)

    async def arun(self, messages: list):
        return await self.agent.ainvoke(messages)


class ToolExecutorAgent:
    def __init__(self, tools=None, debug_tools: bool = False):
        self.tools = tools or []
        self.tools_by_name = {agent_tool.name: agent_tool for agent_tool in self.tools}
        self.debug_tools = debug_tools

    async def ainvoke(self, planner_message) -> list[ToolMessage]:
        tool_messages = []

        for tool_call in getattr(planner_message, "tool_calls", []) or []:
            tool_name = tool_call["name"]
            selected_tool = self.tools_by_name.get(tool_name)

            if selected_tool is None:
                tool_output = f"Error: unknown tool {tool_name!r}."
            else:
                if self.debug_tools:
                    print(f"tool_call: {tool_call}")
                try:
                    tool_output = await selected_tool.ainvoke(tool_call["args"])
                except Exception as exc:
                    tool_output = (
                        f"Tool {tool_name!r} failed: "
                        f"{exc.__class__.__name__}: {exc}"
                    )
                if self.debug_tools:
                    print(f"tool_output: {tool_output}")

            tool_output_text = compact_text(
                str(tool_output),
                MAX_OBSERVATION_CHARS,
            )
            tool_messages.append(
                ToolMessage(
                    content=tool_output_text,
                    tool_call_id=tool_call["id"],
                ),
            )

        return tool_messages


class ExecutorAgent:
    def __init__(self, model=qwen3, executor_prompt: str = EXECUTOR_PROMPT):
        self.model = model
        self.executor_prompt = executor_prompt

    async def ainvoke(
        self,
        react_messages: list,
        session_context: str,
        tool_call_count: int,
    ):
        messages = [
            SystemMessage(content=self.executor_prompt),
            HumanMessage(content=session_context),
            *react_messages,
            HumanMessage(
                content=(
                    "请执行 excu 节点的内部处理。\n"
                    f"本轮工具调用数量：{tool_call_count}\n"
                    "注意：这里只输出内部执行结果，不要生成最终用户回复。"
                ),
            ),
        ]
        return await self.model.ainvoke(messages)


class EvaluatorAgent:
    def __init__(self, model=qwen3, evaluator_prompt: str = EVALUATOR_PROMPT):
        self.model = model
        self.evaluator_prompt = evaluator_prompt

    async def ainvoke(
        self,
        react_messages: list,
        session_context: str,
        steps: int,
        max_steps: int,
        last_tool_call_count: int,
    ):
        messages = [
            SystemMessage(content=self.evaluator_prompt),
            HumanMessage(content=session_context),
            *react_messages,
            HumanMessage(
                content=(
                    "请评估当前工作流是否需要再次进入 think 节点。\n"
                    f"当前 think 次数：{steps}\n"
                    f"最大 think 次数：{max_steps}\n"
                    f"上一轮工具调用数量：{last_tool_call_count}\n"
                    "请严格使用 DECISION/REASON 格式输出。"
                ),
            ),
        ]
        return await self.model.ainvoke(messages)


class ResponderAgent:
    def __init__(self, model=qwen3, responder_prompt: str = RESPONDER_PROMPT):
        self.model = model
        self.responder_prompt = responder_prompt

    async def ainvoke(
        self,
        history_messages: list,
        user_message: HumanMessage,
        session_context: str,
        trace_summary: str,
    ):
        messages = [
            SystemMessage(content=self.responder_prompt),
            HumanMessage(content=session_context),
            *history_messages,
            user_message,
            HumanMessage(content=f"本轮 ReAct 执行轨迹摘要：\n{trace_summary or '无工具调用。'}"),
        ]
        return await self.model.ainvoke(messages)

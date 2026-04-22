from datetime import datetime
from pathlib import Path
import re
from typing import Any, Literal, TypedDict

from agentscope.message import Msg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:
    raise ImportError(
        "agents.agent_1 requires langgraph. Install it with `pip install langgraph` "
        "before running CodeAgent."
    ) from exc

from model.model_1 import qwen3
from tools import code_reader_tools, file_writer_tools

from schema.prompt import PLANNER_PROMPT,RESPONDER_PROMPT, EXECUTOR_PROMPT, EVALUATOR_PROMPT 



MAX_USER_MESSAGE_CHARS = 6000
MAX_OBSERVATION_CHARS = 20000
MAX_TRACE_ITEM_CHARS = 1800
CODE_FILE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".java",
    ".js",
    ".jsx",
    ".kt",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".ts",
    ".tsx",
}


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
        # print(f"PlannerAgent messages:{messages}\n\n")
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

            tool_output_text = CodeAgent._compact_text(
                str(tool_output),
                MAX_OBSERVATION_CHARS,
            )
            tool_messages.append(
                ToolMessage(
                    content=tool_output_text,
                    tool_call_id=tool_call["id"],
                ),
            )
            # print(f"tool_messages{tool_messages}\n\n")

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


class CodeAgentGraphState(TypedDict, total=False):
    user_message: HumanMessage
    react_messages: list
    react_trace: list
    steps: int
    last_tool_call_count: int
    evaluation_next: str
    final_message: Any


class CodeAgent:
    """Supervisor agent coordinated by a LangGraph think/execute/evaluate loop."""

    def __init__(
        self,
        model=qwen3,
        reme=None,
        extra_tools=None,
        planner_agent: PlannerAgent | None = None,
        tool_executor_agent: ToolExecutorAgent | None = None,
        executor_agent: ExecutorAgent | None = None,
        evaluator_agent: EvaluatorAgent | None = None,
        responder_agent: ResponderAgent | None = None,
        planner_prompt: str = PLANNER_PROMPT,
        executor_prompt: str = EXECUTOR_PROMPT,
        evaluator_prompt: str = EVALUATOR_PROMPT,
        responder_prompt: str = RESPONDER_PROMPT,
        max_history_messages: int | None = None,
        max_react_steps: int = 8,
        max_recent_messages: int = 12,
        debug_tools: bool = False,
    ):
        self.model = model
        self.reme = reme
        self.max_history_messages = max_history_messages
        self.max_react_steps = max_react_steps
        self.max_recent_messages = max_recent_messages
        self.debug_tools = debug_tools
        self.messages = []
        self.session_state = self._new_session_state()
        self.extra_tools = extra_tools or []
        self.tools = self._build_tools()
        self.planner_agent = planner_agent or PlannerAgent(
            model=self.model,
            planner_prompt=planner_prompt,
            tools=self.tools,
        )
        self.tool_executor_agent = tool_executor_agent or ToolExecutorAgent(
            tools=self.tools,
            debug_tools=debug_tools,
        )
        self.executor_agent = executor_agent or ExecutorAgent(
            model=self.model,
            executor_prompt=executor_prompt,
        )
        self.evaluator_agent = evaluator_agent or EvaluatorAgent(
            model=self.model,
            evaluator_prompt=evaluator_prompt,
        )
        self.responder_agent = responder_agent or ResponderAgent(
            model=self.model,
            responder_prompt=responder_prompt,
        )
        self.graph = self._build_graph()

    def _build_tools(self):
        @tool
        async def search_memory(query: str) -> str:
            """Search long-term memory only for explicit references to past preferences, prior sessions, or historical decisions."""
            if self.reme is None:
                return "记忆系统未启用。"

            result = await self.reme.memory_search(query=query, max_results=5)
            return str(result.content or "没有找到相关记忆。")

        return [search_memory, *code_reader_tools, *file_writer_tools, *self.extra_tools]

    def _build_graph(self):
        """Build the workflow: think -> excu -> evaluate -> think/output."""
        graph = StateGraph(CodeAgentGraphState)

        graph.add_node("think", self._graph_think)
        graph.add_node("excu", self._graph_excu)
        graph.add_node("evaluate", self._graph_evaluate)
        graph.add_node("output", self._graph_output)

        graph.add_edge(START, "think")
        graph.add_edge("think", "excu")
        graph.add_edge("excu", "evaluate")
        graph.add_conditional_edges(
            "evaluate",
            self._route_after_evaluate,
            {
                "think": "think",
                "output": "output",
            },
        )
        graph.add_edge("output", END)

        return graph.compile()

    async def _graph_think(self, state: CodeAgentGraphState) -> CodeAgentGraphState:
        react_messages = list(state["react_messages"])
        react_trace = list(state.get("react_trace", []))

        react_message = await self.planner_agent.arun(react_messages)
        react_messages.append(react_message)
        react_trace.append(react_message)

        return {
            **state,
            "react_messages": react_messages,
            "react_trace": react_trace,
            "steps": int(state.get("steps", 0)) + 1,
        }

    async def _graph_excu(self, state: CodeAgentGraphState) -> CodeAgentGraphState:
        react_messages = list(state["react_messages"])
        react_trace = list(state.get("react_trace", []))
        planner_message = react_messages[-1]

        tool_calls = getattr(planner_message, "tool_calls", []) or []
        tool_call_count = len(tool_calls)

        if tool_calls:
            tool_messages = await self.tool_executor_agent.ainvoke(planner_message)

            for tool_call, tool_message in zip(tool_calls, tool_messages):
                self._update_state_from_tool(tool_call, tool_message)

            react_messages.extend(tool_messages)
            react_trace.extend(tool_messages)

        executor_message = await self.executor_agent.ainvoke(
            react_messages=react_messages,
            session_context=self._format_session_context(),
            tool_call_count=tool_call_count,
        )
        react_messages.append(executor_message)
        react_trace.append(executor_message)

        return {
            **state,
            "react_messages": react_messages,
            "react_trace": react_trace,
            "last_tool_call_count": tool_call_count,
        }

    async def _graph_evaluate(
        self,
        state: CodeAgentGraphState,
    ) -> CodeAgentGraphState:
        react_messages = list(state["react_messages"])
        react_trace = list(state.get("react_trace", []))

        evaluator_message = await self.evaluator_agent.ainvoke(
            react_messages=react_messages,
            session_context=self._format_session_context(),
            steps=int(state.get("steps", 0)),
            max_steps=self.max_react_steps,
            last_tool_call_count=int(state.get("last_tool_call_count", 0)),
        )
        react_messages.append(evaluator_message)
        react_trace.append(evaluator_message)

        evaluation_next = self._parse_evaluation_next(evaluator_message)
        if int(state.get("steps", 0)) >= self.max_react_steps:
            evaluation_next = "output"
            react_trace.append(
                AIMessage(
                    content=(
                        f"ReAct reached max_react_steps={self.max_react_steps}; "
                        "handing current trace to output."
                    ),
                ),
            )

        return {
            **state,
            "react_messages": react_messages,
            "react_trace": react_trace,
            "evaluation_next": evaluation_next,
        }

    async def _graph_output(self, state: CodeAgentGraphState) -> CodeAgentGraphState:
        user_message = state["user_message"]
        session_context = self._format_session_context()
        trace_summary = self._format_trace_summary(state.get("react_trace", []))
        final_message = await self.responder_agent.ainvoke(
            self._recent_history_messages(),
            user_message,
            session_context,
            trace_summary,
        )

        return {
            **state,
            "final_message": final_message,
        }

    def _route_after_evaluate(
        self,
        state: CodeAgentGraphState,
    ) -> Literal["think", "output"]:
        if int(state.get("steps", 0)) >= self.max_react_steps:
            return "output"
        if state.get("evaluation_next") == "think":
            return "think"
        return "output"

    @staticmethod
    def _parse_evaluation_next(evaluator_message) -> Literal["think", "output"]:
        content = str(getattr(evaluator_message, "content", "") or "").lower()
        decision_match = re.search(r"decision\s*:\s*(think|output)", content)
        if decision_match:
            return decision_match.group(1)  # type: ignore[return-value]
        return "output"

    async def ainvoke(self, user_input: str, save_memory: bool = True) -> str:
        self._update_state_from_user_input(user_input)
        user_message = HumanMessage(
            content=self._compact_text(user_input, MAX_USER_MESSAGE_CHARS),
        )

        react_messages = [
            SystemMessage(content=self.planner_agent.planner_prompt),
            HumanMessage(content=self._format_session_context(user_input)),
            *self._recent_history_messages(),
            user_message,
        ]

        result = await self.graph.ainvoke(
            {
                "user_message": user_message,
                "react_messages": react_messages,
                "react_trace": [],
                "steps": 0,
                "last_tool_call_count": 0,
                "evaluation_next": "output",
            },
        )
        final_message = result["final_message"]

        self.messages.extend([user_message, final_message])
        self._trim_session_history()

        # if save_memory and self.reme is not None:
        #     await self.save_turn(user_input, final_message.content)

        return final_message.content

    @staticmethod
    def _new_session_state() -> dict:
        return {
            "current_project_root": None,
            "current_file": None,
            "last_read_files": [],
            "last_written_files": [],
            "last_task": None,
        }

    def _update_state_from_user_input(self, text: str):
        self.session_state["last_task"] = self._compact_text(text, 500)

        for raw_path in re.findall(r"/[^\s'\"，。；;,\]\)）>]+", text):
            path = raw_path.rstrip(".,;:，。；:）)]\"'")
            if not path:
                continue

            path_obj = Path(path)
            if path_obj.suffix in CODE_FILE_SUFFIXES:
                self.session_state["current_file"] = path
                self.session_state["current_project_root"] = str(path_obj.parent)
                self._remember_path("last_read_files", path)
            elif path_obj.suffix:
                self.session_state["current_file"] = path
                self.session_state["current_project_root"] = str(path_obj.parent)
            else:
                self.session_state["current_project_root"] = path

    def _update_state_from_tool(self, tool_call: dict, tool_message: ToolMessage):
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args") or {}

        if tool_name in {"list_project_files", "list_files"}:
            root_path = tool_args.get("root_path") or tool_args.get("path")
            if root_path:
                self.session_state["current_project_root"] = str(root_path)
            return

        if tool_name in {"read_project_file", "read_file"}:
            path = self._normalise_path(
                tool_args.get("path") or tool_args.get("file_path"),
                tool_args.get("root_path"),
            )
            if path:
                self.session_state["current_file"] = path
                self.session_state["current_project_root"] = str(Path(path).parent)
                self._remember_path("last_read_files", path)
            return

        if tool_name in {"write_into_file", "write_file"}:
            path = self._normalise_path(
                tool_args.get("path") or tool_args.get("file_path"),
                tool_args.get("root_path"),
            )
            if path:
                self.session_state["current_file"] = path
                self.session_state["current_project_root"] = str(Path(path).parent)
                self._remember_path("last_written_files", path)

    @staticmethod
    def _normalise_path(path, root_path=None) -> str | None:
        if not path:
            return None

        path_obj = Path(str(path))
        if not path_obj.is_absolute() and root_path:
            path_obj = Path(str(root_path)) / path_obj
        return str(path_obj)

    def _remember_path(self, key: str, path: str):
        values = list(self.session_state.get(key) or [])
        if path in values:
            values.remove(path)
        values.append(path)
        self.session_state[key] = values[-5:]

    def _format_session_context(self, user_input: str | None = None) -> str:
        state = self.session_state
        lines = [
            "当前工作上下文：",
            f"- current_project_root: {state.get('current_project_root') or '未知'}",
            f"- current_file: {state.get('current_file') or '未知'}",
            f"- last_read_files: {state.get('last_read_files') or []}",
            f"- last_written_files: {state.get('last_written_files') or []}",
            f"- last_task: {state.get('last_task') or '未知'}",
        ]

        if user_input is not None:
            lines.extend(
                [
                    "",
                    "当前用户输入摘要：",
                    self._compact_text(user_input, 1000),
                ],
            )

        return "\n".join(lines)

    def _recent_history_messages(self) -> list:
        if not self.messages:
            return []

        if self.max_recent_messages is None:
            selected_messages = self.messages
        else:
            selected_messages = self.messages[-self.max_recent_messages :]

        return [self._compact_message(message) for message in selected_messages]

    def _compact_message(self, message):
        content = self._compact_text(
            getattr(message, "content", ""),
            MAX_USER_MESSAGE_CHARS,
        )

        if isinstance(message, HumanMessage):
            return HumanMessage(content=content)
        if isinstance(message, AIMessage):
            return AIMessage(content=content)
        if isinstance(message, SystemMessage):
            return SystemMessage(content=content)
        if isinstance(message, ToolMessage):
            return ToolMessage(content=content, tool_call_id=message.tool_call_id)

        return message

    def _format_trace_summary(self, react_trace: list) -> str:
        parts = []

        for message in react_trace:
            tool_calls = getattr(message, "tool_calls", []) or []
            if tool_calls:
                actions = []
                for tool_call in tool_calls:
                    args_text = self._compact_text(str(tool_call.get("args") or {}), 500)
                    actions.append(f"{tool_call.get('name')}({args_text})")
                parts.append("Action: " + "; ".join(actions))
                continue

            if isinstance(message, ToolMessage):
                observation = self._compact_text(
                    str(message.content),
                    MAX_TRACE_ITEM_CHARS,
                )
                parts.append("Observation: " + observation)
                continue

            content = str(getattr(message, "content", "") or "").strip()
            if content:
                parts.append(
                    "Agent: " + self._compact_text(content, MAX_TRACE_ITEM_CHARS),
                )

        return "\n".join(parts[-24:])

    @staticmethod
    def _compact_text(text, max_chars: int) -> str:
        text = "" if text is None else str(text)
        if len(text) <= max_chars:
            return text

        if max_chars <= 120:
            return text[:max_chars]

        marker = f"\n...[已截断 {len(text) - max_chars} 字符]...\n"
        head_chars = max_chars // 2
        tail_chars = max_chars - head_chars - len(marker)
        if tail_chars <= 0:
            return text[:max_chars]

        return text[:head_chars] + marker + text[-tail_chars:]

    def reset_session(self):
        self.messages = []
        self.session_state = self._new_session_state()

    def _trim_session_history(self):
        if self.max_history_messages is None:
            return

        if len(self.messages) <= self.max_history_messages:
            return

        self.messages = self.messages[-self.max_history_messages :]

    async def save_turn(self, user_input: str, assistant_output: str):
        today_memory_path = self._today_memory_path()
        previous_memory = self._read_text(today_memory_path)

        await self.reme.summary_memory(
            messages=[
                Msg(name="user", role="user", content=user_input),
                Msg(name="assistant", role="assistant", content=assistant_output),
            ],
            language="zh",
        )

        self._preserve_today_memory_append(today_memory_path, previous_memory)

    def _today_memory_path(self) -> Path:
        memory_path = Path(getattr(self.reme, "memory_path", ".reme/memory"))
        return memory_path / f"{datetime.now().strftime('%Y-%m-%d')}.md"

    @staticmethod
    def _read_text(path: Path) -> str:
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    def _preserve_today_memory_append(self, today_memory_path: Path, previous_memory: str):
        if not previous_memory.strip():
            return

        current_memory = self._read_text(today_memory_path)
        if not current_memory.strip():
            today_memory_path.write_text(previous_memory, encoding="utf-8")
            return

        if previous_memory.strip() in current_memory:
            return

        merged_memory = previous_memory.rstrip() + "\n\n---\n\n" + current_memory.lstrip()
        today_memory_path.write_text(merged_memory, encoding="utf-8")

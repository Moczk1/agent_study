from datetime import datetime
from pathlib import Path
import re
from typing import Literal

from agentscope.message import Msg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:
    raise ImportError(
        "agents.file_agent requires langgraph. Install it with `pip install langgraph` "
        "before running FileAgent."
    ) from exc

from model.model_1 import qwen3
from agents.code_agent import (
    CodeAgentGraphState,
    EvaluatorAgent,
    ExecutorAgent,
    PlannerAgent,
    ResponderAgent,
    ToolExecutorAgent,
)
from agents.code_agent.constants import MAX_TRACE_ITEM_CHARS, MAX_USER_MESSAGE_CHARS
from agents.code_agent.text import compact_text
from tools.filesystem import create_filesystem_tools, create_search_memory_tool


FILE_PLANNER_PROMPT = """
你是本地文件管理 ReAct 执行 Agent。你的目标是在当前轮次内尽量把用户的文件管理请求推进到完成。

能力范围：
- 读取文本文件内容。
- 复制文本到会话剪贴板，再粘贴到目标文件。
- 直接复制文件或目录到目标路径。
- 移动或重命名文件/目录。
- 列出目录，帮助定位路径。

工作方式：
- 如果用户只是想知道你使用的文件操作集合而无需任何真实的文件操作可以直接返回你的文件操作能力。
- 先理解当前用户请求和“当前文件上下文”，再决定下一步是否需要工具。
- 用户要求读取、复制、粘贴、移动、重命名文件时，优先使用工具完成操作。
- 用户说“这个文件/刚才那个/当前目录/上面的路径”时，要使用当前文件上下文，不要要求重复提供。
- 如果用户给相对路径，默认以用户 Home 目录为基准；如果用户给 root_path，把它作为相对路径基准，但路径仍必须位于用户 Home 目录下。
- 工具参数必须来自用户输入、当前文件上下文或工具 Observation，不要编造路径。
- 复制文本后如果用户要求粘贴，应使用当前剪贴板状态；不要自己凭空复写剪贴板内容。
- 只有用户明确说“之前/上次/我以前说过/我的偏好/历史决策/继续记忆里的内容”时才调用 search_memory。

输出要求：
- 不要输出隐藏推理过程。
- 有工具可用且需要事实或文件操作时，优先 tool_calls。
- 无需继续工具时，用简短中文说明当前状态，最终回答会由 Responder 整理。
""".strip()


FILE_RESPONDER_PROMPT = """
你是文件管理 Agent 的最终回答 Agent。你会收到用户请求、当前文件上下文，以及本轮 ReAct 执行轨迹摘要。

回答规则：
- 优先基于 ReAct 轨迹和当前文件上下文中的事实回答。
- 如果已经执行文件操作，明确说明操作类型、源路径、目标路径，以及是否成功。
- 如果只读取了文件，简洁概括读取范围；除非用户要求，不要复述超长内容。
- 如果操作失败，说明失败原因和用户可采取的下一步。
- 不要要求用户重新提供已经在当前文件上下文里的路径。
""".strip()


FILE_EXECUTOR_PROMPT = """
你是文件管理 Agent 的执行 Agent，运行在工作流的 excu 节点中。

职责：
- 你会收到用户请求、当前文件上下文，以及 think 节点和工具调用产生的中间消息。
- 如果刚刚执行了工具，基于 Observation 判断工具结果意味着什么、是否满足当前动作目标、下一步还缺什么。
- 如果没有工具调用，基于 think 节点的内容完成非工具型执行处理，例如归纳方案、确认无需继续动作、整理最终回答所需事实。
- 不要调用工具；真正的工具调用只由 think 产生、excu 的工具执行器执行。
- 不要写面向用户的最终答复；最终答复由 output 节点生成。

输出要求：
- 简短说明本次执行结果。
- 如果还需要继续 think，明确说明还缺少什么事实或下一步应考虑什么。
- 如果可以结束，明确说明可以交给 output 节点。
""".strip()


FILE_EVALUATOR_PROMPT = """
你是文件管理 Agent 的评估 Agent，运行在工作流的 evaluate 节点中。

职责：
- 判断当前任务是否还需要回到 think 节点继续规划和行动。
- 不要调用工具，不要生成最终用户回复；最终用户回复只由 output 节点生成。

决策规则：
- 如果当前轨迹已经足以回答用户，或者文件操作已经完成，选择 output。
- 如果执行结果失败、事实不足、工具 Observation 需要继续分析，或者存在明确的下一步动作，选择 think。
- 如果复制文本后用户还要求粘贴，并且尚未粘贴，选择 think。
- 如果写入、复制、移动类工具已经返回成功，且任务较简单、用户没有要求验证、当前轨迹足以说明完成，可以选择 output。
- 如果无法继续推进、路径缺失、工具失败且没有新的可行补救动作，选择 output，让用户看到当前状态。

输出格式必须严格遵守：
DECISION: think
REASON: 简短原因，必须指出下一步要让 think 规划什么动作

或者：
DECISION: output
REASON: 简短原因，说明为什么可以交给最终输出
""".strip()


class FileAgent:
    """Supervisor agent for local text/file management operations."""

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
        planner_prompt: str = FILE_PLANNER_PROMPT,
        executor_prompt: str = FILE_EXECUTOR_PROMPT,
        evaluator_prompt: str = FILE_EVALUATOR_PROMPT,
        responder_prompt: str = FILE_RESPONDER_PROMPT,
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
        self.clipboard: dict = self._new_clipboard()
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

    @staticmethod
    def _new_clipboard() -> dict:
        return {
            "content": "",
            "source_path": None,
            "line_range": None,
            "byte_size": 0,
        }

    def _build_tools(self):
        search_memory = create_search_memory_tool(self.reme)
        filesystem_tools = create_filesystem_tools(
            get_clipboard=lambda: self.clipboard,
            set_clipboard=self._set_clipboard,
        )
        return [search_memory, *filesystem_tools, *self.extra_tools]

    def _set_clipboard(self, clipboard: dict):
        self.clipboard = clipboard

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

    async def _graph_evaluate(self, state: CodeAgentGraphState) -> CodeAgentGraphState:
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

    def _route_after_evaluate(self, state: CodeAgentGraphState) -> Literal["think", "output"]:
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
            "current_root": None,
            "current_path": None,
            "last_read_files": [],
            "last_copied_source": None,
            "last_paste_destination": None,
            "last_moved_source": None,
            "last_moved_destination": None,
            "last_task": None,
        }

    def _update_state_from_user_input(self, text: str):
        self.session_state["last_task"] = self._compact_text(text, 500)

        for raw_path in re.findall(r"/[^\s'\"，。；;,\]\)）>]+", text):
            path = raw_path.rstrip(".,;:，。；:）)]\"'")
            if not path:
                continue

            path_obj = Path(path)
            self.session_state["current_path"] = path
            if path_obj.suffix:
                self.session_state["current_root"] = str(path_obj.parent)
            else:
                self.session_state["current_root"] = path

    def _update_state_from_tool(self, tool_call: dict, tool_message: ToolMessage):
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args") or {}

        if tool_name == "list_directory":
            path = self._normalise_path(
                tool_args.get("path"),
                tool_args.get("root_path"),
            )
            if path:
                self.session_state["current_root"] = path
                self.session_state["current_path"] = path
            return

        if tool_name in {"read_text_file", "copy_text"}:
            path = self._normalise_path(
                tool_args.get("path"),
                tool_args.get("root_path"),
            )
            if path:
                self.session_state["current_path"] = path
                self.session_state["current_root"] = str(Path(path).parent)
                if tool_name == "read_text_file":
                    self._remember_path("last_read_files", path)
                else:
                    self.session_state["last_copied_source"] = path
            return

        if tool_name == "paste_text":
            path = self._normalise_path(
                tool_args.get("destination_path"),
                tool_args.get("root_path"),
            )
            if path:
                self.session_state["current_path"] = path
                self.session_state["current_root"] = str(Path(path).parent)
                self.session_state["last_paste_destination"] = path
            return

        if tool_name == "copy_path":
            source = self._normalise_path(
                tool_args.get("source_path"),
                tool_args.get("root_path"),
            )
            destination = self._normalise_path(
                tool_args.get("destination_path"),
                tool_args.get("root_path"),
            )
            if source:
                self.session_state["last_copied_source"] = source
            if destination:
                self.session_state["current_path"] = destination
                self.session_state["current_root"] = str(Path(destination).parent)
                self.session_state["last_paste_destination"] = destination
            return

        if tool_name == "move_path":
            source = self._normalise_path(
                tool_args.get("source_path"),
                tool_args.get("root_path"),
            )
            destination = self._normalise_path(
                tool_args.get("destination_path"),
                tool_args.get("root_path"),
            )
            if source:
                self.session_state["last_moved_source"] = source
            if destination:
                self.session_state["current_path"] = destination
                self.session_state["current_root"] = str(Path(destination).parent)
                self.session_state["last_moved_destination"] = destination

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
        clipboard_summary = "空"
        if self.clipboard.get("content"):
            clipboard_summary = (
                f"source={self.clipboard.get('source_path')}, "
                f"line_range={self.clipboard.get('line_range')}, "
                f"bytes={self.clipboard.get('byte_size')}"
            )

        lines = [
            "当前文件上下文：",
            f"- current_root: {state.get('current_root') or '未知'}",
            f"- current_path: {state.get('current_path') or '未知'}",
            f"- last_read_files: {state.get('last_read_files') or []}",
            f"- last_copied_source: {state.get('last_copied_source') or '未知'}",
            f"- last_paste_destination: {state.get('last_paste_destination') or '未知'}",
            f"- last_moved_source: {state.get('last_moved_source') or '未知'}",
            f"- last_moved_destination: {state.get('last_moved_destination') or '未知'}",
            f"- clipboard: {clipboard_summary}",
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
        return compact_text(text, max_chars)

    def reset_session(self):
        self.messages = []
        self.clipboard = self._new_clipboard()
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

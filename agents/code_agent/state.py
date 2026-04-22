from typing import Any, TypedDict

from langchain_core.messages import HumanMessage


class CodeAgentGraphState(TypedDict, total=False):
    user_message: HumanMessage
    react_messages: list
    react_trace: list
    steps: int
    last_tool_call_count: int
    evaluation_next: str
    final_message: Any

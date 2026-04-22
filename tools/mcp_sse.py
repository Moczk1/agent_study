from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import ClientSession
from mcp.client.sse import sse_client


class SSEMCPToolClient:
    def __init__(
        self,
        url: str,
        name: str = "sse_mcp",
        tool_name_prefix: str = "mcp_",
        timeout: float = 10,
        sse_read_timeout: float = 300,
    ):
        self.url = url
        self.name = name
        self.tool_name_prefix = tool_name_prefix
        self.timeout = timeout
        self.sse_read_timeout = sse_read_timeout
        self._exit_stack = AsyncExitStack()
        self._session: ClientSession | None = None
        self.tools = []

    async def connect(self):
        read_stream, write_stream = await self._exit_stack.enter_async_context(
            sse_client(
                self.url,
                timeout=self.timeout,
                sse_read_timeout=self.sse_read_timeout,
            ),
        )
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream),
        )
        await self._session.initialize()

        tool_result = await self._session.list_tools()
        self.tools = [self._build_langchain_tool(mcp_tool) for mcp_tool in tool_result.tools]
        return self.tools

    async def close(self):
        await self._exit_stack.aclose()
        self._session = None
        self.tools = []

    def _build_langchain_tool(self, mcp_tool):
        mcp_tool_name = mcp_tool.name
        langchain_tool_name = f"{self.tool_name_prefix}{mcp_tool_name}"
        description = mcp_tool.description or f"MCP tool {mcp_tool_name} from {self.name}."
        args_schema = mcp_tool.inputSchema or {"type": "object", "properties": {}}

        async def call_mcp_tool(**kwargs: Any) -> str:
            if self._session is None:
                return "Error: MCP client is not connected."

            result = await self._session.call_tool(mcp_tool_name, arguments=kwargs)
            return self._format_tool_result(result)

        return StructuredTool.from_function(
            coroutine=call_mcp_tool,
            name=langchain_tool_name,
            description=f"{description}\nRemote MCP server: {self.url}",
            args_schema=args_schema,
        )

    @staticmethod
    def _format_tool_result(result) -> str:
        if getattr(result, "isError", False):
            prefix = "Error: "
        else:
            prefix = ""

        parts = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(item))

        if not parts:
            return prefix + str(result)

        return prefix + "\n".join(parts)

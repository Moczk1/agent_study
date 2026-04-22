import asyncio
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

# from agents.code_agent import CodeAgent
from agents.file_agent import FileAgent


from memory.model import build_reme
from tools.mcp_sse import SSEMCPToolClient


EXIT_COMMANDS = {"exit", "quit", "q", "退出"}
MCP_SSE_URLS = [""]
# MCP_SSE_URLS = ["http://122.51.4.130:8101/sse"]


def get_initial_user_input() -> str:
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()

    return ""


async def async_main():
    reme = await build_reme()
    mcp_clients = []
    mcp_tools = []
    for index, mcp_url in enumerate(MCP_SSE_URLS, start=1):
        client = SSEMCPToolClient(
            url=mcp_url,
            name=f"mcp_server_{index}",
            tool_name_prefix=f"mcp{index}_",
        )
        try:
            tools = await client.connect()
            print(f"已注册 MCP 工具 {len(tools)} 个: {mcp_url}")
            mcp_clients.append(client)
            mcp_tools.extend(tools)
        except Exception as exc:
            print(f"注册 MCP 服务失败: {mcp_url}，原因: {exc}")

    agent = FileAgent(reme=reme, extra_tools=mcp_tools)
    pending_input = get_initial_user_input()

    try:
        print("输入 exit/quit/q/退出 可结束对话。")

        while True:
            user_input = pending_input or input("\n用户：").strip()
            pending_input = ""

            if not user_input:
                print("请输入问题。")
                continue

            if user_input.lower() in EXIT_COMMANDS:
                print("已结束对话。")
                break

            print(f"用户输入:{user_input}")
            print("--- Agent 正在思考 ---")

            answer = await agent.ainvoke(user_input)
            print("\n--- AI 回复 ---")
            print(answer)
    finally:
        for client in mcp_clients:
            await client.close()
        await reme.await_summary_tasks()
        await reme.close()


if __name__ == "__main__":
    asyncio.run(async_main())

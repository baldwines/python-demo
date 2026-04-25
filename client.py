import asyncio  # Python 的异步运行时，类似 Java 里用异步框架驱动任务
from mcp.client.session import ClientSession  # MCP 客户端会话对象，类似“连接后的 Session”
from mcp.client.streamable_http import streamablehttp_client  # 通过 HTTP 连接远程 MCP 服务


async def main():  # 异步主函数，类似 Java 的 async workflow 入口
    # 硬编码：固定调用线上 HTTP MCP（按你的真实地址修改）
    REMOTE_MCP_URL = "https://your-remote-mcp.example.com/mcp"
    TOOL_NAME = "get_real_weather"
    TOOL_ARGS = {"city": "Shenzhen"}

    async with streamablehttp_client(REMOTE_MCP_URL) as (read_stream, write_stream, _get_session_id):
        async with ClientSession(read_stream, write_stream) as session:  # 基于流创建 MCP 会话
            # 1) 初始化会话
            await session.initialize()  # 握手初始化，类似客户端连接后先做 init

            # 2) 获取服务端工具列表
            tools_result = await session.list_tools()  # 调用 list_tools RPC 获取所有可调用工具
            print("\n可用工具：")  # 打印标题
            for t in tools_result.tools:  # 遍历工具集合（类似遍历 List<Tool>）
                print(f"- {t.name}: {t.description}")  # 打印工具名和描述

            if not tools_result.tools:
                raise RuntimeError("服务端没有暴露任何工具")

            # 3) 调用硬编码工具
            result = await session.call_tool(  # 远程调用工具，类似 RPC 调用
                name=TOOL_NAME,  # 要调用的工具名称
                arguments=TOOL_ARGS,  # 工具参数
            )  # 调用完成，result 为 CallToolResult

            # 4) 读取返回内容
            print("\n工具返回：")  # 打印结果标题
            for item in result.content:  # 遍历返回内容数组（可能是多段内容）
                text = getattr(item, "text", None)  # 尝试读取 text 字段（有些内容类型可能没有）
                if text:  # 如果是文本内容
                    print(text)  # 打印文本
                else:  # 如果不是纯文本对象
                    print(item)  # 兜底打印对象本身


if __name__ == "__main__":  # 脚本直接运行入口（不是被 import）
    asyncio.run(main())  # 启动事件循环并执行 main()
import httpx
from mcp.server.fastmcp import FastMCP

# 创建 MCP 服务
mcp = FastMCP("weather-service")

# 注册工具
@mcp.tool(name="get_real_weather", description="查询城市实时天气")
async def get_real_weather(city: str) -> str:
    """查询城市实时天气"""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"https://wttr.in/{city}?format=3", timeout=5)
        return resp.text.strip()
    except Exception as e:
        return f"查询失败：{e}"

# 启动服务
if __name__ == "__main__":
    mcp.run(transport="stdio")
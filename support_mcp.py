"""
Context Layer - Support MCP server (prototype)
----------------------------------------------
Exposes support_tools over MCP so any agent (Claude Code, Astrid, others)
gets the same ticket and log tools with the same guardrails.

Run (stdio):
    .mcp-venv/bin/python3 support_mcp.py
"""

import asyncio

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

import support_tools

server = Server("context-layer-support")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name=t["name"],
            description=f"[{support_tools.LEVELS[t['name']]}] {t['description']}",
            inputSchema=t["input_schema"],
        )
        for t in support_tools.TOOL_DEFS
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        text = support_tools.execute(name, arguments)
    except support_tools.ToolRefused as e:
        text = f"REFUSED: {e}"
    except Exception as e:
        text = f"error: {e}"
    return [TextContent(type="text", text=text)]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())

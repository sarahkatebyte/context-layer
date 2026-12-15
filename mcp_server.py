"""
MCP server for the Reasoning Layer.
Exposes Astrid's core capabilities as MCP tools for Claude Code.
"""

import asyncio
import json
import os
import sys

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

PROXY_URL = os.environ.get("REASONING_LAYER_URL", "http://localhost:8000")

server = Server("astrid")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="chat",
            description="Send a message to Astrid and get a response.",
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The message to send to Astrid"},
                    "session_id": {"type": "string", "description": "Optional session ID for conversation continuity"},
                },
                "required": ["message"],
            },
        ),
        Tool(
            name="remember",
            description="Store a fact in Astrid's persistent memory.",
            inputSchema={
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "The fact to remember"},
                    "subject": {"type": "string", "description": "The subject/topic of the fact"},
                },
                "required": ["fact"],
            },
        ),
        Tool(
            name="recall",
            description="Retrieve relevant memories from Astrid's memory store.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for in memory"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="proxy_health",
            description="Check if the Reasoning Layer proxy is running and healthy.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="get_context",
            description="Get the current reasoning layer context including nap state and session info.",
            inputSchema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Optional session ID"},
                },
            },
        ),
        Tool(
            name="route",
            description="Route a task through Astrid's task classifier to determine model and approach.",
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The message to classify and route"},
                },
                "required": ["message"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            if name == "chat":
                payload = {
                    "messages": [{"role": "user", "content": arguments["message"]}],
                    "call_site": "mcp",
                    "session_id": arguments.get("session_id", "mcp-default"),
                }
                r = await client.post(f"{PROXY_URL}/complete", json=payload)
                r.raise_for_status()
                data = r.json()
                content = data.get("response") or data.get("content") or str(data)
                return [TextContent(type="text", text=content)]

            elif name == "remember":
                payload = {
                    "fact": arguments["fact"],
                    "subject": arguments.get("subject", "general"),
                    "confidence": 1.0,
                }
                r = await client.post(f"{PROXY_URL}/memory/remember", json=payload)
                r.raise_for_status()
                return [TextContent(type="text", text="Remembered.")]

            elif name == "recall":
                payload = {"query": arguments["query"]}
                r = await client.post(f"{PROXY_URL}/memory/recall", json=payload)
                r.raise_for_status()
                data = r.json()
                results = data.get("results", [])
                if not results:
                    return [TextContent(type="text", text="No memories found.")]
                text = "\n\n".join(
                    f"[{m.get('subject', 'general')}] {m.get('fact', '')}"
                    for m in results
                )
                return [TextContent(type="text", text=text)]

            elif name == "proxy_health":
                r = await client.get(f"{PROXY_URL}/health")
                r.raise_for_status()
                return [TextContent(type="text", text=json.dumps(r.json(), indent=2))]

            elif name == "get_context":
                r = await client.get(f"{PROXY_URL}/health")
                r.raise_for_status()
                health = r.json()
                session_id = arguments.get("session_id")
                context = {"health": health}
                if session_id:
                    sr = await client.get(f"{PROXY_URL}/session/{session_id}")
                    if sr.status_code == 200:
                        context["session"] = sr.json()
                return [TextContent(type="text", text=json.dumps(context, indent=2))]

            elif name == "route":
                payload = {"message": arguments["message"]}
                r = await client.post(f"{PROXY_URL}/route", json=payload)
                r.raise_for_status()
                return [TextContent(type="text", text=json.dumps(r.json(), indent=2))]

            else:
                return [TextContent(type="text", text=f"Unknown tool: {name}")]

        except httpx.ConnectError:
            return [TextContent(type="text", text=f"Cannot connect to proxy at {PROXY_URL}. Is it running?")]
        except Exception as e:
            return [TextContent(type="text", text=f"Error: {e}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())

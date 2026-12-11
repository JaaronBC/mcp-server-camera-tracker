# Handles registry behavior.
from typing import Any

from mcp.server import MCPServer

from . import execution_trace


class TracedMCPServer(MCPServer):
    """MCPServer that records every tool execution in the execution trace."""

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        client_call_id = execution_trace.client_call_id_from_context(context)
        with execution_trace.ServerToolScope(name, arguments, client_call_id):
            return await super().call_tool(name, arguments, context)


mcp = TracedMCPServer("Object Behavior Assistant")

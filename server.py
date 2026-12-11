# Handles server behavior.
from agents.registry import mcp

# Import tools
from agents.observation import tools as _observation_tools
from agents.orchestration.tools import orchestration as _orchestration_tools
from agents.reasoning import tools as _reasoning_tools
from agents.tracking.tools import visual_tracking as _tracking_visual_tracking_tools

if __name__ == "__main__":
    from agents import execution_trace

    execution_trace.set_process_role("mcp_server")
    mcp.run()
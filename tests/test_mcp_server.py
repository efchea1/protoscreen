import asyncio

from mcp_server.server import mcp


def test_three_tools_are_registered() -> None:
    tools = asyncio.run(mcp.list_tools())
    names = sorted(tool.name for tool in tools)
    assert names == ["evaluate_batch", "extract_eligibility", "screen_patient"]

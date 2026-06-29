"""Adapter for pydantic_ai 2.0+ MCP migration.

In pydantic_ai>=2.0, ``MCPServerStreamableHTTP`` was replaced by
``MCPToolset``. This adapter provides a thin wrapper so callers can
pass a URL string + optional timeout and get back an ``MCPToolset``
that works with pydantic_ai 2.x.
"""

from __future__ import annotations

from pydantic_ai.mcp import MCPToolset


def make_mcp_toolset(url: str, *, timeout: float | None = None) -> MCPToolset:
    """Create an MCPToolset from a URL string.

    MCPToolset accepts a URL string as its ``client`` argument (fastmcp
    auto-builds the streamable-HTTP transport). The ``timeout`` is
    forwarded via ``read_timeout``.

    Parameters
    ----------
    url : str
        MCP server URL (e.g. ``"http://localhost:8000/mcp"``).
    timeout : float | None
        Optional read timeout in seconds.

    Returns
    -------
    MCPToolset
        A configured MCPToolset instance.
    """
    if timeout is None:
        return MCPToolset(client=url)
    return MCPToolset(client=url, read_timeout=timeout)

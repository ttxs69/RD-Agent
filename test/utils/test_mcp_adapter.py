"""Tests for the pydantic_ai 2.0+ MCP migration adapter.

Verifies that make_mcp_toolset() correctly wraps MCPToolset with
optional timeout forwarding.
"""

import unittest
from unittest import mock


class TestMakeMcpToolset(unittest.TestCase):
    """make_mcp_toolset must create MCPToolset from a URL string."""

    def test_accepts_url_without_timeout(self):
        from rdagent.components.agent import mcp_adapter

        with mock.patch.object(mcp_adapter, "MCPToolset") as toolset_cls:
            toolset_cls.return_value = mock.Mock()
            result = mcp_adapter.make_mcp_toolset("http://localhost:8000/mcp")
            toolset_cls.assert_called_once_with(client="http://localhost:8000/mcp")
            self.assertIsNotNone(result)

    def test_accepts_url_and_timeout(self):
        from rdagent.components.agent import mcp_adapter

        with mock.patch.object(mcp_adapter, "MCPToolset") as toolset_cls:
            toolset_cls.return_value = mock.Mock()
            result = mcp_adapter.make_mcp_toolset(
                "http://localhost:8000/mcp", timeout=30.0
            )
            toolset_cls.assert_called_once_with(
                client="http://localhost:8000/mcp", read_timeout=30.0
            )
            self.assertIsNotNone(result)

    def test_timeout_none_does_not_pass_read_timeout(self):
        """When timeout is explicitly None, read_timeout must not be passed."""
        from rdagent.components.agent import mcp_adapter

        with mock.patch.object(mcp_adapter, "MCPToolset") as toolset_cls:
            toolset_cls.return_value = mock.Mock()
            mcp_adapter.make_mcp_toolset("http://example.com/mcp", timeout=None)
            call_kwargs = toolset_cls.call_args
            self.assertNotIn("read_timeout", call_kwargs.kwargs)


if __name__ == "__main__":
    unittest.main()

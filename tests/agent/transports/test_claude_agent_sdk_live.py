"""Live integration tests for the Claude Agent SDK transport.

These tests run the real SDK against the local ``claude`` CLI. They are
the load-bearing verification of our message-lifecycle assumptions —
the mocked unit tests in ``test_claude_agent_sdk_transport.py`` will
happily pass regardless of whether our stop-condition matches the actual
SDK behavior, so live runs are what catch a wrong model.

Skipped when:
  * ``claude-agent-sdk`` is not importable (extra not installed),
  * the ``claude`` CLI is not on PATH,
  * ``~/.claude/`` looks unconfigured (no credentials),
  * the ``RUN_CLAUDE_SDK_LIVE_TESTS`` env var is not set to ``1`` (these
    tests cost subscription/API quota and time, so they're opt-in even
    when prerequisites are satisfied).

Run manually:
    RUN_CLAUDE_SDK_LIVE_TESTS=1 \\
        uv run pytest tests/agent/transports/test_claude_agent_sdk_live.py -v
"""

from __future__ import annotations

import os
import shutil
import pytest


pytestmark = pytest.mark.timeout(120)


def _skip_unless_live_env_ready():
    if os.environ.get("RUN_CLAUDE_SDK_LIVE_TESTS") != "1":
        pytest.skip("set RUN_CLAUDE_SDK_LIVE_TESTS=1 to run live tests")
    if shutil.which("claude") is None:
        pytest.skip("`claude` CLI not on PATH")
    try:
        import claude_agent_sdk  # noqa: F401
    except ImportError:
        pytest.skip("claude-agent-sdk extra not installed")
    from agent.claude_agent_sdk_adapter import claude_credentials_present
    if not claude_credentials_present():
        pytest.skip("~/.claude/ not configured")


@pytest.fixture(autouse=True)
def _live_gate():
    _skip_unless_live_env_ready()


HERMES_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    },
]


SYSTEM_PROMPT = (
    "You are a calculator. Use the provided tools for arithmetic. "
    "When the user asks for multiple computations in one request, emit "
    "all the corresponding tool calls in your SAME assistant turn so "
    "they run in parallel."
)


def _invoke(messages, tools=None):
    from agent.transports import get_transport
    from agent.claude_agent_sdk_adapter import invoke_sdk_sync

    transport = get_transport("claude_agent_sdk")
    api_kwargs = transport.build_kwargs(
        model=None,  # use subscription default
        messages=messages,
        tools=tools,
    )
    raw = invoke_sdk_sync(api_kwargs)
    return transport, raw, transport.normalize_response(raw)


class TestLiveTurnShapes:
    """Three live turn shapes, validated against the real SDK."""

    def test_text_only(self):
        _, raw, nr = _invoke(
            [
                {"role": "system", "content": "Reply with exactly the word OK."},
                {"role": "user", "content": "Acknowledge."},
            ],
            tools=None,
        )
        assert raw.stop_signal in {"result_success", "stream_end"}
        assert nr.tool_calls is None
        assert nr.content is not None
        assert "OK" in nr.content.upper()
        assert nr.finish_reason == "stop"

    def test_single_tool(self):
        _, raw, nr = _invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "What is 17 + 25? Use the add tool."},
            ],
            tools=HERMES_TOOLS,
        )
        assert nr.tool_calls is not None, (
            f"expected tool_calls, got stop_signal={raw.stop_signal} "
            f"content={nr.content!r}"
        )
        assert any(tc.name == "add" for tc in nr.tool_calls)
        assert nr.finish_reason == "tool_calls"

    def test_parallel_multi_tool(self):
        """Confirms the algorithm handles parallel tool_use correctly.

        IMPORTANT: the model running behind the Claude Code CLI may
        choose serial tool calls regardless of the prompt. If we observe
        only one tool_use, that's a model/CLI policy artifact, not a
        bug in the transport — so we assert the SHAPE is correct
        (>=1 tool_calls, all known names) and xfail the
        strict ==2 expectation. The mocked unit test
        ``test_parallel_multi_tool`` in the sibling file exercises the
        N>=2 normalization path.
        """
        _, raw, nr = _invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    "I need two independent results in one assistant turn: "
                    "(1) 7 + 8 and (2) 3 * 9. Emit BOTH tool calls in "
                    "parallel, in the same assistant turn — do not call "
                    "them sequentially."
                )},
            ],
            tools=HERMES_TOOLS,
        )
        assert nr.tool_calls is not None, (
            f"expected at least one tool_call, got stop_signal="
            f"{raw.stop_signal} content={nr.content!r}"
        )
        assert all(tc.name in {"add", "multiply"} for tc in nr.tool_calls)
        assert nr.finish_reason == "tool_calls"
        if len(nr.tool_calls) < 2:
            pytest.xfail(
                "subscription CLI emitted serial tool calls instead of "
                "parallel — see plugin README for the known limitation."
            )
        names = sorted(tc.name for tc in nr.tool_calls)
        assert names == ["add", "multiply"]


class TestLiveMcpIsolation:
    """Confirm only Hermes tools reach the SDK init message.

    The risk: a user with connected Claude.ai MCP servers (Gmail, Drive,
    etc.) would otherwise see their tools injected into the prompt and
    Claude could call them unexpectedly. The transport must isolate.
    """

    def test_no_leakage(self):
        # We don't have a clean hook to inspect the SDK's init message
        # via our normal entry points, so do a direct SDK call here
        # mirroring the same options the adapter uses.
        import anyio
        from claude_agent_sdk import (
            ClaudeAgentOptions, ClaudeSDKClient,
            SystemMessage, ResultMessage,
            create_sdk_mcp_server,
        )
        from agent.claude_agent_sdk_adapter import (
            _HERMES_MCP_SERVER, build_mcp_tools,
        )

        mcp_tools = build_mcp_tools(HERMES_TOOLS)
        allowed = [f"mcp__{_HERMES_MCP_SERVER}__{t.name}" for t in mcp_tools]
        server = create_sdk_mcp_server(
            name=_HERMES_MCP_SERVER, version="0.1.0", tools=mcp_tools,
        )
        options = ClaudeAgentOptions(
            tools=[],
            mcp_servers={_HERMES_MCP_SERVER: server},
            allowed_tools=allowed,
            setting_sources=[],
            strict_mcp_config=True,
            max_turns=1,
            system_prompt="reply with 'ok'",
        )

        tools_seen = []

        async def _run():
            async with ClaudeSDKClient(options=options) as client:
                await client.query("hi")
                async for msg in client.receive_response():
                    if isinstance(msg, SystemMessage) and msg.data.get("subtype") == "init":
                        tools_seen.extend(msg.data.get("tools", []))
                    if isinstance(msg, ResultMessage):
                        break

        anyio.run(_run)

        # Only the Hermes tools should appear; nothing else.
        extra = [t for t in tools_seen if t not in set(allowed)]
        assert not extra, f"unexpected tools in init: {extra}"
        assert sorted(tools_seen) == sorted(allowed)

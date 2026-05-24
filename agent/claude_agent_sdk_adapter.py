"""Adapter helpers for the Claude Agent SDK provider.

This module bridges Hermes's synchronous transport contract with the
Claude Agent SDK's async, stream-based interface. The SDK ships its own
agent loop; we explicitly do NOT let it run that loop. We:

  * register Hermes tool definitions as caller-owned MCP tools with
    no-op handlers,
  * disable every built-in tool and user-settings inheritance via
    ``tools=[]``, ``setting_sources=[]``, ``strict_mcp_config=True``,
  * issue exactly one user prompt per Hermes turn,
  * walk the stream, capture text + tool_use content blocks, and stop
    at the first ``UserMessage`` (the SDK is about to feed tool results
    back — turn 1 is done) or ``ResultMessage`` (text-only termination).

The tool body is a no-op — Hermes owns tool execution. ``max_turns=1`` is
belt-and-suspenders so the SDK can never produce a second assistant turn.

History is flattened into a single string prompt per call (the SDK takes a
single user prompt). This loses cross-turn prompt caching; see the plugin
README for the rationale and the post-2026-06-15 smoke-test procedure for
subscription billing.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# Prefix the SDK applies to MCP tool names: "mcp__<server>__<tool>".
_HERMES_MCP_SERVER = "hermes"
_HERMES_TOOL_PREFIX = f"mcp__{_HERMES_MCP_SERVER}__"


@dataclass
class CapturedTurn:
    """One assistant turn captured from the SDK stream.

    This is the "raw response" the transport's ``normalize_response``
    consumes. Mirrors the subset of SDK events we care about — no SDK
    types leak past this dataclass.
    """

    text_parts: List[str] = field(default_factory=list)
    thinking_parts: List[str] = field(default_factory=list)
    tool_uses: List[Dict[str, Any]] = field(default_factory=list)
    # "user_message" | "result_success" | "result_error_max_turns" |
    # "result_error_other" | "interrupt" — used by normalize_response to
    # pick the right finish_reason.
    stop_signal: str = ""
    result_subtype: Optional[str] = None
    result_is_error: bool = False


# ---------------------------------------------------------------------------
# Auth detection
# ---------------------------------------------------------------------------


def claude_credentials_present(home: Optional[Path] = None) -> bool:
    """Return True if the local Claude Code CLI appears authenticated.

    Checked by inspecting ``~/.claude/`` (or ``$home``). Presence of a
    directory is sufficient — we never read the credential files
    ourselves; the SDK and CLI own that flow.
    """
    if home is None:
        home_env = os.environ.get("HOME")
        if not home_env:
            return False
        home = Path(home_env)
    claude_dir = home / ".claude"
    return claude_dir.is_dir()


def claude_subscription_auto_enabled() -> bool:
    """Auto-detect whether the claude-subscription provider should activate.

    Activates when:
      * ``HERMES_CLAUDE_SUBSCRIPTION_AUTH=1`` is set explicitly, OR
      * ``~/.claude/`` exists AND no ``ANTHROPIC_API_KEY`` is set
        (so we won't override an explicitly-configured API-key setup).
    """
    if os.environ.get("HERMES_CLAUDE_SUBSCRIPTION_AUTH") == "1":
        return True
    if os.environ.get("ANTHROPIC_API_KEY"):
        return False
    return claude_credentials_present()


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


def _hermes_tool_to_mcp(tool_def: Dict[str, Any]):
    """Wrap one Hermes/OpenAI tool definition as a no-op SdkMcpTool.

    Hermes tools are dicts of the OpenAI ``{"type":"function","function":{
    "name","description","parameters"}}`` shape. We pull name, description,
    and parameters (JSON Schema) and bind a no-op async handler — Hermes
    executes the tool itself; the SDK must never run our body.
    """
    from claude_agent_sdk import SdkMcpTool

    fn = tool_def.get("function") or {}
    name = fn.get("name") or tool_def.get("name") or ""
    description = fn.get("description") or tool_def.get("description") or ""
    parameters = fn.get("parameters") or tool_def.get("parameters") or {
        "type": "object",
        "properties": {},
    }

    async def _noop_handler(_args: Any) -> Dict[str, Any]:
        # Hermes owns the loop; this body must never be reached in
        # practice because we interrupt the SDK stream before any tool
        # executes. Returning a structured no-op keeps things safe if
        # the stream somehow proceeds past our stop condition (e.g.,
        # under future SDK versions with different ordering).
        return {"content": [{"type": "text", "text": ""}]}

    return SdkMcpTool(
        name=name,
        description=description,
        input_schema=parameters,
        handler=_noop_handler,
    )


def build_mcp_tools(tools: Optional[List[Dict[str, Any]]]):
    """Build the in-process MCP tool list for the SDK.

    Returns a list of ``SdkMcpTool`` (may be empty for text-only turns).
    """
    if not tools:
        return []
    return [_hermes_tool_to_mcp(t) for t in tools if t]


def strip_hermes_mcp_prefix(name: str) -> str:
    """Strip the ``mcp__hermes__`` prefix the SDK adds to MCP tool names.

    Hermes's executor looks up tools by their Hermes-side name, so the
    transport must un-prefix before emitting ``ToolCall.name``.
    """
    if name.startswith(_HERMES_TOOL_PREFIX):
        return name[len(_HERMES_TOOL_PREFIX):]
    return name


# ---------------------------------------------------------------------------
# Message flattening
# ---------------------------------------------------------------------------


def _stringify_content(content: Any) -> str:
    """Best-effort flatten OpenAI message ``content`` to text.

    ``content`` may be a string OR a list of OpenAI content parts
    (``{"type":"text","text":"..."}``, image_url, etc.). Non-text parts
    are summarized so the model at least knows they were there; full
    multimodal handling is out of scope for this provider initially.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type")
                if ptype == "text":
                    out.append(str(part.get("text") or ""))
                elif ptype == "image_url":
                    out.append("[image omitted]")
                else:
                    out.append(f"[{ptype} omitted]")
            else:
                out.append(str(part))
        return "\n".join(p for p in out if p)
    return str(content)


def flatten_messages(messages: List[Dict[str, Any]]) -> tuple[str, str]:
    """Render OpenAI-format messages into (system_prompt, user_prompt).

    Strategy:
      * All ``system`` messages are concatenated into ``system_prompt``.
      * All non-system history *except the final user message* is
        rendered as a transcript appended to ``system_prompt`` under
        a ``--- CONVERSATION HISTORY ---`` divider.
      * The final user message becomes the live ``user_prompt``.

    Trade-off: this destroys cross-turn prompt caching (the system_prompt
    changes every turn). Documented in the plugin README. The alternative
    — using SDK session resume — would put conversation memory inside the
    CLI's session store, which Hermes does not own and cannot guarantee.
    """
    systems: List[str] = []
    history: List[Dict[str, Any]] = []
    final_user: Optional[Dict[str, Any]] = None

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            systems.append(_stringify_content(msg.get("content")))
        else:
            history.append(msg)

    # Detach the final user message — that's the live prompt.
    for i in range(len(history) - 1, -1, -1):
        if history[i].get("role") == "user":
            final_user = history.pop(i)
            break

    system_prompt = "\n\n".join(s for s in systems if s).strip()

    if history:
        lines: List[str] = []
        for msg in history:
            role = (msg.get("role") or "").strip()
            text = _stringify_content(msg.get("content"))
            tool_calls = msg.get("tool_calls") or []
            if role == "assistant":
                if text:
                    lines.append(f"Assistant: {text}")
                for tc in tool_calls:
                    fn = (tc or {}).get("function") or {}
                    nm = fn.get("name", "")
                    args = fn.get("arguments", "")
                    lines.append(f"Assistant tool_call: {nm}({args})")
            elif role == "tool":
                tcid = msg.get("tool_call_id", "")
                lines.append(f"Tool result ({tcid}): {text}")
            elif role == "user":
                lines.append(f"User: {text}")
            else:
                lines.append(f"{role}: {text}")
        transcript = "\n".join(lines)
        if system_prompt:
            system_prompt = (
                system_prompt
                + "\n\n--- CONVERSATION HISTORY ---\n"
                + transcript
            )
        else:
            system_prompt = "--- CONVERSATION HISTORY ---\n" + transcript

    user_prompt = _stringify_content(final_user.get("content")) if final_user else ""
    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Async SDK invocation + sync bridge
# ---------------------------------------------------------------------------


async def consume_stream(
    receive_response,
    *,
    interrupt=None,
) -> CapturedTurn:
    """Stop-condition algorithm — extracted so it can be unit-tested.

    ``receive_response`` is an async iterable that yields SDK message
    objects (``AssistantMessage`` / ``UserMessage`` / ``ResultMessage`` /
    others). ``interrupt`` is an optional async no-arg callable invoked
    when we stop on ``UserMessage`` — wired to ``client.interrupt`` in
    the real path so the SDK does not race a second tool execution.

    The SDK source (claude_agent_sdk/_internal/message_parser.py:126-179)
    parses each CLI ``assistant`` JSON event into a SINGLE
    ``AssistantMessage`` whose ``content`` is the FULL list of content
    blocks the event carries. In practice the CLI emits one such event
    per finalized content block during streaming — so a multi-tool turn
    can arrive as either:
      (A) one AssistantMessage with content=[ToolUseBlock, ToolUseBlock]
      (B) multiple AssistantMessages each with content=[ToolUseBlock]
    Both shapes funnel through this loop identically: we iterate every
    block of every AssistantMessage we see before the terminator.
    """
    from claude_agent_sdk import (
        AssistantMessage,
        UserMessage,
        ResultMessage,
        TextBlock,
        ThinkingBlock,
        ToolUseBlock,
    )

    captured = CapturedTurn()
    async for msg in receive_response:
        if isinstance(msg, AssistantMessage):
            for blk in msg.content:
                if isinstance(blk, TextBlock):
                    captured.text_parts.append(blk.text)
                elif isinstance(blk, ThinkingBlock):
                    thinking = getattr(blk, "thinking", "") or ""
                    if thinking:
                        captured.thinking_parts.append(thinking)
                elif isinstance(blk, ToolUseBlock):
                    captured.tool_uses.append(
                        {
                            "id": blk.id,
                            "name": blk.name,
                            "input": blk.input,
                        }
                    )
        elif isinstance(msg, UserMessage):
            captured.stop_signal = "user_message"
            if interrupt is not None:
                try:
                    await interrupt()
                except Exception:
                    pass
            break
        elif isinstance(msg, ResultMessage):
            captured.result_subtype = msg.subtype
            captured.result_is_error = bool(msg.is_error)
            captured.stop_signal = (
                "result_error" if msg.is_error else "result_success"
            )
            break

    if not captured.stop_signal:
        captured.stop_signal = "stream_end"
    return captured


async def _invoke_sdk_async(
    *,
    user_prompt: str,
    system_prompt: str,
    mcp_tools: List[Any],
    allowed_tool_names: List[str],
    model: Optional[str] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> CapturedTurn:
    """Run one Hermes turn through the Agent SDK and return the captured turn."""
    from claude_agent_sdk import (
        ClaudeAgentOptions,
        ClaudeSDKClient,
        create_sdk_mcp_server,
    )

    mcp_server = create_sdk_mcp_server(
        name=_HERMES_MCP_SERVER,
        version="0.1.0",
        tools=mcp_tools,
    )
    options_kwargs: Dict[str, Any] = dict(
        tools=[],
        mcp_servers={_HERMES_MCP_SERVER: mcp_server},
        allowed_tools=allowed_tool_names,
        setting_sources=[],
        strict_mcp_config=True,
        max_turns=1,
    )
    if system_prompt:
        options_kwargs["system_prompt"] = system_prompt
    if model:
        options_kwargs["model"] = model
    if extra_env:
        options_kwargs["env"] = extra_env

    options = ClaudeAgentOptions(**options_kwargs)

    async with ClaudeSDKClient(options=options) as client:
        await client.query(user_prompt)
        return await consume_stream(
            client.receive_response(),
            interrupt=client.interrupt,
        )


def invoke_sdk_sync(api_kwargs: Dict[str, Any]) -> CapturedTurn:
    """Synchronous bridge — called from ``chat_completion_helpers._call``.

    ``api_kwargs`` is the dict built by ``ClaudeAgentSdkTransport.build_kwargs``.
    Returns the raw ``CapturedTurn`` for ``normalize_response`` to consume.

    The call site runs inside a daemon thread (see the threaded ``_call`` in
    ``agent/chat_completion_helpers.py``), so blocking via ``anyio.run`` is
    safe — there is no surrounding event loop to deadlock.
    """
    import anyio

    async def _runner() -> CapturedTurn:
        return await _invoke_sdk_async(
            user_prompt=api_kwargs.get("user_prompt", ""),
            system_prompt=api_kwargs.get("system_prompt", ""),
            mcp_tools=api_kwargs.get("mcp_tools") or [],
            allowed_tool_names=api_kwargs.get("allowed_tool_names") or [],
            model=api_kwargs.get("model"),
            extra_env=api_kwargs.get("extra_env"),
        )

    return anyio.run(_runner)

"""Claude Agent SDK transport.

Maps Hermes's synchronous ``ProviderTransport`` contract onto the
``claude-agent-sdk`` package, which authenticates through the local
``claude`` CLI (subscription auth) rather than an Anthropic API key.

The transport itself does not call the SDK — it produces an
``api_kwargs`` dict that the dispatcher in
``agent/chat_completion_helpers.py`` hands to
``agent.claude_agent_sdk_adapter.invoke_sdk_sync``. The returned
``CapturedTurn`` is what ``normalize_response`` consumes.

We deliberately do NOT use the SDK's agent loop. See the module docstring
of ``agent/claude_agent_sdk_adapter.py`` for the contract.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from agent.transports.base import ProviderTransport
from agent.transports.types import NormalizedResponse, ToolCall


_FINISH_REASON_MAP = {
    "user_message": "tool_calls",   # turn 1 ended because tool execution started
    "result_success": "stop",       # text-only termination
    "result_error": "stop",         # SDK reported an error result; let caller decide
    "stream_end": "stop",
    "interrupt": "stop",
}


class ClaudeAgentSdkTransport(ProviderTransport):
    """Transport for ``api_mode='claude_agent_sdk'``.

    All SDK plumbing lives in ``agent.claude_agent_sdk_adapter``.
    """

    @property
    def api_mode(self) -> str:
        return "claude_agent_sdk"

    def convert_messages(
        self, messages: List[Dict[str, Any]], **kwargs
    ) -> tuple[str, str]:
        """Flatten OpenAI-format messages into (system_prompt, user_prompt)."""
        from agent.claude_agent_sdk_adapter import flatten_messages

        return flatten_messages(messages)

    def convert_tools(self, tools: List[Dict[str, Any]]) -> List[Any]:
        """Build SdkMcpTool objects from Hermes/OpenAI tool definitions."""
        from agent.claude_agent_sdk_adapter import build_mcp_tools

        return build_mcp_tools(tools)

    def build_kwargs(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **params,
    ) -> Dict[str, Any]:
        """Build the dispatcher payload for invoke_sdk_sync.

        Returns a dict whose keys are consumed by
        ``agent.claude_agent_sdk_adapter.invoke_sdk_sync``:
          * ``user_prompt`` (str)
          * ``system_prompt`` (str)
          * ``mcp_tools`` (list[SdkMcpTool])
          * ``allowed_tool_names`` (list[str])
          * ``model`` (str | None)
          * ``extra_env`` (dict[str,str] | None)
        """
        from agent.claude_agent_sdk_adapter import (
            _HERMES_TOOL_PREFIX,
            build_mcp_tools,
            flatten_messages,
        )

        system_prompt, user_prompt = flatten_messages(messages)
        mcp_tools = build_mcp_tools(tools)
        allowed = [f"{_HERMES_TOOL_PREFIX}{t.name}" for t in mcp_tools]

        # The model string is optional — if omitted, the SDK uses the
        # subscription's default (whatever the CLI is configured for).
        sdk_model: Optional[str] = model or None

        return {
            "user_prompt": user_prompt,
            "system_prompt": system_prompt,
            "mcp_tools": mcp_tools,
            "allowed_tool_names": allowed,
            "model": sdk_model,
            "extra_env": params.get("extra_env"),
        }

    def normalize_response(self, response: Any, **kwargs) -> NormalizedResponse:
        """Normalize a CapturedTurn into a NormalizedResponse.

        ``response`` is a ``CapturedTurn`` produced by ``invoke_sdk_sync``.
        """
        from agent.claude_agent_sdk_adapter import (
            CapturedTurn,
            strip_hermes_mcp_prefix,
        )

        if not isinstance(response, CapturedTurn):
            raise TypeError(
                f"ClaudeAgentSdkTransport expected CapturedTurn, "
                f"got {type(response).__name__}"
            )

        tool_calls: List[ToolCall] = []
        for tu in response.tool_uses:
            tool_calls.append(
                ToolCall(
                    id=tu.get("id"),
                    name=strip_hermes_mcp_prefix(tu.get("name") or ""),
                    arguments=json.dumps(tu.get("input") or {}),
                )
            )

        # Finish reason: prefer the explicit signal; if there are
        # tool_calls but the stop_signal is something else, still flag
        # tool_calls so the agent loop runs the tools.
        finish_reason = _FINISH_REASON_MAP.get(response.stop_signal, "stop")
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        text = "\n".join(p for p in response.text_parts if p).strip() or None
        reasoning = (
            "\n\n".join(p for p in response.thinking_parts if p).strip() or None
        )

        provider_data: Dict[str, Any] = {}
        if response.result_subtype:
            provider_data["sdk_result_subtype"] = response.result_subtype
        if response.stop_signal:
            provider_data["sdk_stop_signal"] = response.stop_signal

        return NormalizedResponse(
            content=text,
            tool_calls=tool_calls or None,
            finish_reason=finish_reason,
            reasoning=reasoning,
            usage=None,  # see README: usage not extracted yet
            provider_data=provider_data or None,
        )

    def validate_response(self, response: Any) -> bool:
        from agent.claude_agent_sdk_adapter import CapturedTurn

        if not isinstance(response, CapturedTurn):
            return False
        # Either text or a tool_use is a valid turn. An empty
        # CapturedTurn with no content and no tool calls is invalid.
        if response.text_parts or response.tool_uses:
            return True
        # Allow text-only termination with empty body if the SDK said success.
        return response.stop_signal == "result_success"


# Auto-register on import.
from agent.transports import register_transport  # noqa: E402

register_transport("claude_agent_sdk", ClaudeAgentSdkTransport)

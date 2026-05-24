"""Unit tests for the Claude Agent SDK transport.

These tests pin the format-conversion / normalization contract without
calling the SDK or the ``claude`` CLI. The live lifecycle (text-only,
single-tool, parallel-multi-tool) is exercised by the dedicated
integration test in ``tests/agent/transports/test_claude_agent_sdk_live.py``
— the user-visible reasoning here is that mocked tests encode whatever
lifecycle model the author had in mind, so the live test is what
ultimately validates that model.
"""

from __future__ import annotations

import json
import os
import pytest

from agent.transports import get_transport
from agent.transports.types import NormalizedResponse, ToolCall


@pytest.fixture
def transport():
    import agent.transports.claude_agent_sdk  # noqa: F401
    return get_transport("claude_agent_sdk")


class TestRegistration:
    def test_api_mode(self, transport):
        assert transport.api_mode == "claude_agent_sdk"

    def test_registered(self, transport):
        assert transport is not None


class TestFlattenMessages:
    def test_system_plus_user(self):
        from agent.claude_agent_sdk_adapter import flatten_messages
        sys_prompt, user_prompt = flatten_messages([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi."},
        ])
        assert sys_prompt == "Be brief."
        assert user_prompt == "Hi."

    def test_history_appears_under_divider(self):
        from agent.claude_agent_sdk_adapter import flatten_messages
        sys_prompt, user_prompt = flatten_messages([
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ])
        assert "--- CONVERSATION HISTORY ---" in sys_prompt
        assert "User: Q1" in sys_prompt
        assert "Assistant: A1" in sys_prompt
        # Final user message is the live prompt — must NOT appear in transcript.
        assert "Q2" not in sys_prompt
        assert user_prompt == "Q2"

    def test_multimodal_content_summarized(self):
        from agent.claude_agent_sdk_adapter import flatten_messages
        sys_prompt, user_prompt = flatten_messages([
            {"role": "user", "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ]},
        ])
        assert "look at this" in user_prompt
        assert "[image omitted]" in user_prompt

    def test_tool_call_history_rendered(self):
        from agent.claude_agent_sdk_adapter import flatten_messages
        sys_prompt, _ = flatten_messages([
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"function": {"name": "add", "arguments": '{"a":1,"b":2}'}}
            ]},
            {"role": "tool", "tool_call_id": "tc1", "content": "3"},
            {"role": "user", "content": "thanks"},
        ])
        assert "Assistant tool_call: add(" in sys_prompt
        assert "Tool result (tc1): 3" in sys_prompt


class TestBuildMcpTools:
    def test_empty(self):
        from agent.claude_agent_sdk_adapter import build_mcp_tools
        assert build_mcp_tools(None) == []
        assert build_mcp_tools([]) == []

    def test_schema_passthrough(self):
        from agent.claude_agent_sdk_adapter import build_mcp_tools
        tools = [{
            "type": "function",
            "function": {
                "name": "add",
                "description": "Sum two numbers",
                "parameters": {"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"},
                }},
            },
        }]
        built = build_mcp_tools(tools)
        assert len(built) == 1
        assert built[0].name == "add"
        assert built[0].description == "Sum two numbers"
        assert built[0].input_schema["properties"]["a"]["type"] == "integer"


class TestStripPrefix:
    def test_strips_hermes_prefix(self):
        from agent.claude_agent_sdk_adapter import strip_hermes_mcp_prefix
        assert strip_hermes_mcp_prefix("mcp__hermes__add") == "add"

    def test_leaves_unrelated_names_alone(self):
        from agent.claude_agent_sdk_adapter import strip_hermes_mcp_prefix
        assert strip_hermes_mcp_prefix("Write") == "Write"
        assert strip_hermes_mcp_prefix("mcp__other__thing") == "mcp__other__thing"


class TestAuthDetection:
    def test_explicit_env_forces_enable(self, monkeypatch, tmp_path):
        from agent.claude_agent_sdk_adapter import claude_subscription_auto_enabled
        monkeypatch.setenv("HERMES_CLAUDE_SUBSCRIPTION_AUTH", "1")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-...")
        monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.claude here
        assert claude_subscription_auto_enabled() is True

    def test_api_key_blocks_auto(self, monkeypatch, tmp_path):
        from agent.claude_agent_sdk_adapter import claude_subscription_auto_enabled
        monkeypatch.delenv("HERMES_CLAUDE_SUBSCRIPTION_AUTH", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-...")
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".claude").mkdir()
        assert claude_subscription_auto_enabled() is False

    def test_no_creds_no_auto(self, monkeypatch, tmp_path):
        from agent.claude_agent_sdk_adapter import claude_subscription_auto_enabled
        monkeypatch.delenv("HERMES_CLAUDE_SUBSCRIPTION_AUTH", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        assert claude_subscription_auto_enabled() is False

    def test_creds_present_and_no_api_key_enables(self, monkeypatch, tmp_path):
        from agent.claude_agent_sdk_adapter import claude_subscription_auto_enabled
        monkeypatch.delenv("HERMES_CLAUDE_SUBSCRIPTION_AUTH", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".claude").mkdir()
        assert claude_subscription_auto_enabled() is True


class TestNormalizeResponse:
    """Cover the three turn shapes from the spike, plus error cases."""

    def _make_turn(self, **overrides):
        from agent.claude_agent_sdk_adapter import CapturedTurn
        return CapturedTurn(**overrides)

    def test_text_only(self, transport):
        turn = self._make_turn(
            text_parts=["Hello, world."],
            stop_signal="result_success",
            result_subtype="success",
        )
        nr = transport.normalize_response(turn)
        assert isinstance(nr, NormalizedResponse)
        assert nr.content == "Hello, world."
        assert nr.tool_calls is None
        assert nr.finish_reason == "stop"
        assert nr.usage is None

    def test_single_tool(self, transport):
        turn = self._make_turn(
            text_parts=["I'll add those."],
            tool_uses=[
                {"id": "toolu_1", "name": "mcp__hermes__add",
                 "input": {"a": 17, "b": 25}},
            ],
            stop_signal="user_message",
        )
        nr = transport.normalize_response(turn)
        assert nr.content == "I'll add those."
        assert nr.tool_calls is not None and len(nr.tool_calls) == 1
        tc = nr.tool_calls[0]
        assert tc.id == "toolu_1"
        assert tc.name == "add"  # prefix stripped
        assert json.loads(tc.arguments) == {"a": 17, "b": 25}
        assert nr.finish_reason == "tool_calls"

    def test_parallel_multi_tool(self, transport):
        # This is the case that mocked tests pin without exercising the SDK.
        # Live verification of the SDK lifecycle is in the integration test.
        turn = self._make_turn(
            text_parts=["Running both."],
            tool_uses=[
                {"id": "toolu_a", "name": "mcp__hermes__add",
                 "input": {"a": 7, "b": 8}},
                {"id": "toolu_b", "name": "mcp__hermes__multiply",
                 "input": {"a": 3, "b": 9}},
            ],
            stop_signal="user_message",
        )
        nr = transport.normalize_response(turn)
        assert nr.tool_calls is not None and len(nr.tool_calls) == 2
        names = sorted(tc.name for tc in nr.tool_calls)
        assert names == ["add", "multiply"]
        assert nr.finish_reason == "tool_calls"

    def test_finish_reason_tool_calls_overrides_stop_when_tools_present(self, transport):
        turn = self._make_turn(
            tool_uses=[{"id": "x", "name": "mcp__hermes__add",
                        "input": {"a": 1, "b": 2}}],
            stop_signal="stream_end",   # would map to "stop"
        )
        nr = transport.normalize_response(turn)
        assert nr.finish_reason == "tool_calls"

    def test_thinking_blocks_become_reasoning(self, transport):
        turn = self._make_turn(
            text_parts=["ok"],
            thinking_parts=["because reasons"],
            stop_signal="result_success",
        )
        nr = transport.normalize_response(turn)
        assert nr.reasoning == "because reasons"

    def test_rejects_non_captured_turn(self, transport):
        with pytest.raises(TypeError):
            transport.normalize_response({"not": "a CapturedTurn"})

    def test_validate_response_empty_invalid(self, transport):
        from agent.claude_agent_sdk_adapter import CapturedTurn
        empty = CapturedTurn(stop_signal="user_message")
        assert transport.validate_response(empty) is False

    def test_validate_response_text_only_success_valid(self, transport):
        from agent.claude_agent_sdk_adapter import CapturedTurn
        turn = CapturedTurn(text_parts=["hi"], stop_signal="result_success")
        assert transport.validate_response(turn) is True


class TestBuildKwargs:
    def test_packs_expected_keys(self, transport):
        tools = [{
            "type": "function",
            "function": {
                "name": "ping",
                "description": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
        }]
        kw = transport.build_kwargs(
            model="claude-sonnet-4-6",
            messages=[
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Q"},
            ],
            tools=tools,
        )
        assert kw["user_prompt"] == "Q"
        assert kw["system_prompt"] == "S"
        assert kw["model"] == "claude-sonnet-4-6"
        assert len(kw["mcp_tools"]) == 1
        assert kw["allowed_tool_names"] == ["mcp__hermes__ping"]


class TestProviderProfile:
    def test_registered_under_canonical_and_aliases(self):
        from providers import get_provider_profile
        canonical = get_provider_profile("claude-subscription")
        assert canonical is not None
        assert canonical.api_mode == "claude_agent_sdk"
        assert canonical.auth_type == "external_process"
        # aliases
        for alias in ("claude-sdk", "claude-agent-sdk", "claude_subscription"):
            assert get_provider_profile(alias) is canonical, alias

    def test_does_not_collide_with_anthropic(self):
        """The native anthropic provider must remain untouched."""
        from providers import get_provider_profile
        anthropic = get_provider_profile("anthropic")
        claude_sub = get_provider_profile("claude-subscription")
        assert anthropic is not None
        assert claude_sub is not None
        assert anthropic is not claude_sub
        assert anthropic.api_mode == "anthropic_messages"
        assert claude_sub.api_mode == "claude_agent_sdk"


class TestConsumeStreamParallelToolDelivery:
    """Pin the parallel-tool path against BOTH delivery shapes the SDK
    can produce, per ``claude_agent_sdk/_internal/message_parser.py`` —
    the parser builds one ``AssistantMessage`` per CLI ``assistant``
    JSON event, where each event's ``content`` is the full list of
    blocks the event carries. The CLI may bundle multiple blocks into a
    single event OR stream one event per block; ``consume_stream`` must
    handle both identically.

    Live verification of parallel emission through the subscription CLI
    is blocked by the CLI's policy of disabling parallel_tool_use
    (live ``test_parallel_multi_tool`` xfails for this reason) — these
    tests pin the algorithm against the SDK's own data shape so a
    future CLI/model change that does deliver parallel ToolUseBlocks
    cannot regress the consumer silently.
    """

    def _build_message_objects(self):
        """Build real SDK message types so the isinstance checks fire."""
        from claude_agent_sdk import (
            AssistantMessage, UserMessage,
            TextBlock, ToolUseBlock, ToolResultBlock,
        )
        return AssistantMessage, UserMessage, TextBlock, ToolUseBlock, ToolResultBlock

    async def _drive(self, messages):
        """Async-iterate messages into consume_stream, return CapturedTurn."""
        from agent.claude_agent_sdk_adapter import consume_stream

        async def _aiter():
            for m in messages:
                yield m

        return await consume_stream(_aiter(), interrupt=None)

    def test_shape_a_single_assistant_message_with_multiple_tool_uses(self):
        """Shape A: one CLI event delivers all parallel ToolUseBlocks."""
        import anyio
        (AssistantMessage, UserMessage, TextBlock, ToolUseBlock, ToolResultBlock
         ) = self._build_message_objects()

        am = AssistantMessage(
            content=[
                TextBlock(text="Running both."),
                ToolUseBlock(id="t1", name="mcp__hermes__add",
                             input={"a": 7, "b": 8}),
                ToolUseBlock(id="t2", name="mcp__hermes__multiply",
                             input={"a": 3, "b": 9}),
            ],
            model="claude-x",
            parent_tool_use_id=None,
            error=None,
            usage=None,
            message_id="m1",
            stop_reason="tool_use",
        )
        # Tool results would normally come as a UserMessage containing
        # ToolResultBlocks; the SDK uses that to drive turn-2 input.
        um = UserMessage(
            content=[
                ToolResultBlock(tool_use_id="t1", content=None, is_error=None),
                ToolResultBlock(tool_use_id="t2", content=None, is_error=None),
            ],
            parent_tool_use_id=None,
            tool_use_result=None,
        )

        captured = anyio.run(self._drive, [am, um])
        assert captured.stop_signal == "user_message"
        assert captured.text_parts == ["Running both."]
        assert len(captured.tool_uses) == 2
        names = sorted(t["name"] for t in captured.tool_uses)
        assert names == ["mcp__hermes__add", "mcp__hermes__multiply"]

    def test_shape_b_multiple_assistant_messages_each_with_one_tool_use(self):
        """Shape B: CLI streams one event per block (observed in practice)."""
        import anyio
        (AssistantMessage, UserMessage, TextBlock, ToolUseBlock, ToolResultBlock
         ) = self._build_message_objects()

        am_text = AssistantMessage(
            content=[TextBlock(text="Running both.")],
            model="claude-x", parent_tool_use_id=None, error=None,
            usage=None, message_id="m1", stop_reason=None,
        )
        am_tool1 = AssistantMessage(
            content=[ToolUseBlock(id="t1", name="mcp__hermes__add",
                                   input={"a": 7, "b": 8})],
            model="claude-x", parent_tool_use_id=None, error=None,
            usage=None, message_id="m2", stop_reason=None,
        )
        am_tool2 = AssistantMessage(
            content=[ToolUseBlock(id="t2", name="mcp__hermes__multiply",
                                   input={"a": 3, "b": 9})],
            model="claude-x", parent_tool_use_id=None, error=None,
            usage=None, message_id="m3", stop_reason="tool_use",
        )
        um = UserMessage(
            content=[
                ToolResultBlock(tool_use_id="t1", content=None, is_error=None),
                ToolResultBlock(tool_use_id="t2", content=None, is_error=None),
            ],
            parent_tool_use_id=None, tool_use_result=None,
        )

        captured = anyio.run(
            self._drive, [am_text, am_tool1, am_tool2, um]
        )
        assert captured.stop_signal == "user_message"
        assert captured.text_parts == ["Running both."]
        assert len(captured.tool_uses) == 2
        names = sorted(t["name"] for t in captured.tool_uses)
        assert names == ["mcp__hermes__add", "mcp__hermes__multiply"]

    def test_interrupt_called_on_user_message(self):
        """If the SDK starts running tools, we must interrupt to prevent
        the no-op tool body from racing with our captured snapshot."""
        import anyio
        from agent.claude_agent_sdk_adapter import consume_stream
        (AssistantMessage, UserMessage, TextBlock, ToolUseBlock, ToolResultBlock
         ) = self._build_message_objects()

        am = AssistantMessage(
            content=[ToolUseBlock(id="t1", name="mcp__hermes__add",
                                   input={"a": 1, "b": 2})],
            model="x", parent_tool_use_id=None, error=None, usage=None,
            message_id="m1", stop_reason="tool_use",
        )
        um = UserMessage(
            content=[ToolResultBlock(tool_use_id="t1", content=None, is_error=None)],
            parent_tool_use_id=None, tool_use_result=None,
        )

        interrupt_called = []

        async def _interrupt():
            interrupt_called.append(True)

        async def _aiter():
            for m in [am, um]:
                yield m

        async def _run():
            return await consume_stream(_aiter(), interrupt=_interrupt)

        captured = anyio.run(_run)
        assert interrupt_called == [True]
        assert captured.stop_signal == "user_message"


class TestModelSwitchBranch:
    """Pin the B6 arm in agent_runtime_helpers.switch_model.

    Without an explicit claude_agent_sdk arm, /model switching onto our
    provider mid-session falls through to the chat_completions default
    that builds an OpenAI client against our opaque sdk:// base_url —
    silently, no error at switch time, then APIConnectionError on the
    next turn. The user can't /model-switch from `-q` non-interactive
    mode, so this asserting test is the load-bearing coverage. The live
    session-restore path (B5's sibling) was verified end-to-end with
    `hermes --resume <id> -q ...`; the model-switch path is harder to
    drive live without an interactive REPL.
    """

    def _make_agent_with_openai_client(self):
        """Build a minimal stub mimicking an agent post-init on some
        OpenAI-backed provider, so the switch_model code path has
        something to swap out."""
        from types import SimpleNamespace
        agent = SimpleNamespace()
        agent.model = "gpt-4o"
        agent.provider = "openrouter"
        agent.api_mode = "chat_completions"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_key = "old-key"
        # Pretend an OpenAI client is installed.
        agent.client = object()
        agent._client_kwargs = {"api_key": "old-key",
                                 "base_url": "https://openrouter.ai/api/v1"}
        agent._config_context_length = None
        agent._transport_cache = {}
        # Hooks switch_model touches; stub them.
        agent._anthropic_client = None
        agent._anthropic_api_key = None
        agent._anthropic_base_url = None
        agent._is_anthropic_oauth = False
        agent._use_prompt_caching = False
        agent._use_native_cache_layout = False
        agent.context_compressor = SimpleNamespace(
            update_model=lambda **_: None,
            context_length=200_000,
            threshold_tokens=180_000,
        )
        agent._primary_runtime = {}
        agent._create_openai_client = self._fail_if_called
        return agent

    def _fail_if_called(self, *args, **kwargs):
        raise AssertionError(
            "_create_openai_client was called during a /model switch onto "
            "claude-subscription — B6 arm is missing or unreachable. "
            f"args={args!r} kwargs={kwargs!r}"
        )

    def test_switch_to_claude_agent_sdk_does_not_build_openai_client(self, monkeypatch):
        """The critical anti-regression test for B6."""
        from agent import agent_runtime_helpers

        # Stub out the bits of switch_model we don't want to exercise
        # (prompt-caching re-evaluation, model metadata lookups).
        monkeypatch.setattr(
            agent_runtime_helpers, "get_provider_request_timeout",
            lambda *_a, **_k: None,
        )

        agent = self._make_agent_with_openai_client()
        # Drive the switch. switch_model has a lot of post-swap logic
        # (caching, model metadata) — we wrap in try/except so failures
        # AFTER the client arm don't mask a B6 regression. The
        # AssertionError from _fail_if_called would fire BEFORE we reach
        # any of the downstream code.
        try:
            agent_runtime_helpers.switch_model(
                agent,
                new_model="claude-opus-4-7",
                new_provider="claude-subscription",
                api_key="",
                base_url="",
                api_mode="claude_agent_sdk",
            )
        except AssertionError:
            raise  # propagate the B6-regression signal
        except Exception:
            # Downstream code may fail because our stub agent doesn't
            # implement every field switch_model touches — that's fine.
            # We only care about the client-construction arm.
            pass

        # If we got here without _fail_if_called firing, the B6 arm took
        # the switch through the no-client path.
        assert agent.client is None, (
            "agent.client was not cleared on switch to claude-subscription; "
            "B6 arm may be missing"
        )
        assert agent.api_mode == "claude_agent_sdk"
        assert agent.provider == "claude-subscription"
        assert agent.model == "claude-opus-4-7"


class TestStreamingDelegationBranch:
    """Pin the B2 arm in interruptible_streaming_api_call.

    The COMMIT 1 dispatcher only handles the non-streaming path; without
    the B2 delegation, streaming turns (the default UX path in
    conversation_loop.py:1141) fall through to chat.completions.create
    against the opaque sdk:// base_url. Verified live end-to-end via
    `hermes -q ...` which always uses the streaming path; this test
    pins the wire so a future refactor that removes the branch is
    caught synchronously."""

    def test_streaming_dispatcher_has_claude_agent_sdk_branch(self):
        import inspect
        from agent import chat_completion_helpers
        src = inspect.getsource(
            chat_completion_helpers.interruptible_streaming_api_call
        )
        # The B2 branch must be a literal `if agent.api_mode == "claude_agent_sdk"`
        # check, and its body must call `_interruptible_api_call` (the
        # non-streaming delegation per the documented v1 simplification).
        assert 'agent.api_mode == "claude_agent_sdk"' in src, (
            "streaming dispatcher missing 'claude_agent_sdk' branch — B2 regressed"
        )
        # The branch body should delegate to the non-streaming path.
        # Look for it within ~20 lines of the predicate.
        lines = src.splitlines()
        for i, line in enumerate(lines):
            if 'agent.api_mode == "claude_agent_sdk"' in line:
                window = "\n".join(lines[i:i + 25])
                assert "_interruptible_api_call(api_kwargs)" in window, (
                    "B2 branch found but does not delegate to "
                    "_interruptible_api_call — the v1 deliberate-simplification "
                    "contract is broken"
                )
                return
        raise AssertionError("unreachable: branch matched but window logic failed")


class TestBuildApiKwargsBranch:
    """Pin the build_api_kwargs branch (B3 in COMMIT 2b's table). The
    function has per-mode branches for anthropic_messages, bedrock_converse,
    and codex_responses; without an explicit claude_agent_sdk branch it
    falls through to a chat_completions default that builds OpenAI-shaped
    kwargs. invoke_sdk_sync requires {user_prompt, system_prompt,
    mcp_tools, allowed_tool_names, model, extra_env} — anything else means
    an empty prompt and an empty tool list reach the SDK."""

    def _make_stub_agent(self, api_mode):
        from types import SimpleNamespace

        agent = SimpleNamespace()
        agent.api_mode = api_mode
        agent.model = "claude-opus-4-7"
        agent.tools = [{
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two integers",
                "parameters": {"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"},
                }},
            },
        }]
        # _get_transport is called inside build_api_kwargs.
        from agent.transports import get_transport
        agent._get_transport = lambda: get_transport("claude_agent_sdk")
        return agent

    def test_build_api_kwargs_returns_sdk_shape_not_openai_shape(self):
        from agent import chat_completion_helpers
        agent = self._make_stub_agent("claude_agent_sdk")
        api_messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        kwargs = chat_completion_helpers.build_api_kwargs(agent, api_messages)

        # SDK-shape keys must be present.
        assert "user_prompt" in kwargs, (
            "build_api_kwargs returned OpenAI-shaped kwargs (no user_prompt) — "
            "claude_agent_sdk branch is missing or unreachable"
        )
        assert kwargs["user_prompt"] == "What is 2+2?"
        assert kwargs["system_prompt"] == "Be brief."
        assert "mcp_tools" in kwargs and len(kwargs["mcp_tools"]) == 1
        assert kwargs["allowed_tool_names"] == ["mcp__hermes__add"]
        assert kwargs["model"] == "claude-opus-4-7"

        # And critically: OpenAI-shape keys must NOT be present (proves we
        # didn't fall through into the chat_completions default which
        # builds messages/temperature/etc.).
        assert "messages" not in kwargs, (
            "build_api_kwargs leaked OpenAI 'messages' key — branch fell "
            "through to chat_completions default"
        )
        assert "temperature" not in kwargs
        assert "max_completion_tokens" not in kwargs


class TestDispatchBranch:
    """Pin the dispatch-site wiring in ``chat_completion_helpers._call``.

    Without this, a refactor of ``interruptible_api_call`` could silently
    drop our api_mode branch and the provider would fall through to the
    chat_completions OpenAI client path.
    """

    def _make_stub_agent(self, api_mode):
        """Minimal stub satisfying the attributes ``_call`` reaches."""
        from types import SimpleNamespace

        agent = SimpleNamespace()
        agent.api_mode = api_mode
        agent._touch_activity = lambda *_a, **_k: None
        agent._emit_status = lambda *_a, **_k: None
        agent._compute_non_stream_stale_timeout = lambda *_a, **_k: 60.0
        agent._anthropic_client = None
        return agent

    def test_claude_agent_sdk_branch_routes_to_invoke_sdk_sync(self, monkeypatch):
        from agent import chat_completion_helpers
        from agent import claude_agent_sdk_adapter
        from agent.claude_agent_sdk_adapter import CapturedTurn

        captured_kwargs = {}

        def _fake_invoke(api_kwargs):
            captured_kwargs.update(api_kwargs)
            return CapturedTurn(text_parts=["routed"], stop_signal="result_success")

        monkeypatch.setattr(
            claude_agent_sdk_adapter, "invoke_sdk_sync", _fake_invoke
        )

        agent = self._make_stub_agent("claude_agent_sdk")
        api_kwargs = {"user_prompt": "hi", "system_prompt": "S",
                      "mcp_tools": [], "allowed_tool_names": [],
                      "model": None, "messages": []}
        response = chat_completion_helpers.interruptible_api_call(agent, api_kwargs)

        assert isinstance(response, CapturedTurn)
        assert response.text_parts == ["routed"]
        assert captured_kwargs["user_prompt"] == "hi"


class TestInvokeSdkSync:
    """Verify the sync bridge dispatches to the right async coroutine.

    We monkey-patch ``_invoke_sdk_async`` to capture its args and return
    a synthetic ``CapturedTurn``. This validates the sync-over-async
    wiring without spawning the CLI.
    """

    def test_dispatch(self, monkeypatch):
        from agent import claude_agent_sdk_adapter as adapter
        from agent.claude_agent_sdk_adapter import CapturedTurn

        captured_args = {}

        async def _fake(**kwargs):
            captured_args.update(kwargs)
            return CapturedTurn(text_parts=["ok"], stop_signal="result_success")

        monkeypatch.setattr(adapter, "_invoke_sdk_async", _fake)
        turn = adapter.invoke_sdk_sync({
            "user_prompt": "hi",
            "system_prompt": "S",
            "mcp_tools": [],
            "allowed_tool_names": [],
            "model": "claude-x",
            "extra_env": {"FOO": "bar"},
        })
        assert turn.text_parts == ["ok"]
        assert captured_args["user_prompt"] == "hi"
        assert captured_args["system_prompt"] == "S"
        assert captured_args["model"] == "claude-x"
        assert captured_args["extra_env"] == {"FOO": "bar"}

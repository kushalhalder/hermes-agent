# Claude Agent SDK provider (`claude-subscription`)

Routes Hermes through the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python),
which authenticates via the local `claude` CLI. This uses the user's
**Claude subscription** instead of pay-per-token Anthropic API billing.

Issue: [#25267](https://github.com/NousResearch/hermes-agent/issues/25267).

Coexists with the native `anthropic` provider — selecting `claude-subscription`
does not affect anyone using `anthropic` with an API key.

## Install

```bash
uv pip install -e ".[claude-subscription]"     # installs claude-agent-sdk
```

You also need the `claude` CLI installed and authenticated:

```bash
claude --version          # 2.x.x
claude login              # opens the subscription auth flow if needed
```

## Select the provider

```bash
hermes model              # interactive picker; choose 'claude-subscription'
```

Or set environment-driven auto-detect:

```bash
export HERMES_CLAUDE_SUBSCRIPTION_AUTH=1
```

Without that env var, the provider auto-activates when:

- `~/.claude/` exists (CLI is authenticated), AND
- no `ANTHROPIC_API_KEY` is set (we never override an explicit API-key setup).

Aliases: `claude-subscription`, `claude-sdk`, `claude-agent-sdk`,
`claude_subscription`.

## What it does (and doesn't) do

This provider treats the Claude Agent SDK as a **single-turn transport**:

- Hermes owns the agent loop. The SDK does **not** run its own agent loop.
- Hermes tools are exposed to the model as in-process MCP tools with
  **no-op handlers**; the SDK never executes them. The transport captures
  the model's tool_use blocks and returns them to Hermes for execution.
- All requests go through the Agent SDK, which talks to the `claude` CLI
  over stdio. **No direct `/v1/messages` calls** are made by this provider.
  Per Anthropic's policy, that's what keeps usage on the subscription
  rather than billed as third-party API traffic.

## Known limitations

These are deliberate trade-offs of the single-turn transport model.

| Limitation | Why | Workaround |
|---|---|---|
| **History flattening — no cross-turn prompt cache** | The SDK's `query()` takes a single user prompt. Hermes's multi-turn history is rendered into the `system_prompt` as a transcript on every call, which invalidates Anthropic's prompt cache between turns. | None today. A future revision could use the SDK's session resume to keep history server-side, but that puts conversation state inside the CLI's session store, which Hermes does not own. |
| **Multi-step tool turns may not converge** | A direct consequence of history flattening. The model receives its own prior tool calls and tool results as plain transcript text in `system_prompt` rather than as structured `tool_call` / `tool_result` blocks. Without the structured shape Claude expects (the one Anthropic's Messages API gives it natively), the model often cannot recognise that a task has been completed and re-invokes the same tool repeatedly. Single-step tool turns ("call X then stop") work; multi-step or open-ended tool turns ("investigate Y") may loop until Hermes's `max_turns` cap fires. The transport dispatches every tool call correctly — convergence is the limitation, not dispatch. | Use `--max-turns <N>` to bound looping; use explicit "do X then stop" prompts. The real fix is delivering structured history to the SDK via its session-resume API (tracked as a follow-up issue) rather than flattening to text. |
| **`usage` is always `None`** | We `interrupt` the SDK stream as soon as turn 1 ends (before the `ResultMessage` arrives for tool turns), so we don't read the SDK's usage payload. | None today. A future revision could read the usage from `ResultMessage` after letting the no-op tool body run. |
| **Parallel tool use may not fire** | Through the subscription CLI, Claude tends to emit serial tool calls even when prompted for parallel. This is a property of the CLI's underlying request, not the transport — the transport handles N parallel tool_use blocks correctly when they appear. | None on subscription auth. With API-key auth (the `anthropic` provider) parallel works. |
| **No token-by-token streaming UX** | The Agent SDK **can** stream partial text via `include_partial_messages` → `StreamEvent` (`claude_agent_sdk/types.py:1170-1177`, `_internal/transport/subprocess_cli.py:334`). For v1 we deliberately delegate the streaming path to the non-streaming code path (the same trick Codex uses; see `interruptible_streaming_api_call`) so one unified `CapturedTurn → NormalizedResponse` path covers every turn. **Tradeoff:** the thinking spinner stays up until the full SDK call returns — no first-token UX. Acceptable for v1 because Hermes's UX still works; if first-delta streaming becomes a requirement, swap the delegation for a real `StreamEvent`-consuming variant. | None today. The SDK supports the streaming path natively; only the transport layer would change. |
| **Session-resume restores conversation history, not credential state** | Resume from session file reattaches Hermes's normal message history (user turns, assistant text, tool calls, tool results — all stored in Hermes's session JSON). What is **not** snapshotted is per-provider credential state (Anthropic OAuth tokens, refresh state, etc.) because there is nothing to snapshot: the `claude` CLI owns auth, the Agent SDK is stateless single-turn, and `~/.claude/` is read fresh on each call. | None needed — credentials don't need to round-trip through Hermes's session file because the SDK reads them from `~/.claude/` on every invocation. |
| **Provider may not appear in the interactive `hermes model` picker** | The picker auto-extends `CANONICAL_PROVIDERS` from `list_providers()` but filters out `auth_type="external_process"` providers (and the `oauth_external` family) from the interactive list for UX reasons — these providers can't be authenticated by typing an API key into the picker. | Select explicitly with `--provider claude-subscription` or by editing `~/.hermes/config.yaml` `model.provider`. |
| **Subscription billing cannot yet be verified end-to-end** | Subscription billing for third-party Claude Agent SDK applications is scheduled to begin **2026-06-15**. Until then we cannot prove that a call routed through this provider counts against subscription quota rather than API quota. | See the smoke-test procedure below — run it after 2026-06-15. |

## Verifying behavior today (pre-2026-06-15)

What this PR has actually exercised:

```bash
export RUN_CLAUDE_SDK_LIVE_TESTS=1
uv run pytest tests/agent/transports/test_claude_agent_sdk_live.py -v
```

These four tests cover the three message-lifecycle shapes (text-only,
single tool, parallel-multi-tool) plus MCP isolation. They were run
against **subscription auth** — i.e. `~/.claude/` populated, no
`ANTHROPIC_API_KEY` set; the SDK reports `apiKeySource: 'none'` in its
init message, confirming the subscription path is the one being exercised.
The parallel case xfails because the subscription CLI enforces serial
tool calls; that's the documented limitation above.

The SDK also supports an API-key path (`ANTHROPIC_API_KEY` honoured by
the same `ClaudeAgentOptions`), but we did **not** exercise it as part
of this PR — running the suite with `ANTHROPIC_API_KEY` set would route
the SDK through API billing, which contradicts the whole point of this
provider. If you want to verify the API-key route as a third-party Agent
SDK app, you can; we have not. **What this PR's live tests prove is the
SDK code path against subscription auth.** What they do *not* prove is
billing attribution — see the next section.

## Smoke-test for subscription billing (after 2026-06-15)

The legitimate way to confirm a call is being billed to the user's
subscription is to inspect Claude Code's own usage telemetry — Hermes
does **not** read or attempt to verify subscription billing itself.

1. Note the current usage from the Claude Code dashboard / `claude` CLI's
   built-in usage reporting (the `/usage` slash command or equivalent for
   your CLI version).
2. Ensure `ANTHROPIC_API_KEY` is **unset** and `~/.claude/` is configured.
3. Make a single Hermes call with the `claude-subscription` provider:
   ```bash
   hermes model claude-subscription
   hermes ask "say hi in one word"
   ```
4. Re-check usage. The subscription counter should have moved; the
   Anthropic API console should show **no** activity for the time of
   this call.

If the API console shows activity, the call is being billed as API
traffic — stop using the provider and file a bug.

## Model string handling

Hermes's CLI runs every selected model through `normalize_model_for_provider`
before dispatch. For `claude-subscription` the observed behavior (verified with
the default `claude-opus-4-7` against `claude --version 2.1.123`) is that the
string passes through unchanged. **This is a one-sample empirical observation,
not exhaustive proof:** a future Hermes-side normalizer rule keyed on
`claude-subscription` could rewrite the model id, and a model id outside the
normalizer's known-rules table could behave differently. If you select a model
the `claude` CLI rejects with `--model <name>`, the error surfaces at the SDK
subprocess level on the first turn.

Valid model id forms accepted by the `claude` CLI:
- Aliases: `sonnet`, `opus`, `haiku`.
- Fully qualified ids: e.g. `claude-sonnet-4-6`, `claude-opus-4-7`.

## Hard constraints honored

- **Do not call `/v1/messages` directly with a bearer/OAuth token.** All
  requests are routed through the Claude Agent SDK, which talks to the
  CLI. The transport never imports an HTTP client, an OAuth token, or
  the `anthropic` Python SDK.
- **Do not modify the existing `anthropic` provider.** Verified by the
  `test_does_not_collide_with_anthropic` unit test.

## Where to look in the code

| File | Purpose |
|---|---|
| `plugins/model-providers/claude-agent-sdk/__init__.py` | `ProviderProfile` registration. |
| `agent/transports/claude_agent_sdk.py` | Transport (`api_mode="claude_agent_sdk"`). |
| `agent/claude_agent_sdk_adapter.py` | Message flattening, MCP tool wrapping, sync/async bridge, auth detection. |
| `tests/agent/transports/test_claude_agent_sdk_transport.py` | Unit tests (no live SDK). |
| `tests/agent/transports/test_claude_agent_sdk_live.py` | Live integration tests (opt-in via `RUN_CLAUDE_SDK_LIVE_TESTS=1`). |

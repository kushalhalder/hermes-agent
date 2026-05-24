# Follow-up: claude-subscription structured tool-call history

**Status:** proposed (not implemented in initial PR)
**Related:** the `claude-subscription` provider added in `feat/claude-agent-sdk-provider`
**Filed against:** upstream `hermes-agent` (issues disabled on the working fork)

## Context

The `claude-subscription` provider routes Claude through the Claude Agent SDK + local
`claude` CLI. It works correctly for text-only turns and single-step tool turns. For
multi-step tool turns ("investigate Y" / "until X is true") the model often re-invokes
the same tool repeatedly without recognising the task is done, looping until Hermes's
`max_turns` cap fires.

## Root cause

The Claude Agent SDK's `query()` takes **one user prompt string** per call. The
current transport (`agent/claude_agent_sdk_adapter.py:flatten_messages`) renders
Hermes's multi-turn history — including assistant tool calls and tool results — into a
transcript string appended to `system_prompt`. Claude reads its own past `tool_use`
blocks and `tool_result` blocks as plain text rather than as the structured
`tool_call` / `tool_result` shape Anthropic's Messages API delivers natively. The
model cannot reliably recognise "this task was already done" from a text transcript.

This is documented as a Known Limitation in
`plugins/model-providers/claude-agent-sdk/README.md`; this document tracks the real
fix.

## Proposed fix

Use the Agent SDK's **session resume** to keep conversation state inside the CLI's
session store between turns, so structured tool-call / tool-result blocks are
preserved instead of being flattened to text.

Sketch:

- First Hermes turn: call SDK with no session id; capture the returned `session_id`
  from the SDK's init `SystemMessage`.
- Subsequent turns: pass `ClaudeAgentOptions(resume=<session_id>, ...)` and send only
  the new user message — the SDK relays it on top of the existing structured history.
- Hermes's existing session-file snapshot keeps the canonical conversation record for
  resume-after-restart. The SDK session id is a per-Hermes-session cache, not
  authoritative storage.

## Risks / design choices to settle

1. **State ownership.** SDK session state lives in the CLI's session store, which
   Hermes does not own. If the user's `~/.claude/sessions/` is wiped between Hermes
   turns, we need to detect that and rebuild from Hermes's own history (i.e. fall
   back to today's flattening).
2. **Tool definitions on resume.** Hermes's tool list can change mid-session (user
   toggles toolsets). Verify the SDK accepts a new tool list on resume without
   invalidating prior structured tool_result references.
3. **Multi-turn caching gains.** This change should restore Anthropic's prompt cache
   across turns — measure `cache_read_input_tokens` on the second and subsequent
   turns to confirm.
4. **Conversation truncation / compaction.** Hermes's context compressor rewrites
   history mid-session. With the SDK owning the structured copy, Hermes-side
   compaction needs to mirror into the SDK session (probably via a fresh session id
   when compaction fires).

## Acceptance criteria

- Multi-step tool turn ("investigate the repo and report what it does") runs to
  completion without hitting `max_turns`.
- Single-step turns still work (regression).
- `cache_read_input_tokens` on turn 2+ > 0 for an unchanged `system_prompt` (proves
  prompt cache is reused).
- Plugin README Known Limitations row about multi-step looping is removed (or
  qualified to "only when the SDK session is unavailable").
- Existing live tests stay green; new live test covers a 3-turn flow.

## Out of scope

- Parallel tool use (separate limitation; subscription CLI enforces serial).
- Token-level streaming (separate limitation; documented as a v1 simplification —
  SDK supports it natively via `include_partial_messages` → `StreamEvent`).
- Subscription billing verification (gated on 2026-06-15 per Anthropic policy).

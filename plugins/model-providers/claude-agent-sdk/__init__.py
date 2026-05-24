"""Claude Agent SDK provider profile.

Routes Claude requests through the Claude Agent SDK
(``anthropics/claude-agent-sdk-python``), which authenticates via the local
``claude`` CLI rather than an Anthropic API key. This routes usage through
the user's Claude subscription instead of pay-per-token API billing.

Coexists with the native ``anthropic`` provider — selecting one does not
affect the other. Subscription billing for third-party Agent SDK apps is
scheduled to take effect 2026-06-15; until then the subscription billing
path cannot be verified end-to-end and the README documents a smoke-test
procedure for after that date.
"""

from providers import register_provider
from providers.base import ProviderProfile


claude_subscription = ProviderProfile(
    name="claude-subscription",
    aliases=("claude-sdk", "claude-agent-sdk", "claude_subscription"),
    # api_mode owned by agent/transports/claude_agent_sdk.py
    api_mode="claude_agent_sdk",
    env_vars=(),  # auth lives in ~/.claude/, managed by the Claude Code CLI
    base_url="sdk://claude-agent-sdk",  # opaque scheme — no REST endpoint
    auth_type="external_process",  # SDK shells out to the `claude` binary
    display_name="Claude (subscription via Claude Agent SDK)",
    description=(
        "Claude routed through the Claude Agent SDK + local Claude Code CLI; "
        "uses your Claude subscription, not the Anthropic API."
    ),
    supports_health_check=False,  # no /models endpoint
)


register_provider(claude_subscription)

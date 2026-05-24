"""CLI-registry pins for the claude-subscription provider.

This file covers the second of Hermes's two parallel provider registries —
``hermes_cli/providers.py`` (``ProviderDef`` / ``HermesOverlay``) — which
is what the ``--provider`` flag, ``hermes model``, doctor, and config
validation gate on. The plugin-side ``ProviderProfile`` registry is
covered by ``tests/agent/transports/test_claude_agent_sdk_transport.py``.
Both registries must agree on identity, transport/api_mode, and auth
type or the CLI rejects the provider before the dispatcher branch can
fire (verified end-to-end in COMMIT 1).
"""

from __future__ import annotations

import pytest


@pytest.fixture
def cli_pdef():
    """Resolve through the CLI's full resolution chain."""
    from hermes_cli.providers import resolve_provider_full
    pdef = resolve_provider_full("claude-subscription")
    assert pdef is not None, (
        "resolve_provider_full returned None — the CLI cannot see the "
        "claude-subscription overlay. Without this, --provider "
        "claude-subscription is rejected before the dispatcher."
    )
    return pdef


class TestProviderDefShape:
    def test_id(self, cli_pdef):
        assert cli_pdef.id == "claude-subscription"

    def test_transport_is_honest_claude_agent_sdk(self, cli_pdef):
        # Pinned against the divergence noted in HERMES_OVERLAYS:
        # copilot-acp declares transport="codex_responses" while its
        # ProviderProfile uses api_mode="chat_completions". We do NOT
        # mimic that — our transport string matches our api_mode.
        assert cli_pdef.transport == "claude_agent_sdk"

    def test_auth_type_external_process(self, cli_pdef):
        assert cli_pdef.auth_type == "external_process"

    def test_no_api_key_env_vars(self, cli_pdef):
        # Subscription auth lives in ~/.claude/ and is owned by the CLI;
        # no env-key plumbing.
        assert cli_pdef.api_key_env_vars == ()

    def test_base_url_opaque_scheme(self, cli_pdef):
        # Same shape as copilot-acp's "acp://copilot" — signals "no REST
        # endpoint, the transport is a local subprocess".
        assert cli_pdef.base_url == "sdk://claude-agent-sdk"

    def test_source_is_hermes(self, cli_pdef):
        # Provenance tag — Hermes-only overlay, not from models.dev.
        assert cli_pdef.source == "hermes"


class TestAliasResolution:
    @pytest.mark.parametrize(
        "alias",
        [
            "claude-subscription",  # canonical
            "claude-sdk",
            "claude-agent-sdk",
            "claude_subscription",
        ],
    )
    def test_alias_resolves_to_canonical(self, alias):
        from hermes_cli.providers import resolve_provider_full, normalize_provider
        assert normalize_provider(alias) == "claude-subscription"
        pdef = resolve_provider_full(alias)
        assert pdef is not None
        assert pdef.id == "claude-subscription"

    def test_does_not_collide_with_anthropic_aliases(self):
        # The native Anthropic provider owns "claude" and "claude-code"
        # — touching those would silently re-route every user of the
        # existing provider.
        from hermes_cli.providers import normalize_provider
        assert normalize_provider("claude") == "anthropic"
        assert normalize_provider("claude-code") == "anthropic"


class TestApiModeMapping:
    def test_determine_api_mode_returns_claude_agent_sdk(self):
        # The dispatcher branch in chat_completion_helpers._call gates
        # on api_mode == "claude_agent_sdk". If the CLI computes a
        # different api_mode from our transport, the dispatcher will
        # never fire and the call will fall through to OpenAI's
        # chat.completions.create — which is the failure mode this
        # test exists to prevent.
        from hermes_cli.providers import determine_api_mode
        assert determine_api_mode("claude-subscription") == "claude_agent_sdk"

    def test_transport_to_api_mode_identity(self):
        from hermes_cli.providers import TRANSPORT_TO_API_MODE
        assert TRANSPORT_TO_API_MODE["claude_agent_sdk"] == "claude_agent_sdk"


class TestConfigApiModeAccepted:
    def test_parse_api_mode_accepts_claude_agent_sdk(self):
        # config.yaml users who specify `api_mode: claude_agent_sdk`
        # must not be silently dropped by the validator.
        from hermes_cli.runtime_provider import _parse_api_mode
        assert _parse_api_mode("claude_agent_sdk") == "claude_agent_sdk"
        # Also tolerate whitespace + case variation per the validator's contract.
        assert _parse_api_mode("  CLAUDE_AGENT_SDK  ") == "claude_agent_sdk"

    def test_parse_api_mode_still_rejects_garbage(self):
        # Belt-and-suspenders — confirm we didn't accidentally widen
        # the validator to accept any string.
        from hermes_cli.runtime_provider import _parse_api_mode
        assert _parse_api_mode("not_a_real_mode") is None


class TestDisplayLabel:
    def test_label_override(self):
        from hermes_cli.providers import get_label
        # If unset, the picker would just show "claude-subscription" —
        # functional but ugly.
        label = get_label("claude-subscription")
        assert "Claude" in label
        assert "subscription" in label.lower()


class TestAuthRegistry:
    """The auth layer keeps its own registry (PROVIDER_REGISTRY in
    hermes_cli/auth.py) — a third one beyond ProviderProfile and
    ProviderDef. resolve_provider() gates on it, so without an entry
    the CLI rejects --provider before the dispatcher ever runs."""

    def test_resolve_provider_accepts_canonical(self):
        from hermes_cli.auth import resolve_provider
        assert resolve_provider("claude-subscription") == "claude-subscription"

    @pytest.mark.parametrize(
        "alias",
        ["claude-sdk", "claude-agent-sdk", "claude_subscription"],
    )
    def test_resolve_provider_accepts_alias(self, alias):
        # Aliases are auto-loaded from ProviderProfile.aliases at module
        # load — confirm that wiring is intact and routes to canonical.
        from hermes_cli.auth import resolve_provider
        assert resolve_provider(alias) == "claude-subscription"

    def test_auth_registry_entry_is_external_process(self):
        from hermes_cli.auth import PROVIDER_REGISTRY
        cfg = PROVIDER_REGISTRY["claude-subscription"]
        assert cfg.auth_type == "external_process"
        # No API key env vars: subscription auth lives in ~/.claude/.
        assert cfg.api_key_env_vars == ()


class TestRuntimeResolver:
    """End-to-end runtime resolution pins. The CLI's chat loop calls
    ``resolve_runtime_provider`` and treats its return dict as the source
    of truth for provider, api_mode, base_url, and api_key. The failure
    mode this test guards against is the resolver silently falling back
    to OpenRouter (or any other default) when our provider's branch is
    missing — see the empty-OPENROUTER_API_KEY error reported in
    COMMIT 2a's first end-to-end attempt."""

    def test_returns_claude_subscription_not_a_fallback(self):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        rt = resolve_runtime_provider(requested="claude-subscription")
        assert rt["provider"] == "claude-subscription", (
            f"resolver fell back to {rt['provider']!r}; the runtime branch "
            "for claude-subscription is missing or unreachable"
        )
        assert rt["api_mode"] == "claude_agent_sdk"
        assert rt["requested_provider"] == "claude-subscription"

    def test_api_key_nonempty_to_pass_downstream_guard(self):
        # cli.py rejects empty api_key for non-custom endpoints with
        # "Provider resolver returned an empty API key" — so the
        # external-process provider must hand back a placeholder string
        # (mirroring copilot-acp's "copilot-acp" placeholder).
        from hermes_cli.runtime_provider import resolve_runtime_provider
        rt = resolve_runtime_provider(requested="claude-subscription")
        assert isinstance(rt["api_key"], str) and rt["api_key"], (
            "api_key must be a non-empty placeholder; an empty string "
            "trips the OPENROUTER_API_KEY error path in cli.py"
        )

    def test_base_url_nonempty(self):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        rt = resolve_runtime_provider(requested="claude-subscription")
        assert isinstance(rt["base_url"], str) and rt["base_url"]


class TestAliasAutoLoadFromProviderProfile:
    """The auth.resolve_provider() function builds its alias map fresh
    on every call (auth.py:1404) and extends it with aliases declared in
    plugin ProviderProfiles (auth.py:1442-1448). This test pins that
    auto-load path: it confirms aliases that exist ONLY on our
    ProviderProfile.aliases tuple — and are NOT in auth.py's hardcoded
    _PROVIDER_ALIASES dict — still resolve to the canonical id. If the
    auto-load is broken or the alias hits a hardcoded entry instead, we
    want to know."""

    @pytest.mark.parametrize(
        "alias",
        ["claude-sdk", "claude-agent-sdk", "claude_subscription"],
    )
    def test_alias_not_in_hardcoded_dict(self, alias):
        """Confirm the alias only exists via auto-load, not via the
        hardcoded _PROVIDER_ALIASES at auth.py:1404. If a future
        refactor moves these aliases into the hardcoded dict, this
        test will fail and the sibling TestAuthRegistry test would
        stop proving the auto-load path."""
        import hermes_cli.auth as auth_mod
        import inspect
        # Read the source so we test what's literally in the file,
        # not a reconstructed dict that's already been auto-extended.
        source = inspect.getsource(auth_mod.resolve_provider)
        # _PROVIDER_ALIASES is defined inside resolve_provider; check
        # that none of our aliases appear in the hardcoded literal.
        # The literal ends before the "# Extend with aliases" comment.
        hardcoded_section = source.split("# Extend with aliases", 1)[0]
        assert f'"{alias}"' not in hardcoded_section, (
            f"alias {alias!r} unexpectedly found in the hardcoded "
            "_PROVIDER_ALIASES literal — this test no longer proves "
            "the auto-load path; move it or update the assertion"
        )

    @pytest.mark.parametrize(
        "alias",
        ["claude-sdk", "claude-agent-sdk", "claude_subscription"],
    )
    def test_alias_resolves_via_auto_load(self, alias):
        """The actual auto-load proof: aliases declared only in
        ProviderProfile.aliases must resolve correctly via
        auth.resolve_provider()."""
        from hermes_cli.auth import resolve_provider
        assert resolve_provider(alias) == "claude-subscription"

    def test_auto_load_reads_plugin_profile_aliases(self):
        """Confirm our ProviderProfile actually declares these aliases —
        otherwise the auto-load has nothing to load and the previous
        tests pass for the wrong reason."""
        from providers import get_provider_profile
        prof = get_provider_profile("claude-subscription")
        assert prof is not None
        for alias in ("claude-sdk", "claude-agent-sdk", "claude_subscription"):
            assert alias in prof.aliases, (
                f"alias {alias!r} missing from ProviderProfile.aliases; "
                "auto-load would have nothing to pick up"
            )


class TestAgentInitApiModePassthrough:
    """The agent_init guard at agent/agent_init.py:292 pass-through-or-
    rewrite. If our api_mode is not in the inclusion set, the function
    falls through to provider/host heuristics and ultimately defaults to
    'chat_completions' — which is what triggered the APIConnectionError
    in the COMMIT 2a trace before this guard was fixed."""

    def test_claude_agent_sdk_passthrough_to_agent_api_mode(self):
        """Pin that init_agent preserves 'claude_agent_sdk' verbatim."""
        # We probe the guard by parsing the source so we don't have to
        # stand up the full init_agent (which requires a populated
        # client, model registry, etc.).
        import inspect
        from agent import agent_init
        src = inspect.getsource(agent_init.init_agent)
        # The line under test — find it by anchor, then assert membership.
        guard_line = None
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("if api_mode in {") and "chat_completions" in stripped:
                guard_line = stripped
                break
        assert guard_line is not None, (
            "could not locate the api_mode passthrough guard in init_agent; "
            "the function may have been restructured — update this test"
        )
        assert "claude_agent_sdk" in guard_line, (
            f"api_mode passthrough guard does not include 'claude_agent_sdk'.\n"
            f"  guard: {guard_line}\n"
            "Without this, init_agent silently rewrites our api_mode to "
            "'chat_completions' (the default fallback at the bottom of the "
            "if/elif ladder), which breaks the COMMIT 1 dispatcher branch."
        )


class TestExistingProvidersUntouched:
    """Catch accidental displacement of the existing anthropic / codex /
    copilot-acp providers. The hard constraint is 'do NOT touch the
    existing anthropic provider' — these tests fail loudly if we did."""

    def test_anthropic_overlay_unchanged(self):
        from hermes_cli.providers import resolve_provider_full
        pdef = resolve_provider_full("anthropic")
        assert pdef is not None
        assert pdef.id == "anthropic"
        assert pdef.transport == "anthropic_messages"
        assert pdef.auth_type == "api_key"

    def test_copilot_acp_overlay_unchanged(self):
        # We deliberately did not mimic copilot-acp's transport choice;
        # confirm we also didn't change it.
        from hermes_cli.providers import resolve_provider_full
        pdef = resolve_provider_full("copilot-acp")
        assert pdef is not None
        assert pdef.transport == "codex_responses"
        assert pdef.auth_type == "external_process"

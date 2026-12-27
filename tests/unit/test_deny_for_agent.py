"""``PolicyDenied.for_agent()``: what a model is told when its call is refused."""

from __future__ import annotations

import json

import pytest

from agentic_auth.schemas.authorize import DenyReason
from agentic_auth.sdk import PolicyDenied


def denied(reason: DenyReason) -> PolicyDenied:
    return PolicyDenied(
        reason,
        message="internal: policy v7 row 12",
        target="mcp://accounts.internal/terminate_account",
        hop=3,
        session_id="session-secret",
        policy_version=7,
        action_id="action-secret",
        taint="untrusted_external",
        taint_source="mcp://source-secret/search",
        challenge={"challenge_id": "challenge-secret"},
        data_class="account.write",
    )


@pytest.mark.parametrize("reason", list(DenyReason))
def test_every_deny_reason_has_an_agent_message(reason: DenyReason) -> None:
    told = denied(reason).for_agent()
    assert set(told) == {"error", "reason", "retry", "ask_user", "message"}
    assert told["error"] == "not_authorized"
    assert told["reason"] == reason.value
    assert told["retry"] is False
    assert told["message"]


@pytest.mark.parametrize("reason", list(DenyReason))
def test_only_missing_consent_asks_the_user(reason: DenyReason) -> None:
    assert denied(reason).for_agent()["ask_user"] is (reason is DenyReason.SCOPE_NOT_CONSENTED)


@pytest.mark.parametrize("reason", list(DenyReason))
def test_the_agent_never_sees_the_challenge_or_the_session(reason: DenyReason) -> None:
    text = json.dumps(denied(reason).for_agent())
    assert "secret" not in text
    assert "internal" not in text

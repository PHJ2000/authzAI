"""``agentic_auth.mcp.RequireGrant`` decides which calls reach a tool, and nothing else does.

The verifier is a stub here: what ``Verifier.admit()`` accepts is tested where it lives. These
tests pin what the middleware adds: the target a tool name becomes, which tools are checked
as privileged, what a refusal looks like, and the configuration mistakes it catches.
``tests/integration/test_mcp_middleware.py`` runs it with the real verifier and MCP client.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp.types import InputRequiredResult

from agentic_auth.mcp import RequireGrant
from agentic_auth.verify import Admission

SERVER = "accounts.internal"
RESULT = {"content": [{"type": "text", "text": "ran"}]}


class StubVerifier:
    def __init__(self, admission: Admission | None = None) -> None:
        self.admission = admission or Admission(ok=True)
        self.calls: list[dict[str, Any]] = []

    def admit(self, headers, *, target, params=None, privileged=False) -> Admission:
        self.calls.append(
            {
                "headers": dict(headers),
                "target": target,
                "params": params,
                "privileged": privileged,
            }
        )
        return self.admission


class Tool:
    """Stands in for the rest of the chain, and records whether it was reached."""

    def __init__(self, result: Any = None) -> None:
        self.result = RESULT if result is None else result
        self.ran = 0

    async def __call__(self, ctx: Any) -> Any:
        self.ran += 1
        return self.result


def request(
    name: Any = "read_balance",
    arguments: Any = None,
    headers: dict[str, str] | None = None,
    *,
    method: str = "tools/call",
) -> Any:
    params: dict[str, Any] = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return SimpleNamespace(
        method=method, params=params, request=SimpleNamespace(headers=headers or {})
    )


def guard(verifier: StubVerifier | None = None, **overrides: Any) -> RequireGrant:
    options: dict[str, Any] = {
        "server": SERVER,
        "tools": ["read_balance"],
        "privileged": ["terminate_account"],
        **overrides,
    }
    return RequireGrant(verifier or StubVerifier(), **options)  # type: ignore[arg-type]


def refused_with(result: Any) -> str:
    assert result.is_error is True
    error = result.structured_content["error"]
    assert set(error) == {"code", "reason", "detail"}
    assert error["code"] == "not_admitted"
    assert result.content[0].text == f"not admitted: {error['reason']}"
    return error["reason"]


# -- what the verifier is asked ---------------------------------------------------------


async def test_the_target_is_the_server_and_tool_name() -> None:
    verifier, tool = StubVerifier(), Tool()
    headers = {"authorization": "Bearer x"}
    assert await guard(verifier)(request(headers=headers), tool) is RESULT
    assert verifier.calls == [
        {
            "headers": headers,
            "target": "mcp://accounts.internal/read_balance",
            "params": None,
            "privileged": False,
        }
    ]
    assert tool.ran == 1


async def test_a_target_override_is_used() -> None:
    verifier = StubVerifier()
    await guard(verifier, targets={"read_balance": "mcp://bank/balance"})(request(), Tool())
    assert verifier.calls[0]["target"] == "mcp://bank/balance"


async def test_a_privileged_call_is_checked_with_its_arguments() -> None:
    verifier = StubVerifier()
    await guard(verifier)(request("terminate_account", {"account_id": "acc-1"}), Tool())
    assert verifier.calls[0]["privileged"] is True
    assert verifier.calls[0]["params"] == {"account_id": "acc-1"}
    assert verifier.calls[0]["target"] == "mcp://accounts.internal/terminate_account"


async def test_a_privileged_call_with_no_arguments_is_bound_to_an_empty_object() -> None:
    verifier = StubVerifier()
    missing = request("terminate_account")
    null = request("terminate_account")
    null.params["arguments"] = None
    for ctx in (missing, null):
        await guard(verifier)(ctx, Tool())
    assert [call["params"] for call in verifier.calls] == [{}, {}]


@pytest.mark.parametrize("arguments", [[], "", ["acc-1"], 7])
async def test_arguments_that_are_not_an_object_are_not_read_as_empty(arguments: Any) -> None:
    """``None`` is how the verifier is told there is nothing to bind, which it refuses."""
    verifier = StubVerifier()
    await guard(verifier)(request("terminate_account", arguments), Tool())
    assert verifier.calls[0]["params"] is None


async def test_no_http_request_means_no_headers() -> None:
    """stdio: there is nothing to read a grant from, so the verifier refuses the call."""
    verifier = StubVerifier(Admission(ok=False, reason="GRANT_MISSING"))
    ctx, tool = request(), Tool()
    ctx.request = None
    assert refused_with(await guard(verifier)(ctx, tool)) == "GRANT_MISSING"
    assert verifier.calls[0]["headers"] == {}
    assert tool.ran == 0


# -- what is refused, and what is not ----------------------------------------------------


async def test_a_refusal_never_reaches_the_tool() -> None:
    verifier = StubVerifier(Admission(ok=False, reason="GRANT_EXPIRED", detail="too old"))
    tool = Tool()
    result = await guard(verifier)(request(), tool)
    assert refused_with(result) == "GRANT_EXPIRED"
    assert result.structured_content["error"]["detail"] == "too old"
    assert tool.ran == 0


@pytest.mark.parametrize("name", ["close_everything", "READ_BALANCE", None, ["read_balance"]])
async def test_an_unlisted_tool_is_refused(name: Any) -> None:
    verifier, tool = StubVerifier(), Tool()
    assert refused_with(await guard(verifier)(request(name), tool)) == "TOOL_NOT_PROTECTED"
    assert verifier.calls == []
    assert tool.ran == 0


@pytest.mark.parametrize("header", ["Txn-Token", "txn-token", "TXN-TOKEN"])
async def test_a_transaction_token_on_an_unprivileged_tool_is_refused(header, caplog) -> None:
    verifier, tool = StubVerifier(), Tool()
    with caplog.at_level(logging.ERROR, logger="agentic_auth.mcp"):
        result = await guard(verifier)(request(headers={header: "secret-token"}), tool)
    assert refused_with(result) == "TOOL_PRIVILEGE_MISMATCH"
    assert tool.ran == 0
    (record,) = caplog.records
    assert "read_balance" in record.getMessage()
    assert "secret-token" not in record.getMessage()


@pytest.mark.parametrize(
    "paused",
    [
        {"resultType": "input_required", "requestState": "s"},
        InputRequiredResult(request_state="s"),
    ],
    ids=["wire", "typed"],
)
async def test_a_privileged_tool_that_pauses_is_refused(paused, caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="agentic_auth.mcp"):
        result = await guard()(request("terminate_account", {"account_id": "acc-1"}), Tool(paused))
    assert refused_with(result) == "PRIVILEGED_TOOL_PAUSED"
    (record,) = caplog.records
    assert "terminate_account" in record.getMessage()
    assert "acc-1" not in record.getMessage()


async def test_an_unprivileged_tool_may_pause() -> None:
    paused = {"resultType": "input_required", "requestState": "s"}
    assert await guard()(request(), Tool(paused)) is paused


async def test_other_methods_pass_through() -> None:
    verifier, tool = StubVerifier(), Tool()
    assert await guard(verifier)(request(method="tools/list"), tool) is RESULT
    assert verifier.calls == []
    assert tool.ran == 1


# -- mistakes that stop the server at start-up -------------------------------------------


def test_a_tool_in_both_lists_is_an_error() -> None:
    with pytest.raises(ValueError, match="read_balance"):
        guard(privileged=["read_balance"])


@pytest.mark.parametrize("option", ["tools", "privileged"])
def test_a_bare_string_is_an_error(option: str) -> None:
    """Iterating it would protect tools named ``r``, ``e``, ``a``..."""
    with pytest.raises(TypeError, match=option):
        guard(**{option: "close_account"})


@pytest.mark.parametrize("server", ["", "mcp://accounts.internal", "https://a.b/", "a.b/", "a b"])
def test_the_server_name_is_a_bare_authority(server: str) -> None:
    with pytest.raises(ValueError, match="accounts.internal"):
        guard(server=server)


async def test_a_server_name_may_carry_a_port() -> None:
    verifier = StubVerifier()
    await guard(verifier, server="accounts.internal:8443")(request(), Tool())
    assert verifier.calls[0]["target"] == "mcp://accounts.internal:8443/read_balance"


def test_an_override_for_an_unlisted_tool_is_an_error() -> None:
    with pytest.raises(ValueError, match="read_balence"):
        guard(targets={"read_balence": "mcp://bank/balance"})

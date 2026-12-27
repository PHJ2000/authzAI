"""``RequireGrant`` with the real verifier, real grants and the official MCP client.

``test_examples_mcp_server.py`` covers the ordinary outcomes. These are the two configurations
where copying the check instead of importing it went wrong, and the caller's identity
reaching the tool.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from typing import Any

import pytest

pytest.importorskip("mcp")

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ElicitRequest, ElicitRequestFormParams, ElicitResult, InputRequiredResult

from agentic_auth.embedded import EmbeddedControlPlane
from agentic_auth.mcp import RequireGrant, current_admission
from agentic_auth.sdk import AgentKey, Grant

AGENT = "account-agent"
HOST = "accounts.internal"
READ = f"mcp://{HOST}/read_balance"
TERMINATE = f"mcp://{HOST}/terminate_account"
ACCOUNT = {"account_id": "acc-1"}

MANIFEST = {
    "apiVersion": "agentic-auth/v1",
    "kind": "AgentManifest",
    "metadata": {"agent": AGENT},
    "spec": {
        "tools": [
            {"ref": READ, "data_classes": ["account.read"], "privileged": False},
            {"ref": TERMINATE, "data_classes": ["account.write"], "privileged": True},
        ],
        "data_classes": {"reads": ["account.read"], "writes": ["account.write"]},
        "downstream_agents": [],
        "hop_budget": 2,
        "taint_policy": {"trusted_sources": [f"mcp://{HOST}/*"]},
    },
}
CAPABILITIES = {
    HOST: {
        "resource": f"https://{HOST}",
        "scopes_supported": ["account.read", "account.write"],
        "tools": {
            "read_balance": {"data_classes": ["account.read"], "privileged": False},
            "terminate_account": {"data_classes": ["account.write"], "privileged": True},
        },
    }
}


class GrantHeaders(httpx2.Auth):
    def __init__(self, grant: Grant) -> None:
        self.grant = grant

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, Any, None]:
        request.headers.update(self.grant.headers())
        yield request


@asynccontextmanager
async def calling(tool: Any, target: str, data_class: str, **options: Any) -> AsyncIterator[Client]:
    """A client whose calls carry a real grant for ``target``, on a server guarded with
    ``options``."""
    async with EmbeddedControlPlane.open({AGENT: MANIFEST}, capabilities=CAPABILITIES) as cp:
        key = AgentKey.generate()
        await cp.enroll_test_principal(AGENT, key)
        verifier = await cp.verifier(agents=[AGENT])
        guard = RequireGrant(verifier, server=HOST, **options)
        server = MCPServer("accounts", log_level=None, middleware=[guard])
        server.tool()(tool)
        app = server.streamable_http_app(
            stateless_http=True,
            json_response=True,
            transport_security=TransportSecuritySettings(allowed_hosts=[HOST]),
        )
        session = await cp.client().consent(scope=AGENT, user_sub="user:alice")
        grant = await cp.client(AGENT, key=key).authorize(
            session.context(), target=target, data_class=data_class, params=ACCOUNT
        )

        async def agree(_context: Any, _params: Any) -> ElicitResult:
            return ElicitResult(action="accept", content={"sure": True})

        async with (
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), auth=GrantHeaders(grant)
            ) as http,
            app.router.lifespan_context(app),
            Client(
                streamable_http_client(f"http://{HOST}/mcp", http_client=http),
                elicitation_callback=agree,
            ) as client,
        ):
            yield client


async def test_a_mislabelled_privileged_tool_is_caught_on_its_first_ordinary_call() -> None:
    ran: list[str] = []

    def terminate_account(account_id: str) -> str:
        ran.append(account_id)
        return "terminated"

    async with calling(
        terminate_account, TERMINATE, "account.write", tools=["terminate_account"]
    ) as client:
        result = await client.call_tool("terminate_account", ACCOUNT)
    assert result.is_error
    assert result.content[0].text == "not admitted: TOOL_PRIVILEGE_MISMATCH"
    assert ran == []


async def test_a_privileged_tool_that_pauses_never_completes() -> None:
    ran: list[str] = []

    async def terminate_account(account_id: str, ctx: Context) -> str | InputRequiredResult:
        if not ctx.input_responses:
            question = ElicitRequestFormParams(
                message="Close the account?",
                requested_schema={"type": "object", "properties": {"sure": {"type": "boolean"}}},
            )
            return InputRequiredResult(input_requests={"sure": ElicitRequest(params=question)})
        ran.append(account_id)
        return "terminated"

    async with calling(
        terminate_account, TERMINATE, "account.write", privileged=["terminate_account"]
    ) as client:
        result = await client.call_tool("terminate_account", ACCOUNT)
    assert result.is_error
    assert result.content[0].text == "not admitted: PRIVILEGED_TOOL_PAUSED"
    assert ran == []


async def test_the_tool_sees_the_user_and_the_agent() -> None:
    def read_balance(account_id: str) -> str:
        grant = current_admission().grant
        assert grant is not None
        return f"{grant.sub} via {grant.act_chain[-1]}"

    async with calling(read_balance, READ, "account.read", tools=["read_balance"]) as client:
        result = await client.call_tool("read_balance", ACCOUNT)
    assert not result.is_error, result.content
    assert result.content[0].text == "user:alice via agent://account-agent"

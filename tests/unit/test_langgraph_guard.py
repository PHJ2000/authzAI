"""``agentic_auth.langgraph.GuardTools`` in front of LangGraph's own ``ToolNode``.

Real compiled graphs; only the control plane is a stub, which records what it was asked.
``tests/integration/test_langgraph_adapter.py`` runs it against real grants.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from agentic_auth.langgraph import GuardTools, Protected
from agentic_auth.schemas.authorize import DenyReason
from agentic_auth.sdk import (
    ControlPlaneUnavailable,
    Grant,
    HopContext,
    PolicyDenied,
    acting_as,
    current_grant,
)

CTX = HopContext("session-1", "token")
READ = Protected("mcp://accounts.internal/read_balance", "account.read")
ARGS = {"account_id": "acc-1"}


def refusal(reason: DenyReason) -> PolicyDenied:
    return PolicyDenied(reason, message="no", target=READ.target, hop=2, session_id="session-1")


class StubClient:
    """Answers each ``authorize`` with the next outcome, repeating the last one."""

    def __init__(self, *outcomes: Exception | None) -> None:
        self.outcomes = list(outcomes) or [None]
        self.asked: list[dict[str, Any]] = []

    async def authorize(self, ctx, *, target, data_class, taint=None, params=None) -> Grant:
        self.asked.append(
            {"ctx": ctx, "target": target, "data_class": data_class, "params": params}
        )
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if outcome is not None:
            raise outcome
        return Grant(f"grant-{len(self.asked)}", data_class, 60, 2, target=target)


class State(TypedDict):
    messages: Annotated[list[Any], add_messages]


class Tools:
    """``read_balance`` and ``add``, recording what ran and the grant each held."""

    def __init__(self, body: Callable[[], Any] | None = None) -> None:
        self.ran: list[tuple[str, str | None]] = []

        def held() -> str | None:
            try:
                return current_grant().access_token
            except RuntimeError:
                return None

        @tool
        async def read_balance(account_id: str) -> str:
            """The balance."""
            self.ran.append(("read_balance", held()))
            if body is not None:
                await body()
            return f"{account_id}: 10"

        @tool
        async def add(a: int) -> str:
            """Add one."""
            self.ran.append(("add", held()))
            return str(a + 1)

        self.all = [read_balance, add]


def calling(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    made = [{"name": name, "args": args, "id": f"call-{i}"} for i, (name, args) in enumerate(calls)]
    return {"messages": [AIMessage("", tool_calls=made)]}


def build(client: StubClient, tools: Tools, checkpointer: Any = None, **options: Any) -> Any:
    options = {"tools": {"read_balance": READ}, "unprotected": ["add"], **options}
    guard = GuardTools(client, **options)  # type: ignore[arg-type]
    graph = StateGraph(State)
    graph.add_node("tools", guard.tool_node(tools.all))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile(checkpointer=checkpointer)


def told(message: ToolMessage) -> dict[str, Any]:
    assert message.status == "error"
    return json.loads(str(message.content))


async def test_a_tool_runs_with_its_grant() -> None:
    client, tools = StubClient(), Tools()
    with acting_as(CTX):
        result = await build(client, tools).ainvoke(calling(("read_balance", ARGS)))
    assert client.asked == [
        {"ctx": CTX, "target": READ.target, "data_class": "account.read", "params": ARGS}
    ]
    assert tools.ran == [("read_balance", "grant-1")]
    assert result["messages"][-1].content == "acc-1: 10"


async def test_a_refusal_is_a_failed_tool_message() -> None:
    denied = refusal(DenyReason.TAINTED_INTO_PRIVILEGED)
    tools = Tools()
    with acting_as(CTX):
        result = await build(StubClient(denied), tools).ainvoke(calling(("read_balance", ARGS)))
    message = result["messages"][-1]
    assert told(message) == denied.for_agent()
    assert message.tool_call_id == "call-0"
    assert message.name == "read_balance"
    assert tools.ran == []


async def test_an_unlisted_tool_is_refused() -> None:
    client, tools = StubClient(), Tools()
    with acting_as(CTX):
        result = await build(client, tools, unprotected=[]).ainvoke(calling(("add", {"a": 1})))
    answer = told(result["messages"][-1])
    assert answer["reason"] == "TOOL_NOT_PROTECTED"
    assert set(answer) == set(refusal(DenyReason.OUT_OF_SCOPE).for_agent())
    assert client.asked == [] and tools.ran == []


async def test_an_unprotected_tool_runs_without_a_token() -> None:
    client, tools = StubClient(), Tools()
    result = await build(client, tools).ainvoke(calling(("add", {"a": 1})))
    assert result["messages"][-1].content == "2"
    assert tools.ran == [("add", None)]
    assert client.asked == []


async def test_an_unprotected_tool_never_sees_an_outer_calls_grant() -> None:
    """A guarded tool that runs another agent, whose unprotected tool runs inside it."""
    inner_tools = Tools()
    inner = build(StubClient(), inner_tools)

    async def body() -> None:
        await inner.ainvoke(calling(("add", {"a": 1})))

    outer_tools = Tools(body)
    with acting_as(CTX):
        await build(StubClient(), outer_tools).ainvoke(calling(("read_balance", ARGS)))
    assert outer_tools.ran == [("read_balance", "grant-1")]
    assert inner_tools.ran == [("add", None)]


async def test_no_acting_as_raises() -> None:
    client, tools = StubClient(), Tools()
    with pytest.raises(RuntimeError, match="acting_as"):
        await build(client, tools).ainvoke(calling(("read_balance", ARGS)))
    assert client.asked == [] and tools.ran == []


@pytest.mark.parametrize("call", [("read_balance", ARGS), ("add", {"a": 1})])
def test_a_sync_run_never_runs_a_tool(call: tuple[str, dict[str, Any]]) -> None:
    """Given only the async hook, ToolNode's sync path runs the tool with no guard at all."""
    tools = Tools()
    with acting_as(CTX), pytest.raises(RuntimeError, match="ainvoke"):
        build(StubClient(), tools).invoke(calling(call))
    assert tools.ran == []


@pytest.mark.parametrize(
    "outage",
    [ControlPlaneUnavailable("down"), refusal(DenyReason.PDP_UNAVAILABLE)],
    ids=["unreachable", "reported"],
)
async def test_an_outage_raises(outage: Exception) -> None:
    tools = Tools()
    with acting_as(CTX), pytest.raises(type(outage)):
        await build(StubClient(outage), tools).ainvoke(calling(("read_balance", ARGS)))
    assert tools.ran == []


async def test_a_refusal_inside_a_tool_is_reported_the_same_way() -> None:
    """For example a tool that hands work to another agent, when ``delegate`` is refused."""
    denied = refusal(DenyReason.OUT_OF_SCOPE)

    async def body() -> None:
        raise denied

    with acting_as(CTX):
        result = await build(StubClient(), Tools(body)).ainvoke(calling(("read_balance", ARGS)))
    assert told(result["messages"][-1]) == denied.for_agent()


# -- asking the user for more consent ----------------------------------------------------


class Ask:
    def __init__(self, approved: bool = True) -> None:
        self.approved = approved
        self.asked: list[PolicyDenied] = []

    async def __call__(self, denied: PolicyDenied) -> bool:
        self.asked.append(denied)
        return self.approved


async def test_step_up_approved_runs_the_tool_once() -> None:
    denied = refusal(DenyReason.SCOPE_NOT_CONSENTED)
    client, tools, ask = StubClient(denied, None), Tools(), Ask()
    with acting_as(CTX):
        await build(client, tools, on_step_up=ask).ainvoke(calling(("read_balance", ARGS)))
    assert ask.asked == [denied]
    assert len(client.asked) == 2 and client.asked[0] == client.asked[1]
    assert tools.ran == [("read_balance", "grant-2")]


@pytest.mark.parametrize(("approved", "attempts"), [(False, 1), (True, 2)])
async def test_step_up_declined_or_refused_again_is_a_refusal(approved, attempts) -> None:
    client = StubClient(refusal(DenyReason.SCOPE_NOT_CONSENTED))
    tools, ask = Tools(), Ask(approved)
    with acting_as(CTX):
        result = await build(client, tools, on_step_up=ask).ainvoke(calling(("read_balance", ARGS)))
    assert told(result["messages"][-1])["reason"] == "SCOPE_NOT_CONSENTED"
    assert len(client.asked) == attempts
    assert len(ask.asked) == 1
    assert tools.ran == []


async def test_other_refusals_never_ask() -> None:
    client, ask = StubClient(refusal(DenyReason.TAINTED_INTO_PRIVILEGED)), Ask()
    with acting_as(CTX):
        await build(client, Tools(), on_step_up=ask).ainvoke(calling(("read_balance", ARGS)))
    assert ask.asked == []


async def test_an_error_in_the_callback_is_not_hidden() -> None:
    async def broken(_denied: PolicyDenied) -> bool:
        raise ConnectionError("the approval service is down")

    tools = Tools()
    client = StubClient(refusal(DenyReason.SCOPE_NOT_CONSENTED))
    with acting_as(CTX), pytest.raises(ConnectionError):
        await build(client, tools, on_step_up=broken).ainvoke(calling(("read_balance", ARGS)))
    assert tools.ran == []


async def test_an_interrupt_from_the_callback_pauses_the_graph() -> None:
    async def ask(_denied: PolicyDenied) -> bool:
        return bool(interrupt("approve?"))

    denied = refusal(DenyReason.SCOPE_NOT_CONSENTED)
    client, tools = StubClient(denied, denied, None), Tools()
    graph = build(client, tools, InMemorySaver(), on_step_up=ask)
    config = {"configurable": {"thread_id": "1"}}
    with acting_as(CTX):
        paused = await graph.ainvoke(calling(("read_balance", ARGS)), config)
    assert paused["__interrupt__"][0].value == "approve?"
    assert tools.ran == []
    with acting_as(CTX):
        await graph.ainvoke(Command(resume=True), config)
    assert tools.ran == [("read_balance", "grant-3")]


# -- concurrency and configuration -------------------------------------------------------


async def test_parallel_calls_hold_their_own_grants() -> None:
    both_inside = asyncio.Barrier(2)
    seen: list[tuple[str, str]] = []

    async def body() -> None:
        before = current_grant().access_token
        await both_inside.wait()
        seen.append((before, current_grant().access_token))

    with acting_as(CTX):
        async with asyncio.timeout(5):
            await build(StubClient(), Tools(body)).ainvoke(
                calling(("read_balance", ARGS), ("read_balance", {"account_id": "acc-2"}))
            )
    assert sorted(seen) == [("grant-1", "grant-1"), ("grant-2", "grant-2")]


def test_configuration_mistakes_stop_at_start_up() -> None:
    client: Any = StubClient()
    with pytest.raises(ValueError, match="read_balance"):
        GuardTools(client, tools={"read_balance": READ}, unprotected=["read_balance"])
    with pytest.raises(TypeError, match="unprotected"):
        GuardTools(client, tools={}, unprotected="add")
    guard = GuardTools(client, tools={"read_balance": READ})
    for hook in ("wrap_tool_call", "awrap_tool_call"):
        with pytest.raises(TypeError, match=hook):
            guard.tool_node([], **{hook: None})

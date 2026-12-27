"""Authorize every tool call a LangGraph graph makes, before the tool runs::

    guard = GuardTools(
        client,
        tools={
            "read_balance": Protected("mcp://accounts.internal/read_balance", "account.read"),
        },
        unprotected=["calculator"],
    )
    graph.add_node("tools", guard.tool_node([read_balance, calculator]))

    with acting_as(session.context()):
        await graph.compile().ainvoke({"messages": [...]})

For a LangChain agent, use ``create_agent(model, tools, middleware=[guard.middleware()])``.

Inside ``read_balance``, ``current_grant().headers()`` are the headers to send. A refused call
does not run: the model gets the refusal as a failed tool message and carries on. A tool in
neither list is refused.

**What this does not stop.** The guard runs in the agent's own process, in front of the calls the
model asks for. Code in that process can still call a tool's API directly. To stop that, check
the grant where the tool is served (``agentic_auth.mcp.RequireGrant`` or
``agentic_auth.sdk.Verifier``), or put a sidecar in between.
"""

from __future__ import annotations

from agentic_auth._extras import require_extra

require_extra("agentic_auth.langgraph", "langgraph", "langgraph", "langchain_core")

import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from agentic_auth.schemas.authorize import INFRASTRUCTURE_REASONS
from agentic_auth.sdk import AgenticAuthClient, Grant, PolicyDenied, current_context
from agentic_auth.sdk.acting import holding

type _Result = ToolMessage | Command[Any]
type _Handler = Callable[[ToolCallRequest], Awaitable[_Result]]

_NOT_PROTECTED: dict[str, Any] = {
    "error": "not_authorized",
    "reason": "TOOL_NOT_PROTECTED",
    "retry": False,
    "ask_user": False,
    "message": (
        "This tool is not set up for use. Don't retry it. Continue without it and tell the user."
    ),
}


@dataclass(frozen=True)
class Protected:
    """The manifest entry a tool stands for: its ref, and the data class it touches."""

    target: str
    data_class: str


class GuardTools:
    """``tools`` maps each guarded tool's name to its manifest entry. ``unprotected`` names the
    tools that need no authorization; they run without a grant.

    ``on_step_up`` is called when the user has not consented to what a call needs and could
    approve it now (step-up is enabled on the control plane). Ask them
    however your app does, complete the challenge on the refusal with *their* credential
    (``client.approve``), and return whether they agreed. The call is then tried once more.
    Without it, the model is told to ask the user.

    An outage raises out of the graph: it is for you, not the model.
    """

    def __init__(
        self,
        client: AgenticAuthClient,
        *,
        tools: Mapping[str, Protected],
        unprotected: Iterable[str] = (),
        on_step_up: Callable[[PolicyDenied], Awaitable[bool]] | None = None,
    ) -> None:
        if isinstance(unprotected, str):
            raise TypeError("unprotected must be a list of tool names, not one string")
        self._client = client
        self._tools = dict(tools)
        self._unprotected = frozenset(unprotected)
        self._on_step_up = on_step_up
        if both := sorted(self._unprotected & self._tools.keys()):
            raise ValueError(f"listed as both protected and unprotected: {', '.join(both)}")

    def tool_node(self, tools: Sequence[Any], **options: Any) -> ToolNode:
        """A LangGraph ``ToolNode`` over ``tools`` with this guard in front. ``options`` go to
        ``ToolNode``, except its two hooks, which are the guard."""
        for hook in ("wrap_tool_call", "awrap_tool_call"):
            if hook in options:
                raise TypeError(f"{hook} is set by the guard")
        # Both hooks: given only the async one, ToolNode runs tools unguarded in a sync run.
        return ToolNode(
            tools, wrap_tool_call=self._refuse_sync, awrap_tool_call=self._call, **options
        )

    def middleware(self) -> Any:
        """This guard for LangChain's ``create_agent(..., middleware=[...])``. Put it **last**:
        middleware listed after it could change the arguments once they have been authorized."""
        try:
            from langchain.agents.middleware import AgentMiddleware
        except ImportError as missing:
            raise ImportError(
                "GuardTools.middleware() is for LangChain agents: pip install langchain",
                name="langchain",
            ) from missing
        guard = self

        class GuardToolsMiddleware(AgentMiddleware):
            def wrap_tool_call(self, request: ToolCallRequest, handler: Any) -> _Result:
                return guard._refuse_sync(request, handler)

            async def awrap_tool_call(self, request: ToolCallRequest, handler: _Handler) -> _Result:
                return await guard._call(request, handler)

        return GuardToolsMiddleware()

    def _refuse_sync(self, request: ToolCallRequest, _execute: Any) -> _Result:
        raise RuntimeError(
            f"{request.tool_call['name']} was not run: guarded tools need an async run, "
            "so use ainvoke() or astream()"
        )

    async def _call(self, request: ToolCallRequest, execute: _Handler) -> _Result:
        name = request.tool_call["name"]
        if request.tool is not None and request.tool.name != name:
            # Other middleware swapped the tool; the name no longer says what would run.
            return _refused(request, _NOT_PROTECTED)
        protected = self._tools.get(name)
        if protected is None and name not in self._unprotected:
            return _refused(request, _NOT_PROTECTED)

        grant: Grant | None = None
        if protected is not None:
            outcome = await self._authorize(protected, request.tool_call["args"])
            if isinstance(outcome, PolicyDenied):
                return _refused(request, outcome.for_agent())
            grant = outcome
        try:
            with holding(grant):
                return await execute(request)
        except PolicyDenied as denied:
            # From the tool itself: one that hands work to another agent, say, when that is
            # refused.
            if denied.reason in INFRASTRUCTURE_REASONS:
                raise
            return _refused(request, denied.for_agent())

    async def _authorize(self, protected: Protected, args: dict[str, Any]) -> Grant | PolicyDenied:
        """A grant, or the refusal to report. Outages and errors from ``on_step_up`` raise."""
        ctx = current_context()

        async def ask() -> Grant | PolicyDenied:
            try:
                return await self._client.authorize(
                    ctx, target=protected.target, data_class=protected.data_class, params=args
                )
            except PolicyDenied as denied:
                if denied.reason in INFRASTRUCTURE_REASONS:
                    raise
                return denied

        outcome = await ask()
        # Without a challenge there is nothing the user could approve.
        if (
            isinstance(outcome, PolicyDenied)
            and outcome.challenge is not None
            and self._on_step_up is not None
            and await self._on_step_up(outcome)
        ):
            return await ask()
        return outcome


def _refused(request: ToolCallRequest, answer: dict[str, Any]) -> ToolMessage:
    return ToolMessage(
        json.dumps(answer),
        name=request.tool_call["name"],
        tool_call_id=request.tool_call["id"],
        status="error",
    )


__all__ = ["GuardTools", "Protected"]

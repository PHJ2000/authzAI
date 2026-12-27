"""Require a grant on every tool call of an MCP server you own.

One middleware for the official MCP Python SDK. It asks :class:`agentic_auth.verify.Verifier`
about each ``tools/call`` and runs the tool only if the call is admitted::

    server = MCPServer(
        "accounts",
        middleware=[
            RequireGrant(
                verifier,
                server="accounts.internal",
                tools=["read_balance"],
                privileged=["terminate_account"],
            )
        ],
    )

Put it **last** in the list. Middleware after it runs closer to the tool, and could change the
call once it has been checked. An MCP extension's own middleware always runs closer to the tool,
wherever this one is listed, so install only extensions you trust with that.

What it does not cover: resources, prompts and methods added by extensions pass through
unchecked, and a tool call over stdio is always refused, because there are no HTTP headers to
carry a grant.
"""

from __future__ import annotations

from agentic_auth._extras import require_extra

require_extra("agentic_auth.mcp", "mcp", "mcp")

import logging
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from functools import partial
from typing import Any

from anyio import to_thread
from mcp.server import ServerRequestContext
from mcp.server.context import CallNext, HandlerResult
from mcp.types import CallToolResult, TextContent
from mcp_types.methods import is_input_required

from agentic_auth.verify import Admission, Verifier

logger = logging.getLogger(__name__)

_TXN_TOKEN = "txn-token"


class _Call:
    """One tool call in progress. A task the tool starts copies the context variable but shares
    this object, so ending the call ends it there too."""

    def __init__(self, admission: Admission) -> None:
        self.admission: Admission | None = admission


_call: ContextVar[_Call | None] = ContextVar("agentic_auth_mcp_call", default=None)


def current_admission() -> Admission:
    """Who is calling, from inside a tool: ``current_admission().grant.sub`` is the user and
    ``.grant.act_chain`` the user followed by each agent. Use it for checks a grant does not
    make, such as whether the account belongs to that user.

    It stops working when the call ends, including in tasks the tool started. Read it in the
    tool and pass on what background work needs."""
    call = _call.get()
    if call is None or call.admission is None:
        raise RuntimeError(
            "current_admission() works only inside a tool call admitted by RequireGrant, "
            "and only until that call ends"
        )
    return call.admission


class RequireGrant:
    """MCP server middleware: ``Verifier.admit()`` in front of every tool call.

    ``server`` and a tool's name make the target its grants must be for:
    ``mcp://<server>/<tool>``. ``targets`` replaces that for a tool whose manifest entry is
    named differently.

    Every tool goes in ``tools`` or in ``privileged``, and one in neither is refused, so a tool
    nobody classified fails closed. ``privileged`` must match the manifests: those calls also
    need a transaction token bound to their arguments. The grant itself does not say whether
    its target is privileged, so a privileged tool listed under ``tools`` is caught only when a
    caller presents the transaction token it was issued.
    """

    def __init__(
        self,
        verifier: Verifier,
        *,
        server: str,
        tools: Iterable[str] = (),
        privileged: Iterable[str] = (),
        targets: Mapping[str, str] | None = None,
    ) -> None:
        if not server or "/" in server or any(c.isspace() for c in server):
            raise ValueError(
                f"server must be a bare name such as 'accounts.internal', "
                f"with no scheme or path: got {server!r}"
            )
        ordinary = _names("tools", tools)
        self._privileged = _names("privileged", privileged)
        if both := ordinary & self._privileged:
            raise ValueError(f"listed in both tools and privileged: {sorted(both)}")
        overrides = dict(targets or {})
        if unlisted := overrides.keys() - ordinary - self._privileged:
            raise ValueError(f"targets names tools listed in neither: {sorted(unlisted)}")
        self._verifier = verifier
        self._targets = {
            name: overrides.get(name, f"mcp://{server}/{name}")
            for name in ordinary | self._privileged
        }

    async def __call__(
        self, ctx: ServerRequestContext[Any, Any], call_next: CallNext
    ) -> HandlerResult:
        if ctx.method != "tools/call":
            return await call_next(ctx)
        params = ctx.params or {}
        name = params.get("name")
        target = self._targets.get(name) if isinstance(name, str) else None
        if target is None:
            return _refusal("TOOL_NOT_PROTECTED", f"this server has not classified tool {name!r}")

        privileged = name in self._privileged
        headers = getattr(ctx.request, "headers", None) or {}
        if not privileged and any(key.lower() == _TXN_TOKEN for key in headers):
            logger.error(
                "refused %r: the call carries a transaction token, so its manifest marks this "
                "tool privileged. Move it from tools= to privileged= in RequireGrant.",
                name,
            )
            return _refusal(
                "TOOL_PRIVILEGE_MISMATCH", "this server does not treat the tool as privileged"
            )

        admit = partial(self._verifier.admit, headers, target=target, privileged=privileged)
        if privileged:
            # Claiming the transaction token is blocking I/O with RedisReplay. On the event
            # loop, a slow store would hold up every other request this server has.
            arguments = _bindable(params.get("arguments"))
            admission = await to_thread.run_sync(partial(admit, params=arguments))
        else:
            admission = admit()
        if admission.reason == "REPLAY_STORE_UNAVAILABLE":
            # The detail can name the store's host and port: for the operator, not the caller.
            logger.error("refused %r: %s", name, admission.detail)
            return _refusal("REPLAY_STORE_UNAVAILABLE", "the replay store could not be consulted")
        if not admission.ok:
            return _refusal(admission.reason or "NOT_ADMITTED", admission.detail or "")

        call = _Call(admission)
        token = _call.set(call)
        try:
            result = await call_next(ctx)
        finally:
            call.admission = None
            _call.reset(token)
        if privileged and is_input_required(result):
            # The client would answer by calling again with the same transaction token, which
            # is now spent. Say so here rather than let it fail as a replay. The tool has
            # already run as far as the pause.
            logger.error(
                "refused %r: a privileged tool cannot pause for input, because its transaction "
                "token works once. Ask for the input before the privileged call, or split the "
                "tool in two.",
                name,
            )
            return _refusal("PRIVILEGED_TOOL_PAUSED", "a privileged tool cannot pause for input")
        return result


def _names(option: str, names: Iterable[str]) -> frozenset[str]:
    if isinstance(names, str):
        raise TypeError(f"{option} takes a list of tool names, not the string {names!r}")
    return frozenset(names)


def _bindable(arguments: Any) -> Mapping[str, Any] | None:
    """What a transaction token is checked against. No arguments is an empty object;
    arguments that are not an object are ``None``, which the verifier refuses to bind."""
    if arguments is None:
        return {}
    return arguments if isinstance(arguments, Mapping) else None


def _refusal(reason: str, detail: str) -> CallToolResult:
    """A tool error, not a protocol error, so the model driving the agent can read it."""
    return CallToolResult(
        content=[TextContent(type="text", text=f"not admitted: {reason}")],
        structured_content={"error": {"code": "not_admitted", "reason": reason, "detail": detail}},
        is_error=True,
    )


__all__ = ["RequireGrant", "current_admission"]

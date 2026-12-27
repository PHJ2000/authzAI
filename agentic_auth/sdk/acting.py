"""The current token, carried with the work instead of through every function::

    with acting_as(session.context()):            # the user who consented
        async with delegate(client, "agent://balance-agent", data_class="account.read"):
            ...                                   # everything here holds the narrower token

It lives in context variables, so concurrent tasks don't see each other's, and nothing has to
put a token in state that a framework might save or trace.

Leaving a block ends it for work still running, too. A task copies the context variables of
whoever started it, so without that a queue worker started during Alice's request would go on
acting as Alice.

**Don't ``yield`` inside one of these blocks** from a generator that streams results. A generator
shares the context of whoever reads it, so the block stays in force for the reader between items,
and two such streams read in turn by one task act as whichever user entered last. Enter the block
where the stream is read, and read one user's stream per task::

    with acting_as(session.context()):
        async for event in agent.astream(...):
            ...
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from agentic_auth.schemas.authorize import Taint
from agentic_auth.sdk.context import HopContext

if TYPE_CHECKING:
    from agentic_auth.sdk.client import AgenticAuthClient, Grant


class _Held[T]:
    """A value until its block ends. Copied contexts share this object, not the value."""

    def __init__(self, value: T | None) -> None:
        self.value = value


_context: ContextVar[_Held[HopContext] | None] = ContextVar("agentic_auth_context", default=None)
_grant: ContextVar[_Held[Grant] | None] = ContextVar("agentic_auth_grant", default=None)


@contextmanager
def _hold[T](variable: ContextVar[_Held[T] | None], value: T | None) -> Iterator[None]:
    held: _Held[T] = _Held(value)
    token = variable.set(held)
    try:
        yield
    finally:
        held.value = None
        if variable.get() is not held:
            # Another block replaced this one, or another task is ending it. Work in here may
            # have run under someone else's token, so this must not pass quietly.
            raise RuntimeError(
                "this block overlapped another one, or was ended by another task: don't yield "
                "inside acting_as() or delegate(); enter them where the stream is read"
            )
        variable.reset(token)


@contextmanager
def acting_as(ctx: HopContext) -> Iterator[HopContext]:
    """Do what is inside with ``ctx``: usually ``session.context()``, or the context another
    process handed over."""
    with _hold(_context, ctx):
        yield ctx


@asynccontextmanager
async def delegate(
    client: AgenticAuthClient,
    target: str,
    *,
    data_class: str,
    taint: Taint | str | None = None,
) -> AsyncIterator[HopContext]:
    """Hand what is inside to another agent, with a token narrowed for it.

    ``client`` is the delegating agent's. A refusal raises ``PolicyDenied`` and nothing inside
    runs."""
    _, narrowed = await client.hop(
        current_context(), target=target, data_class=data_class, taint=taint
    )
    with acting_as(narrowed):
        yield narrowed


def current_context() -> HopContext:
    held = _context.get()
    if held is None or held.value is None:
        raise RuntimeError(
            "no user or agent to act for: run this inside `with acting_as(session.context()):`"
        )
    return held.value


def current_grant() -> Grant:
    """The grant for the tool call in progress. Send ``current_grant().headers()`` with the
    request that makes the call."""
    held = _grant.get()
    if held is None or held.value is None:
        raise RuntimeError(
            "current_grant() works only inside a guarded tool call, and only until it ends"
        )
    return held.value


@contextmanager
def holding(grant: Grant | None) -> Iterator[None]:
    """For framework adapters: make ``grant`` the current one while a tool runs. ``None`` runs
    the tool with no grant, hiding any that an enclosing call holds."""
    with _hold(_grant, grant):
        yield


__all__ = ["acting_as", "current_context", "current_grant", "delegate", "holding"]

"""The token follows the work: ``acting_as``, ``delegate``, ``current_grant``.

These replace a developer threading a ``HopContext`` through every function. What matters is
what they must never do: hand one call's authority to another, or keep it after the work ends.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any

import pytest

from agentic_auth.schemas.authorize import DenyReason
from agentic_auth.sdk import (
    Grant,
    HopContext,
    PolicyDenied,
    acting_as,
    current_context,
    current_grant,
    delegate,
)
from agentic_auth.sdk.acting import holding

ALICE = HopContext("session-1", "alice-token")
BOB = HopContext("session-2", "bob-token")
NARROWED = HopContext("session-1", "narrowed-token")
TARGET = "agent://balance-agent"


def grant(name: str) -> Grant:
    return Grant(
        access_token=name,
        expires_in=60,
        scope="account.read",
        target="mcp://accounts.internal/read_balance",
        hop=2,
    )


class StubClient:
    def __init__(self, denied: PolicyDenied | None = None) -> None:
        self.denied = denied
        self.hops: list[dict[str, Any]] = []

    async def hop(self, ctx, *, target, data_class, taint=None):
        self.hops.append({"ctx": ctx, "target": target, "data_class": data_class, "taint": taint})
        if self.denied is not None:
            raise self.denied
        return grant("hop"), NARROWED


def test_the_context_is_restored_when_the_block_ends() -> None:
    with acting_as(ALICE):
        with acting_as(BOB) as inner:
            assert inner is BOB
            assert current_context() is BOB
        assert current_context() is ALICE
        with pytest.raises(LookupError), acting_as(BOB):
            raise LookupError
        assert current_context() is ALICE


async def test_delegating_narrows_inside_the_block_only() -> None:
    client = StubClient()
    with acting_as(ALICE):
        async with delegate(client, TARGET, data_class="account.read") as ctx:  # type: ignore[arg-type]
            assert ctx is NARROWED
            assert current_context() is NARROWED
        assert current_context() is ALICE
    assert client.hops == [
        {"ctx": ALICE, "target": TARGET, "data_class": "account.read", "taint": None}
    ]


async def test_a_refused_delegation_never_enters_the_block() -> None:
    denied = PolicyDenied(
        DenyReason.EDGE_NOT_IN_DAG, message="no", target=TARGET, hop=2, session_id="session-1"
    )
    entered = False
    with acting_as(ALICE):
        with pytest.raises(PolicyDenied):
            async with delegate(StubClient(denied), TARGET, data_class="account.read"):  # type: ignore[arg-type]
                entered = True
        assert current_context() is ALICE
    assert not entered


def test_no_context_is_an_error_that_names_acting_as() -> None:
    with pytest.raises(RuntimeError, match="acting_as"):
        current_context()

    errors: list[Exception] = []

    def elsewhere() -> None:
        try:
            current_context()
        except RuntimeError as error:
            errors.append(error)

    with acting_as(ALICE):
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()
    assert len(errors) == 1


async def test_concurrent_work_keeps_its_own_context_and_grant() -> None:
    both_inside = asyncio.Barrier(2)

    async def work(ctx: HopContext, held: Grant) -> tuple[HopContext, Grant]:
        with acting_as(ctx), holding(held):
            await both_inside.wait()
            return current_context(), current_grant()

    a, b = grant("a"), grant("b")
    async with asyncio.timeout(5):
        got = await asyncio.gather(work(ALICE, a), work(BOB, b))
    assert got[0][0] is ALICE and got[0][1] is a
    assert got[1][0] is BOB and got[1][1] is b


async def test_blocks_that_overlap_across_a_yield_are_reported() -> None:
    """A generator shares its consumer's context. Two users' streams read in turn by one task
    each run as whichever user entered last. Python offers no way to see that as it happens,
    so the block that finds itself replaced says so when it ends."""

    async def stream(ctx: HopContext) -> AsyncIterator[HopContext]:
        with acting_as(ctx):
            while True:
                yield current_context()

    alice, bob = stream(ALICE), stream(BOB)
    await anext(alice)
    await anext(bob)
    with pytest.raises(RuntimeError, match="yield"):
        await alice.aclose()
    await bob.aclose()
    with pytest.raises(RuntimeError, match="acting_as"):
        current_context()


async def test_a_block_ended_by_another_task_is_reported() -> None:
    async def stream() -> AsyncIterator[None]:
        with acting_as(ALICE):
            yield

    held = stream()

    async def read_one() -> None:
        await anext(held)

    await asyncio.create_task(read_one())
    with pytest.raises(RuntimeError, match="yield"):
        await held.aclose()


async def test_work_left_running_stops_acting_as_the_user() -> None:
    """A queue worker started during Alice's request must not go on acting as Alice."""
    request_ended = asyncio.Event()

    async def left_running() -> HopContext:
        await request_ended.wait()
        return current_context()

    with acting_as(ALICE):
        task = asyncio.create_task(left_running())
        await asyncio.sleep(0)
    request_ended.set()
    with pytest.raises(RuntimeError, match="acting_as"):
        await task


async def test_a_grant_ends_with_its_call() -> None:
    call_ended = asyncio.Event()

    async def left_running() -> Grant:
        await call_ended.wait()
        return current_grant()

    with holding(grant("a")):
        task = asyncio.create_task(left_running())
        await asyncio.sleep(0)
    call_ended.set()
    with pytest.raises(RuntimeError, match="tool call"):
        await task
    with pytest.raises(RuntimeError, match="tool call"):
        current_grant()

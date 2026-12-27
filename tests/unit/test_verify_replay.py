"""``RedisReplay`` refuses a client it cannot get an answer from.

``Verifier.admit()`` is synchronous, so the store needs a synchronous client. An asyncio
client returns a coroutine instead of an answer, and a coroutine is truthy: every claim
would look like the first, and a transaction token would work any number of times.
"""

from __future__ import annotations

import pytest

from agentic_auth.verify import RedisReplay, ReplayStoreUnavailable


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_an_asyncio_client_is_refused_rather_than_believed() -> None:
    class AsyncClient:
        async def set(self, *_args: object, **_kwargs: object) -> bool:
            return True

    store = RedisReplay(AsyncClient())
    with pytest.raises(ReplayStoreUnavailable, match="synchronous"):
        store.claim("txn:1", 60)


def test_the_real_asyncio_client_is_refused() -> None:
    redis_asyncio = pytest.importorskip("redis.asyncio")
    store = RedisReplay(redis_asyncio.Redis(host="127.0.0.1", port=1))
    with pytest.raises(ReplayStoreUnavailable, match="synchronous"):
        store.claim("txn:1", 60)

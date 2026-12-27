"""Revocation: cut an agent off, and everything built on it.

One transaction flips the live anchor's ``revoked_at`` and the agent's status. That commit is
the revocation: every later decision reads the table (:meth:`RevocationService.revoked_on`).

Redis is still told, but only for control planes on 0.7.0 or earlier that share it during a
rolling upgrade. They decide from its ``revoked_agents`` set; nothing in this version reads it.
"""

from __future__ import annotations

import contextlib
import logging
import uuid
from datetime import UTC, datetime

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_auth.errors import NotEnrolled, NotFoundError
from agentic_auth.repositories import agents as agents_repo
from agentic_auth.repositories import trust_anchors as anchors_repo
from agentic_auth.schemas.identity import (
    RevocationItem,
    RevocationListRead,
    RevocationPage,
    RevokeOutcome,
)
from agentic_auth.services.acting_admin import ActingAdmin, recorded_by
from agentic_auth.services.anchors import AnchorReader
from agentic_auth.services.metrics import get_metrics
from agentic_auth.services.tokens.profile import VerifiedToken

logger = logging.getLogger(__name__)

REVOKED_SET = "revoked_agents"


class RevocationService:
    def __init__(self, anchors: AnchorReader) -> None:
        self._anchors = anchors

    async def revoke(
        self,
        db: AsyncSession,
        redis: Redis | None,
        agent_id: uuid.UUID,
        reason: str | None,
        acting: ActingAdmin | None = None,
    ) -> RevokeOutcome:
        agent = await agents_repo.get_by_id(db, agent_id)
        if agent is None:
            raise NotFoundError(f"agent {agent_id} not found")
        current = await anchors_repo.current(db, agent.id)
        if current is None:
            raise NotEnrolled(f"agent {agent.name} has no trust anchor")

        if agent.status == "revoked" and current.revoked_at is not None:
            # Idempotent: the same body, no second write, no second count. The first revoker
            # stays the revoker.
            return RevokeOutcome(
                status="revoked",
                trust_anchor_version=current.version,
                revoked_at=current.revoked_at,
                revoked_by=current.revoked_by,
                revoked_by_subject=current.revoked_by_subject,
            )

        now = datetime.now(UTC)
        by, by_subject = recorded_by(acting)
        live = await anchors_repo.revoke_current(
            db, agent.id, at=now, reason=reason, by=by, by_subject=by_subject
        )
        version = live.version if live is not None else current.version
        await agents_repo.set_status(
            db,
            agent,
            status="revoked",
            principal_ref=agent.principal_ref,
            trust_anchor_version=version,
            pending_identity=None,
        )
        await db.commit()

        await self._anchors.invalidate(agent.name)
        await self._add_revoked(redis, agent.name)
        get_metrics().revocations.inc()
        return RevokeOutcome(
            status="revoked",
            trust_anchor_version=version,
            revoked_at=now,
            revoked_by=by,
            revoked_by_subject=by_subject,
        )

    # -- the revoked set -----------------------------------------------------------------

    async def revoked_on(
        self, db: AsyncSession, token: VerifiedToken, target: str
    ) -> frozenset[str]:
        """The revoked agents this hop involves: anyone on the chain, the holder, or the
        agent it delegates to.

        Read from the table on every decision, never from a cache. A copy can miss a
        revocation (a failed write, a crash between the two, a restored snapshot) and
        nothing would notice, so a revoked agent would keep working.
        """
        names = {a.removeprefix("agent://") for a in token.act_chain[1:]}
        if token.holder is not None:
            names.add(token.holder)
        if target.startswith("agent://"):
            names.add(target.removeprefix("agent://"))
        return await agents_repo.revoked_names(db, names) if names else frozenset()

    async def _add_revoked(self, redis: Redis | None, name: str) -> None:
        """For 0.7.0 and earlier only; see the module docstring."""
        if redis is None:
            return
        with contextlib.suppress(Exception):
            await redis.sadd(REVOKED_SET, name)

    # -- the list -----------------------------------------------------------------------------

    async def list(
        self,
        db: AsyncSession,
        *,
        since: datetime | None,
        limit: int,
        cursor: str | None,
    ) -> RevocationListRead:
        rows, next_cursor = await anchors_repo.list_revocations(
            db, since=since, limit=limit, cursor=cursor
        )
        names: dict[uuid.UUID, str] = {}
        for row in rows:
            if row.agent_id not in names:
                agent = await agents_repo.get_by_id(db, row.agent_id)
                names[row.agent_id] = agent.name if agent is not None else str(row.agent_id)
        return RevocationListRead(
            as_of=datetime.now(UTC),
            items=[
                RevocationItem(
                    agent=names[row.agent_id],
                    trust_anchor_version=row.version,
                    revoked_at=row.revoked_at,
                )
                for row in rows
            ],
            page=RevocationPage(next_cursor=next_cursor, limit=limit),
        )


__all__ = ["REVOKED_SET", "RevocationService"]

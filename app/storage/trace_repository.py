"""Хранение трасс и их этапов в PostgreSQL. Все чтения фильтруются по user_id."""

import uuid
from dataclasses import dataclass
from datetime import datetime

import asyncpg


@dataclass(frozen=True)
class SpanRecord:
    span_id: uuid.UUID
    parent_span_id: uuid.UUID | None
    component: str
    operation: str
    status: str
    started_at: datetime
    finished_at: datetime
    tool_name: str | None
    model_name: str | None
    input_tokens: int | None
    output_tokens: int | None
    error_code: str | None

    @property
    def duration_ms(self) -> int:
        return int((self.finished_at - self.started_at).total_seconds() * 1000)


class TraceRepository:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def start(
        self,
        trace_id: uuid.UUID,
        request_id: uuid.UUID,
        user_id: int,
        kind: str,
        started_at: datetime,
    ) -> None:
        await self.pool.execute(
            "INSERT INTO traces (trace_id, request_id, user_id, kind, started_at)"
            " VALUES ($1, $2, $3, $4, $5)",
            trace_id,
            request_id,
            user_id,
            kind,
            started_at,
        )

    async def add_span(
        self, trace_id: uuid.UUID, span, started_at: datetime, finished_at: datetime
    ):
        await self.pool.execute(
            """
            INSERT INTO trace_spans
                (span_id, trace_id, parent_span_id, component, operation, status, started_at,
                 finished_at, tool_name, model_name, input_tokens, output_tokens, error_code)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            """,
            span.id,
            trace_id,
            span.parent_id,
            span.component,
            span.operation,
            span.status,
            started_at,
            finished_at,
            span.tool_name,
            span.model_name,
            span.input_tokens,
            span.output_tokens,
            span.error_code,
        )

    async def finish(self, trace_id: uuid.UUID, status: str, finished_at: datetime) -> None:
        await self.pool.execute(
            "UPDATE traces SET status = $2, finished_at = $3 WHERE trace_id = $1",
            trace_id,
            status,
            finished_at,
        )

    async def last_trace_id(self, user_id: int) -> uuid.UUID | None:
        return await self.pool.fetchval(
            "SELECT trace_id FROM traces WHERE user_id = $1 ORDER BY started_at DESC LIMIT 1",
            user_id,
        )

    async def get_spans(self, trace_id: uuid.UUID, user_id: int) -> list[SpanRecord] | None:
        """Этапы трассы или None, если трассы нет ИЛИ она принадлежит другому пользователю."""
        owner = await self.pool.fetchval(
            "SELECT user_id FROM traces WHERE trace_id = $1 AND user_id = $2", trace_id, user_id
        )
        if owner is None:
            return None
        rows = await self.pool.fetch(
            """
            SELECT span_id, parent_span_id, component, operation, status, started_at, finished_at,
                   tool_name, model_name, input_tokens, output_tokens, error_code
            FROM trace_spans WHERE trace_id = $1
            ORDER BY started_at, parent_span_id IS NOT NULL, finished_at
            """,
            trace_id,
        )
        return [SpanRecord(**dict(r)) for r in rows]

    async def purge(self, before: datetime) -> int:
        """Срок хранения: удаляет трассы (и их этапы) старше `before`."""
        result = await self.pool.execute("DELETE FROM traces WHERE started_at < $1", before)
        return int(result.split()[-1])

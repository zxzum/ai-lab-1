"""Трассировка: трасса — одна операция (запрос или фоновый запуск), span — один её этап.

В этапы пишутся только имена компонентов и операций, статусы, длительность, имя инструмента,
имя модели, число токенов и код ошибки. Тексты сообщений и промпты не сохраняются.
"""

import logging
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from app.storage.trace_repository import TraceRepository

logger = logging.getLogger("app.tracing")

RETENTION = timedelta(days=7)


class Span:
    """Изменяемая запись об этапе: код внутри `with` дописывает в неё статус и атрибуты."""

    def __init__(self, parent_id: uuid.UUID | None, component: str, operation: str):
        self.id = uuid.uuid4()
        self.parent_id = parent_id
        self.component = component
        self.operation = operation
        self.status = "ok"
        self.tool_name: str | None = None
        self.model_name: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.error_code: str | None = None


class Trace:
    def __init__(self, repo: TraceRepository, trace_id: uuid.UUID, clock: Callable[[], datetime]):
        self.repo = repo
        self.id = trace_id
        self.clock = clock

    @asynccontextmanager
    async def span(self, component: str, operation: str, parent: Span | None = None):
        span = Span(parent.id if parent else None, component, operation)
        started = self.clock()
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.error_code = span.error_code or type(exc).__name__
            raise
        finally:
            await self._safely(self.repo.add_span(self.id, span, started, self.clock()))

    async def finish(self, status: str) -> None:
        await self._safely(self.repo.finish(self.id, status, self.clock()))

    @staticmethod
    async def _safely(write) -> None:
        # Сбой трассировки не должен ломать ответ пользователю.
        try:
            await write
        except Exception as exc:
            logger.warning("Не удалось записать трассу: %s", type(exc).__name__)


class Tracer:
    def __init__(
        self, repo: TraceRepository, clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    ):
        self.repo = repo
        self.clock = clock

    async def start(
        self,
        user_id: int,
        kind: str,
        request_id: uuid.UUID | None = None,
        trace_id: uuid.UUID | None = None,
    ) -> Trace:
        trace = Trace(self.repo, trace_id or uuid.uuid4(), self.clock)
        await trace._safely(
            self.repo.start(trace.id, request_id or uuid.uuid4(), user_id, kind, self.clock())
        )
        return trace

    async def purge_old(self) -> int:
        return await self.repo.purge(self.clock() - RETENTION)


class TracedLLM:
    """Обёртка над LLM-клиентом: каждый ход модели становится этапом трассы."""

    def __init__(self, llm, trace: Trace, parent: Span | None, component: str):
        self.llm = llm
        self.trace = trace
        self.parent = parent
        self.component = component

    async def chat_with_tools(self, messages: list[dict], tools: list[dict], temperature: float):
        async with self.trace.span(self.component, "llm_call", self.parent) as span:
            span.model_name = getattr(self.llm, "model", None)
            turn = await self.llm.chat_with_tools(messages, tools, temperature)
            usage = getattr(turn, "usage", None) or {}
            span.input_tokens = _count(usage.get("prompt_tokens"))
            span.output_tokens = _count(usage.get("completion_tokens"))
            return turn


def _count(value) -> int | None:
    return value if isinstance(value, int) else None

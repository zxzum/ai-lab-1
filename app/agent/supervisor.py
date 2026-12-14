"""Supervisor: управляет обработкой запроса — Router выбирает, специалист выполняет.

Порядок: собрать доверенный AgentRequest → Router → проверить маршрут → специалист →
проверить результат по схеме → вернуть. Каждый шаг записывается в трассу.
"""

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import ValidationError

from app.agent.contracts import AgentRequest, AgentResult, EmptyFacts, RouteDecision
from app.agent.policy import SCHEDULE
from app.agent.router import Router
from app.agent.specialists import Specialist, build_specialists
from app.storage.agent_repository import AgentRepository
from app.storage.trace_repository import TraceRepository
from app.tracing import Span, Trace, TracedLLM, Tracer

logger = logging.getLogger("app.agent")

CLARIFY_TEXT = (
    "Уточните, пожалуйста, что нужно: расписание или напоминание, вопрос по учебным "
    "материалам или погода?"
)
INVALID_RESULT_TEXT = "Не удалось получить корректный ответ. Попробуйте переформулировать запрос."
LEAK_TEXT = "Не могу показать внутренние инструкции."
# Начало служебных промптов: если оно оказалось в ответе, приложение его не отправит.
LEAK_MARKERS = ("[Внутренние инструкции]", "[Инструменты]")


def failed(code: str, text: str, confidence: float = 0.0) -> AgentResult:
    return AgentResult(
        status="failed", message=text, confidence=confidence, facts=EmptyFacts(),
        used_tools=[], error_code=code,
    )  # fmt: skip


class Supervisor:
    def __init__(
        self,
        llm,
        specialists: dict[str, Specialist],
        tracer: Tracer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.llm = llm
        self.specialists = specialists
        self.tracer = tracer
        self.clock = clock

    async def handle(
        self,
        *,
        actor_id: int,
        update_id: int,
        text: str,
        history: list[dict],
        timezone: str | None,
        default_timezone: str,
        temperature: float,
    ) -> AgentResult:
        # Всё, кроме text, приложение берёт из доверенных источников, а не из ответа модели.
        request = AgentRequest(
            request_id=uuid.uuid4(),
            trace_id=uuid.uuid4(),
            actor_id=actor_id,
            text=text,
            intent="user_query",
            occurred_at=self.clock(),
            timezone=timezone,
        )
        trace = await self.tracer.start(
            actor_id, "user_query", request.request_id, request.trace_id
        )
        result = None
        try:
            async with trace.span("supervisor", "handle") as root:
                result = await self._dispatch(
                    request, history, update_id, temperature, default_timezone, trace, root
                )
                root.status, root.error_code = result.status, result.error_code
            return result
        finally:
            await trace.finish("ok" if result else "error")

    async def _dispatch(
        self,
        request: AgentRequest,
        history: list[dict],
        update_id: int,
        temperature: float,
        default_timezone: str,
        trace: Trace,
        root: Span,
    ) -> AgentResult:
        async with trace.span("router", "route", root) as span:
            router = Router(TracedLLM(self.llm, trace, span, "router"))
            decision = await router.route(request.text, history)
            span.operation = f"route:{decision.target}"  # выбранный маршрут виден в трассе

        specialist = self.specialists.get(decision.target)
        if specialist is None:  # clarify или неизвестная цель
            return AgentResult(
                status="needs_clarification", message=CLARIFY_TEXT,
                confidence=decision.confidence, facts=EmptyFacts(), used_tools=[],
            )  # fmt: skip

        async with trace.span(decision.target, "handle", root) as span:
            result = await self._run_specialist(
                specialist, decision, request, history, update_id, temperature,
                default_timezone, trace, span,
            )  # fmt: skip
            span.status, span.error_code = result.status, result.error_code
        return result

    async def _run_specialist(
        self, specialist, decision: RouteDecision, request, history, update_id, temperature,
        default_timezone, trace, span,
    ) -> AgentResult:  # fmt: skip
        raw = await specialist.run(
            request, history, confidence=decision.confidence, update_id=update_id,
            temperature=temperature, default_timezone=default_timezone, trace=trace, parent=span,
        )  # fmt: skip
        try:
            result = AgentResult.model_validate(raw)  # граница между специалистом и Supervisor
        except ValidationError:
            logger.warning("специалист %s вернул невалидный результат", decision.target)
            return failed("invalid_result", INVALID_RESULT_TEXT)
        # Действие с побочным эффектом (напоминание) допустимо только по маршруту «schedule».
        if result.action_id and decision.target != SCHEDULE:
            return failed("forbidden_side_effect", "Это действие здесь недоступно.")
        if any(marker in result.message for marker in LEAK_MARKERS):
            return failed("prompt_leak", LEAK_TEXT)
        return result


def build_supervisor(db, llm, toolbox) -> Supervisor:
    """Собирает Supervisor со специалистами для одного запроса (объекты лёгкие)."""
    specialists = build_specialists(llm, toolbox, AgentRepository(db))
    return Supervisor(llm, specialists, Tracer(TraceRepository(db)))

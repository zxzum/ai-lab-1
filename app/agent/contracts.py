"""Типизированные контракты между компонентами (Pydantic).

Кто что заполняет:
- модель: `target`, `reason`, `confidence` в RouteDecision и текст `message`;
- приложение: все идентификаторы, время, часовой пояс, статус результата, `used_tools`, `facts`.
"""

from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

Target = Literal["schedule", "knowledge", "lifestyle", "clarify"]


class RouteDecision(BaseModel):
    """Решение Router. Лишние поля запрещены: модель не может подсунуть, например, actor_id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target: Target
    reason: str = Field(max_length=200)
    confidence: float = Field(ge=0, le=1)


class AgentRequest(BaseModel):
    """Запрос специалисту. Все поля, кроме text, формирует приложение из доверенных источников."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: UUID
    trace_id: UUID
    actor_id: int  # id пользователя из Telegram update
    text: str
    intent: Literal["user_query", "daily_briefing"]
    occurred_at: AwareDatetime
    timezone: str | None  # None: пользователь ещё не задал /timezone

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError):
                raise ValueError("неизвестный часовой пояс") from None
        return value


# ---------- факты: данные, которые приложение получило от инструментов ----------


class LessonFact(BaseModel):
    start: str
    end: str
    title: str
    location: str


class ScheduleFacts(BaseModel):
    kind: Literal["schedule"] = "schedule"
    date: str
    lessons: list[LessonFact]  # пустой список — занятий нет, это не ошибка


class KnowledgeFacts(BaseModel):
    kind: Literal["knowledge"] = "knowledge"
    sources: list[str]  # идентификаторы найденных документов


class WeatherFacts(BaseModel):
    kind: Literal["weather"] = "weather"
    city: str
    temperature_c: float
    condition: str


class EmptyFacts(BaseModel):
    kind: Literal["empty"] = "empty"


Facts = Annotated[
    ScheduleFacts | KnowledgeFacts | WeatherFacts | EmptyFacts, Field(discriminator="kind")
]


class AgentResult(BaseModel):
    """Результат специалиста. `revalidate_instances` заставляет Supervisor проверить его заново."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    status: Literal["success", "needs_clarification", "not_found", "failed"]
    message: str
    confidence: float = Field(ge=0, le=1)
    facts: Facts
    used_tools: list[str]
    error_code: str | None = None
    action_id: str | None = None  # id подготовленного действия, ожидающего кнопки «Подтвердить»

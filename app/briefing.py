"""Ежедневная сводка: собирается без LLM, данные читаются через специалистов.

Каждый раздел собирается отдельно с ограничением времени. Если раздел недоступен, остальные
всё равно отправляются, а на месте пропущенного указана причина. «Нет данных» (занятий нет)
и «ошибка получения данных» различаются в тексте.
"""

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from app.agent.contracts import ScheduleFacts, WeatherFacts
from app.agent.policy import KNOWLEDGE, LIFESTYLE, SCHEDULE, AccessDenied
from app.agent.specialists import Specialist, facts_from_tool
from app.mcp_client.client import ToolUnavailableError
from app.storage.notification_repository import NotificationProfile, NotificationRepository
from app.tracing import Span, Trace

logger = logging.getLogger("app.briefing")

SECTION_TIMEOUT = 10  # секунд на раздел; к каждому специалисту ровно одно обращение
CATALOG_TTL = timedelta(hours=1)


class BriefingService:
    def __init__(
        self,
        specialists: dict[str, Specialist],
        repo: NotificationRepository,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.specialists = specialists
        self.repo = repo
        self.clock = clock
        # Каталог материалов меняется редко, а сводки уходят многим пользователям почти
        # одновременно (в 08:00 по их поясам): читаем его раз в час, а не для каждого.
        self._catalog: tuple[datetime, list[dict]] | None = None

    async def compose(
        self, profile: NotificationProfile, now: datetime, trace: Trace, parent: Span
    ) -> str:
        local = now.astimezone(ZoneInfo(profile.timezone))
        day = local.date()
        sections = await asyncio.gather(
            self._section("Занятия", self._schedule(day, trace, parent)),
            self._section("Напоминания", self._reminders(profile, local)),
            self._section("Погода", self._weather(profile, trace, parent)),
            self._section("Учебный фокус", self._focus(day, trace, parent)),
        )
        header = f"Сводка на {day:%d.%m.%Y} ({profile.timezone}), подготовлена в {local:%H:%M}"
        return header + "\n\n" + "\n\n".join(sections)

    async def _section(self, title: str, work) -> str:
        try:
            body = await asyncio.wait_for(work, SECTION_TIMEOUT)
        except TimeoutError:
            body = "данные недоступны (истекло время ожидания)"
        except (ToolUnavailableError, AccessDenied):
            body = "данные недоступны (сервис не отвечает)"
        except Exception as exc:  # один сбойный раздел не должен отменять всю сводку
            logger.warning("раздел сводки %s: %s", title, type(exc).__name__)
            body = "данные недоступны (ошибка получения)"
        return f"{title}: {body}"

    async def _schedule(self, day, trace, parent) -> str:
        data = await self.specialists[SCHEDULE].read(
            "get_schedule", {"date": day.isoformat()}, trace, parent
        )
        facts = facts_from_tool("get_schedule", data)
        assert isinstance(facts, ScheduleFacts)
        if not facts.lessons:
            return "занятий нет"
        lines = [f"• {x.start}–{x.end} {x.title} ({x.location})" for x in facts.lessons]
        return "\n" + "\n".join(lines)

    async def _reminders(self, profile: NotificationProfile, local: datetime) -> str:
        start = datetime.combine(local.date(), time.min, tzinfo=local.tzinfo)
        found = await self.repo.reminders_between(profile.user_id, start, start + timedelta(days=1))
        if not found:
            return "напоминаний нет"
        zone = local.tzinfo
        return "\n" + "\n".join(f"• {at.astimezone(zone):%H:%M} {text}" for at, text in found)

    async def _weather(self, profile: NotificationProfile, trace, parent) -> str:
        city = profile.city
        query = f"{city.name}, {city.region or city.country}"
        data = await self.specialists[LIFESTYLE].read("get_weather", {"city": query}, trace, parent)
        facts = facts_from_tool("get_weather", data)
        if not isinstance(facts, WeatherFacts):
            return "данных нет (не удалось определить город)"
        return f"{facts.city}, {facts.temperature_c:+.0f} °C, {facts.condition}"

    async def _focus(self, day, trace, parent) -> str:
        documents = await self._documents(trace, parent)
        if not documents:
            return "материалов пока нет"
        # Материал выбирается по номеру дня: каждый день новый, повторов подряд нет.
        doc = documents[day.toordinal() % len(documents)]
        return f"повторите тему «{doc['title']}» (источник: {doc['id']})"

    async def _documents(self, trace, parent) -> list[dict]:
        now = self.clock()
        if self._catalog and now - self._catalog[0] < CATALOG_TTL:
            return self._catalog[1]
        text = await self.specialists[KNOWLEDGE].read_resource("materials://catalog", trace, parent)
        documents = json.loads(text)["documents"]
        self._catalog = (now, documents)
        return documents

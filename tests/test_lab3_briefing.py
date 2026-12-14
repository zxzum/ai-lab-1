"""Ежедневная сводка: разделы, частичные отказы, «нет данных» против «ошибка», кэш каталога."""

import asyncio
from datetime import UTC, datetime

import pytest

from app import briefing
from app.agent.policy import SCHEDULE, AccessDenied
from app.agent.specialists import build_specialists
from app.briefing import BriefingService
from app.mcp_client.client import ToolUnavailableError
from app.storage.notification_repository import City, NotificationProfile
from app.tracing import Span, Tracer
from tests.lab3_fakes import (
    CATALOG,
    DAY,
    NOW,
    WEATHER_OK,
    FakeAgentRepo,
    FakeToolbox,
    MemoryTraceRepo,
    ok,
)

CITY = City("Казань", "Россия", "Татарстан", 55.8, 49.1)
PROFILE = NotificationProfile(7, "Europe/Moscow", 100, CITY, True, NOW)
REMINDER_AT = datetime(2026, 11, 15, 15, 0, tzinfo=UTC)  # 18:00 по Москве, тот же день


class FakeNotifications:
    def __init__(self, reminders=()):
        self.reminders = list(reminders)

    async def reminders_between(self, user_id, start, end):
        return [(at, text) for at, text in self.reminders if start <= at < end]


def good_toolbox(**override):
    results = {
        "get_schedule": ok({**DAY, "date": "2026-11-15"}),
        "get_weather": ok(WEATHER_OK),
    }
    return FakeToolbox(results={**results, **override}, resources={"materials://catalog": CATALOG})


def make_service(toolbox, reminders=()):
    specialists = build_specialists(None, toolbox, FakeAgentRepo())
    return BriefingService(specialists, FakeNotifications(reminders), clock=lambda: NOW)


async def compose(service, profile=PROFILE):
    trace = await Tracer(MemoryTraceRepo(), lambda: NOW).start(profile.user_id, "daily_briefing")
    return await service.compose(profile, NOW, trace, Span(None, "worker", "deliver"))


async def test_full_briefing_contains_all_four_sections_and_preparation_time():
    service = make_service(good_toolbox(), [(REMINDER_AT, "Позвонить в деканат")])

    text = await compose(service)

    assert text.startswith("Сводка на 15.11.2026 (Europe/Moscow), подготовлена в 15:00")
    assert "Занятия: \n• 09:00–10:30 Алгоритмы (ауд. 101)" in text
    assert "Напоминания: \n• 18:00 Позвонить в деканат" in text
    assert "Погода: Казань, +5 °C, пасмурно" in text
    assert "Учебный фокус: повторите тему «Стек и очередь» (источник: ds-stack-queue)" in text


async def test_empty_data_is_reported_as_no_data_not_as_an_error():
    toolbox = good_toolbox(get_schedule=ok({**DAY, "lessons": []}))

    text = await compose(make_service(toolbox))

    assert "Занятия: занятий нет" in text
    assert "Напоминания: напоминаний нет" in text
    assert "недоступны" not in text


async def test_unavailable_specialist_does_not_cancel_other_sections():
    toolbox = good_toolbox(get_schedule=ToolUnavailableError("упал"))

    text = await compose(make_service(toolbox))

    assert "Занятия: данные недоступны (сервис не отвечает)" in text
    assert "Погода: Казань" in text and "Учебный фокус: повторите" in text


async def test_slow_weather_service_hits_the_time_limit(monkeypatch):
    monkeypatch.setattr(briefing, "SECTION_TIMEOUT", 0.05)

    class SlowWeather(FakeToolbox):
        async def call_tool(self, name, arguments, meta=None):
            if name == "get_weather":
                await asyncio.sleep(1)
            return await super().call_tool(name, arguments, meta)

    toolbox = SlowWeather(
        results={"get_schedule": ok({**DAY, "date": "2026-11-15"}), "get_weather": ok(WEATHER_OK)},
        resources={"materials://catalog": CATALOG},
    )

    text = await compose(make_service(toolbox))

    assert "Погода: данные недоступны (истекло время ожидания)" in text
    assert "Занятия: \n•" in text


async def test_unavailable_materials_and_unknown_city_are_reported_separately():
    toolbox = good_toolbox(get_weather=ok({"status": "not_found", "candidates": []}))
    toolbox.resources = {}  # каталог недоступен

    text = await compose(make_service(toolbox))

    assert "Учебный фокус: данные недоступны (сервис не отвечает)" in text
    assert "Погода: данных нет (не удалось определить город)" in text


async def test_catalog_is_cached_between_users_and_each_service_is_called_once():
    toolbox = good_toolbox()
    reads = []
    original = toolbox.read_resource

    async def counting(uri):
        reads.append(uri)
        return await original(uri)

    toolbox.read_resource = counting
    service = make_service(toolbox)

    await compose(service)
    await compose(service, NotificationProfile(8, "Asia/Tokyo", 200, CITY, True, NOW))

    assert reads == ["materials://catalog"]  # второй пользователь получил каталог из кэша
    assert [n for n, _ in toolbox.calls] == ["get_schedule", "get_weather"] * 2


async def test_briefing_reads_only_read_only_tools_of_the_right_specialist():
    specialists = build_specialists(None, good_toolbox(), FakeAgentRepo())

    with pytest.raises(AccessDenied):
        await specialists[SCHEDULE].read("add_reminder", {"text": "x", "remind_at": "y"})
    with pytest.raises(AccessDenied):
        await specialists[SCHEDULE].read("get_weather", {"city": "Казань"})

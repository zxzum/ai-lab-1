"""Команды /city, /briefing_on, /briefing_off, /notifications и /trace (без Telegram и БД)."""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, Update, User

from app.config import Settings
from app.handlers import agent as agent_module
from app.handlers import notifications as notif_module
from app.handlers import trace as trace_module
from app.mcp_server.weather import WeatherUpstreamError
from app.storage.agent_repository import PendingAction
from app.storage.notification_repository import City, NotificationProfile
from app.storage.trace_repository import SpanRecord

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
NOW = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)
USER_ID, CHAT_ID = 424242, 515151
KAZAN = City("Казань", "Россия", "Татарстан", 55.79, 49.12)


class FakeNotifications:
    profile = NotificationProfile(USER_ID, None, None, None, False, None)
    calls: list = []

    def __init__(self, _pool):
        pass

    async def remember_chat(self, user_id, chat_id):
        FakeNotifications.calls.append(("chat", user_id, chat_id))

    async def get_profile(self, user_id):
        return FakeNotifications.profile

    async def set_city(self, user_id, city):
        FakeNotifications.calls.append(("city", user_id, city))

    async def set_briefing(self, user_id, enabled, now):
        FakeNotifications.calls.append(("briefing", user_id, enabled))


class FakeAgentRepo:
    created: list = []

    def __init__(self, _pool):
        pass

    async def get_timezone(self, user_id):
        return "Europe/Moscow"

    async def create_action(self, user_id, update_id, request_id, tool_name, arguments, timezone):
        FakeAgentRepo.created.append((user_id, tool_name, arguments))
        action = PendingAction(
            "c" * 32, user_id, request_id, tool_name, arguments, timezone, "pending", NOW
        )
        return action, True


@pytest.fixture
def feed(monkeypatch):
    FakeNotifications.calls = []
    FakeNotifications.profile = NotificationProfile(USER_ID, None, None, None, False, None)
    FakeAgentRepo.created = []
    monkeypatch.setattr(notif_module, "NotificationRepository", FakeNotifications)
    monkeypatch.setattr(notif_module, "AgentRepository", FakeAgentRepo)
    bot = Bot(TOKEN)
    bot.session = AsyncMock()
    dispatcher = Dispatcher()
    dispatcher.include_router(notif_module.create_notifications_router())

    async def send(text):
        message = Message(
            message_id=1, date=NOW, chat=Chat(id=CHAT_ID, type="private"),
            from_user=User(id=USER_ID, is_bot=False, first_name="С"), text=text,
        )  # fmt: skip
        await dispatcher.feed_update(
            bot, Update(update_id=9, message=message), db=object(),
            settings=Settings(bot_token=TOKEN, postgres_password="x"),
        )  # fmt: skip
        calls = [
            c.args[1] for c in bot.session.call_args_list if isinstance(c.args[1], SendMessage)
        ]
        return calls[-1]

    return send


def lookup(*places):
    async def fake(_query):
        return list(places)

    return fake


async def test_city_is_saved_only_after_confirmation_button(monkeypatch, feed):
    monkeypatch.setattr(notif_module, "lookup_places", lookup(KAZAN))

    sent = await feed("/city Казань, Россия")

    assert "Казань, Татарстан, Россия" in sent.text
    assert [b.callback_data for b in sent.reply_markup.inline_keyboard[0]] == [
        "act:ok:" + "c" * 32, "act:no:" + "c" * 32,
    ]  # fmt: skip
    # координаты ещё не сохранены: только подготовленное действие и адрес чата из update
    assert not [c for c in FakeNotifications.calls if c[0] == "city"]
    assert FakeNotifications.calls == [("chat", USER_ID, CHAT_ID)]
    assert FakeAgentRepo.created[0][1] == "set_city"


async def test_confirmed_city_action_is_applied_by_the_callback_handler(monkeypatch):
    monkeypatch.setattr(agent_module, "NotificationRepository", FakeNotifications)
    FakeNotifications.calls = []
    action = PendingAction(
        "c" * 32, USER_ID, "r", "set_city", KAZAN.__dict__, "Europe/Moscow", "confirmed", NOW
    )

    ok, text = await agent_module._apply(action, object(), toolbox=None, secret="s")

    assert ok and "Казань, Татарстан, Россия" in text
    assert FakeNotifications.calls == [("city", USER_ID, KAZAN)]


async def test_city_ambiguous_missing_and_service_down(monkeypatch, feed):
    other = City("Казань", "Россия", "Другая область", 1.0, 2.0)
    monkeypatch.setattr(notif_module, "lookup_places", lookup(KAZAN, other))
    assert "Найдено несколько мест" in (await feed("/city Казань")).text

    monkeypatch.setattr(notif_module, "lookup_places", lookup())
    assert "Не нашёл" in (await feed("/city Нигденск")).text

    async def down(_query):
        raise WeatherUpstreamError("сервис недоступен")

    monkeypatch.setattr(notif_module, "lookup_places", down)
    assert "недоступен" in (await feed("/city Казань")).text

    assert "Укажите город" in (await feed("/city")).text
    assert FakeAgentRepo.created == []  # ничего не подготовлено


async def test_briefing_requires_timezone_and_city_then_records_consent(feed):
    assert "/timezone" in (await feed("/briefing_on")).text

    FakeNotifications.profile = NotificationProfile(
        USER_ID, "Europe/Moscow", None, None, False, None
    )
    assert "/city" in (await feed("/briefing_on")).text
    assert not [c for c in FakeNotifications.calls if c[0] == "briefing"]  # согласие не записано

    FakeNotifications.profile = NotificationProfile(
        USER_ID, "Europe/Moscow", None, KAZAN, False, None
    )
    text = (await feed("/briefing_on")).text

    assert "08:00" in text and "/briefing_off" in text
    assert ("briefing", USER_ID, True) in FakeNotifications.calls
    assert ("chat", USER_ID, CHAT_ID) in FakeNotifications.calls

    await feed("/briefing_off")
    assert ("briefing", USER_ID, False) in FakeNotifications.calls


async def test_notifications_show_settings_without_internal_ids(feed):
    FakeNotifications.profile = NotificationProfile(
        USER_ID, "Europe/Moscow", CHAT_ID, KAZAN, True, NOW
    )

    text = (await feed("/notifications")).text

    assert "Казань, Татарстан, Россия" in text and "Europe/Moscow" in text and "включена" in text
    assert str(USER_ID) not in text and str(CHAT_ID) not in text


# ---------- /trace ----------


class FakeTraceRepo:
    own_trace = uuid.uuid4()
    foreign_trace = uuid.uuid4()
    seen: list = []

    def __init__(self, _pool):
        pass

    async def last_trace_id(self, user_id):
        return FakeTraceRepo.own_trace

    async def get_spans(self, trace_id, user_id):
        FakeTraceRepo.seen.append((trace_id, user_id))
        if trace_id != FakeTraceRepo.own_trace:  # чужая или несуществующая трасса
            return None
        root, child = uuid.uuid4(), uuid.uuid4()
        t = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)
        later = t.replace(microsecond=250000)
        return [
            SpanRecord(
                root,
                None,
                "supervisor",
                "handle",
                "success",
                t,
                later,
                None,
                None,
                None,
                None,
                None,
            ),  # fmt: skip
            SpanRecord(
                child,
                root,
                "lifestyle",
                "tool:get_weather",
                "ok",
                t,
                later,
                "get_weather",
                None,
                None,
                None,
                None,
            ),  # fmt: skip
            SpanRecord(
                uuid.uuid4(), root, "router", "llm_call", "ok", t, later, None, "m", 10, 2, None
            ),  # fmt: skip
        ]


async def trace_feed(monkeypatch, text):
    monkeypatch.setattr(trace_module, "TraceRepository", FakeTraceRepo)
    bot = Bot(TOKEN)
    bot.session = AsyncMock()
    dispatcher = Dispatcher()
    dispatcher.include_router(trace_module.create_trace_router())
    message = Message(
        message_id=1, date=NOW, chat=Chat(id=CHAT_ID, type="private"),
        from_user=User(id=USER_ID, is_bot=False, first_name="С"), text=text,
    )  # fmt: skip
    await dispatcher.feed_update(bot, Update(update_id=1, message=message), db=object())
    return [c.args[1] for c in bot.session.call_args_list][-1].text


async def test_trace_last_shows_tree_with_durations_tools_and_tokens(monkeypatch):
    text = await trace_feed(monkeypatch, "/trace last")

    lines = text.splitlines()
    assert lines[0] == f"Трасса {FakeTraceRepo.own_trace}"
    assert lines[1] == "supervisor handle: success, 250 мс"
    assert lines[2].startswith("  lifestyle tool:get_weather: ok, 250 мс")  # вложенный этап
    assert "модель m, токены 10/2" in lines[3]


async def test_foreign_and_unknown_traces_look_identical_and_garbage_gets_usage(monkeypatch):
    foreign = await trace_feed(monkeypatch, f"/trace {FakeTraceRepo.foreign_trace}")
    unknown = await trace_feed(monkeypatch, f"/trace {uuid.uuid4()}")
    garbage = await trace_feed(monkeypatch, "/trace ../../etc/passwd")

    assert foreign == unknown == "Трасса не найдена."
    assert "/trace last" in garbage
    assert all(
        user_id == USER_ID for _, user_id in FakeTraceRepo.seen
    )  # запрос всегда с владельцем

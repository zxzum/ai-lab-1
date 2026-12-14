"""Уведомления и трассировка на настоящем PostgreSQL: идемпотентность, опоздания, повторы.

RUN_INTEGRATION=1 python -m pytest tests/test_lab3_pg.py -v
(без Docker можно указать запущенный PostgreSQL: TEST_PG_PORT=54329)

Время управляется «поддельными часами»: ожидать реальных минут не нужно.
"""

import asyncio
import os
from datetime import UTC, datetime, timedelta

import pytest

from app.agent.specialists import build_specialists
from app.briefing import BriefingService
from app.db import create_pool, init_db
from app.storage.agent_repository import AgentRepository
from app.storage.notification_repository import City, NotificationRepository
from app.storage.trace_repository import TraceRepository
from app.tracing import Tracer
from app.worker import (
    LEASE,
    MAX_ATTEMPTS,
    NotificationWorker,
    PermanentDeliveryError,
)
from tests.lab3_fakes import CATALOG, DAY, WEATHER_OK, FakeAgentRepo, FakeToolbox, ok

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="Включите RUN_INTEGRATION=1 для проверок на PostgreSQL",
    ),
]

KAZAN = City("Казань", "Россия", "Татарстан", 55.79, 49.12)
DUE = datetime(2026, 11, 16, 6, 0, tzinfo=UTC)  # 09:00 по Москве
MORNING = datetime(2026, 11, 16, 5, 0, tzinfo=UTC)  # 08:00 по Москве


@pytest.fixture
async def pool(database):
    settings, *_ = database
    pool = await create_pool(settings)
    await init_db(pool)
    yield pool
    await pool.close()


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class Sender:
    """Записывает отправки; поведение каждой попытки задаётся списком (None = успех)."""

    def __init__(self, *script):
        self.script = list(script)
        self.sent = []

    async def __call__(self, chat_id, text):
        self.sent.append((chat_id, text))
        behaviour = self.script.pop(0) if self.script else None
        if behaviour is not None:
            raise behaviour


class StubBriefing:
    async def compose(self, profile, now, trace, parent):
        return "СВОДКА"


def make_worker(pool, clock, sender, briefing=None):
    return NotificationWorker(
        NotificationRepository(pool),
        sender,
        briefing or StubBriefing(),
        Tracer(TraceRepository(pool), clock),
        clock,
    )


async def seed_user(pool, user_id=7, *, chat_id=100, tz="Europe/Moscow", city=KAZAN, briefing=True):
    repo = NotificationRepository(pool)
    if chat_id:
        await repo.remember_chat(user_id, chat_id)
    if tz:
        await AgentRepository(pool).set_timezone(user_id, tz)
    if city:
        await repo.set_city(user_id, city)
    if briefing:
        await repo.set_briefing(user_id, True, DUE)


async def add_reminder(pool, text="Сдать лабу", at=DUE, owner=7, key="k1"):
    await pool.execute(
        "INSERT INTO reminders (owner_id, text, remind_at, timezone, idempotency_key)"
        " VALUES ($1, $2, $3, 'Europe/Moscow', $4)",
        owner, text, at, key,
    )  # fmt: skip


async def outbox(pool):
    rows = await pool.fetch("SELECT event_key, status, attempts, chat_id FROM outbox ORDER BY id")
    return [dict(r) for r in rows]


async def test_schema_creation_is_repeatable(pool):
    await init_db(pool)
    await init_db(pool)  # существующие данные и таблицы не ломаются


# ---------- идемпотентная подготовка ----------


async def test_same_event_prepared_twice_and_concurrently_gives_one_job(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    repo = NotificationRepository(pool)

    first = await repo.prepare_reminders(DUE)
    second = await repo.prepare_reminders(DUE)  # два последовательных запуска
    await asyncio.gather(*[repo.prepare_reminders(DUE) for _ in range(5)])  # и конкурентные

    assert (first, second) == (1, 0)
    assert [r["event_key"] for r in await outbox(pool)] == ["reminder:1"]


async def test_concurrent_briefing_preparation_gives_one_job(pool):
    repo = NotificationRepository(pool)
    day = DUE.date()

    made = await asyncio.gather(
        *[repo.prepare_briefing(7, 100, day, MORNING, MORNING) for _ in range(5)]
    )

    assert sum(made) == 1
    assert await pool.fetchval("SELECT count(*) FROM outbox") == 1


async def test_future_reminders_and_users_without_chat_are_not_prepared(pool):
    await seed_user(pool, 7, briefing=False)
    await seed_user(pool, 8, chat_id=None, briefing=False)
    await add_reminder(pool, at=DUE + timedelta(hours=1), key="future")  # время ещё не наступило
    await add_reminder(pool, at=DUE, owner=8, key="nochat")  # некуда доставлять

    assert await NotificationRepository(pool).prepare_reminders(DUE) == 0


async def test_destination_comes_only_from_the_stored_trusted_chat(pool):
    await seed_user(pool, chat_id=111, briefing=False)
    await add_reminder(pool)

    await NotificationRepository(pool).prepare_reminders(DUE)

    assert [r["chat_id"] for r in await outbox(pool)] == [111]  # адрес не берётся из текста задания


# ---------- напоминания ----------


async def test_reminder_is_sent_once_and_not_repeated(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool, "Сдать лабу")
    sender, clock = Sender(), Clock(DUE)
    worker = make_worker(pool, clock, sender)

    await worker.tick()
    clock.now += timedelta(minutes=5)
    await worker.tick()
    await make_worker(pool, clock, sender).tick()  # даже «перезапущенный» исполнитель

    assert sender.sent == [(100, "⏰ Напоминание: Сдать лабу")]
    assert await outbox(pool) == [
        {"event_key": "reminder:1", "status": "sent", "attempts": 1, "chat_id": 100}
    ]


@pytest.mark.parametrize(
    ("late", "status", "note"),
    [
        (timedelta(seconds=30), "sent", False),  # обычный интервал опроса, без пометки
        (timedelta(minutes=1), "sent", False),
        (timedelta(minutes=2), "sent", True),
        (timedelta(minutes=15), "sent", True),  # граница допустимого опоздания включена
        (timedelta(minutes=15, seconds=1), "missed", None),
        (timedelta(hours=3), "missed", None),
    ],
)
async def test_reminder_lateness_boundaries(pool, late, status, note):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    sender = Sender()

    await make_worker(pool, Clock(DUE + late), sender).tick()

    assert (await outbox(pool))[0]["status"] == status
    if status == "missed":
        assert sender.sent == []  # старое напоминание не отправляется
    else:
        assert ("с опозданием" in sender.sent[0][1]) is note


# ---------- ежедневная сводка ----------


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (timedelta(minutes=-1), None),  # 07:59 — рано
        (timedelta(0), "sent"),
        (timedelta(minutes=59), "sent"),
        (timedelta(minutes=60), "sent"),  # граница допустимого опоздания включена
        (timedelta(minutes=60, seconds=1), "missed"),
        (timedelta(hours=8), "missed"),  # запуск пропущен до следующего дня
    ],
)
async def test_briefing_time_window_in_user_timezone(pool, offset, expected):
    await seed_user(pool)
    sender = Sender()

    await make_worker(pool, Clock(MORNING + offset), sender).tick()

    rows = await outbox(pool)
    assert [r["status"] for r in rows] == ([expected] if expected else [])
    assert len(sender.sent) == (1 if expected == "sent" else 0)


async def test_briefing_follows_the_users_timezone(pool):
    await seed_user(pool, tz="Asia/Tokyo")
    sender = Sender()
    just_before = datetime(2026, 11, 15, 22, 59, tzinfo=UTC)  # 07:59 в Токио

    await make_worker(pool, Clock(just_before), sender).tick()
    assert sender.sent == []
    await make_worker(pool, Clock(just_before + timedelta(minutes=1)), sender).tick()  # 08:00

    assert sender.sent == [(100, "СВОДКА")]


async def test_one_briefing_per_local_date_and_missed_days_are_not_accumulated(pool):
    await seed_user(pool)
    sender, clock = Sender(), Clock(MORNING)
    worker = make_worker(pool, clock, sender)

    await worker.tick()
    clock.now += timedelta(minutes=10)
    await worker.tick()  # та же дата: повтора нет
    assert len(sender.sent) == 1

    clock.now = MORNING + timedelta(days=3, minutes=5)  # бот простоял три дня
    await worker.tick()

    assert len(sender.sent) == 2  # за все пропущенные дни — одна сводка на сегодня
    assert [r["event_key"] for r in await outbox(pool)] == [
        "briefing:7:2026-11-16", "briefing:7:2026-11-19",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "setup",
    [
        {"briefing": False},  # нет согласия
        {"city": None},  # город не подтверждён
        {"tz": None},  # часовой пояс не задан
        {"chat_id": None},  # нет адреса доставки
    ],
)
async def test_briefing_is_not_prepared_without_consent_city_timezone_or_chat(pool, setup):
    await seed_user(pool, **setup)
    sender = Sender()

    await make_worker(pool, Clock(MORNING), sender).tick()

    assert sender.sent == [] and await outbox(pool) == []


async def test_consent_is_checked_again_right_before_sending(pool):
    await seed_user(pool)
    worker = make_worker(pool, Clock(MORNING), sender := Sender())
    await worker._prepare_briefings(MORNING)  # задание создано, пока согласие было
    await NotificationRepository(pool).set_briefing(7, False, MORNING)  # затем отозвано

    await worker.tick()

    assert sender.sent == []
    assert [r["status"] for r in await outbox(pool)] == ["cancelled"]


async def test_real_briefing_service_end_to_end(pool):
    await seed_user(pool)
    await add_reminder(pool, "Позвонить в деканат", at=MORNING + timedelta(hours=9), key="evening")
    toolbox = FakeToolbox(
        results={"get_schedule": ok({**DAY, "date": "2026-11-16"}), "get_weather": ok(WEATHER_OK)},
        resources={"materials://catalog": CATALOG},
    )
    specialists = build_specialists(None, toolbox, FakeAgentRepo())
    service = BriefingService(specialists, NotificationRepository(pool), lambda: MORNING)
    sender = Sender()

    await make_worker(pool, Clock(MORNING), sender, service).tick()

    [(chat_id, text)] = sender.sent
    assert chat_id == 100
    assert text.startswith("Сводка на 16.11.2026 (Europe/Moscow), подготовлена в 08:00")
    assert "Алгоритмы" in text and "Позвонить в деканат" in text and "Казань, +5 °C" in text


# ---------- ошибки доставки и восстановление ----------


async def reminder_worker(pool, *script):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    clock, sender = Clock(DUE), Sender(*script)
    return make_worker(pool, clock, sender), clock, sender


async def test_temporary_errors_are_retried_three_times_then_the_job_fails(pool):
    worker, clock, sender = await reminder_worker(pool, *[RuntimeError("сеть")] * 5)

    await worker.tick()  # попытка 1
    clock.now += timedelta(seconds=10)
    await worker.tick()  # рано: повтор назначен позже
    assert len(sender.sent) == 1
    clock.now += timedelta(seconds=20)
    await worker.tick()  # попытка 2 (через 30 с после первой)
    clock.now += timedelta(minutes=2)
    await worker.tick()  # попытка 3 (через 2 мин)
    clock.now += timedelta(hours=1)
    await worker.tick()  # больше попыток нет

    assert len(sender.sent) == MAX_ATTEMPTS
    assert await outbox(pool) == [
        {"event_key": "reminder:1", "status": "failed", "attempts": 3, "chat_id": 100}
    ]


async def test_success_after_a_temporary_error(pool):
    worker, clock, sender = await reminder_worker(pool, RuntimeError("сеть"))

    await worker.tick()
    clock.now += timedelta(seconds=31)
    await worker.tick()

    assert len(sender.sent) == 2
    assert (await outbox(pool))[0]["status"] == "sent"


async def test_permanent_error_stops_processing_immediately(pool):
    worker, clock, sender = await reminder_worker(
        pool, PermanentDeliveryError("TelegramForbiddenError")
    )

    await worker.tick()
    clock.now += timedelta(hours=1)
    await worker.tick()

    assert len(sender.sent) == 1
    row = await pool.fetchrow("SELECT status, attempts, last_error FROM outbox")
    assert tuple(row) == (
        "failed",
        1,
        "TelegramForbiddenError",
    )  # причина сохранена для диагностики


async def test_unfinished_delivery_continues_after_restart(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    repo = NotificationRepository(pool)
    await repo.prepare_reminders(DUE)
    claimed = await repo.claim_due(DUE, LEASE, MAX_ATTEMPTS)  # процесс упал сразу после взятия
    assert claimed is not None
    sender = Sender()

    await make_worker(pool, Clock(DUE + timedelta(seconds=30)), sender).tick()  # аренда ещё идёт
    assert sender.sent == []
    await make_worker(pool, Clock(DUE + LEASE + timedelta(seconds=1)), sender).tick()  # после неё

    assert len(sender.sent) == 1
    assert (await outbox(pool))[0]["status"] == "sent"


async def test_job_that_crashed_on_the_last_attempt_is_failed_not_resent(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    await NotificationRepository(pool).prepare_reminders(DUE)
    await pool.execute("UPDATE outbox SET attempts = $1", MAX_ATTEMPTS)
    sender = Sender()

    await make_worker(pool, Clock(DUE + timedelta(minutes=1)), sender).tick()

    assert sender.sent == []
    assert tuple(await pool.fetchrow("SELECT status, last_error FROM outbox")) == (
        "failed", "attempts_exhausted",
    )  # fmt: skip


async def test_two_workers_never_send_the_same_job_twice(pool):
    await seed_user(pool, briefing=False)
    for i in range(6):
        await add_reminder(pool, f"задача {i}", key=f"k{i}")
    sender = Sender()
    first, second = make_worker(pool, Clock(DUE), sender), make_worker(pool, Clock(DUE), sender)

    await asyncio.gather(first.tick(), second.tick())

    texts = sorted(text for _, text in sender.sent)
    assert texts == sorted(f"⏰ Напоминание: задача {i}" for i in range(6))  # по одному разу каждое


# ---------- трассировка ----------


async def test_delivery_is_traced_and_traces_are_private_per_user(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool, "секретный текст")
    clock = Clock(DUE)
    await make_worker(pool, clock, Sender()).tick()
    traces = TraceRepository(pool)

    trace_id = await traces.last_trace_id(7)
    spans = await traces.get_spans(trace_id, 7)

    assert [(s.component, s.operation, s.status) for s in spans] == [
        ("worker", "deliver", "sent"), ("delivery", "send", "ok"),
    ]  # fmt: skip
    assert spans[1].parent_span_id == spans[0].span_id
    assert await pool.fetchval("SELECT kind FROM traces") == "reminder_delivery"
    assert await traces.get_spans(trace_id, 8) is None  # чужая трасса недоступна
    assert await traces.last_trace_id(8) is None
    dump = repr(await pool.fetch("SELECT * FROM trace_spans")) + repr(
        await pool.fetch("SELECT * FROM traces")
    )
    assert "секретный текст" not in dump  # тексты в трассу не попадают


async def test_old_traces_are_purged_with_their_spans(pool):
    await seed_user(pool, briefing=False)
    await add_reminder(pool)
    clock = Clock(DUE)
    await make_worker(pool, clock, Sender()).tick()

    clock.now += timedelta(days=8)
    await Tracer(TraceRepository(pool), clock).purge_old()

    assert await pool.fetchval("SELECT count(*) FROM traces") == 0
    assert await pool.fetchval("SELECT count(*) FROM trace_spans") == 0

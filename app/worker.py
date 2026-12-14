"""Фоновый исполнитель: доставляет напоминания и ежедневную сводку.

Раз в TICK_SECONDS выполняет `tick`: готовит задания (идемпотентно, по ключу события в outbox),
затем доставляет готовые. Все состояния лежат в PostgreSQL, поэтому после перезапуска работа
продолжается с того же места. Модель в этом процессе не участвует и не может создавать задания.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from app.briefing import BriefingService
from app.storage.notification_repository import NotificationRepository, OutboxRow
from app.tracing import Span, Trace, Tracer

logger = logging.getLogger("app.worker")

TICK_SECONDS = 30
BRIEFING_TIME = time(8, 0)  # локальное время пользователя
MAX_ATTEMPTS = 3
RETRY_DELAYS = (timedelta(seconds=30), timedelta(minutes=2))  # после 1-й и 2-й неудачной попытки
LEASE = timedelta(minutes=1)  # столько задание «занято» после взятия в работу
LATE_NOTE_AFTER = timedelta(minutes=1)  # с какого опоздания добавляется пометка
# Допустимое опоздание: более старое задание получает статус missed и не отправляется.
MISFIRE = {
    "reminder_delivery": timedelta(minutes=15),
    "daily_briefing": timedelta(minutes=60),
}

Sender = Callable[[int, str], Awaitable[None]]


class PermanentDeliveryError(Exception):
    """Повторять бессмысленно (бот заблокирован, чат не найден)."""


class NotificationWorker:
    def __init__(
        self,
        repo: NotificationRepository,
        send: Sender,
        briefing: BriefingService,
        tracer: Tracer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.repo = repo
        self.send = send
        self.briefing = briefing
        self.tracer = tracer
        self.clock = clock

    async def run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:  # сбой одного прохода не должен останавливать фон и спамить чаты
                logger.exception("Сбой прохода фонового исполнителя")
            await asyncio.sleep(TICK_SECONDS)

    async def tick(self) -> None:
        now = self.clock()
        await self.repo.prepare_reminders(now)
        await self._prepare_briefings(now)
        await self.repo.fail_exhausted(now, MAX_ATTEMPTS)
        while (row := await self.repo.claim_due(self.clock(), LEASE, MAX_ATTEMPTS)) is not None:
            await self._deliver(row)
        await self.tracer.purge_old()

    # ---------- подготовка ----------

    async def _prepare_briefings(self, now: datetime) -> None:
        """Сводка на сегодняшнюю локальную дату. Пропущенные прошлые дни не догоняются."""
        for profile in await self.repo.briefing_candidates():
            zone = ZoneInfo(profile.timezone)
            local = now.astimezone(zone)
            due_local = datetime.combine(local.date(), BRIEFING_TIME, tzinfo=zone)
            if local >= due_local:
                await self.repo.prepare_briefing(
                    profile.user_id, profile.chat_id, local.date(), due_local, now
                )

    # ---------- доставка ----------

    async def _deliver(self, row: OutboxRow) -> None:
        now = self.clock()
        trace = await self.tracer.start(row.user_id, row.kind)
        try:
            async with trace.span("worker", "deliver") as root:
                root.status = await self._process(row, now, trace, root)
        finally:
            await trace.finish("ok")

    async def _process(self, row: OutboxRow, now: datetime, trace: Trace, root: Span) -> str:
        late = now - row.due_at
        if late > MISFIRE[row.kind]:
            await self.repo.mark_missed(row.id)
            return "missed"

        text = await self._text(row, now, late, trace, root)
        if text is None:  # согласие отозвано или настройки сброшены
            await self.repo.mark_cancelled(row.id, "no_consent")
            return "cancelled"

        async with trace.span("delivery", "send", root) as span:
            try:
                await self.send(row.chat_id, text)
            except PermanentDeliveryError as exc:
                span.status, span.error_code = "failed", str(exc)[:60]
                await self.repo.mark_failed(row.id, str(exc))
                return "failed"
            except Exception as exc:  # временная ошибка: повтор по расписанию, но не более 3 раз
                code = type(exc).__name__
                span.status, span.error_code = "error", code
                if row.attempts >= MAX_ATTEMPTS:
                    await self.repo.mark_failed(row.id, code)
                    return "failed"
                await self.repo.retry_at(row.id, code, now + RETRY_DELAYS[row.attempts - 1])
                return "retry"
        # Если процесс упадёт ровно здесь, после перезапуска сообщение уйдёт повторно:
        # у Telegram sendMessage нет ключа идемпотентности (риск описан в отчёте).
        await self.repo.mark_sent(row.id, now)
        return "sent"

    async def _text(
        self, row: OutboxRow, now: datetime, late: timedelta, trace: Trace, root: Span
    ) -> str | None:
        if row.kind == "reminder_delivery":
            note = ""
            if late > LATE_NOTE_AFTER:
                note = f"\n(доставлено с опозданием на {int(late.total_seconds() // 60)} мин)"
            return f"⏰ Напоминание: {row.body}{note}"
        # Согласие проверяется перед отправкой, а не только при создании задания.
        profile = await self.repo.get_profile(row.user_id)
        if not (
            profile.briefing_enabled and profile.consent_at and profile.city and profile.timezone
        ):
            return None
        return await self.briefing.compose(profile, now, trace, root)

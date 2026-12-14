"""Настройки уведомлений и очередь исходящих сообщений (outbox) в PostgreSQL.

Все моменты времени передаются параметром `now`, а не берутся из NOW() в SQL:
так в тестах время управляется «поддельными часами».
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import asyncpg


@dataclass(frozen=True)
class City:
    name: str
    country: str
    region: str | None
    lat: float
    lon: float


@dataclass(frozen=True)
class NotificationProfile:
    user_id: int
    timezone: str | None
    chat_id: int | None
    city: City | None
    briefing_enabled: bool
    consent_at: datetime | None


@dataclass(frozen=True)
class OutboxRow:
    id: int
    kind: str  # reminder_delivery | daily_briefing
    user_id: int
    chat_id: int
    body: str
    due_at: datetime
    attempts: int


def _profile(row: asyncpg.Record) -> NotificationProfile:
    city = None
    if row["city_name"] is not None:
        city = City(
            row["city_name"],
            row["city_country"],
            row["city_region"],
            row["city_lat"],
            row["city_lon"],
        )
    return NotificationProfile(
        user_id=row["user_id"],
        timezone=row["timezone"],
        chat_id=row["destination_chat_id"],
        city=city,
        briefing_enabled=row["briefing_enabled"],
        consent_at=row["briefing_consent_at"],
    )


class NotificationRepository:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    # ---------- настройки пользователя ----------

    async def remember_chat(self, user_id: int, chat_id: int) -> None:
        """Адрес доставки. Вызывается только из обработчиков с данными Telegram update."""
        await self.pool.execute(
            """
            INSERT INTO user_settings (user_id, destination_chat_id) VALUES ($1, $2)
            ON CONFLICT (user_id) DO UPDATE SET destination_chat_id = EXCLUDED.destination_chat_id
            """,
            user_id,
            chat_id,
        )

    async def get_profile(self, user_id: int) -> NotificationProfile:
        row = await self.pool.fetchrow("SELECT * FROM user_settings WHERE user_id = $1", user_id)
        if row is None:
            return NotificationProfile(user_id, None, None, None, False, None)
        return _profile(row)

    async def set_city(self, user_id: int, city: City) -> None:
        await self.pool.execute(
            """
            INSERT INTO user_settings
                (user_id, city_name, city_country, city_region, city_lat, city_lon)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (user_id) DO UPDATE SET
                city_name = EXCLUDED.city_name, city_country = EXCLUDED.city_country,
                city_region = EXCLUDED.city_region, city_lat = EXCLUDED.city_lat,
                city_lon = EXCLUDED.city_lon
            """,
            user_id,
            city.name,
            city.country,
            city.region,
            city.lat,
            city.lon,
        )

    async def set_briefing(self, user_id: int, enabled: bool, now: datetime) -> None:
        """Включение = явное согласие (время фиксируется); выключение отзывает согласие."""
        await self.pool.execute(
            """
            INSERT INTO user_settings (user_id, briefing_enabled, briefing_consent_at)
            VALUES ($1, $2, $3)
            ON CONFLICT (user_id) DO UPDATE SET
                briefing_enabled = EXCLUDED.briefing_enabled,
                briefing_consent_at = EXCLUDED.briefing_consent_at
            """,
            user_id,
            enabled,
            now if enabled else None,
        )

    async def briefing_candidates(self) -> list[NotificationProfile]:
        """Кому можно готовить сводку: включена, есть согласие, пояс, город и чат."""
        rows = await self.pool.fetch(
            """
            SELECT * FROM user_settings
            WHERE briefing_enabled AND briefing_consent_at IS NOT NULL
              AND timezone IS NOT NULL AND city_name IS NOT NULL
              AND destination_chat_id IS NOT NULL
            """
        )
        return [_profile(r) for r in rows]

    async def reminders_between(
        self, user_id: int, start: datetime, end: datetime
    ) -> list[tuple[datetime, str]]:
        rows = await self.pool.fetch(
            """
            SELECT remind_at, text FROM reminders
            WHERE owner_id = $1 AND remind_at >= $2 AND remind_at < $3 ORDER BY remind_at
            """,
            user_id,
            start,
            end,
        )
        return [(r["remind_at"], r["text"]) for r in rows]

    # ---------- подготовка заданий (идемпотентна: UNIQUE event_key) ----------

    async def prepare_reminders(self, now: datetime) -> int:
        """Создаёт задания для напоминаний, чьё время наступило. Повтор не создаёт дубликатов."""
        rows = await self.pool.fetch(
            """
            INSERT INTO outbox (event_key, kind, user_id, chat_id, body, due_at, next_attempt_at)
            SELECT 'reminder:' || r.id, 'reminder_delivery', r.owner_id, s.destination_chat_id,
                   r.text, r.remind_at, $1
            FROM reminders r JOIN user_settings s ON s.user_id = r.owner_id
            WHERE r.remind_at <= $1 AND s.destination_chat_id IS NOT NULL
            ON CONFLICT (event_key) DO NOTHING
            RETURNING id
            """,
            now,
        )
        return len(rows)

    async def prepare_briefing(
        self, user_id: int, chat_id: int, local_day: date, due_at: datetime, now: datetime
    ) -> bool:
        """Одно задание на пару «пользователь — локальная дата». True, если создано сейчас."""
        row = await self.pool.fetchrow(
            """
            INSERT INTO outbox (event_key, kind, user_id, chat_id, due_at, next_attempt_at)
            VALUES ($1, 'daily_briefing', $2, $3, $4, $5)
            ON CONFLICT (event_key) DO NOTHING
            RETURNING id
            """,
            f"briefing:{user_id}:{local_day.isoformat()}",
            user_id,
            chat_id,
            due_at,
            now,
        )
        return row is not None

    # ---------- доставка ----------

    async def claim_due(
        self, now: datetime, lease: timedelta, max_attempts: int
    ) -> OutboxRow | None:
        """Берёт одно готовое задание и сдвигает его следующую попытку на `lease`.

        Если процесс упадёт после взятия, задание снова станет доступным через `lease`:
        так незавершённая доставка продолжается после перезапуска.
        """
        row = await self.pool.fetchrow(
            """
            UPDATE outbox SET attempts = attempts + 1, next_attempt_at = $1 + $2
            WHERE id = (
                SELECT id FROM outbox
                WHERE status = 'pending' AND next_attempt_at <= $1 AND attempts < $3
                ORDER BY next_attempt_at, id LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            RETURNING id, kind, user_id, chat_id, body, due_at, attempts
            """,
            now,
            lease,
            max_attempts,
        )
        return OutboxRow(**dict(row)) if row else None

    async def fail_exhausted(self, now: datetime, max_attempts: int) -> int:
        """Задания, у которых попытки кончились (например, процесс упал на последней)."""
        result = await self.pool.execute(
            """
            UPDATE outbox SET status = 'failed', last_error = 'attempts_exhausted'
            WHERE status = 'pending' AND attempts >= $2 AND next_attempt_at <= $1
            """,
            now,
            max_attempts,
        )
        return int(result.split()[-1])

    async def mark_sent(self, row_id: int, now: datetime) -> None:
        await self._finish(row_id, "sent", None, now)

    async def mark_missed(self, row_id: int) -> None:
        await self._finish(row_id, "missed", "too_late", None)

    async def mark_cancelled(self, row_id: int, reason: str) -> None:
        await self._finish(row_id, "cancelled", reason, None)

    async def mark_failed(self, row_id: int, error: str) -> None:
        await self._finish(row_id, "failed", error, None)

    async def retry_at(self, row_id: int, error: str, when: datetime) -> None:
        await self.pool.execute(
            "UPDATE outbox SET next_attempt_at = $2, last_error = $3"
            " WHERE id = $1 AND status = 'pending'",
            row_id,
            when,
            error[:100],
        )

    async def _finish(self, row_id: int, status: str, error: str | None, sent_at) -> None:
        await self.pool.execute(
            "UPDATE outbox SET status = $2, last_error = $3, sent_at = $4"
            " WHERE id = $1 AND status = 'pending'",
            row_id,
            status,
            error[:100] if error else None,
            sent_at,
        )

    async def status_of(self, event_key: str) -> tuple[str, int] | None:
        """Состояние и число попыток по ключу события (для проверок и диагностики)."""
        row = await self.pool.fetchrow(
            "SELECT status, attempts FROM outbox WHERE event_key = $1", event_key
        )
        return (row["status"], row["attempts"]) if row else None

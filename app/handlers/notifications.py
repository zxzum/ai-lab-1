"""Команды проактивных уведомлений: /city, /briefing_on, /briefing_off, /notifications."""

import uuid
from dataclasses import asdict
from datetime import UTC, datetime

import asyncpg
from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message, Update

from app.city import lookup_places
from app.config import Settings
from app.handlers.agent import SET_CITY, confirm_keyboard
from app.mcp_server.weather import WeatherUpstreamError
from app.storage.agent_repository import AgentRepository
from app.storage.notification_repository import City, NotificationRepository

CITY_USAGE = "Укажите город и страну, например: /city Казань, Россия"


def describe_city(city: City) -> str:
    return ", ".join(part for part in (city.name, city.region, city.country) if part)


async def cmd_city(
    message: Message,
    command: CommandObject,
    db: asyncpg.Pool,
    settings: Settings,
    event_update: Update,
) -> None:
    """Геокодирование и подтверждение: координаты сохраняются только после кнопки."""
    if not message.from_user:
        return
    query = (command.args or "").strip()
    if not query:
        await message.answer(CITY_USAGE, parse_mode=None)
        return
    try:
        places = await lookup_places(query)
    except (WeatherUpstreamError, KeyError):
        await message.answer("Сервис поиска городов сейчас недоступен.", parse_mode=None)
        return
    if not places:
        await message.answer(f"Не нашёл такой город. {CITY_USAGE}", parse_mode=None)
        return
    if len(places) > 1:
        variants = "\n".join(f"• {describe_city(c)}" for c in places)
        await message.answer(
            f"Найдено несколько мест:\n{variants}\nУточните область или страну: {CITY_USAGE}",
            parse_mode=None,
        )
        return

    user_id, city = message.from_user.id, places[0]
    await NotificationRepository(db).remember_chat(user_id, message.chat.id)
    agent_repo = AgentRepository(db)
    zone = await agent_repo.get_timezone(user_id) or settings.schedule_timezone
    action, _ = await agent_repo.create_action(
        user_id, event_update.update_id, uuid.uuid4().hex[:8], SET_CITY, asdict(city), zone
    )
    await message.answer(
        f"Нашёл: {describe_city(city)}.\nСохранить для ежедневной погоды?",
        reply_markup=confirm_keyboard(action.id),
        parse_mode=None,
    )


async def cmd_briefing_on(message: Message, db: asyncpg.Pool) -> None:
    """Включение сводки — отдельное явное согласие; нужны часовой пояс и город."""
    if not message.from_user:
        return
    repo = NotificationRepository(db)
    profile = await repo.get_profile(message.from_user.id)
    if not profile.timezone:
        await message.answer(
            "Сначала задайте часовой пояс: /timezone Europe/Moscow", parse_mode=None
        )
        return
    if not profile.city:
        await message.answer(f"Сначала выберите город. {CITY_USAGE}", parse_mode=None)
        return
    await repo.remember_chat(message.from_user.id, message.chat.id)
    await repo.set_briefing(message.from_user.id, True, datetime.now(UTC))
    await message.answer(
        "Ежедневная сводка включена. Каждый день в 08:00 по вашему времени "
        f"({profile.timezone}) я буду присылать занятия, напоминания, погоду "
        f"({profile.city.name}) и учебный фокус. Отключить: /briefing_off",
        parse_mode=None,
    )


async def cmd_briefing_off(message: Message, db: asyncpg.Pool) -> None:
    if not message.from_user:
        return
    await NotificationRepository(db).set_briefing(message.from_user.id, False, datetime.now(UTC))
    await message.answer("Ежедневная сводка отключена.", parse_mode=None)


async def cmd_notifications(message: Message, db: asyncpg.Pool) -> None:
    """Текущие настройки без внутренних идентификаторов."""
    if not message.from_user:
        return
    profile = await NotificationRepository(db).get_profile(message.from_user.id)
    city = describe_city(profile.city) if profile.city else "не выбран (/city)"
    await message.answer(
        "Настройки уведомлений:\n"
        f"• Город: {city}\n"
        f"• Часовой пояс: {profile.timezone or 'не задан (/timezone)'}\n"
        f"• Ежедневная сводка в 08:00: {'включена' if profile.briefing_enabled else 'выключена'}",
        parse_mode=None,
    )


def create_notifications_router() -> Router:
    r = Router(name="notifications")
    r.message.filter(F.chat.type == "private")
    r.message.register(cmd_city, Command("city"))
    r.message.register(cmd_briefing_on, Command("briefing_on"))
    r.message.register(cmd_briefing_off, Command("briefing_off"))
    r.message.register(cmd_notifications, Command("notifications"))
    return r


router = create_notifications_router()

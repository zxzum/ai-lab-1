from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramNotFound

from app.config import Settings
from app.worker import PermanentDeliveryError, Sender


def create_bot(settings: Settings) -> Bot:
    # Одна сессия для getMe, polling и ответов; прямого fallback нет.
    session = AiohttpSession(proxy=settings.telegram_proxy_url or None, timeout=40)
    return Bot(token=settings.bot_token, session=session)


def make_sender(bot: Bot) -> Sender:
    """Отправка текста в чат. Постоянные ошибки Telegram отделены от временных."""

    async def send(chat_id: int, text: str) -> None:
        try:
            await bot.send_message(chat_id, text, parse_mode=None)
        except (TelegramForbiddenError, TelegramBadRequest, TelegramNotFound) as exc:
            raise PermanentDeliveryError(type(exc).__name__) from exc
        # Остальные ошибки (сеть, лимиты, 5xx) считаются временными: их повторит исполнитель.

    return send

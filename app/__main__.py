import argparse
import asyncio
import logging

from aiogram import Dispatcher

from app.agent.specialists import build_specialists
from app.briefing import BriefingService
from app.config import ConfigError, Settings
from app.db import create_pool, init_db
from app.handlers.agent import router as agent_router
from app.handlers.chat import router as chat_router
from app.handlers.commands import router as commands_router
from app.handlers.echo import router as echo_router
from app.handlers.notifications import router as notifications_router
from app.handlers.trace import router as trace_router
from app.health import HealthState, start_health_server
from app.llm.client import LLMClient
from app.logging_setup import configure_logging
from app.mcp_client.client import MCPToolbox, server_params
from app.mcp_trust import new_secret
from app.storage.agent_repository import AgentRepository
from app.storage.notification_repository import NotificationRepository
from app.storage.trace_repository import TraceRepository
from app.telegram import create_bot, make_sender
from app.tracing import Tracer
from app.worker import NotificationWorker

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    llm_client = LLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.llm_timeout_seconds,
        proxy=settings.llm_proxy_url,
    )
    # Секрет подписи доверенного контекста живёт только в памяти бота и дочернего сервера.
    mcp_secret = new_secret()
    toolbox = MCPToolbox(server_params(settings, mcp_secret))
    runner = None
    worker_task = None
    try:
        await toolbox.start()
        state.pool = await create_pool(settings)
        await init_db(state.pool)
        logger.info("PostgreSQL подключён: таблицы и индексы проверены.")
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        dispatcher = Dispatcher()
        dispatcher.include_router(commands_router)
        dispatcher.include_router(agent_router)
        dispatcher.include_router(notifications_router)
        dispatcher.include_router(trace_router)
        dispatcher.include_router(chat_router)
        dispatcher.include_router(echo_router)
        # Фоновый исполнитель: напоминания и ежедневная сводка (состояние хранится в PostgreSQL).
        notifications = NotificationRepository(state.pool)
        specialists = build_specialists(llm_client, toolbox, AgentRepository(state.pool))
        worker = NotificationWorker(
            notifications,
            make_sender(bot),
            BriefingService(specialists, notifications),
            Tracer(TraceRepository(state.pool)),
        )
        worker_task = asyncio.create_task(worker.run_forever())
        runner = await start_health_server(state, settings.health_port)
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                settings=settings,
                llm_client=llm_client,
                toolbox=toolbox,
                mcp_secret=mcp_secret,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
            )
        )
        state.initialized = True
        await state.polling_task
    finally:
        state.initialized = False
        if worker_task:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        await llm_client.close()
        await toolbox.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный AI-ассистент студента")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file, require_llm=True)
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен и прокси.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

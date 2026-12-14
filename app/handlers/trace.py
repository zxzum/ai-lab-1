"""Команда /trace: показывает этапы обработки запроса пользователя (только его трассы)."""

import uuid

import asyncpg
from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.storage.trace_repository import SpanRecord, TraceRepository

USAGE = "Используйте: /trace last или /trace <id трассы>"
NOT_FOUND = "Трасса не найдена."  # одинаково для несуществующей и чужой трассы


def _depth(span: SpanRecord, by_id: dict[uuid.UUID, SpanRecord]) -> int:
    depth, parent = 0, span.parent_span_id
    while parent in by_id:
        depth, parent = depth + 1, by_id[parent].parent_span_id
    return depth


def format_trace(trace_id: uuid.UUID, spans: list[SpanRecord]) -> str:
    by_id = {s.span_id: s for s in spans}
    lines = [f"Трасса {trace_id}"]
    for span in spans:
        line = f"{'  ' * _depth(span, by_id)}{span.component} {span.operation}: "
        line += f"{span.status}, {span.duration_ms} мс"
        if span.error_code:
            line += f", ошибка {span.error_code}"
        if span.model_name:
            line += f", модель {span.model_name}"
        if span.input_tokens is not None or span.output_tokens is not None:
            line += f", токены {span.input_tokens}/{span.output_tokens}"
        lines.append(line)
    return "\n".join(lines)


async def cmd_trace(message: Message, command: CommandObject, db: asyncpg.Pool) -> None:
    if not message.from_user:
        return
    repo, user_id = TraceRepository(db), message.from_user.id
    arg = (command.args or "").strip()
    if arg == "last":
        trace_id = await repo.last_trace_id(user_id)
    else:
        try:
            trace_id = uuid.UUID(arg)
        except ValueError:
            await message.answer(USAGE, parse_mode=None)
            return
    spans = await repo.get_spans(trace_id, user_id) if trace_id else None
    if spans is None:
        await message.answer(NOT_FOUND, parse_mode=None)
        return
    await message.answer(format_trace(trace_id, spans), parse_mode=None)


def create_trace_router() -> Router:
    r = Router(name="trace")
    r.message.filter(F.chat.type == "private")
    r.message.register(cmd_trace, Command("trace"))
    return r


router = create_trace_router()

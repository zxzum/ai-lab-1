"""Общие заглушки для тестов лабораторной № 3: LLM, MCP, хранилище и трасса в памяти."""

import json
from datetime import UTC, datetime

from app.agent.specialists import build_specialists
from app.agent.supervisor import Supervisor
from app.llm.client import LLMTurn, ToolCall
from app.mcp_client.client import ToolInfo, ToolResult, ToolUnavailableError
from app.storage.agent_repository import PendingAction
from app.tracing import Tracer

NOW = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)


def _schema(**props):
    return {
        "type": "object",
        "properties": props,
        "required": [k for k, v in props.items() if "default" not in v],
        "additionalProperties": False,
    }


WEATHER = ToolInfo("get_weather", "Погода", True, _schema(city={"type": "string", "minLength": 1}))
SCHEDULE = ToolInfo("get_schedule", "Занятия", True, _schema(date={"type": "string"}))
SEARCH = ToolInfo(
    "search_materials",
    "Поиск по материалам",
    True,
    _schema(query={"type": "string", "minLength": 1}, limit={"type": "integer", "default": 5}),
)
REMINDER = ToolInfo(
    "add_reminder",
    "Напоминание",
    False,
    _schema(text={"type": "string"}, remind_at={"type": "string"}),
)
ALL_TOOLS = [WEATHER, SCHEDULE, SEARCH, REMINDER]

WEATHER_OK = {
    "status": "ok",
    "weather": {
        "place": {"name": "Казань", "country": "Россия", "region": "Татарстан"},
        "temperature_c": 5.0,
        "condition": "пасмурно",
        "weather_code": 3,
        "wind_speed": 3.0,
        "wind_speed_unit": "m/s",
        "observed_at": "2026-11-15T15:00",
        "timezone": "Europe/Moscow",
    },
    "candidates": [],
}
LESSON = {"start": "09:00", "end": "10:30", "title": "Алгоритмы", "location": "ауд. 101"}
DAY = {"date": "2026-11-16", "timezone": "Europe/Moscow", "lessons": [LESSON]}
FOUND = {
    "query": "стек",
    "results": [{"doc_id": "ds-stack-queue", "title": "Стек и очередь", "snippet": "LIFO"}],
}
CATALOG = json.dumps(
    {"documents": [{"id": "ds-stack-queue", "title": "Стек и очередь"}]}, ensure_ascii=False
)


def ok(data) -> ToolResult:
    return ToolResult(False, data, "")


def call(name, call_id="c1", **arguments) -> ToolCall:
    return ToolCall(call_id, name, json.dumps(arguments, ensure_ascii=False))


def says(text) -> LLMTurn:
    return LLMTurn(text, [], {"role": "assistant", "content": text})


def asks(*calls) -> LLMTurn:
    return LLMTurn("", list(calls), {"role": "assistant", "content": None, "tool_calls": []})


def route(target="lifestyle", confidence=0.9, **extra) -> LLMTurn:
    arguments = {"target": target, "reason": "тест", "confidence": confidence, **extra}
    return asks(call("choose_route", **arguments))


def use(name, **arguments) -> LLMTurn:
    return asks(call(name, rationale="нужно для ответа", **arguments))


class ScriptedLLM:
    """Отдаёт заранее заданные ходы по порядку: сначала Router, затем специалист."""

    model = "fake-model"

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []

    async def chat_with_tools(self, messages, tools, temperature):
        self.requests.append({"messages": list(messages), "tools": tools})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


class FakeToolbox:
    def __init__(self, tools=ALL_TOOLS, results=None, resources=None):
        self.tools = list(tools)
        self.results = dict(results or {})
        self.resources = dict(resources or {})
        self.calls = []

    async def call_tool(self, name, arguments, meta=None):
        self.calls.append((name, arguments))
        result = self.results[name]
        if isinstance(result, Exception):
            raise result
        return result

    async def read_resource(self, uri):
        if uri not in self.resources:
            raise ToolUnavailableError("ресурс недоступен")
        return self.resources[uri]


class FakeAgentRepo:
    def __init__(self):
        self.audit = []
        self.actions = {}

    async def get_action_by_update(self, user_id, update_id):
        return self.actions.get((user_id, update_id))

    async def create_action(self, user_id, update_id, request_id, tool_name, arguments, timezone):
        key = (user_id, update_id)
        if key in self.actions:
            return self.actions[key], False
        action = PendingAction(
            f"{len(self.actions):032x}", user_id, request_id, tool_name, arguments, timezone,
            "pending", NOW,
        )  # fmt: skip
        self.actions[key] = action
        return action, True

    async def add_audit(self, user_id, request_id, action, **fields):
        self.audit.append({"user_id": user_id, "action": action, **fields})


class MemoryTraceRepo:
    """Хранит трассу в памяти; повторяет интерфейс TraceRepository."""

    def __init__(self):
        self.traces = {}
        self.spans = []

    async def start(self, trace_id, request_id, user_id, kind, started_at):
        self.traces[trace_id] = {"user_id": user_id, "kind": kind, "status": "running"}

    async def add_span(self, trace_id, span, started_at, finished_at):
        self.spans.append(
            {
                "id": span.id, "parent": span.parent_id, "trace": trace_id,
                "component": span.component, "operation": span.operation, "status": span.status,
                "tool": span.tool_name, "model": span.model_name, "error": span.error_code,
                "in": span.input_tokens, "out": span.output_tokens,
            }
        )  # fmt: skip

    async def finish(self, trace_id, status, finished_at):
        self.traces[trace_id]["status"] = status

    def names(self):
        return [(s["component"], s["operation"]) for s in self.spans]


def make_supervisor(llm, toolbox, repo=None):
    repo = repo or FakeAgentRepo()
    trace_repo = MemoryTraceRepo()
    specialists = build_specialists(llm, toolbox, repo, clock=lambda: NOW)
    supervisor = Supervisor(llm, specialists, Tracer(trace_repo, lambda: NOW), lambda: NOW)
    return supervisor, trace_repo, repo


async def ask(supervisor, text="вопрос", timezone="Europe/Moscow", actor_id=7, history=None):
    return await supervisor.handle(
        actor_id=actor_id, update_id=1, text=text, history=history or [], timezone=timezone,
        default_timezone="Europe/Moscow", temperature=0.3,
    )  # fmt: skip

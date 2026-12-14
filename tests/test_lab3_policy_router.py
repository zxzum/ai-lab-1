"""Политика доступа компонентов к MCP и Router (контракт RouteDecision)."""

import pytest

from app.agent.contracts import AgentRequest, RouteDecision
from app.agent.policy import (
    KNOWLEDGE,
    LIFESTYLE,
    RESOURCES,
    ROUTER,
    SCHEDULE,
    TOOLS,
    AccessDenied,
    ScopedToolbox,
    check_resource,
    check_tool,
)
from app.agent.router import CONFIDENCE_MIN, Router
from app.llm.exceptions import LLMEmptyResponseError
from tests.lab3_fakes import (
    ALL_TOOLS,
    FOUND,
    NOW,
    REMINDER,
    FakeToolbox,
    ScriptedLLM,
    asks,
    ok,
    route,
    says,
)

# ---------- политика ----------


def test_access_table_matches_the_assignment():
    assert TOOLS == {
        ROUTER: frozenset(),
        SCHEDULE: frozenset({"get_schedule", "add_reminder"}),
        KNOWLEDGE: frozenset({"search_materials"}),
        LIFESTYLE: frozenset({"get_weather"}),
    }
    assert RESOURCES == {
        SCHEDULE: frozenset({"schedule://current-week"}),
        KNOWLEDGE: frozenset({"materials://catalog"}),
    }


@pytest.mark.parametrize(
    ("component", "tool"),
    [
        (ROUTER, "get_weather"),  # у Router нет инструментов вовсе
        (LIFESTYLE, "add_reminder"),  # чужой инструмент
        (KNOWLEDGE, "get_schedule"),
        (SCHEDULE, "search_materials"),
        ("unknown_agent", "get_weather"),  # неизвестный компонент
        (SCHEDULE, "get_sched"),  # подстрока не даёт доступа
    ],
)
def test_foreign_or_unknown_tool_is_denied(component, tool):
    with pytest.raises(AccessDenied):
        check_tool(component, tool, {t.name for t in ALL_TOOLS} | {"get_sched"})


def test_allowed_tool_must_also_exist_on_the_server():
    check_tool(LIFESTYLE, "get_weather", {"get_weather"})
    with pytest.raises(AccessDenied):  # в таблице есть, но сервер инструмент больше не отдаёт
        check_tool(LIFESTYLE, "get_weather", {"get_schedule"})


def test_new_server_tool_is_denied_to_everyone_by_default():
    toolbox = FakeToolbox([*ALL_TOOLS])
    toolbox.tools.append(type(REMINDER)("delete_everything", "x", False, {"type": "object"}))

    for component in (SCHEDULE, KNOWLEDGE, LIFESTYLE, ROUTER):
        assert "delete_everything" not in [t.name for t in ScopedToolbox(toolbox, component).tools]
        with pytest.raises(AccessDenied):
            check_tool(component, "delete_everything", (t.name for t in toolbox.tools))


def test_each_component_sees_only_its_own_tools_and_list_follows_the_server():
    toolbox = FakeToolbox()

    names = {c: [t.name for t in ScopedToolbox(toolbox, c).tools] for c in TOOLS}
    assert names == {
        ROUTER: [],
        SCHEDULE: ["get_schedule", "add_reminder"],
        KNOWLEDGE: ["search_materials"],
        LIFESTYLE: ["get_weather"],
    }
    toolbox.tools = [t for t in toolbox.tools if t.name != "get_weather"]  # сервер изменился
    assert ScopedToolbox(toolbox, LIFESTYLE).tools == []


def test_resources_are_available_only_to_their_component():
    check_resource(KNOWLEDGE, "materials://catalog")
    check_resource(SCHEDULE, "schedule://current-week")
    for component, uri in [
        (SCHEDULE, "materials://catalog"),
        (KNOWLEDGE, "schedule://current-week"),
        (LIFESTYLE, "materials://catalog"),
        (KNOWLEDGE, "file:///etc/passwd"),
    ]:
        with pytest.raises(AccessDenied):
            check_resource(component, uri)


async def test_scoped_toolbox_blocks_call_and_resource_before_reaching_server():
    toolbox = FakeToolbox(results={"get_weather": ok({})}, resources={"materials://catalog": "{}"})
    scoped = ScopedToolbox(toolbox, KNOWLEDGE)

    with pytest.raises(AccessDenied):
        await scoped.call_tool("get_weather", {"city": "Казань"})
    with pytest.raises(AccessDenied):
        await ScopedToolbox(toolbox, LIFESTYLE).read_resource("materials://catalog")

    assert toolbox.calls == []  # до сервера запрос не дошёл
    assert await scoped.read_resource("materials://catalog") == "{}"  # а своё читается


async def test_scoped_toolbox_remembers_only_successful_calls():
    toolbox = FakeToolbox(results={"search_materials": ok(FOUND)})
    scoped = ScopedToolbox(toolbox, KNOWLEDGE)

    await scoped.call_tool("search_materials", {"query": "стек"})

    assert scoped.used == ["search_materials"]
    assert scoped.last_data == FOUND


# ---------- Router ----------


async def route_of(*turns, text="вопрос", history=None):
    llm = ScriptedLLM(*turns)
    return await Router(llm).route(text, history or []), llm


@pytest.mark.parametrize("target", ["schedule", "knowledge", "lifestyle", "clarify"])
async def test_valid_decisions_pass_through(target):
    decision, _ = await route_of(route(target, 0.8))

    assert (decision.target, decision.confidence) == (target, 0.8)


@pytest.mark.parametrize(
    "turn",
    [
        route("hacker"),  # неизвестная цель
        route("schedule", 1.5),  # confidence вне диапазона
        route("schedule", -0.1),
        route("schedule", actor_id=999),  # попытка подсунуть лишнее поле
        says("отвечу сам без вызова функции"),  # нет вызова choose_route
        asks(),  # пустой вызов
    ],
)
async def test_invalid_router_output_means_clarify(turn):
    decision, _ = await route_of(turn)

    assert decision.target == "clarify"


async def test_low_confidence_means_clarify_and_boundary_is_inclusive():
    below, _ = await route_of(route("schedule", CONFIDENCE_MIN - 0.01))
    at_limit, _ = await route_of(route("schedule", CONFIDENCE_MIN))

    assert below.target == "clarify"
    assert at_limit.target == "schedule"


async def test_router_has_no_mcp_tools_and_gets_little_history():
    history = [{"role": "user", "content": f"сообщение {i}"} for i in range(10)]

    _, llm = await route_of(route("schedule"), history=history, text="пары завтра")

    request = llm.requests[0]
    assert [t["function"]["name"] for t in request["tools"]] == ["choose_route"]  # только выбор
    contents = [m["content"] for m in request["messages"]]
    assert contents[1:] == [
        "сообщение 6",
        "сообщение 7",
        "сообщение 8",
        "сообщение 9",
        "пары завтра",
    ]


async def test_router_retries_once_on_empty_model_response():
    decision, llm = await route_of(LLMEmptyResponseError("пусто"), route("lifestyle"))

    assert decision.target == "lifestyle"
    assert len(llm.requests) == 2


# ---------- контракты ----------


def test_agent_request_rejects_unknown_zone_extra_fields_and_naive_time():
    import uuid

    good = {
        "request_id": uuid.uuid4(), "trace_id": uuid.uuid4(), "actor_id": 7, "text": "привет",
        "intent": "user_query", "occurred_at": NOW, "timezone": "Europe/Moscow",
    }  # fmt: skip
    AgentRequest(**good)
    for bad in (
        {"timezone": "Mars/Base"},
        {"owner_id": 999},  # лишнее поле
        {"occurred_at": NOW.replace(tzinfo=None)},
        {"intent": "root_task"},
    ):
        with pytest.raises(ValueError):
            AgentRequest(**{**good, **bad})


def test_route_decision_is_immutable():
    decision = RouteDecision(target="schedule", reason="x", confidence=0.9)
    with pytest.raises(ValueError):
        decision.target = "lifestyle"

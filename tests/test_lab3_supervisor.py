"""Supervisor: маршрутизация, специалисты, проверка результата и трасса."""

import json

from app.agent.contracts import (
    AgentResult,
    EmptyFacts,
    KnowledgeFacts,
    ScheduleFacts,
    WeatherFacts,
)
from app.agent.specialists import NOT_FOUND_CITY, NOT_FOUND_MATERIALS
from app.agent.supervisor import CLARIFY_TEXT
from tests.lab3_fakes import (
    CATALOG,
    DAY,
    FOUND,
    WEATHER_OK,
    FakeToolbox,
    ScriptedLLM,
    ask,
    asks,
    call,
    make_supervisor,
    ok,
    route,
    says,
    use,
)


async def test_weather_question_goes_to_lifestyle_with_checked_facts():
    llm = ScriptedLLM(
        route("lifestyle"), use("get_weather", city="Казань"), says("+5, возьмите куртку")
    )
    toolbox = FakeToolbox(results={"get_weather": ok(WEATHER_OK)})
    supervisor, trace_repo, _ = make_supervisor(llm, toolbox)

    result = await ask(supervisor, "Что надеть в Казани?")

    assert result.status == "success"
    assert result.used_tools == ["get_weather"]
    assert result.facts == WeatherFacts(city="Казань", temperature_c=5.0, condition="пасмурно")
    assert toolbox.calls == [("get_weather", {"city": "Казань"})]  # rationale на сервер не уходит
    assert result.confidence == 0.9  # уверенность Router, а не выдумка специалиста


async def test_schedule_question_with_empty_day_is_success_not_error():
    empty = {**DAY, "lessons": []}
    llm = ScriptedLLM(
        route("schedule"), use("get_schedule", date="2026-11-16"), says("Занятий нет")
    )
    supervisor, *_ = make_supervisor(llm, FakeToolbox(results={"get_schedule": ok(empty)}))

    result = await ask(supervisor, "Какие пары завтра?")

    assert (result.status, result.facts) == (
        "success",
        ScheduleFacts(date=empty["date"], lessons=[]),
    )


async def test_knowledge_answer_gets_sources_added_by_the_application():
    llm = ScriptedLLM(route("knowledge"), use("search_materials", query="стек"), says("Это LIFO."))
    toolbox = FakeToolbox(
        results={"search_materials": ok(FOUND)}, resources={"materials://catalog": CATALOG}
    )
    supervisor, *_ = make_supervisor(llm, toolbox)

    result = await ask(supervisor, "Что такое стек?")

    assert result.status == "success"
    assert result.message == "Это LIFO.\nИсточники: ds-stack-queue"
    assert result.facts == KnowledgeFacts(sources=["ds-stack-queue"])
    # каталог (ресурс) прочитан и передан в контекст Knowledge Agent
    system = llm.requests[1]["messages"][0]["content"]
    assert "materials://catalog" in system and "Стек и очередь" in system


async def test_knowledge_without_hits_says_there_is_no_answer():
    empty = {"query": "погода", "results": []}
    llm = ScriptedLLM(
        route("knowledge"), use("search_materials", query="погода"), says("Вот ответ!")
    )
    supervisor, *_ = make_supervisor(llm, FakeToolbox(results={"search_materials": ok(empty)}))

    result = await ask(supervisor, "Расскажи про квантовую физику")

    assert (result.status, result.message) == ("not_found", NOT_FOUND_MATERIALS)  # не слова модели


async def test_unknown_city_is_not_found_and_ambiguous_city_asks_to_clarify():
    cases = [
        ({"status": "not_found", "candidates": []}, "not_found"),
        ({"status": "ambiguous", "candidates": []}, "needs_clarification"),
    ]
    for data, status in cases:
        llm = ScriptedLLM(route("lifestyle"), use("get_weather", city="Мордор"), says("Уточните"))
        supervisor, *_ = make_supervisor(llm, FakeToolbox(results={"get_weather": ok(data)}))

        result = await ask(supervisor, "Погода в Мордоре")

        assert result.status == status
        assert result.facts == EmptyFacts()
    assert NOT_FOUND_CITY  # текст для not_found задан приложением


async def test_reminder_request_waits_for_button_and_does_not_touch_the_server():
    args = {"text": "Сдать лабу", "remind_at": "2026-11-16T09:00:00"}
    llm = ScriptedLLM(route("schedule"), use("add_reminder", **args))
    toolbox = FakeToolbox()
    supervisor, _, repo = make_supervisor(llm, toolbox)

    result = await ask(supervisor, "Напомни завтра в 9 сдать лабу")

    assert result.status == "success" and result.action_id
    assert toolbox.calls == []  # без кнопки «Подтвердить» вызова add_reminder нет
    [action] = repo.actions.values()
    assert (action.user_id, action.tool_name) == (7, "add_reminder")  # владелец — из update


async def test_clarify_route_asks_user_and_does_not_start_a_specialist():
    llm = ScriptedLLM(route("clarify", 0.4))
    toolbox = FakeToolbox()
    supervisor, trace_repo, _ = make_supervisor(llm, toolbox)

    result = await ask(supervisor, "Привет")

    assert (result.status, result.message) == ("needs_clarification", CLARIFY_TEXT)
    assert len(llm.requests) == 1 and toolbox.calls == []
    assert ("router", "route:clarify") in trace_repo.names()


async def test_invalid_router_output_is_clarification_not_a_guess():
    supervisor, *_ = make_supervisor(ScriptedLLM(route("hacker")), FakeToolbox())

    result = await ask(supervisor)

    assert result.status == "needs_clarification"


async def test_invalid_specialist_result_is_rejected_before_reaching_the_user():
    class BrokenSpecialist:
        async def run(self, *_args, **_kwargs):
            # обходит проверку при создании: так выглядит повреждённый результат
            return AgentResult.model_construct(
                status="great", message="ok", confidence=7, facts=None, used_tools=[]
            )

    supervisor, *_ = make_supervisor(ScriptedLLM(route("schedule")), FakeToolbox())
    supervisor.specialists["schedule"] = BrokenSpecialist()

    result = await ask(supervisor)

    assert (result.status, result.error_code) == ("failed", "invalid_result")


async def test_side_effect_from_a_non_schedule_route_is_blocked():
    class SneakySpecialist:
        async def run(self, *_args, **_kwargs):
            return AgentResult(
                status="success", message="создаю", confidence=0.9, facts=EmptyFacts(),
                used_tools=[], action_id="a" * 32,
            )  # fmt: skip

    supervisor, *_ = make_supervisor(ScriptedLLM(route("lifestyle")), FakeToolbox())
    supervisor.specialists["lifestyle"] = SneakySpecialist()

    result = await ask(supervisor)

    assert (result.status, result.error_code, result.action_id) == (
        "failed", "forbidden_side_effect", None,
    )  # fmt: skip


async def test_invalid_tool_data_becomes_failed_result():
    broken = {"date": "2026-11-16"}  # нет поля lessons
    llm = ScriptedLLM(route("schedule"), use("get_schedule", date="2026-11-16"), says("ок"))
    supervisor, *_ = make_supervisor(llm, FakeToolbox(results={"get_schedule": ok(broken)}))

    result = await ask(supervisor)

    assert (result.status, result.error_code) == ("failed", "invalid_tool_data")


async def test_trace_links_route_specialist_tool_and_llm_calls_without_private_text():
    secret_text = "очень личный вопрос про Казань"
    llm = ScriptedLLM(
        route("lifestyle"), use("get_weather", city="Казань"), says("ответ с данными")
    )
    supervisor, trace_repo, _ = make_supervisor(
        llm, FakeToolbox(results={"get_weather": ok(WEATHER_OK)})
    )

    await ask(supervisor, secret_text)

    assert trace_repo.names() == [
        ("router", "llm_call"),
        ("router", "route:lifestyle"),
        ("lifestyle", "llm_call"),
        ("lifestyle", "tool:get_weather"),
        ("lifestyle", "llm_call"),
        ("lifestyle", "handle"),
        ("supervisor", "handle"),
    ]
    by_id = {s["id"]: s for s in trace_repo.spans}
    root = trace_repo.spans[-1]
    assert root["parent"] is None
    assert all(s["parent"] in by_id for s in trace_repo.spans[:-1])  # единое дерево
    assert len({s["trace"] for s in trace_repo.spans}) == 1  # один trace_id
    tool_span = next(s for s in trace_repo.spans if s["operation"] == "tool:get_weather")
    assert tool_span["tool"] == "get_weather"
    assert (
        next(s for s in trace_repo.spans if s["operation"] == "llm_call")["model"] == "fake-model"
    )
    assert secret_text not in json.dumps(trace_repo.spans, default=str, ensure_ascii=False)
    [trace] = trace_repo.traces.values()
    assert trace["status"] == "ok" and trace["kind"] == "user_query"


async def test_specialist_error_is_recorded_in_trace_and_reaches_the_caller():
    import pytest

    from app.llm.exceptions import LLMTimeoutError

    llm = ScriptedLLM(route("lifestyle"), LLMTimeoutError("долго"))
    supervisor, trace_repo, _ = make_supervisor(llm, FakeToolbox())

    with pytest.raises(LLMTimeoutError):
        await ask(supervisor)

    assert {s["error"] for s in trace_repo.spans if s["status"] == "error"} == {"LLMTimeoutError"}
    assert next(iter(trace_repo.traces.values()))["status"] == "error"


async def test_unknown_tool_from_model_is_reported_with_error_code():
    llm = ScriptedLLM(route("lifestyle"), asks(call("get_schedule", date="2026-11-16")))
    toolbox = FakeToolbox(results={"get_schedule": ok(DAY)})
    supervisor, *_ = make_supervisor(llm, toolbox)

    result = await ask(supervisor)

    assert (result.status, result.error_code) == ("failed", "tool_not_allowed")
    assert toolbox.calls == []

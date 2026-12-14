"""Router: выбирает специалиста для запроса. Сам ничего не выполняет, инструментов у него нет."""

from pydantic import ValidationError

from app.agent.contracts import RouteDecision
from app.llm.exceptions import LLMEmptyResponseError

ROUTE_FUNCTION = "choose_route"
CONFIDENCE_MIN = 0.5  # ниже этого порога вместо специалиста просим уточнение
HISTORY_LIMIT = 4  # Router получает минимум истории: только последние сообщения

ROUTER_PROMPT = """Ты — маршрутизатор запросов студента. Не отвечай на вопрос сам:
вызови функцию choose_route и выбери, кто должен ответить.
- schedule: расписание занятий, пары, а также просьбы «напомни...» (напоминания).
- knowledge: вопросы по учебным материалам: сложность алгоритмов, стек и очередь, рекурсия, Git.
- lifestyle: погода и советы на день с учётом погоды (что надеть, нужен ли зонт, идти ли гулять).
- clarify: запрос неоднозначен, не относится к этим темам или непонятно, к кому он относится.
confidence — твоя уверенность от 0 до 1. Если сомневаешься между темами, выбирай clarify."""

ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": ROUTE_FUNCTION,
        "description": "Выбрать специалиста для запроса пользователя.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["schedule", "knowledge", "lifestyle", "clarify"],
                },
                "reason": {"type": "string", "maxLength": 200},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["target", "reason", "confidence"],
            "additionalProperties": False,
        },
    },
}


def clarify(reason: str, confidence: float = 0.0) -> RouteDecision:
    return RouteDecision(target="clarify", reason=reason, confidence=confidence)


def parse_decision(turn) -> RouteDecision:
    """Проверяет ответ модели по схеме. Любая неясность — просьба уточнить, а не угадывание."""
    call = next((c for c in turn.tool_calls if c.name == ROUTE_FUNCTION), None)
    if call is None:
        return clarify("router_gave_no_route")
    try:
        decision = RouteDecision.model_validate_json(call.arguments)
    except ValidationError:
        # неизвестная цель, лишние поля, confidence вне 0..1
        return clarify("router_output_invalid")
    if decision.target != "clarify" and decision.confidence < CONFIDENCE_MIN:
        return clarify("low_confidence", decision.confidence)
    return decision


class Router:
    def __init__(self, llm):
        self.llm = llm

    async def route(self, text: str, history: list[dict]) -> RouteDecision:
        messages = [
            {"role": "system", "content": ROUTER_PROMPT},
            *history[-HISTORY_LIMIT:],
            {"role": "user", "content": text},
        ]
        try:
            turn = await self.llm.chat_with_tools(messages, [ROUTE_TOOL], 0.0)
        except LLMEmptyResponseError:  # модель иногда отвечает пустотой: один повтор
            turn = await self.llm.chat_with_tools(messages, [ROUTE_TOOL], 0.0)
        return parse_decision(turn)

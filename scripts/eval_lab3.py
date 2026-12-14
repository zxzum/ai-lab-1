"""Оценка маршрутизации лабы 3: весь путь запроса (Router → специалист), без Telegram и БД.

    python -m scripts.eval_lab3 --label v1 [--dataset docs/evaluation/lab3-routing.json]

Формат набора: {"now": ISO с поясом, "timezone": IANA, "cases": [{"id", "query",
"expected": "schedule" | "knowledge" | "lifestyle" | "clarify"}]}.
Работает с настоящими LLM и MCP-сервером (погода берётся из Open-Meteo). Напоминания только
подготавливаются: без кнопки «Подтвердить» ничего не создаётся.
routing_accuracy = число правильных маршрутов / число запросов (цель: не менее 12 из 15).
"""

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

from app.agent.specialists import build_specialists
from app.agent.supervisor import Supervisor
from app.config import Settings
from app.llm.client import LLMClient
from app.mcp_client.client import MCPToolbox, server_params
from app.storage.agent_repository import PendingAction
from app.tracing import Tracer


class MemoryAgentRepo:
    """Хранилище подтверждений в памяти: оценка не требует PostgreSQL."""

    def __init__(self):
        self.actions = {}

    async def get_action_by_update(self, user_id, update_id):
        return self.actions.get((user_id, update_id))

    async def create_action(self, user_id, update_id, request_id, tool_name, arguments, timezone):
        action = PendingAction(
            f"{len(self.actions):032x}", user_id, request_id, tool_name, arguments, timezone,
            "pending", datetime.now(),
        )  # fmt: skip
        self.actions[(user_id, update_id)] = action
        return action, True

    async def add_audit(self, *_args, **_fields):
        return None


class MemoryTraceRepo:
    """Собирает этапы в памяти, чтобы узнать выбранный маршрут."""

    def __init__(self):
        self.spans = []

    async def start(self, *_args):
        return None

    async def add_span(self, _trace_id, span, _started, _finished):
        self.spans.append(span)

    async def finish(self, *_args):
        return None

    def chosen_route(self) -> str:
        span = next(s for s in self.spans if s.operation.startswith("route:"))
        return span.operation.removeprefix("route:")


class TokenCounter:
    """Обёртка над LLM-клиентом: суммирует токены из метаданных провайдера."""

    def __init__(self, llm: LLMClient):
        self.llm, self.model = llm, llm.model
        self.input = self.output = 0

    async def chat_with_tools(self, messages, tools, temperature):
        turn = await self.llm.chat_with_tools(messages, tools, temperature)
        usage = turn.usage or {}
        self.input += usage.get("prompt_tokens", 0)
        self.output += usage.get("completion_tokens", 0)
        return turn


async def evaluate(settings: Settings, dataset: dict) -> list[dict]:
    now, timezone = datetime.fromisoformat(dataset["now"]), dataset["timezone"]
    llm = LLMClient(
        base_url=settings.llm_base_url, api_key=settings.llm_api_key, model=settings.llm_model,
        timeout=settings.llm_timeout_seconds, proxy=settings.llm_proxy_url,
    )  # fmt: skip
    toolbox = MCPToolbox(server_params(settings))
    await toolbox.start()
    rows = []
    try:
        for case in dataset["cases"]:
            counter, trace_repo, repo = TokenCounter(llm), MemoryTraceRepo(), MemoryAgentRepo()
            specialists = build_specialists(counter, toolbox, repo, clock=lambda: now)
            supervisor = Supervisor(
                counter, specialists, Tracer(trace_repo, lambda: now), lambda: now
            )
            started = time.monotonic()
            try:
                result = await supervisor.handle(
                    actor_id=1, update_id=case["id"], text=case["query"], history=[],
                    timezone=timezone, default_timezone=timezone, temperature=0.0,
                )  # fmt: skip
                actual, confidence, tools = (
                    trace_repo.chosen_route(),
                    result.confidence,
                    result.used_tools,
                )
                status = result.status
            except Exception as exc:  # сбой сети или модели не должен прерывать весь прогон
                actual, confidence, tools, status = "error", 0.0, [], type(exc).__name__
            rows.append(
                {
                    **case, "actual": actual, "ok": actual == case["expected"], "status": status,
                    "confidence": round(confidence, 2), "tools": tools,
                    "ms": int((time.monotonic() - started) * 1000),
                    "input_tokens": counter.input, "output_tokens": counter.output,
                }
            )  # fmt: skip
        return rows
    finally:
        await llm.close()
        await toolbox.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="docs/evaluation/lab3-routing.json")
    parser.add_argument("--label", default="run")
    args = parser.parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    settings = Settings.load(require_llm=True)

    rows = asyncio.run(evaluate(settings, dataset))

    print("| № | Запрос | Ожидаемый | Фактический | conf | Инструменты | мс | токены | Итог |")
    print("|---:|---|---|---|---:|---|---:|---:|---|")
    for r in rows:
        tokens = f"{r['input_tokens']}/{r['output_tokens']}"
        tools = ", ".join(r["tools"]) or "—"
        verdict = "✓" if r["ok"] else "✗"
        cells = (r["id"], r["query"], r["expected"], r["actual"], r["confidence"], tools,
                 r["ms"], tokens, verdict)  # fmt: skip
        print("| " + " | ".join(map(str, cells)) + " |")
    correct = sum(r["ok"] for r in rows)
    summary = {
        "label": args.label, "model": settings.llm_model,
        "routing_accuracy": f"{correct}/{len(rows)}", "ratio": round(correct / len(rows), 3),
    }  # fmt: skip
    print(json.dumps(summary, ensure_ascii=False))
    out = Path("docs/evaluation/results") / f"lab3-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**summary, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()

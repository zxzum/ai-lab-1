# План лабораторных № 2 и № 3

Спецификация: [spec.md](spec.md). Правила безопасности: [constitution.md](constitution.md).

# Лабораторная № 2

| Этап | Результат | Тесты | Статус |
|---|---|---|---|
| 1 | `get_weather` (Open-Meteo, неоднозначные города) | `test_mcp_weather.py` | ✅ |
| 2 | FastMCP-сервер по stdio, схемы, запрет лишних аргументов | `test_mcp_server.py` | ✅ |
| 3 | `get_schedule`, ресурс недели, файл расписания на 3 недели | `test_mcp_schedule.py` | ✅ |
| 4 | MCP-клиент в боте, `/tools` | `test_mcp_client.py` | ✅ |
| 5 | Таблицы, `add_reminder`, подписанный контекст владельца | `test_agent_pg.py` | ✅ |
| 6 | Агентный цикл, нативный tool calling, лимит 2 вызова | `test_agent_loop.py`, `test_agent_tools.py` | ✅ |
| 7 | Подтверждение кнопками, идемпотентность, `/timezone`, `/why`, аудит | `test_agent_pg.py`, `test_agent_handlers.py` | ✅ |
| 8 | Оценка маршрутизации на 12 запросах | `scripts/eval_routing.py` | ⏳ нужен рабочий `LLM_API_KEY` и набор `lab2-routing.json` |
| 9 | Отчёт, проверка MCP Inspector, тег `lab2` | — | ⏳ |

## Отклонения от первоначального решения
- Инструменты доступны только в режиме `/study`, чтобы не ломать `/translate` и `/code_review`.
- Выбор «уточнить» реализован служебным инструментом `ask_clarification`, а не разбором текста.
- Поле `rationale` добавляется приложением к схеме для модели и не передаётся серверу.
- Часовой пояс времени из ответа модели не принимается: смещение должно совпасть с зоной пользователя.

## Оценка маршрутизации (черновой набор, gemini-2.5-flash-lite, temperature 0)
| Версия | Изменение | routing | arguments |
|---|---|---|---|
| v1-baseline | — | 11/12 | 9/9 |
| v2-clarify-rule | правило 3 в промпте: вопросы только через `ask_clarification` | 11/12 | 9/9 |
| v3-clarify-tool-description | усиленное описание `ask_clarification` | 10/12 | 8/9 |

Единственная ошибка v1 — запрос 12 («Какая погода?»): модель корректно спрашивает город, но
обычным текстом, а не через `ask_clarification`. Ни v2, ни v3 это не исправили (v3 ухудшил другие
запросы), изменения откатаны, в коде остаётся v1. Результаты: `docs/evaluation/results/`.
Набор черновой: официальный `lab2-routing.json` не выдан.

### Смена модели
`gemini-2.5-flash-lite` в боте иногда возвращала пустой ответ и теряла страну в `city`. На том же наборе:
`google/gemini-2.5-flash` — routing 12/12, arguments 9/9; `openai/gpt-4.1-mini` — 10/12 и 6/9; `deepseek/deepseek-v4.1-flash` — 9/12 и 3/9
(на напоминания отвечает текстом вместо вызова инструмента).
Модель по умолчанию заменена на `google/gemini-2.5-flash` (`.env.example`, `app/config.py`).

### Сравнение моделей (по 2 прогона, 12 запросов)
| Модель | Действия | Аргументы | Цена вход/выход, $/1M |
|---|---|---|---|
| `google/gemini-2.5-flash` (выбрана) | 12/12, 12/12 | 9/9, 9/9 | 0.30 / 2.50 |
| `qwen/qwen3.8-flash` | 12/12, 12/12 | 9/9, 8/9 | 0.15 / 0.47 |
| `openai/gpt-4o-mini` | 11/12, 11/12 | 8/9, 9/9 | 0.15 / 0.60 |
| `deepseek/deepseek-v4-flash` | 8/12, 9/12 | 5/9, 5/9 | 0.09 / 0.18 |
| `deepseek/deepseek-v3.2` | таймаут | — | 0.28 / 0.42 |
Выбрана самая стабильная модель; `qwen3.8-flash` — дешёвая альтернатива.

---

# Лабораторная № 3

| Этап | Результат | Тесты | Статус |
|---|---|---|---|
| 1 | Схема: `outbox`, `traces`, `trace_spans`, поля настроек уведомлений | `test_lab3_pg.py` | ✅ |
| 2 | MCP: `search_materials`, `materials://catalog`, 4 учебных документа; чтение ресурсов в клиенте | `test_lab3_materials.py` | ✅ |
| 3 | Контракты Pydantic и таблица прав (`ScopedToolbox`) | `test_lab3_policy_router.py` | ✅ |
| 4 | Router, три специалиста на общем цикле лабы 2, Supervisor | `test_lab3_supervisor.py` | ✅ |
| 5 | Трассировка (`Tracer`, `TracedLLM`) и `/trace` | `test_lab3_supervisor.py`, `test_lab3_handlers.py` | ✅ |
| 6 | `/city`, `/briefing_on`, `/briefing_off`, `/notifications` | `test_lab3_handlers.py` | ✅ |
| 7 | Фоновый исполнитель: подготовка, аренда, повторы, пропуски | `test_lab3_pg.py` | ✅ |
| 8 | Ежедневная сводка без LLM, частичные отказы, кэш каталога | `test_lab3_briefing.py`, `test_lab3_pg.py` | ✅ |
| 9 | Шесть сценариев безопасности | `test_lab3_security.py` | ✅ |
| 10 | Оценка маршрутизации на 15 запросах | `scripts/eval_lab3.py` | ✅ 15/15 (`docs/evaluation/results/lab3-v1.json`) |
| 11 | Отчёт [docs/lab3-report.md](docs/lab3-report.md), тег `lab3` | — | ⏳ черновик отчёта; тег ставит студент |

## Решения и отклонения
- Router, Schedule, Knowledge, Lifestyle — один LLM и один агентный цикл (`app/agent/loop.py`).
  Специалисты отличаются ролью, правами и сборкой `AgentResult`, поэтому код короткий.
- Инструменты доступны только в новом режиме `/agent`; `/study`, `/translate`, `/code_review`
  не получили инструментов (в лабе 2 их имел `/study`).
- Планировщик — цикл `asyncio` раз в 30 с по данным PostgreSQL: отдельная библиотека не нужна,
  а все состояния всё равно хранятся в БД.
- Сводка собирается без LLM: нет инъекций, стоимость и время предсказуемы.
- Набор из 15 запросов — собственный (`docs/evaluation/lab3-routing.json`): официальный не выдан.
- `/city` переиспользует подтверждение кнопкой лабы 2 (`pending_actions`, действие `set_city`).

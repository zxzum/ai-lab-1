"""Программная политика доступа: какой компонент какие MCP-инструменты и ресурсы может использовать.

Промпт лишь подсказывает модели, а эта проверка выполняется перед каждым вызовом. Правило одно:
вызвать можно только то, что одновременно есть на MCP-сервере И разрешено компоненту в таблице.
Всё остальное, включая новый инструмент, появившийся на сервере, запрещено по умолчанию.
"""

from collections.abc import Iterable

from app.mcp_client.client import MCPToolbox, ToolInfo, ToolResult
from app.tracing import Span, Trace

ROUTER = "router"
SCHEDULE = "schedule"
KNOWLEDGE = "knowledge"
LIFESTYLE = "lifestyle"

TOOLS: dict[str, frozenset[str]] = {
    ROUTER: frozenset(),
    SCHEDULE: frozenset({"get_schedule", "add_reminder"}),
    KNOWLEDGE: frozenset({"search_materials"}),
    LIFESTYLE: frozenset({"get_weather"}),
}
RESOURCES: dict[str, frozenset[str]] = {
    SCHEDULE: frozenset({"schedule://current-week"}),
    KNOWLEDGE: frozenset({"materials://catalog"}),
}


class AccessDenied(Exception):
    """Компонент не имеет права на инструмент или ресурс."""


def check_tool(component: str, name: str, server_tools: Iterable[str]) -> None:
    if name not in set(server_tools) or name not in TOOLS.get(component, frozenset()):
        raise AccessDenied(f"{component}: инструмент {name} запрещён")


def check_resource(component: str, uri: str) -> None:
    if uri not in RESOURCES.get(component, frozenset()):
        raise AccessDenied(f"{component}: ресурс {uri} запрещён")


class ScopedToolbox:
    """Вид на MCP-клиент для одного компонента на время одного запроса.

    Модель видит только разрешённые инструменты, а каждый вызов дополнительно проверяется
    непосредственно перед отправкой на сервер. Запоминает, что реально было вызвано.
    """

    def __init__(
        self,
        toolbox: MCPToolbox,
        component: str,
        trace: Trace | None = None,
        parent: Span | None = None,
    ):
        self._toolbox = toolbox
        self.component = component
        self._trace = trace
        self._parent = parent
        self.used: list[str] = []  # инструменты, вызванные без ошибки
        self.failed: list[str] = []  # инструменты, вернувшие ошибку
        self.last_data: dict | None = None  # данные последнего успешного вызова

    @property
    def tools(self) -> list[ToolInfo]:
        """Список пересчитывается при каждом обращении: он следует за возможностями сервера."""
        allowed = TOOLS.get(self.component, frozenset())
        return [t for t in self._toolbox.tools if t.name in allowed]

    async def call_tool(self, name: str, arguments: dict, meta: dict | None = None) -> ToolResult:
        async with self._span(f"tool:{name}") as span:
            span.tool_name = name
            try:
                check_tool(self.component, name, (t.name for t in self._toolbox.tools))
            except AccessDenied:
                span.status, span.error_code = "denied", "tool_not_allowed"
                raise
            result = await self._toolbox.call_tool(name, arguments, meta=meta)
            if result.is_error:
                span.status, span.error_code = "error", "tool_error"
                self.failed.append(name)
            else:
                self.used.append(name)
                self.last_data = result.data
            return result

    async def read_resource(self, uri: str) -> str:
        async with self._span("resource") as span:
            try:
                check_resource(self.component, uri)
            except AccessDenied:
                span.status, span.error_code = "denied", "resource_not_allowed"
                raise
            return await self._toolbox.read_resource(uri)

    def _span(self, operation: str):
        if self._trace is None:
            return _NoSpan()
        return self._trace.span(self.component, operation, self._parent)


class _NoSpan:
    """Пустой этап, когда трассировка не подключена (например, в части тестов)."""

    async def __aenter__(self) -> Span:
        return Span(None, "", "")

    async def __aexit__(self, *_exc) -> None:
        return None

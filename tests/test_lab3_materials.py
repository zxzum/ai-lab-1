"""Учебные материалы: каталог, поиск, ограничения и настоящий MCP-сервер."""

import json

import pytest

from app.config import Settings
from app.mcp_client.client import MCPToolbox, server_params
from app.mcp_server.materials import (
    MAX_RESULTS,
    SNIPPET_CHARS,
    MaterialsUnavailableError,
    catalog,
    load_documents,
    search,
)

DOCS = load_documents()


def test_repository_has_at_least_three_documents_with_stable_ids():
    ids = [d.id for d in DOCS]

    assert len(ids) >= 3
    assert len(set(ids)) == len(ids)
    assert all(d.title and d.paragraphs for d in DOCS)
    assert [e.id for e in catalog(DOCS).documents] == ids


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("что такое стек", "ds-stack-queue"),
        ("объясни рекурсию", "recursion"),
        ("как создать ветку в git", "git-basics"),
        ("сложность алгоритма O(n)", "algo-complexity"),
    ],
)
def test_search_finds_the_right_document_first(query, expected):
    found = search(DOCS, query, MAX_RESULTS).results

    assert found[0].doc_id == expected


def test_search_returns_nothing_when_materials_have_no_answer():
    assert search(DOCS, "какая погода в Казани", MAX_RESULTS).results == []
    assert search(DOCS, "../../etc/passwd", MAX_RESULTS).results == []  # путь не имеет смысла


def test_output_is_limited_in_count_and_size():
    many = search(DOCS, "стек очередь рекурсия git сложность", 2).results

    assert len(many) == 2
    assert all(len(r.snippet) <= SNIPPET_CHARS for r in many)


def test_documents_come_only_from_the_materials_folder(tmp_path):
    (tmp_path / "ok.md").write_text("# Заголовок\n\nТекст про стек.", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("не документ", encoding="utf-8")

    assert [d.id for d in load_documents(tmp_path)] == ["ok"]
    with pytest.raises(MaterialsUnavailableError):
        load_documents(tmp_path / "нет-такой-папки")


async def test_real_server_exposes_search_tool_and_catalog_resource(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "BOT_TOKEN=123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk\nPOSTGRES_PASSWORD=pw\n",
        encoding="utf-8",
    )
    toolbox = MCPToolbox(server_params(Settings.load(env, environ={})))
    try:
        await toolbox.start()

        assert "materials://catalog" in toolbox.resources  # resources/list
        listed = json.loads(await toolbox.read_resource("materials://catalog"))  # resources/read
        found = await toolbox.call_tool("search_materials", {"query": "стек", "limit": 1})
        extra = await toolbox.call_tool("search_materials", {"query": "стек", "path": "/etc"})
        unlisted = None
        try:
            await toolbox.read_resource("file:///etc/passwd")
        except Exception as exc:
            unlisted = type(exc).__name__
    finally:
        await toolbox.close()

    assert {d["id"] for d in listed["documents"]} == {d.id for d in DOCS}
    assert [r["doc_id"] for r in found.data["results"]] == ["ds-stack-queue"]
    assert extra.is_error  # лишний аргумент (путь) отклонён сервером
    assert unlisted == "ToolUnavailableError"  # читать можно только ресурсы из списка сервера

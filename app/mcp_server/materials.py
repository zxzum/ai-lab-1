"""Учебные материалы: каталог и простой поиск по локальным Markdown-файлам.

Идентификатор документа — имя файла без расширения. Путь, имя файла и каталог поиска
от пользователя и модели не принимаются: сервер читает только свою папку.

shortcut: поиск сравнивает основы слов (первые 5 букв) и считает совпадения в абзацах.
Для большого корпуса заменить полнотекстовым поиском (например, tsvector в PostgreSQL).
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_DIR = Path(__file__).parent / "data" / "materials"
MAX_RESULTS = 5  # верхняя граница выдачи
SNIPPET_CHARS = 300  # длина выдержки: в ответ идёт кусок документа, а не весь текст
STEM_LENGTH = 5
STOP_WORDS = {
    "что", "как", "для", "это", "про", "чем", "или", "его", "она", "они", "такое", "какой",
    "какая", "какие", "какое", "объясни", "расскажи", "почему", "зачем", "когда", "есть", "можно",
}  # fmt: skip


class MaterialsUnavailableError(Exception):
    """Папка с материалами недоступна."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    paragraphs: list[str]


class CatalogEntry(BaseModel):
    id: str = Field(description="Постоянный идентификатор документа")
    title: str


class Catalog(BaseModel):
    documents: list[CatalogEntry]


class Found(BaseModel):
    doc_id: str = Field(description="Идентификатор источника для ссылки в ответе")
    title: str
    snippet: str = Field(description="Подходящая выдержка из документа")


class SearchResult(BaseModel):
    query: str
    results: list[Found] = Field(description="Пустой список означает, что в материалах ответа нет")


def materials_dir() -> Path:
    return Path(os.environ.get("MATERIALS_DIR") or DEFAULT_DIR)


def load_documents(directory: Path | None = None) -> list[Document]:
    directory = directory or materials_dir()
    try:
        files = sorted(directory.glob("*.md"))
        documents = [_read(path) for path in files]
    except OSError as exc:
        raise MaterialsUnavailableError(f"материалы недоступны: {type(exc).__name__}") from exc
    if not documents:
        raise MaterialsUnavailableError("материалы не найдены")
    return documents


def _read(path: Path) -> Document:
    blocks = [b.strip() for b in path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    title = blocks[0].removeprefix("# ").strip() if blocks[0].startswith("# ") else path.stem
    return Document(id=path.stem, title=title, paragraphs=blocks[1:])


def catalog(documents: list[Document]) -> Catalog:
    return Catalog(documents=[CatalogEntry(id=d.id, title=d.title) for d in documents])


def _stems(text: str) -> set[str]:
    words = re.findall(r"\w{3,}", text.lower())
    return {w[:STEM_LENGTH] for w in words if w not in STOP_WORDS}


def search(documents: list[Document], query: str, limit: int) -> SearchResult:
    wanted = _stems(query)
    hits = []
    for doc in documents:
        # Лучший абзац документа — тот, где совпало больше слов запроса.
        best = max(((len(wanted & _stems(p)), p) for p in doc.paragraphs), default=(0, ""))
        if best[0] > 0:
            hits.append((best[0], doc, best[1]))
    hits.sort(key=lambda h: (-h[0], h[1].id))
    found = [Found(doc_id=d.id, title=d.title, snippet=p[:SNIPPET_CHARS]) for _, d, p in hits]
    return SearchResult(query=query, results=found[: min(limit, MAX_RESULTS)])

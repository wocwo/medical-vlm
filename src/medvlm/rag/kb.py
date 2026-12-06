"""知识库文档模型与加载器。

支持格式：``.jsonl`` / ``.json`` / ``.md`` / ``.txt``。
纯文本与 Markdown 会按段落切块（chunk），避免一条文档长到挤爆上下文预算。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

DEFAULT_CHUNK_CHARS = 800


class KBDocument(BaseModel):
    """一条可检索的知识条目。"""

    id: str = ""
    title: str
    text: str
    source: str = "unknown"
    language: str = "zh"
    tags: list[str] = Field(default_factory=list)
    # 研究原型里的条目默认标记为“未审核”，UI 与文档需要显式提示
    review_status: str = "unreviewed"
    # 指南/说明书导入后的页级定位信息；旧知识库没有这些字段时保持 None/空
    doc_id: str = ""
    page: int | None = None
    section: str = ""
    publisher: str = ""
    published_at: str = ""
    version: str = ""
    license: str = ""

    @field_validator("title", "text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("title/text 不能为空")
        return value.strip()

    def ensure_id(self) -> KBDocument:
        if not self.id:
            digest = hashlib.sha1(f"{self.title}\n{self.text}".encode()).hexdigest()[:12]
            self.id = digest
        return self


class KnowledgeBaseError(ValueError):
    pass


def load_documents(path: str | Path, *, chunk_chars: int = DEFAULT_CHUNK_CHARS) -> list[KBDocument]:
    """按扩展名加载文档；返回去重后的列表。"""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"知识库文件不存在: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        documents = _load_jsonl(file_path)
    elif suffix == ".json":
        documents = _load_json(file_path)
    elif suffix in {".md", ".txt"}:
        documents = _load_text(file_path, chunk_chars=chunk_chars)
    else:
        raise KnowledgeBaseError(f"不支持的知识库格式: {suffix or '(无扩展名)'}")

    return _dedupe(documents)


def _load_jsonl(path: Path) -> list[KBDocument]:
    documents: list[KBDocument] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KnowledgeBaseError(f"{path}:{line_no} 不是合法 JSON: {exc}") from exc
            documents.append(_parse(payload, fallback_source=path.name))
    return documents


def _load_json(path: Path) -> list[KBDocument]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "documents" in payload:
        payload = payload["documents"]
    if not isinstance(payload, list):
        raise KnowledgeBaseError(f"{path} 顶层应为数组，或包含 documents 字段")
    return [_parse(item, fallback_source=path.name) for item in payload]


def _parse(payload: dict, *, fallback_source: str) -> KBDocument:
    if not isinstance(payload, dict):
        raise KnowledgeBaseError(f"文档条目应为对象，实际为 {type(payload).__name__}")
    data = dict(payload)
    # 兼容旧知识库字段：content / metadata.source
    if "text" not in data and "content" in data:
        data["text"] = data.pop("content")
    metadata = data.pop("metadata", {}) or {}
    if "source" not in data and isinstance(metadata, dict):
        data["source"] = metadata.get("source", fallback_source)
    if "title" not in data:
        data["title"] = str(data.get("text", ""))[:40]
    return KBDocument(**data)


def _load_text(path: Path, *, chunk_chars: int) -> list[KBDocument]:
    raw = path.read_text(encoding="utf-8")
    title = path.stem
    heading = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
    if heading:
        title = heading.group(1).strip()

    documents: list[KBDocument] = []
    for index, chunk in enumerate(chunk_text(raw, max_chars=chunk_chars)):
        documents.append(
            KBDocument(
                title=f"{title} #{index + 1}" if index else title,
                text=chunk,
                source=path.name,
                language=_guess_language(chunk),
                tags=["chunked"],
            )
        )
    return documents


def chunk_text(text: str, *, max_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """按空行切段，再把小段落合并到 ``max_chars`` 以内。"""

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_long(paragraph, max_chars))
            continue
        if buffer and len(buffer) + len(paragraph) + 2 > max_chars:
            chunks.append(buffer)
            buffer = paragraph
        else:
            buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
    if buffer:
        chunks.append(buffer)
    return chunks


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    return [paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars)]


def _dedupe(documents: Sequence[KBDocument]) -> list[KBDocument]:
    seen: set[str] = set()
    unique: list[KBDocument] = []
    for document in documents:
        document.ensure_id()
        if document.id in seen:
            continue
        seen.add(document.id)
        unique.append(document)
    return unique


def _guess_language(text: str) -> str:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= max(1, len(text) // 20) else "en"


def iter_documents(documents: Iterable[KBDocument]) -> Iterable[dict]:
    for document in documents:
        yield document.model_dump()

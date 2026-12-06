"""指南 / 药品说明书 PDF 的页级导入。

设计目标不是“把 PDF 变成一段文本”，而是保留可核对的位置信息：

* 每一条 ``KBDocument`` 对应 PDF 的**一页内的一个 chunk**；
* ``page`` 是 PDF 物理页码（从 1 开始），``section`` 是最近的标题；
* ``doc_id`` / ``version`` / ``publisher`` / ``license`` 来自 manifest；
* 页眉页脚与孤立页码在切块前清掉，避免每页都重复进入检索。

版权边界：这里只提供本地导入工具。使用方必须自己确认 PDF 的授权，
不要把受版权保护的全文提交到公开仓库。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medvlm.rag.kb import KBDocument, chunk_text

DEFAULT_CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 20
RUNNING_LINE_MAX = 90
_ALLOWED_REVIEW = {"unreviewed", "reviewed", "deprecated"}
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:第?\s*\d+\s*页|page\s*\d+(?:\s*/\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-)\s*$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百]+[章节部分]"
    r"|[一二三四五六七八九十]+[、.．]"
    r"|[（(][一二三四五六七八九十]+[）)]"
    # 只把带编号分隔符的标题当标题；避免 "1 咯血" / "100 U/kg" 这类表头/数值行
    r"|\d+(?:\.\d+)+[、.．]?\s+\S"
    r"|\d+[、.．]\s*\S"
    r"|chapter\s+\d+"
    r")\s*",
    re.IGNORECASE,
)


class GuidelineError(ValueError):
    """manifest / PDF 导入错误。"""


@dataclass(frozen=True)
class GuidelineEntry:
    """manifest 中的一份指南/说明书。"""

    id: str
    title: str
    file: str
    publisher: str = ""
    published_at: str = ""
    version: str = ""
    url: str = ""
    license: str = ""
    review_status: str = "unreviewed"
    language: str = "zh"
    tags: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, line_no: int = 0) -> GuidelineEntry:
        if not isinstance(payload, dict):
            raise GuidelineError(f"manifest 第 {line_no} 行必须是对象")
        doc_id = str(payload.get("id") or "").strip()
        title = str(payload.get("title") or "").strip()
        file_name = str(payload.get("file") or "").strip()
        if not doc_id or not title or not file_name:
            raise GuidelineError(f"manifest 第 {line_no} 行需要 id/title/file")
        if not file_name.lower().endswith(".pdf"):
            raise GuidelineError(f"{doc_id}: 目前只支持 PDF（file={file_name!r}）")
        status = str(payload.get("review_status") or "unreviewed").strip().lower()
        if status not in _ALLOWED_REVIEW:
            raise GuidelineError(
                f"{doc_id}: review_status 必须是 {sorted(_ALLOWED_REVIEW)}，实际为 {status!r}"
            )
        tags = payload.get("tags") or []
        if not isinstance(tags, list):
            raise GuidelineError(f"{doc_id}: tags 必须是数组")
        return cls(
            id=doc_id,
            title=title,
            file=file_name,
            publisher=str(payload.get("publisher") or "").strip(),
            published_at=str(payload.get("published_at") or "").strip(),
            version=str(payload.get("version") or "").strip(),
            url=str(payload.get("url") or "").strip(),
            license=str(payload.get("license") or "").strip(),
            review_status=status,
            language=str(payload.get("language") or "zh").strip() or "zh",
            tags=tuple(str(item).strip() for item in tags if str(item).strip()),
        )


def load_manifest(path: str | Path) -> list[GuidelineEntry]:
    """读取 JSONL manifest；重复 id 直接报错。"""

    manifest_path = Path(path)
    if not manifest_path.exists():
        raise GuidelineError(f"manifest 不存在: {manifest_path}")
    entries: list[GuidelineEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GuidelineError(f"{manifest_path}:{line_no} 不是合法 JSON: {exc}") from exc
        entry = GuidelineEntry.from_dict(payload, line_no=line_no)
        if entry.id in seen:
            raise GuidelineError(f"{manifest_path}:{line_no} 重复 id: {entry.id}")
        seen.add(entry.id)
        entries.append(entry)
    if not entries:
        raise GuidelineError(f"manifest 为空: {manifest_path}")
    return entries


def _import_pymupdf():  # pragma: no cover - 依赖安装失败时由调用方处理
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise GuidelineError(
                "PDF 解析需要 PyMuPDF：pip install 'pymupdf>=1.24'"
            ) from exc
    return fitz


def extract_pdf_pages(path: str | Path) -> list[str]:
    """按 PDF 物理页码提取文本；不做 OCR（扫描件请先用 OCR 生成文本层）。"""

    fitz = _import_pymupdf()
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise GuidelineError(f"PDF 不存在: {pdf_path}")
    try:
        with fitz.open(str(pdf_path)) as document:
            return [(page.get_text("text") or "") for page in document]
    except Exception as exc:
        raise GuidelineError(f"无法解析 PDF {pdf_path.name}: {exc}") from exc


def clean_pages(pages: Sequence[str]) -> list[str]:
    """清掉跨页重复的页眉页脚与孤立页码，保留正文换行。"""

    raw_pages = [str(page or "").replace("\x00", "") for page in pages]
    if not raw_pages:
        return []
    threshold = max(2, int(len(raw_pages) * 0.6 + 0.999))
    candidates: Counter[str] = Counter()
    for page in raw_pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        # 短页（1–2 行）时首尾集合会重叠，必须先去重，否则整页都会被判成页眉
        edges = list(dict.fromkeys(lines[:2] + lines[-2:]))
        for line in edges:
            if 0 < len(line) <= RUNNING_LINE_MAX:
                candidates[line] += 1
    running = {line for line, count in candidates.items() if count >= threshold}

    cleaned: list[str] = []
    for page in raw_pages:
        kept: list[str] = []
        for line in page.splitlines():
            stripped = line.strip()
            if not stripped:
                kept.append("")
                continue
            if stripped in running or _PAGE_NUMBER_RE.match(stripped):
                continue
            kept.append(line.rstrip())
        text = "\n".join(kept)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        cleaned.append(text)
    return cleaned


def detect_section(text: str, previous: str = "") -> str:
    """返回本页最后一个短标题；没有标题时沿用上一页。"""

    section = previous
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) > 48 or len(candidate) < 2:
            continue
        if _HEADING_RE.match(candidate):
            # 取页内第一个标题，而不是最后一个：页面末尾的小节/表格标题
            # 往往只是局部标签，拿来当整页 section 会误导引用。
            return candidate
    return section


def build_guideline_documents(
    pages: Sequence[str],
    entry: GuidelineEntry,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
) -> list[KBDocument]:
    """把 PDF 页文本转成带页码/章节的 KBDocument 列表。"""

    if chunk_chars < 100:
        raise GuidelineError("chunk_chars 太小，至少 100")
    cleaned = clean_pages(pages)
    source = entry.publisher or Path(entry.file).name
    documents: list[KBDocument] = []
    section = ""
    for page_number, page_text in enumerate(cleaned, 1):
        if not page_text.strip():
            continue
        section = detect_section(page_text, section)
        for chunk_index, chunk in enumerate(chunk_text(page_text, max_chars=chunk_chars), 1):
            if len(chunk.strip()) < MIN_CHUNK_CHARS:
                continue
            documents.append(
                KBDocument(
                    id=f"guide:{entry.id}:p{page_number}:c{chunk_index}",
                    title=entry.title,
                    text=chunk,
                    source=source,
                    language=entry.language,
                    tags=["guideline", *entry.tags],
                    review_status=entry.review_status,
                    doc_id=entry.id,
                    page=page_number,
                    section=section,
                    publisher=entry.publisher,
                    published_at=entry.published_at,
                    version=entry.version,
                    license=entry.license,
                )
            )
    return documents


def resolve_pdf_path(entry: GuidelineEntry, docs_dir: str | Path) -> Path:
    base = Path(docs_dir).resolve()
    candidate = (base / entry.file).resolve()
    if candidate != base and base not in candidate.parents:
        raise GuidelineError(f"{entry.id}: file 不能跳出 docs_dir: {entry.file}")
    return candidate


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_kb(documents: Sequence[KBDocument], path: str | Path) -> None:
    """原子写入 JSONL，避免半截文件被索引。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for document in documents:
            fh.write(document.model_dump_json() + "\n")
    tmp.replace(target)


def ingest_manifest(
    manifest_path: str | Path,
    docs_dir: str | Path,
    output_path: str | Path,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    extractor: Callable[[str | Path], list[str]] | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """导入整个 manifest；返回逐文档报告并写 kb JSONL。"""

    manifest = Path(manifest_path)
    entries = load_manifest(manifest)
    base = Path(docs_dir)
    extract = extractor or extract_pdf_pages
    all_documents: list[KBDocument] = []
    report_entries: list[dict[str, Any]] = []
    missing: list[str] = []

    for entry in entries:
        path = resolve_pdf_path(entry, base)
        if not path.exists():
            missing.append(entry.id)
            report_entries.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "file": entry.file,
                    "status": "missing",
                    "pages": 0,
                    "chunks": 0,
                }
            )
            continue
        pages = extract(path)
        documents = build_guideline_documents(pages, entry, chunk_chars=chunk_chars)
        all_documents.extend(documents)
        report_entries.append(
            {
                "id": entry.id,
                "title": entry.title,
                "file": entry.file,
                "status": "ok" if documents else "empty",
                "pages": len(pages),
                "chunks": len(documents),
                "sha256": sha256_file(path),
                "review_status": entry.review_status,
            }
        )

    if not all_documents and not allow_empty:
        raise GuidelineError(
            "没有导入任何 chunk；检查 PDF 是否存在、是否有文本层，或加 --allow-empty"
        )
    write_kb(all_documents, output_path)
    return {
        "manifest": str(manifest),
        "docs_dir": str(base),
        "output": str(output_path),
        "documents": len(all_documents),
        "pages": sum(int(item["pages"]) for item in report_entries if item["status"] == "ok"),
        "entries": report_entries,
        "missing": missing,
        "unreviewed_chunks": sum(
            1 for document in all_documents if document.review_status != "reviewed"
        ),
    }


__all__ = [
    "DEFAULT_CHUNK_CHARS",
    "GuidelineEntry",
    "GuidelineError",
    "build_guideline_documents",
    "clean_pages",
    "detect_section",
    "extract_pdf_pages",
    "ingest_manifest",
    "load_manifest",
    "resolve_pdf_path",
    "sha256_file",
    "write_kb",
]

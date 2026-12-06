from __future__ import annotations

import json
from pathlib import Path

import pytest

from medvlm.clinic import _citation
from medvlm.guidelines import (
    GuidelineEntry,
    GuidelineError,
    build_guideline_documents,
    clean_pages,
    detect_section,
    ingest_manifest,
    load_manifest,
    resolve_pdf_path,
)
from medvlm.rag.kb import KBDocument, load_documents
from medvlm.rag.store import Hit


def test_clean_pages_removes_running_header_and_page_numbers() -> None:
    pages = [
        "某医院影像科指南\n第 1 页\n\n第一章 总则\n胸痛患者应先排除急危重症。\n- 1 -",
        "某医院影像科指南\n第 2 页\n\n1.1 肺栓塞\nCTPA 是首选检查。\n- 2 -",
    ]
    cleaned = clean_pages(pages)

    assert "某医院影像科指南" not in "\n".join(cleaned)
    assert "第 1 页" not in cleaned[0]
    assert "第一章 总则" in cleaned[0]
    assert "CTPA 是首选检查" in cleaned[1]


def test_detect_section_keeps_previous_when_page_has_no_heading() -> None:
    assert detect_section("第一章 总则\n正文") == "第一章 总则"
    assert detect_section("只有正文，没有标题。", "第一章 总则") == "第一章 总则"


def test_build_documents_keeps_page_and_section() -> None:
    entry = GuidelineEntry(
        id="demo-pe",
        title="肺栓塞影像指南",
        file="demo.pdf",
        publisher="示例出版社",
        version="2024",
        review_status="reviewed",
        tags=("呼吸",),
    )
    pages = [
        "第一章 肺栓塞\nCTPA 直接征象包括肺动脉内充盈缺损，可表现为完全或部分充盈缺损。",
        "第二章 随访\n抗凝治疗后 3 个月复查 CTPA，评估残余血栓与右心负荷。",
    ]
    documents = build_guideline_documents(pages, entry, chunk_chars=200)

    assert documents
    first = documents[0]
    assert first.id.startswith("guide:demo-pe:p1:c")
    assert first.page == 1
    assert first.doc_id == "demo-pe"
    assert first.version == "2024"
    assert first.review_status == "reviewed"
    assert "guideline" in first.tags
    assert documents[-1].page == 2


def test_citation_includes_page_and_version() -> None:
    document = KBDocument(
        id="guide:demo:p7:c1",
        title="示例指南",
        text="示例正文",
        source="示例出版社",
        doc_id="demo",
        page=7,
        section="第五章 随访",
        version="2024",
    )
    citation = _citation(Hit(document=document, score=0.9), 1)

    assert citation["page"] == 7
    assert citation["version"] == "2024"
    assert citation["section"] == "第五章 随访"
    assert citation["doc_id"] == "demo"


def test_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    line = {"id": "dup", "title": "重复", "file": "dup.pdf"}
    manifest.write_text(
        json.dumps(line, ensure_ascii=False) + "\n" + json.dumps(line, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(GuidelineError, match="重复 id"):
        load_manifest(manifest)


def test_manifest_path_cannot_escape_docs_dir(tmp_path: Path) -> None:
    entry = GuidelineEntry(id="bad", title="越界", file="../secret.pdf")

    with pytest.raises(GuidelineError, match="不能跳出"):
        resolve_pdf_path(entry, tmp_path)


def test_ingest_manifest_with_injected_extractor(tmp_path: Path) -> None:
    (tmp_path / "guide.pdf").write_bytes(b"%PDF-1.4\nplaceholder\n")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "demo",
                "title": "演示指南",
                "file": "guide.pdf",
                "publisher": "示例机构",
                "version": "v1",
                "review_status": "unreviewed",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "kb.jsonl"

    report = ingest_manifest(
        manifest,
        tmp_path,
        output,
        extractor=lambda _path: [
            "第一章 总则\n胸痛患者先排除急危重症，尤其是肺栓塞和主动脉夹层。",
            "第二章 处理\n按流程完成 CTPA 检查，并在报告中记录页码依据。",
        ],
    )

    documents = load_documents(output)
    assert report["documents"] == len(documents)
    assert report["entries"][0]["status"] == "ok"
    assert len(documents) >= 2
    assert {doc.page for doc in documents} == {1, 2}
    assert documents[0].source == "示例机构"


def test_actual_pdf_extraction_when_pymupdf_available(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "sample.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Chest pain guideline: exclude PE first.")
    document.save(pdf_path)
    document.close()

    from medvlm.guidelines import extract_pdf_pages

    pages = extract_pdf_pages(pdf_path)
    assert pages
    assert "Chest pain guideline" in pages[0]

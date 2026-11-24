from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from medvlm.rag.embeddings import HashingEmbedder, create_embedder
from medvlm.rag.kb import KBDocument, chunk_text, load_documents
from medvlm.rag.store import IndexMismatchError, VectorStore


@pytest.fixture()
def documents() -> list[KBDocument]:
    return [
        KBDocument(title="脑出血CT", text="急性脑出血在CT上呈高密度影。", tags=["脑部"]),
        KBDocument(title="肺炎CT", text="细菌性肺炎表现为实变和空气支气管征。", tags=["胸部"]),
        KBDocument(title="骨折X线", text="骨折可见骨皮质中断与骨折线。", tags=["骨关节"]),
    ]


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=256)


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dim=64)
    first = embedder.encode(["脑出血"])
    second = embedder.encode(["脑出血"])
    assert np.allclose(first, second)
    assert np.isclose(np.linalg.norm(first[0]), 1.0, atol=1e-5)
    assert embedder.dim == 64


def test_create_embedder_factory(monkeypatch):
    assert create_embedder("hashing", dim=32).dim == 32
    # 模拟未安装 sentence-transformers，避免真的去 import torch
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError):
        create_embedder("BAAI/bge-small-zh-v1.5")


def test_build_and_search(tmp_path: Path, documents, embedder):
    store = VectorStore.build(tmp_path / "idx", documents, embedder)
    hits = store.search(embedder.encode(["脑出血"])[0], top_k=2, min_score=0.0)
    assert hits
    assert hits[0].document.title == "脑出血CT"
    assert 0.0 <= hits[0].score <= 1.0


def test_persistence_roundtrip(tmp_path: Path, documents, embedder):
    index_dir = tmp_path / "idx"
    VectorStore.build(index_dir, documents, embedder)
    loaded = VectorStore.load(index_dir)
    assert loaded.stats()["documents"] == 3
    query = embedder.encode(["肺炎"])[0]
    hits = loaded.search(query, top_k=1)
    assert hits[0].document.title == "肺炎CT"


def test_add_is_idempotent(tmp_path: Path, documents, embedder):
    store = VectorStore.build(tmp_path / "idx", documents, embedder)
    added = store.add(documents, embedder)
    assert added == 0


def test_add_new_document_increments(tmp_path: Path, documents, embedder):
    store = VectorStore.build(tmp_path / "idx", documents, embedder)
    added = store.add([KBDocument(title="气胸", text="胸膜线外肺纹理消失。")], embedder)
    assert added == 1
    store.save()
    assert VectorStore.load(tmp_path / "idx").stats()["documents"] == 4


def test_dimension_mismatch_raises(tmp_path: Path, documents):
    store = VectorStore.build(tmp_path / "idx", documents, HashingEmbedder(dim=128))
    with pytest.raises(IndexMismatchError):
        store.add(documents, HashingEmbedder(dim=64))


def test_manifest_mismatch_raises(tmp_path: Path, documents, embedder):
    index_dir = tmp_path / "idx"
    VectorStore.build(index_dir, documents, embedder)
    # 删除一条向量：模拟索引文件被外部改动
    vectors = np.load(index_dir / "vectors.npy")
    np.save(index_dir / "vectors.npy", vectors[:-1])
    with pytest.raises(IndexMismatchError):
        VectorStore.load(index_dir)


def test_search_on_empty_store_returns_empty(tmp_path: Path, embedder):
    store = VectorStore(tmp_path / "empty", dim=embedder.dim, embedder_name=embedder.name)
    assert store.search(embedder.encode(["脑"])[0]) == []


def test_stale_tokenizer_version_requires_rebuild(tmp_path: Path, documents, embedder):
    import json

    index_dir = tmp_path / "idx"
    VectorStore.build(index_dir, documents, embedder)
    manifest_path = index_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tokenizer"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="分词器"):
        VectorStore.load(index_dir)


def test_min_score_filters(tmp_path: Path, documents, embedder):
    store = VectorStore.build(tmp_path / "idx", documents, embedder)
    query = embedder.encode(["完全不相关的内容xyz"])[0]
    assert store.search(query, top_k=3, min_score=0.99) == []


def test_chunk_text_splits_long_paragraphs():
    chunks = chunk_text("甲" * 2500, max_chars=800)
    assert len(chunks) == 4
    assert all(len(chunk) <= 800 for chunk in chunks)


def test_load_documents_from_markdown(tmp_path: Path):
    path = tmp_path / "notes.md"
    path.write_text("# 影像笔记\n\n第一段内容足够长以通过过滤。\n\n第二段内容。", encoding="utf-8")
    documents = load_documents(path)
    assert documents
    assert documents[0].source == "notes.md"


def test_load_documents_legacy_schema(tmp_path: Path):
    import json

    path = tmp_path / "kb.json"
    path.write_text(
        json.dumps([{"content": "旧格式内容", "metadata": {"source": "旧版"}}], ensure_ascii=False),
        encoding="utf-8",
    )
    documents = load_documents(path)
    assert documents[0].text == "旧格式内容"
    assert documents[0].source == "旧版"


def test_load_documents_rejects_unknown_format(tmp_path: Path):
    path = tmp_path / "kb.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        load_documents(path)

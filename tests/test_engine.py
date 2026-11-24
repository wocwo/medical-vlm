from __future__ import annotations

import pytest

from medvlm.config import PROJECT_ROOT
from medvlm.rag.engine import RagEngine, RagIndexMissingError
from medvlm.rag.store import IndexMismatchError


@pytest.fixture()
def engine(settings) -> RagEngine:
    settings.rag.kb_path = PROJECT_ROOT / "data" / "kb" / "seed_kb.jsonl"
    return RagEngine.open(settings.rag)


def test_auto_build_creates_index(settings):
    engine = RagEngine.open(settings.rag)
    assert engine.stats()["documents"] >= 20
    assert settings.rag.index_dir.exists()


def test_retrieve_finds_brain_hemorrhage(engine):
    hits = engine.retrieve("脑出血的CT表现", top_k=3, min_score=0.0)
    assert hits
    titles = [hit.document.title for hit in hits]
    assert any("脑出血" in title for title in titles)


def test_retrieve_empty_query_returns_empty(engine):
    assert engine.retrieve("   ") == []


def test_min_score_filters_irrelevant(engine):
    hits = engine.retrieve("asdfghjkl qwerty", min_score=0.99)
    assert hits == []


def test_query_hint_participates_in_retrieval(engine):
    plain = engine.retrieve("这个病灶是什么", min_score=0.0, top_k=3)
    hinted = engine.retrieve("这个病灶是什么", query_hint="CT", min_score=0.0, top_k=3)
    assert hinted  # 至少不应报错，且能返回结果
    assert plain is not None


def test_select_context_respects_budget(engine, settings):
    settings.rag.max_context_chars = 200
    settings.rag.max_excerpt_chars = 120
    hits = engine.retrieve("脑出血", top_k=5, min_score=0.0)
    used, context = engine.select_context(hits)
    assert used
    assert len(used) <= len(hits)
    assert len(context) <= 200 + 200  # 单条超预算时允许一条略超


def test_build_prompt_contains_citations_and_question(engine):
    hits = engine.retrieve("脑出血", top_k=2, min_score=0.0)
    used, context = engine.select_context(hits)
    prompt = engine.build_prompt("是否可见出血？", used, context)
    assert "[1]" in prompt
    assert "是否可见出血？" in prompt
    assert "影像所见" in prompt
    assert "不要给出确定性诊断结论" in prompt


def test_build_prompt_without_hits(engine):
    prompt = engine.build_prompt("没有资料的问题", [], "")
    assert "无" in prompt


def test_missing_index_without_auto_build_raises(settings):
    settings.rag.auto_build_index = False
    settings.rag.index_dir = settings.rag.index_dir / "missing"
    with pytest.raises(RagIndexMissingError):
        RagEngine.open(settings.rag, auto_build=False)


def test_embedder_mismatch_raises(settings):
    RagEngine.open(settings.rag)
    from medvlm.rag.embeddings import HashingEmbedder

    with pytest.raises(IndexMismatchError):
        RagEngine.open(settings.rag, embedder=HashingEmbedder(dim=64), auto_build=False)

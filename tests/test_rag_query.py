from types import SimpleNamespace

from medvlm.rag.query import expand_query, lexical_overlap, rerank_hits


def _hit(text: str, score: float):
    document = SimpleNamespace(title="doc", text=text, section="", page=1)
    return SimpleNamespace(document=document, score=score)


def test_expand_query_adds_domain_synonyms_once() -> None:
    expanded = expand_query("肺栓塞 CTPA")
    assert "PE" in expanded
    assert "pulmonary embolism" in expanded
    assert expand_query("普通问题") == "普通问题"
    twice = expand_query(expanded)
    assert twice.count("pulmonary embolism") == 1


def test_lexical_overlap_and_rerank_prefer_matching_document() -> None:
    query = "肺栓塞 CTPA 直接征象"
    weak = _hit("肺炎的影像表现", 0.8)
    strong = _hit("肺栓塞 CTPA 直接征象：充盈缺损", 0.7)
    assert lexical_overlap(query, strong.document.text) > lexical_overlap(
        query, weak.document.text
    )
    ranked = rerank_hits(query, [weak, strong], top_k=2)
    assert ranked[0] is strong
    assert len(rerank_hits(query, [weak, strong], top_k=1)) == 1
    assert rerank_hits("", [weak, strong]) == [weak, strong]

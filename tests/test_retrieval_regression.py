"""检索分词与排序的回归测试（对应 0.2.1 修的两个分词 bug）。"""

from __future__ import annotations

from medvlm.rag.embeddings import informative_tokens


def test_punctuation_breaks_bigram():
    tokens = informative_tokens("出血，征象")
    assert "b:血征" not in tokens
    assert "b:出血" in tokens
    assert "b:征象" not in tokens  # 套话本身也在停用表里


def test_stopword_chars_do_not_form_bigrams():
    tokens = informative_tokens("有出血")
    assert "b:有出" not in tokens
    assert "b:出血" in tokens
    assert "c:有" not in tokens


def test_ascii_words_break_cjk_adjacency():
    tokens = informative_tokens("头颅CT出血")
    assert "b:颅c" not in tokens
    assert "b:出血" in tokens


def test_long_noisy_query_ranks_expected_document(settings):
    from medvlm.rag.engine import RagEngine

    engine = RagEngine.open(settings.rag)
    hits = engine.retrieve("这张头颅 CT 上有没有出血征象？请说明依据。", top_k=3)
    assert hits
    assert hits[0].document.id == "kb-brain-ich"


def test_irrelevant_query_returns_nothing(settings):
    from medvlm.rag.engine import RagEngine

    engine = RagEngine.open(settings.rag)
    assert engine.retrieve("今天南京天气怎么样", top_k=3) == []


def test_retrieval_eval_set_top1(settings):
    """小型检索评测：确保这次修分词没有把已有的排序搞坏。"""

    from medvlm.rag.engine import RagEngine

    engine = RagEngine.open(settings.rag)
    cases = {
        "脑出血的CT表现": "kb-brain-ich",
        "肺结节恶性概率": "kb-lung-nodule",
        "肝血管瘤增强特点": "kb-liver-hemangioma",
        "肠梗阻CT": "kb-bowel-obstruction",
        "甲状腺结节分级": "kb-thyroid-tirads",
        "主动脉夹层": "kb-aortic-dissection",
        "半月板撕裂MRI": "kb-meniscus",
        "气胸影像表现": "kb-lung-pneumothorax",
        "胆囊结石超声": "kb-gallstone",
        "脑梗死分期": "kb-brain-infarct",
    }
    for query, expected in cases.items():
        hits = engine.retrieve(query, top_k=1)
        assert hits, f"{query} 没有检索结果"
        assert hits[0].document.id == expected, f"{query} -> {hits[0].document.id}"

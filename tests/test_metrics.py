from __future__ import annotations

import pytest

from medvlm.evaluate.metrics import (
    batch_evaluate,
    entity_recall,
    evaluate_report,
    extract_entities,
    rouge_l,
    sentence_bleu,
    tokenize,
)


def test_tokenize_chinese_is_not_empty():
    tokens = tokenize("脑出血CT表现")
    assert tokens == ["脑", "出", "血", "ct", "表", "现"]


def test_bleu_identical_is_one():
    text = "右侧基底节区可见高密度影，考虑脑出血。"
    assert sentence_bleu(text, text) == pytest.approx(1.0, abs=1e-3)


def test_bleu_chinese_similar_is_nonzero():
    hypothesis = "右侧基底节区可见高密度影，考虑脑出血。"
    reference = "右侧基底节区高密度影，符合脑出血表现。"
    score = sentence_bleu(hypothesis, reference)
    # 原实现用 split() 分词，这里会恒为 0
    assert 0 < score < 1


def test_bleu_unrelated_is_low():
    assert sentence_bleu("今天天气很好", "右侧基底节区可见高密度影") < 0.1


def test_rouge_l_identical_and_partial():
    text = "双肺纹理增粗，未见明确实变。"
    assert rouge_l(text, text) == pytest.approx(1.0)
    assert 0 < rouge_l("双肺纹理增粗", text) < 1


def test_negation_is_not_counted_as_finding():
    positive = extract_entities("可见出血灶")
    negative = extract_entities("未见出血灶")
    assert "出血" in positive["findings"]
    assert "出血" not in negative["findings"]


def test_entity_recall_counts_disease():
    scores = entity_recall("考虑脑出血可能", "脑出血")
    assert scores["disease_recall"] == 1.0


def test_entity_recall_penalises_negated_reference_term():
    scores = entity_recall("未见脑出血", "脑出血")
    assert scores["disease_recall"] == 0.0


def test_evaluate_report_has_expected_keys():
    metrics = evaluate_report("脑出血", "脑出血")
    for key in ("bleu", "rouge_l", "findings_recall", "disease_recall", "entity_recall_macro"):
        assert key in metrics


def test_batch_evaluate_rejects_length_mismatch():
    with pytest.raises(ValueError):
        batch_evaluate(["a"], ["a", "b"])


def test_batch_evaluate_averages():
    metrics = batch_evaluate(["脑出血", "肺炎"], ["脑出血", "肺炎"])
    assert metrics["bleu"] == pytest.approx(1.0)

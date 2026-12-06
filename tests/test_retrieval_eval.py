from types import SimpleNamespace

import pytest

from medvlm.evaluation import evaluate_retrieval, load_retrieval_cases


class FakeRetriever:
    def __init__(self, ids_by_query):
        self.ids_by_query = ids_by_query
        self.calls = []

    def retrieve(self, query, *, top_k=4):
        self.calls.append((query, top_k))
        ids = self.ids_by_query.get(query, [])
        return [SimpleNamespace(document=SimpleNamespace(id=item)) for item in ids]


def test_load_cases_and_metrics():
    cases = [
        {"id": "a", "query": "q1", "expected_ids": ["x"]},
        {"id": "b", "query": "q2", "expected_ids": ["y"]},
    ]
    engine = FakeRetriever({"q1": ["x", "z"], "q2": ["a", "b", "y"]})
    report = evaluate_retrieval(cases, engine, top_k=4)
    assert report["summary"]["count"] == 2
    assert report["summary"]["hit_at_1"] == 0.5
    assert report["summary"]["hit_at_3"] == 1.0
    assert report["summary"]["hit_at_4"] == 1.0
    assert report["summary"]["mrr"] == pytest.approx((1 + 1 / 3) / 2, abs=1e-4)
    assert report["cases"][1]["rank"] == 3


def test_bad_cases_file(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id":"a","query":"","expected_ids":[]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_retrieval_cases(path)

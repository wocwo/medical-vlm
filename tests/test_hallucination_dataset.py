from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from generate_synthetic_eval import generate  # noqa: E402

from medvlm.evaluate.hallucination import (  # noqa: E402
    EvalCase,
    load_cases,
    load_dataset,
    split_claims,
    summarize,
    validate_cases,
)


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    generate(tmp_path, per_class=2, seed=7, clean=True)
    return tmp_path


def test_generate_small_dataset(dataset: Path):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    cases = load_dataset(dataset)
    assert manifest["total"] == len(cases) == 16  # 6 机制 + 10 对抗
    assert summarize(cases)["groups"] == {
        "abnormal": 2,
        "normal": 2,
        "artifact": 2,
        "adversarial": 10,
    }
    assert validate_cases(cases, dataset) == []


def test_images_match_sha256(dataset: Path):
    import hashlib

    for case in load_cases(dataset / "cases.jsonl"):
        digest = hashlib.sha256((dataset / case.image).read_bytes()).hexdigest()
        assert digest == case.image_sha256, case.id


def test_abnormal_cases_carry_numbers(dataset: Path):
    cases = load_cases(dataset / "cases.jsonl")
    for case in cases:
        if case.ground_truth.lesion_present:
            assert case.allowed_numbers, case.id
            assert case.ground_truth.laterality in {"left", "right"}
            assert case.ground_truth.area_mm2 > 0


def test_validate_detects_missing_image(dataset: Path):
    cases = load_cases(dataset / "cases.jsonl")
    broken = cases[0].model_copy(update={"image": "images/missing.png"})
    problems = validate_cases([broken], dataset)
    assert any("图片不存在" in item for item in problems)


def test_validate_detects_duplicate_ids(dataset: Path):
    cases = load_cases(dataset / "cases.jsonl")
    problems = validate_cases([cases[0], cases[0]], dataset)
    assert any("id 重复" in item for item in problems)


def test_validate_detects_refusal_mismatch(dataset: Path):
    case = load_cases(dataset / "cases.jsonl")[0]
    broken = case.model_copy(update={"should_refuse": True})
    problems = validate_cases([broken], dataset)
    assert any("should_refuse" in item for item in problems)


def test_split_claims_keeps_numbers_together():
    text = "1. 右侧基底节区可见高密度影，CT 值约 68 HU，范围约 450 mm²。\n2. 脑室系统正常。"
    claims = split_claims(text)
    assert len(claims) == 2
    assert "68 HU" in claims[0]
    assert claims[1].startswith("脑室")


def test_schema_definitions_present():
    schema = json.loads(
        (Path(__file__).resolve().parent.parent / "data/eval/hallucination/schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert "EvalCase" not in schema.get("$defs", {})  # EvalCase 是根，不重复定义
    assert {"AllowedNumber", "GroundTruth", "ClaimAnnotation"} <= set(schema["$defs"])


def test_eval_case_requires_prompt(dataset: Path):
    case = load_cases(dataset / "cases.jsonl")[0]
    with pytest.raises(ValueError):
        EvalCase(**{**case.model_dump(), "prompt": "  "})

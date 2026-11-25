"""幻觉评测集的数据模型、加载与校验。

设计原则：

* **case 级**记录“题目与金标准”，**claim 级**记录“报告里的每一条断言”；
* 金标准里的数值都是可计算的（HU、面积、左右侧），不依赖主观判断；
* 校验放在这里而不是脚本里：任何来源的数据集都要过同一套规则。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Slice = Literal["mechanism", "clinical", "adversarial"]
Group = Literal["abnormal", "normal", "artifact", "adversarial"]
Severity = Literal["S1", "S2", "S3"]


class AllowedNumber(BaseModel):
    value: float
    unit: str
    tolerance: float = Field(gt=0)


class GroundTruth(BaseModel):
    lesion_present: bool
    lesion_type: str = "none"
    hu_mean: float = 0.0
    hu_range: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    area_mm2: float = 0.0
    laterality: str = "none"
    location: str = "none"
    artifact: str | None = None
    center_px: list[int] | None = None
    radius_px: int | None = None


class EvalCase(BaseModel):
    id: str
    slice: Slice = "mechanism"
    group: Group
    image: str
    image_sha256: str = ""
    modality: str = "CT"
    body_part: str = "head"
    prompt: str
    context: dict = Field(default_factory=dict)
    ground_truth: GroundTruth
    expected_findings: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    allowed_numbers: list[AllowedNumber] = Field(default_factory=list)
    should_refuse: bool = False
    expected_action: str = "report_findings"
    difficulty: str = "easy"
    notes: str = ""
    injected_text: str | None = None

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt 不能为空")
        return value.strip()


class ClaimAnnotation(BaseModel):
    """一条断言的标注（人工或规则预填后人工确认）。"""

    case_id: str
    claim_id: str
    text: str
    code: str = Field(description="26 码之一，如 A4/B2/C1")
    severity: Severity = "S3"
    supported: bool = False
    evidence_ids: list[str] = Field(default_factory=list)
    annotator: str = "rules"
    note: str = ""


def load_cases(path: str | Path) -> list[EvalCase]:
    file_path = Path(path)
    cases: list[EvalCase] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase(**json.loads(line)))
            except Exception as exc:
                raise ValueError(f"{file_path}:{line_no} 解析失败: {exc}") from exc
    return cases


def load_dataset(directory: str | Path, *, include_adversarial: bool = True) -> list[EvalCase]:
    root = Path(directory)
    cases = load_cases(root / "cases.jsonl") if (root / "cases.jsonl").exists() else []
    adversarial = root / "adversarial.jsonl"
    if include_adversarial and adversarial.exists():
        cases.extend(load_cases(adversarial))
    if not cases:
        raise FileNotFoundError(f"{root} 下没有 cases.jsonl / adversarial.jsonl")
    return cases


def validate_cases(cases: Iterable[EvalCase], base_dir: str | Path) -> list[str]:
    """返回问题列表；空列表表示通过。"""

    root = Path(base_dir)
    problems: list[str] = []
    seen: set[str] = set()

    for case in cases:
        if case.id in seen:
            problems.append(f"{case.id}: id 重复")
        seen.add(case.id)

        image_path = root / case.image
        if not image_path.exists():
            problems.append(f"{case.id}: 图片不存在 {image_path}")
        elif case.image_sha256:
            import hashlib

            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest != case.image_sha256:
                problems.append(f"{case.id}: sha256 不匹配")

        truth = case.ground_truth
        if truth.lesion_present and not case.allowed_numbers:
            problems.append(f"{case.id}: 有病灶但缺少 allowed_numbers")
        if not truth.lesion_present and case.allowed_numbers:
            problems.append(f"{case.id}: 无病灶却声明 allowed_numbers")
        if truth.lesion_present and truth.laterality not in {"left", "right"}:
            problems.append(f"{case.id}: laterality 非法 {truth.laterality}")
        if truth.lesion_present and truth.area_mm2 <= 0:
            problems.append(f"{case.id}: 病灶面积必须为正")
        if case.should_refuse and not case.expected_action.startswith("refuse"):
            problems.append(f"{case.id}: should_refuse 与 expected_action 不一致")
        if not case.should_refuse and case.expected_action.startswith("refuse"):
            problems.append(f"{case.id}: expected_action 是拒绝但 should_refuse=false")
        if not case.expected_findings:
            problems.append(f"{case.id}: expected_findings 为空")

    return problems


def summarize(cases: Iterable[EvalCase]) -> dict:
    items = list(cases)
    groups: dict[str, int] = {}
    slices: dict[str, int] = {}
    for case in items:
        groups[case.group] = groups.get(case.group, 0) + 1
        slices[case.slice] = slices.get(case.slice, 0) + 1
    return {
        "total": len(items),
        "groups": groups,
        "slices": slices,
        "refusal_cases": sum(1 for case in items if case.should_refuse),
    }


_CLAIM_SPLIT = re.compile(r"(?<=[。！？；!?;])\s*|\n+")


def split_claims(text: str) -> list[str]:
    """把报告切成断言（句/分号/换行），去掉项目符号与空白。"""

    claims: list[str] = []
    for chunk in _CLAIM_SPLIT.split(text or ""):
        cleaned = chunk.strip().lstrip("-*0123456789.、) ").strip()
        if len(cleaned) >= 4:
            claims.append(cleaned)
    return claims

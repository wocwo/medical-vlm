from __future__ import annotations

import json
import sys
from pathlib import Path

from medvlm.config import Settings
from medvlm.tools.imaging import RoiStat
from medvlm.verify import build_safe_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from replay_batch import load_facts, replay_batch  # noqa: E402

HIGH_FACTS = [
    RoiStat("r1c1", mean_hu=62.0, p95_hu=78.0, max_hu=82.0, high_area_mm2=210.0)
]

_DISCLAIMER = Settings().safety.disclaimer


def _settings() -> Settings:
    settings = Settings()
    settings.model.backend = "mock"
    return settings


def _write_case(root: Path, case_id: str, report: str) -> None:
    payload = {
        "request_id": case_id,
        "report": report,
        "facts": [
            {
                "key": "measure",
                "data": {
                    "rois": [
                        {
                            "roi": fact.roi_id,
                            "mean_hu": fact.mean_hu,
                            "p95_hu": fact.p95_hu,
                            "max_hu": fact.max_hu,
                            "high_area_mm2": fact.high_area_mm2,
                        }
                        for fact in HIGH_FACTS
                    ]
                },
            }
        ],
    }
    case_dir = root / case_id
    case_dir.mkdir(parents=True)
    (case_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def test_load_facts_reads_measure_rois(tmp_path: Path):
    _write_case(tmp_path, "case-1", build_safe_report(HIGH_FACTS, ""))
    payload = json.loads((tmp_path / "case-1" / "result.json").read_text(encoding="utf-8"))
    facts = load_facts(payload)
    assert [fact.roi_id for fact in facts] == ["r1c1"]
    assert facts[0].max_hu == 82.0


def test_replay_repairs_leaked_commentary(tmp_path: Path):
    clean = build_safe_report(HIGH_FACTS, "", disclaimer=_DISCLAIMER)
    leaked = clean.replace(
        "### 建议",
        "### 鉴别诊断\n- 测量提示存在高密度区，与“未见”的表述不一致，请复核。\n### 建议",
    )
    _write_case(tmp_path, "case-leak", leaked)
    rows = replay_batch(tmp_path, _settings())
    assert len(rows) == 1
    # repair 先删过程语言，verify 才能在文本层过关
    assert rows[0]["changed"] is True
    assert rows[0]["hygiene"] == "pass"
    assert rows[0]["passed"] is True


def test_replay_clean_safe_report_passes(tmp_path: Path):
    _write_case(tmp_path, "case-clean", build_safe_report(HIGH_FACTS, "", disclaimer=_DISCLAIMER))
    rows = replay_batch(tmp_path, _settings())
    assert rows[0]["hygiene"] == "pass"
    assert rows[0]["blocking"] == []
    assert rows[0]["passed"] is True

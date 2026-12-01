from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from medvlm.training.iu_xray import (
    IuXraySample,
    build_samples,
    clean_text,
    format_report,
    split_samples,
    write_dataset,
)


def _write_metadata(root: Path, reports: list[dict[str, str]], projections: list[dict[str, str]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, rows in (("indiana_reports.csv", reports), ("indiana_projections.csv", projections)):
        with (root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _report(uid: str, findings: str, impression: str) -> dict[str, str]:
    return {
        "uid": uid,
        "MeSH": "",
        "Problems": "",
        "image": "Xray Chest PA and Lateral",
        "indication": "",
        "comparison": "",
        "findings": findings,
        "impression": impression,
    }


def _projection(uid: str, filename: str, projection: str) -> dict[str, str]:
    return {"uid": uid, "filename": filename, "projection": projection}


def test_clean_text_removes_deid_placeholder_and_whitespace() -> None:
    assert clean_text("  There are no XXXX of a pleural effusion.  ") == (
        "There are no [REDACTED] of a pleural effusion."
    )
    assert clean_text(None) == ""


def test_format_report_omits_empty_sections() -> None:
    assert format_report("normal", "") == "Findings:\nnormal"
    assert format_report("", "normal") == "Impression:\nnormal"
    assert format_report("", "") == ""


def test_build_samples_prefers_frontal_and_skips_missing(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    _write_metadata(
        meta,
        [
            _report("1", "normal", "normal"),
            _report("2", "effusion", "effusion"),
            _report("3", "", ""),
        ],
        [
            _projection("1", "1_lateral.png", "Lateral"),
            _projection("1", "1_frontal.png", "Frontal"),
            _projection("2", "2_frontal.png", "Frontal"),
        ],
    )
    image_root = meta / "images" / "images_normalized"
    image_root.mkdir(parents=True)
    for name in ("1_lateral.png", "1_frontal.png", "2_frontal.png"):
        (image_root / name).write_bytes(b"png")

    samples = build_samples(meta, image_root=image_root)
    assert [sample.uid for sample in samples] == ["1", "2"]
    assert samples[0].image.name == "1_frontal.png"
    assert samples[0].projection == "Frontal"
    assert "Findings" in samples[0].report
    assert "Impression" in samples[0].report


def test_split_samples_is_deterministic_and_disjoint() -> None:
    samples = [
        IuXraySample(
            uid=str(index),
            image=Path(f"{index}.png"),
            findings="f",
            impression="i",
            report="f",
            projection="Frontal",
        )
        for index in range(20)
    ]
    first = split_samples(samples, seed=7)
    second = split_samples(samples, seed=7)
    assert {key: [item.uid for item in value] for key, value in first.items()} == {
        key: [item.uid for item in value] for key, value in second.items()
    }
    all_ids = [item.uid for part in first.values() for item in part]
    assert len(all_ids) == 20
    assert len(set(all_ids)) == 20
    assert len(first["train"]) == 16
    assert len(first["val"]) == 2
    assert len(first["test"]) == 2


def test_write_dataset_records_study_level_split_and_counts(tmp_path: Path) -> None:
    samples = [
        IuXraySample(
            uid=str(index),
            image=tmp_path / f"{index}.png",
            findings="normal",
            impression="normal",
            report="Findings:\nnormal",
            projection="Frontal",
        )
        for index in range(10)
    ]
    manifest = write_dataset(samples, tmp_path / "out", seed=1)
    assert manifest["split"].startswith("study-level")
    assert manifest["counts"] == {"train": 8, "val": 1, "test": 1}
    assert len(manifest["missing_images"]) == 10
    record = json.loads((tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["messages"][0]["content"].startswith("<image>")
    assert record["answer"] == "Findings:\nnormal"
    info = json.loads((tmp_path / "out" / "dataset_info.json").read_text(encoding="utf-8"))
    assert info["medvlm_iu_train"]["formatting"] == "sharegpt"


def test_split_rejects_invalid_ratios() -> None:
    with pytest.raises(ValueError):
        split_samples([], val_ratio=0.6, test_ratio=0.5)

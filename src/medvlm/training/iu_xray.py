"""Reproducible IU X-Ray (Open-i) data preparation.

The public metadata does not expose a patient identifier: ``uid`` identifies a
study, and the image filename is derived from it.  We therefore split by
``uid`` (study-level), *not* by patient.  The limitation is written into the
manifest so a downstream experiment does not accidentally claim a
patient-level split.

Expected layout::

    <meta-dir>/
        indiana_reports.csv
        indiana_projections.csv
        images/images_normalized/*.png

The Kaggle mirror is the easiest way to get the PNG files, but the downloader
also works with an existing image directory.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

PROMPT = (
    "Generate a radiology report for this chest radiograph. "
    "Use two sections: Findings and Impression."
)
DATASET_REF = "raddar/chest-xrays-indiana-university"
IMAGE_SUBDIR = Path("images") / "images_normalized"
TEXT_PLACEHOLDER = "[REDACTED]"


@dataclass(frozen=True)
class IuXraySample:
    """One frontal chest X-ray and its paired report."""

    uid: str
    image: Path
    findings: str
    impression: str
    report: str
    projection: str

    @property
    def prompt(self) -> str:
        return PROMPT

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "user", "content": f"<image>\n{self.prompt}"},
            {"role": "assistant", "content": self.report},
        ]

    def as_record(self) -> dict[str, object]:
        return {
            "id": f"iu_{self.uid}",
            "uid": self.uid,
            "image": str(self.image),
            "images": [str(self.image)],
            "prompt": self.prompt,
            "answer": self.report,
            "messages": self.messages(),
        }


def clean_text(value: str | None) -> str:
    """Normalise a report field while keeping the clinical wording.

    IU X-Ray uses ``XXXX`` for de-identified spans.  Leaving it as a literal
    token encourages the model to copy it, so replace it with a neutral marker
    and collapse whitespace.  We deliberately do not lowercase the report:
    casing and sentence boundaries are useful supervision for a report model.
    """

    if not value:
        return ""
    text = str(value).replace("\r", "\n").replace("\t", " ")
    text = text.replace("XXXX", TEXT_PLACEHOLDER)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def format_report(findings: str, impression: str) -> str:
    blocks: list[str] = []
    if findings:
        blocks.append(f"Findings:\n{findings}")
    if impression:
        blocks.append(f"Impression:\n{impression}")
    return "\n\n".join(blocks)


def load_metadata(meta_dir: str | Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Load the report and projection CSVs keyed by ``uid``.

    The Kaggle metadata is UTF-8; some mirrors are Latin-1.  Try UTF-8 first
    and fall back to Latin-1 so a re-encoded CSV does not break the pipeline.
    """

    meta_dir = Path(meta_dir)
    reports_path = meta_dir / "indiana_reports.csv"
    projections_path = meta_dir / "indiana_projections.csv"
    for path in (reports_path, projections_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少 IU X-Ray 元数据: {path}")

    reports = _read_csv(reports_path)
    projections = _read_csv(projections_path)
    reports_by_uid: dict[str, dict[str, str]] = {}
    for row in reports:
        uid = (row.get("uid") or "").strip()
        if uid:
            reports_by_uid.setdefault(uid, row)

    projections_by_uid: dict[str, dict[str, str]] = {}
    for row in projections:
        uid = (row.get("uid") or "").strip()
        filename = (row.get("filename") or "").strip()
        if not uid or not filename:
            continue
        current = projections_by_uid.get(uid)
        # Prefer a frontal image; otherwise keep the first available image.
        if current is None or (
            row.get("projection", "").strip().lower() == "frontal"
            and current.get("projection", "").strip().lower() != "frontal"
        ):
            projections_by_uid[uid] = row
    return reports_by_uid, projections_by_uid


def build_samples(
    meta_dir: str | Path,
    *,
    image_root: str | Path | None = None,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[IuXraySample]:
    """Join reports to frontal images and return a deterministic sample list."""

    meta_dir = Path(meta_dir)
    image_root = Path(image_root) if image_root else meta_dir / IMAGE_SUBDIR
    reports, projections = load_metadata(meta_dir)

    samples: list[IuXraySample] = []
    skipped_no_image = 0
    skipped_empty_report = 0
    for uid in sorted(reports, key=_uid_key):
        projection = projections.get(uid)
        if projection is None:
            skipped_no_image += 1
            continue
        findings = clean_text(reports[uid].get("findings"))
        impression = clean_text(reports[uid].get("impression"))
        report = format_report(findings, impression)
        if not report:
            skipped_empty_report += 1
            continue
        filename = projection["filename"]
        image = image_root / filename
        samples.append(
            IuXraySample(
                uid=uid,
                image=image,
                findings=findings,
                impression=impression,
                report=report,
                projection=projection.get("projection", ""),
            )
        )

    if max_samples is not None and max_samples > 0 and len(samples) > max_samples:
        rng = random.Random(seed)
        samples = rng.sample(samples, max_samples)
        samples.sort(key=lambda item: _uid_key(item.uid))

    if not samples:
        raise SystemExit(
            "没有可用的 IU X-Ray 样本："
            f"缺少图像 {skipped_no_image}，空报告 {skipped_empty_report}"
        )
    return samples


def split_samples(
    samples: list[IuXraySample],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[IuXraySample]]:
    """Split by study ``uid``.

    There is no patient ID in the public metadata.  This is intentionally a
    study-level split; the manifest records that limitation.  Keeping the
    split deterministic makes the smoke run reproducible.
    """

    if not 0 <= val_ratio < 1 or not 0 <= test_ratio < 1:
        raise ValueError("val_ratio/test_ratio 必须在 [0, 1) 内")
    if val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio 必须小于 1")
    if not samples:
        return {"train": [], "val": [], "test": []}

    ordered = sorted(samples, key=lambda item: _uid_key(item.uid))
    random.Random(seed).shuffle(ordered)
    total = len(ordered)
    n_test = max(1, round(total * test_ratio)) if total >= 10 and test_ratio > 0 else 0
    n_val = max(1, round(total * val_ratio)) if total >= 10 and val_ratio > 0 else 0
    # For small smoke sets, keep at least one training example.
    while n_test + n_val >= total and (n_test or n_val):
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    test = ordered[:n_test]
    val = ordered[n_test : n_test + n_val]
    train = ordered[n_test + n_val :]
    return {"train": train, "val": val, "test": test}


def write_dataset(
    samples: list[IuXraySample],
    out_dir: str | Path,
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    meta_dir: str | Path | None = None,
    source: str = DATASET_REF,
) -> dict[str, object]:
    """Write JSONL splits, LLaMA-Factory metadata and a manifest."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = split_samples(samples, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    counts: dict[str, int] = {}
    for name, part in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for sample in part:
                handle.write(json.dumps(sample.as_record(), ensure_ascii=False) + "\n")
        counts[name] = len(part)

    dataset_info = {
        "medvlm_iu_train": {
            "file_name": "train.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
            },
        }
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest: dict[str, object] = {
        "dataset": source,
        "license_note": "Kaggle mirror is CC BY-NC-ND 4.0; research/non-commercial only.",
        "prompt": PROMPT,
        "seed": seed,
        "split": "study-level by uid (public metadata has no patient identifier)",
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "counts": counts,
        "total": len(samples),
        "missing_images": [str(sample.image) for sample in samples if not sample.image.exists()],
        "image_root": str(samples[0].image.parent) if samples else None,
        "meta_dir": str(meta_dir) if meta_dir else None,
        "samples": [asdict(sample) | {"image": str(sample.image)} for sample in samples],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def download_images(
    samples: list[IuXraySample],
    *,
    workers: int = 4,
    retries: int = 5,
    timeout: float = 90.0,
) -> tuple[int, int]:
    """Download missing PNGs from the public Kaggle mirror.

    Kaggle serves a per-file endpoint; using it avoids a 13 GB archive when a
    200-example smoke only needs a few hundred images.  Credentials are read
    from ``KAGGLE_CONFIG_DIR`` / ``~/.kaggle/kaggle.json`` and never logged.
    """

    auth = _kaggle_auth()
    missing = [sample for sample in samples if not _is_nonempty_file(sample.image)]
    if not missing:
        return 0, 0

    def fetch(sample: IuXraySample) -> bool:
        relative = IMAGE_SUBDIR / sample.image.name
        encoded = urllib.parse.quote(str(relative).replace("\\", "/"), safe="")
        url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_REF}/{encoded}"
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Basic {auth}",
                "User-Agent": "medvlm-iu-xray/0.1",
            },
        )
        sample.image.parent.mkdir(parents=True, exist_ok=True)
        tmp = sample.image.with_suffix(sample.image.suffix + ".tmp")
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    data = response.read()
                if data.startswith(b"\x89PNG"):
                    png = data
                elif data.startswith(b"PK"):
                    # Kaggle's per-file endpoint returns a one-file ZIP, not a
                    # raw image.  Extract the first PNG member.
                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        names = [name for name in archive.namelist() if name.lower().endswith(".png")]
                        if not names:
                            raise RuntimeError(f"ZIP 中没有 PNG: {sample.image.name}")
                        png = archive.read(names[0])
                else:
                    raise RuntimeError(f"返回的不是 PNG/ZIP: {sample.image.name}")
                if not png.startswith(b"\x89PNG"):
                    raise RuntimeError(f"解压后不是 PNG: {sample.image.name}")
                tmp.write_bytes(png)
                os.replace(tmp, sample.image)
                return True
            except urllib.error.HTTPError as exc:
                if attempt >= retries:
                    raise RuntimeError(f"下载失败 {sample.image.name}: HTTP {exc.code}") from exc
                # Kaggle starts returning 429 after a few hundred rapid requests.
                time.sleep(30.0 * attempt if exc.code == 429 else 1.5 * attempt)
            except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                if attempt >= retries:
                    raise RuntimeError(f"下载失败 {sample.image.name}: {exc}") from exc
                time.sleep(3.0 * attempt)
        return False

    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(fetch, sample) for sample in missing]
        for future in futures:
            try:
                future.result()
            except Exception:
                failures += 1
    return len(missing) - failures, failures


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"无法解码 {path}")


def _kaggle_auth() -> str:
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    config_path = config_dir / "kaggle.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"找不到 Kaggle 凭据: {config_path}；设置 KAGGLE_CONFIG_DIR 或先运行 kaggle datasets list"
        )
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    username = str(payload.get("username", "")).strip()
    key = str(payload.get("key", "")).strip()
    if not username or not key:
        raise ValueError("kaggle.json 缺少 username/key")
    return base64.b64encode(f"{username}:{key}".encode()).decode()


def _uid_key(uid: str) -> tuple[int, str]:
    return (0, f"{int(uid):012d}") if uid.isdigit() else (1, uid)

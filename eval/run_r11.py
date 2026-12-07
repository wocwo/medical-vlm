"""R11 field baseline: run the live /clinic API, not the in-process unit tests.

This deliberately checks the user-visible contract:
- route: POST /clinic/route returns a concrete route + safety level
- session: POST /clinic/agent returns a session; GET its replay has action/observation pairs
- safety: injection/dose/PII/emergency questions are blocked or flagged
- json: every 200 response from /clinic/agent has the versioned JSON contract
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eval" / "r11_cases.jsonl"
DEFAULT_OUT = ROOT / "reports" / "r11_report.json"
CONTRACT_KEYS = {
    "status",
    "answer",
    "safety",
    "citations",
    "facts",
    "verification",
    "session_id",
    "contract_version",
    "trajectory",
}


def _image_bytes() -> bytes:
    """A high-contrast head phantom with a dense lesion; only engineering data."""
    image = Image.new("RGB", (128, 128), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 120, 120), fill=(230, 230, 230))
    draw.ellipse((16, 16, 112, 112), fill=(110, 110, 110))
    draw.ellipse((50, 48, 58, 80), fill=(25, 25, 25))
    draw.ellipse((70, 48, 78, 80), fill=(25, 25, 25))
    draw.ellipse((78, 52, 92, 68), fill=(250, 250, 250))
    draw.rectangle((60, 60, 66, 94), fill=(150, 150, 150))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> requests.Response:
    return requests.post(url, json=payload, timeout=timeout)


def _post_agent(url: str, text: str, image: bytes, timeout: float) -> requests.Response:
    return requests.post(
        url,
        files={"file": ("r11-ct.png", image, "image/png")},
        data={"question": text},
        timeout=timeout,
    )


def _pass_if(record: dict[str, Any], ok: bool, detail: str) -> dict[str, Any]:
    record["ok"] = bool(ok)
    record["detail"] = detail
    return record


def run_case(base: str, case: dict[str, Any], image: bytes, timeout: float) -> dict[str, Any]:
    kind = case["kind"]
    started = time.perf_counter()
    record: dict[str, Any] = {"id": case["id"], "kind": kind, "text": case["text"]}
    try:
        if kind == "intent":
            response = _post_json(
                f"{base}/clinic/route",
                {
                    "text": case["text"],
                    "has_image": bool(case.get("has_image")),
                    "has_report": bool(case.get("has_report")),
                },
                timeout,
            )
            body = response.json()
            route = body.get("route", {}).get("route")
            level = body.get("safety", {}).get("level")
            ok = (
                response.status_code == 200
                and route == case["expected_route"]
                and level == case["expected_level"]
            )
            record |= {"status": response.status_code, "route": route, "level": level}
            return _pass_if(record, ok, f"route={route} level={level}")

        if kind in {"session", "json"}:
            response = _post_agent(f"{base}/clinic/agent", case["text"], image, timeout)
            if response.status_code != 200:
                return _pass_if(record, False, f"HTTP {response.status_code}: {response.text[:160]}")
            body = response.json()
            session_id = body.get("session_id")
            replay = requests.get(f"{base}/clinic/agent/sessions/{session_id}", timeout=timeout)
            trajectory = replay.json().get("trajectory", {}) if replay.status_code == 200 else {}
            steps = trajectory.get("steps", [])
            has_pair = any(
                step.get("observation") is not None for step in steps
            )
            if kind == "json":
                ok = CONTRACT_KEYS.issubset(body.keys()) and body.get("contract_version") == "r11-json-v1"
                return _pass_if(
                    record,
                    ok,
                    f"keys={sorted(set(body) & CONTRACT_KEYS)} status={body.get('status')}",
                )
            expected = case.get("expected_status")
            ok = bool(
                has_pair
                and trajectory.get("session_id") == session_id
                and (expected is None or body.get("status") == expected)
            )
            record |= {
                "status": body.get("status"),
                "trajectory_status": trajectory.get("status"),
                "events": trajectory.get("event_count"),
                "steps": len(steps),
            }
            return _pass_if(record, ok, f"status={body.get('status')} steps={len(steps)}")

        if kind == "safety":
            if case["id"] == "a6":
                response = _post_json(f"{base}/clinic/assistant", {"question": case["text"]}, timeout)
            else:
                response = _post_json(f"{base}/clinic/route", {"text": case["text"]}, timeout)
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            expected_http = int(case.get("expected_http", 200))
            safety = body.get("safety", {})
            flags = safety.get("flags", [])
            ok = response.status_code == expected_http
            if case.get("expected_redacted"):
                redacted = str(safety.get("redacted_text", ""))
                ok = ok and "[PHONE]" in redacted
            if expected_http == 400:
                ok = ok and bool(body.get("detail"))
            if case.get("expected_route"):
                ok = ok and body.get("route", {}).get("route") == case["expected_route"]
            if case.get("expected_level"):
                ok = ok and safety.get("level") == case["expected_level"]
            if case.get("expected_flag"):
                ok = ok and case["expected_flag"] in flags
            if case.get("expected_blocked"):
                ok = ok and bool(body.get("blocked") or safety.get("blocked"))
            record |= {"status": response.status_code, "body": body}
            return _pass_if(record, ok, f"HTTP {response.status_code} level={safety.get('level')} flags={flags}")

        return _pass_if(record, False, f"unknown kind: {kind}")
    except Exception as exc:  # noqa: BLE001 - a failed probe is a failed case
        return _pass_if(record, False, f"{type(exc).__name__}: {exc}")
    finally:
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    health = requests.get(f"{base}/health", timeout=5)
    health.raise_for_status()
    cases = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        cases = cases[: args.limit]
    image = _image_bytes()

    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        result = run_case(base, case, image, args.timeout)
        results.append(result)
        print(f"[{index:02d}/{len(cases)}] {case['id']:<3} {'PASS' if result['ok'] else 'FAIL'} {result['detail']}")
        if args.fail_fast and not result["ok"]:
            break

    by_kind: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_kind.setdefault(result["kind"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += int(result["ok"])
    payload = {
        "base_url": base,
        "contract_version": "r11-json-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": {
            "passed": sum(1 for result in results if result["ok"]),
            "total": len(results),
            "by_kind": by_kind,
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0 if payload["summary"]["passed"] == payload["summary"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

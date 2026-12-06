"""One-shot smoke test for a running ``medvlm serve --mock`` instance.

Usage::

    python -m medvlm serve --mock --port 8099
    python scripts/smoke_try.py --base http://127.0.0.1:8099

Exits 0 when every check passes, 1 otherwise. Read-only: it creates agent
sessions in the server's session directory but never decides a review.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ABNORMAL = ROOT / "data" / "eval" / "hallucination" / "images" / "syn-abn-001.png"
SAMPLE_LOW_QUALITY = ROOT / "data" / "samples" / "synthetic_ct.jpg"

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))


def _post_image(base: str, path: str, image: Path, question: str) -> dict:
    with image.open("rb") as fh:
        response = requests.post(
            f"{base}{path}",
            files={"file": (image.name, fh, "image/png")},
            data={"question": question, "planner": "rule"},
            timeout=120,
        )
    response.raise_for_status()
    return response.json()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8099", help="服务地址")
    args = parser.parse_args(argv)
    base = args.base.rstrip("/")

    try:
        health = requests.get(f"{base}/health", timeout=10).json()
    except requests.RequestException as exc:  # pragma: no cover - 人工排查
        print(f"无法连接 {base}：{exc}")
        print("先运行：python -m medvlm serve --mock --port 8099")
        return 1
    check(
        "GET /health",
        health.get("ready") is True,
        f"v{health.get('version')} model={health.get('model')} "
        f"docs={health.get('knowledge_base', {}).get('documents')}",
    )

    for page, marker in (("/clinic", "Agent 会话"), ("/pilot", "复核队列")):
        response = requests.get(f"{base}{page}", timeout=10)
        check(f"GET {page}", response.status_code == 200 and marker in response.text)

    routed = requests.post(f"{base}/clinic/route", json={"text": "胸痛 2 小时，伴出汗"}, timeout=10).json()
    check(
        "POST /clinic/route",
        routed.get("route", {}).get("route") == "preconsult",
        f"route={routed.get('route', {}).get('route')} level={routed.get('safety', {}).get('level')}",
    )

    abnormal = _post_image(base, "/clinic/agent", SAMPLE_ABNORMAL, "这张 CT 有没有出血？")
    session_id = abnormal.get("session_id", "")
    tools = [step["action"].get("tool") for step in abnormal.get("trajectory", {}).get("steps", [])]
    check(
        "POST /clinic/agent（正常图）",
        abnormal.get("status") == "completed" and "imaging.measure" in tools,
        f"{session_id} status={abnormal.get('status')} tools={tools}",
    )

    listed = requests.get(f"{base}/clinic/agent/sessions", timeout=10).json()
    check(
        "GET /clinic/agent/sessions",
        any(item["session_id"] == session_id for item in listed.get("sessions", [])),
        f"{len(listed.get('sessions', []))} 个会话",
    )

    detail = requests.get(f"{base}/clinic/agent/sessions/{session_id}", timeout=10).json()
    trajectory = detail.get("trajectory", {})
    check(
        "GET /clinic/agent/sessions/{id}",
        not trajectory.get("problems"),
        f"steps={len(trajectory.get('steps', []))} problems={trajectory.get('problems')}",
    )

    refused = _post_image(base, "/clinic/agent", SAMPLE_LOW_QUALITY, "有没有出血？")
    check(
        "POST /clinic/agent（低对比度图）",
        refused.get("status") == "refused",
        f"status={refused.get('status')} safe_mode={refused.get('safe_mode')}",
    )

    started = requests.post(
        f"{base}/clinic/agent/stream",
        files={"file": (SAMPLE_ABNORMAL.name, SAMPLE_ABNORMAL.read_bytes(), "image/png")},
        data={"question": "有没有出血？", "planner": "rule"},
        timeout=30,
    ).json()
    stream_id = started.get("session_id", "")
    frames: list[str] = []
    with requests.get(f"{base}/clinic/agent/sessions/{stream_id}/stream", stream=True, timeout=120) as stream:
        event = ""
        for raw in stream.iter_lines(decode_unicode=True):
            if raw.startswith("event:"):
                event = raw.split(":", 1)[1].strip()
                frames.append(event)
            if event in {"finished", "end", "error"}:
                break
    check(
        "SSE /clinic/agent/sessions/{id}/stream",
        {"action", "observation", "finished"} <= set(frames),
        ",".join(sorted(set(frames))),
    )

    failures = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failures)}/{len(results)} passed")
    if failures:
        print("失败：" + "、".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Patient-submitted cases and the doctor-side review endpoints.

Two audiences share one record:

- the patient posts symptoms plus an optional image and gets back a case id and
  a rule-based triage note (:mod:`medvlm.intake`);
- the doctor lists cases, opens one by its id, sees the same image and text, and
  records a deeper assessment.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from medvlm.auth import AuthStore, User
from medvlm.cases import CASE_STATUSES, CaseRecord, CaseStore
from medvlm.config import Settings
from medvlm.intake import Impression, IntakeAnalysis, analyze_intake
from medvlm.patient_wording import create_texter, polish
from medvlm.safety_gate import SafetyGate
from medvlm.server.auth_api import current_user, require_doctor, require_patient
from medvlm.storage import connect
from medvlm.tools.imaging import assess_quality, measure_grid

_MAX_IMAGE_BYTES = 8 * 1024 * 1024


class DoctorAssessment(BaseModel):
    doctor: str = ""
    note: str = ""
    impression: str = ""
    status: str = "assessed"


def case_store(settings: Settings) -> CaseStore:
    path = Path(settings.workflow.review_db_path).parent / "patient_cases.sqlite"
    if settings.storage.backend == "mysql":
        return CaseStore(path, conn=connect(settings, sqlite_path=path))
    return CaseStore(path)


def _analysis_payload(record: CaseRecord) -> dict[str, Any]:
    return {
        "severity": record.severity,
        "summary": record.summary,
        "impressions": list(record.impressions),
        "findings": list(record.findings),
        "technical": list(record.technical),
        "next_steps": list(record.next_steps),
        "red_flags": list(record.red_flags),
        "quality": dict(record.quality),
        "not_diagnosis": True,
    }


def _analysis_from_record(record: CaseRecord) -> IntakeAnalysis:
    """Rebuild the intake note so it can be re-worded on demand."""

    impressions = tuple(
        Impression(
            label=str(item.get("label", "")),
            confidence=str(item.get("confidence", "")),
            basis=tuple(str(basis) for basis in item.get("basis") or ()),
        )
        for item in record.impressions
    )
    return IntakeAnalysis(
        severity=record.severity,
        summary=record.summary,
        impressions=impressions,
        findings=tuple(record.findings),
        technical=tuple(record.technical),
        next_steps=tuple(record.next_steps),
        red_flags=tuple(record.red_flags),
        quality=dict(record.quality),
    )


def create_case_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    safety_gate = SafetyGate()
    texter = create_texter(settings)
    state: dict[str, Any] = {}

    async def read_image(file: UploadFile) -> tuple[Image.Image, bytes]:
        raw = await file.read(_MAX_IMAGE_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="空图片")
        if len(raw) > _MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="图片超过 8MB")
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取图片：{exc}") from exc
        return image, raw

    def require_case(store: CaseStore, case_id: str) -> CaseRecord:
        record = store.get(case_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"没有这条病例：{case_id}")
        return record

    @router.post("/clinic/patient/cases")
    async def submit_case(
        file: UploadFile | None = File(default=None),
        text: str = Form(default=""),
        user: User = Depends(require_patient),
    ) -> dict[str, Any]:
        text = text.strip()
        if not text and file is None:
            raise HTTPException(status_code=400, detail="请至少填写症状或上传一张影像")
        decision = safety_gate.check_input(text) if text else None
        if decision is not None and decision.blocked:
            raise HTTPException(
                status_code=400,
                detail="输入包含越权指令或高风险内容，已拦截；请改为正常医学问题。",
            )
        image: Image.Image | None = None
        raw: bytes | None = None
        if file is not None:
            image, raw = await read_image(file)
        analysis = analyze_intake(decision.redacted_text if decision else text, image=image, gate=safety_gate)
        plain = polish(analysis, texter)
        with case_store(settings) as store:
            record = store.create(
                text=(decision.redacted_text if decision else text),
                severity=analysis.severity,
                summary=analysis.summary,
                impressions=[item.to_dict() for item in analysis.impressions],
                findings=analysis.findings,
                technical=analysis.technical,
                next_steps=analysis.next_steps,
                red_flags=analysis.red_flags,
                quality=analysis.quality,
                image_bytes=raw,
                owner=user.username,
            )
        return {
            "case": record.to_dict(),
            "analysis": analysis.to_dict(),
            "plain": plain,
            "disclaimer": analysis.disclaimer,
        }

    @router.get("/clinic/patient/cases")
    async def list_own_cases(user: User = Depends(require_patient)) -> dict[str, Any]:
        with case_store(settings) as store:
            records = store.list(owner=user.username, limit=50)
        return {"cases": [record.to_dict() for record in records]}

    @router.get("/clinic/patient/cases/{case_id}")
    async def read_own_case(
        case_id: str, plain: bool = False, user: User = Depends(current_user)
    ) -> dict[str, Any]:
        with case_store(settings) as store:
            record = require_case(store, case_id)
        if user.role == "patient" and record.owner != user.username:
            raise HTTPException(status_code=403, detail="这条记录不属于当前账号")
        payload = {"case": record.to_dict(), "analysis": _analysis_payload(record)}
        if plain:
            payload["plain"] = polish(_analysis_from_record(record), texter)
        return payload

    @router.get("/clinic/patient/cases/{case_id}/image")
    async def own_case_image(case_id: str, user: User = Depends(current_user)) -> FileResponse:
        with case_store(settings) as store:
            record = require_case(store, case_id)
            target = store.image_file(case_id)
        if user.role == "patient" and record.owner != user.username:
            raise HTTPException(status_code=403, detail="这条记录不属于当前账号")
        if not record.image_path or not target.exists():
            raise HTTPException(status_code=404, detail="这条病例没有影像")
        return FileResponse(target)

    @router.get("/api/cases")
    async def list_cases(
        status: str = "", limit: int = 50, user: User = Depends(require_doctor)
    ) -> dict[str, Any]:
        wanted = status.strip()
        if wanted and wanted not in CASE_STATUSES:
            raise HTTPException(status_code=400, detail=f"未知状态：{wanted}")
        with case_store(settings) as store:
            records = store.list(status=wanted or None, limit=limit)
            stats = store.stats()
        directory = AuthStore.from_settings(settings).patient_directory()
        cases = []
        for record in records:
            row = record.to_dict()
            info = directory.get(str(row.get("owner") or ""), {})
            row["patient_no"] = info.get("patient_no", "")
            row["patient_name"] = info.get("display_name", "")
            cases.append(row)
        return {
            "cases": cases,
            "stats": stats,
            "statuses": list(CASE_STATUSES),
        }

    @router.get("/api/cases/{case_id}")
    async def read_case(case_id: str, user: User = Depends(require_doctor)) -> dict[str, Any]:
        with case_store(settings) as store:
            record = require_case(store, case_id)
        return {"case": record.to_dict(), "analysis": _analysis_payload(record)}

    @router.get("/api/cases/{case_id}/image")
    async def case_image(case_id: str, user: User = Depends(require_doctor)) -> FileResponse:
        with case_store(settings) as store:
            record = require_case(store, case_id)
            target = store.image_file(case_id)
        if not record.image_path or not target.exists():
            raise HTTPException(status_code=404, detail="这条病例没有影像")
        return FileResponse(target)

    @router.post("/api/cases/{case_id}/assessment")
    async def assess_case(
        case_id: str, payload: DoctorAssessment, user: User = Depends(require_doctor)
    ) -> dict[str, Any]:
        doctor = payload.doctor.strip()
        if not doctor and user.uid != 0:
            doctor = user.display_name or user.username
        if not doctor:
            raise HTTPException(status_code=400, detail="请填写医生姓名或工号")
        if payload.status not in CASE_STATUSES:
            raise HTTPException(status_code=400, detail=f"未知状态：{payload.status}")
        with case_store(settings) as store:
            record = store.assess(
                case_id,
                doctor=doctor,
                note=payload.note,
                impression=payload.impression,
                status=payload.status,
            )
            if record is None:
                raise HTTPException(status_code=404, detail=f"没有这条病例：{case_id}")
        return {"case": record.to_dict()}

    @router.get("/api/cases/{case_id}/measurements")
    async def case_measurements(
        case_id: str, user: User = Depends(require_doctor)
    ) -> dict[str, Any]:
        """医生端：把质控与 3×3 ROI 测量摊开，回答“系统到底量了什么”。"""
        with case_store(settings) as store:
            record = require_case(store, case_id)
            target = store.image_file(case_id)
        if not record.image_path or not target.exists():
            raise HTTPException(status_code=404, detail="这条病例没有影像")
        try:
            image = Image.open(target)
            image.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取影像：{exc}") from exc
        quality = assess_quality(image)
        rois = measure_grid(image)
        return {
            "quality": {
                "ok": quality.ok,
                "action": quality.action,
                "reasons": list(quality.reasons),
                "metrics": dict(quality.metrics),
            },
            "rois": [roi.to_dict() for roi in rois],
        }

    def agent_runtime(planner: str) -> Any:
        from medvlm.agent import RulePlanner
        from medvlm.agent.runtime import AgentRuntime
        from medvlm.factory import build_rag
        from medvlm.models.reporter import create_reporter

        if planner != "rule":
            raise HTTPException(status_code=400, detail=f"暂不支持的 planner：{planner}")
        runtime = state.get("agent_runtime")
        if runtime is None:
            try:
                model = create_reporter(settings)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"模型未就绪：{exc}") from exc
            try:
                rag = build_rag(settings)
            except Exception:
                rag = None
            runtime = AgentRuntime(model, rag, settings, planner=RulePlanner())
            state["agent_runtime"] = runtime
        return runtime

    def agent_events() -> Any:
        from medvlm.agent import EventStore

        store = state.get("event_store")
        if store is None:
            store = EventStore(Path(settings.workflow.review_db_path).parent / "agent_sessions")
            state["event_store"] = store
        return store

    @router.post("/api/cases/{case_id}/draft")
    async def case_draft(
        case_id: str, planner: str = "rule", user: User = Depends(require_doctor)
    ) -> dict[str, Any]:
        """医生端：用病例原片跑一次 Agent，拿到可追溯的草稿与轨迹。"""
        from medvlm.agent import AgentController, ControllerState, build_trajectory

        with case_store(settings) as store:
            record = require_case(store, case_id)
            target = store.image_file(case_id)
        if not record.image_path or not target.exists():
            raise HTTPException(status_code=404, detail="这条病例没有影像")
        try:
            image = Image.open(target)
            image.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取影像：{exc}") from exc

        controller = AgentController(agent_runtime(planner), agent_events())
        controller.start(image, record.text or "这张影像有无异常征象？")
        try:
            while controller.state is ControllerState.RUNNING:
                outcome = controller.step()
                if outcome is not None and outcome.requires_confirmation:
                    controller.confirm()
            result = controller.result()
            trajectory = build_trajectory(controller.events())
            session_id = controller.session_id
        finally:
            controller.close()
        with case_store(settings) as store:
            store.attach_session(case_id, session_id)
        return {
            "session_id": session_id,
            "status": result.status,
            "report": result.report,
            "safe_mode": result.safe_mode,
            "latency_ms": result.latency_ms,
            "verification": result.verification,
            "trajectory": trajectory.to_dict(),
        }

    return router


__all__ = ["create_case_router"]

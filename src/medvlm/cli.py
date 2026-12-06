"""命令行入口：``medvlm <command>``。

命令设计原则：一个命令只做一件事，全部复用 ``medvlm.factory`` 与配置系统，
不再出现“不同脚本各自读环境变量、参数名还不一致”的情况。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from medvlm import __version__
from medvlm.config import Settings
from medvlm.observability import configure_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="YAML 配置文件路径")
    common.add_argument("--log-level", help="日志级别，默认 INFO")

    model_group = argparse.ArgumentParser(add_help=False)
    model_group.add_argument("--backend", choices=["mock", "qwen2_5_vl"], help="模型后端")
    model_group.add_argument("--model-path", help="模型路径或 Hugging Face repo id")
    model_group.add_argument("--adapter-path", help="LoRA adapter 路径")
    model_group.add_argument(
        "--quantization", choices=["none", "4bit", "8bit"], help="量化方式（4/8bit 需 CUDA）"
    )
    model_group.add_argument(
        "--dtype", choices=["bfloat16", "float16", "float32", "auto"], help="权重精度"
    )
    model_group.add_argument("--device-map", help="transformers device_map，例如 auto / cpu")
    model_group.add_argument(
        "--max-new-tokens", type=int, help="单次生成上限（CPU 上建议 32-64，否则很慢）"
    )
    model_group.add_argument(
        "--max-image-pixels", type=int, help="图像像素上限，超过则等比降采样（例如 65536 = 256²）"
    )

    rag_group = argparse.ArgumentParser(add_help=False)
    rag_group.add_argument("--index-dir", help="向量索引目录")
    rag_group.add_argument("--kb", help="知识库文件（构建索引时使用）")
    rag_group.add_argument("--embedding-model", help="hashing 或 sentence-transformers 模型名")
    rag_group.add_argument("--no-rag", action="store_true", help="禁用检索增强")

    parser = argparse.ArgumentParser(
        prog="medvlm",
        description="医学影像 VLM 检索增强推理工具（研究原型，非医疗器械）",
    )
    parser.add_argument("--version", action="version", version=f"medvlm {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index = subparsers.add_parser(
        "index", parents=[common, rag_group], help="从知识库构建/更新向量索引"
    )
    index.add_argument("--rebuild", action="store_true", help="清空并重建索引")

    serve = subparsers.add_parser(
        "serve", parents=[common, model_group, rag_group], help="启动 HTTP 服务"
    )
    serve.add_argument("--mock", action="store_true", help="强制使用 mock 后端（无需 GPU）")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--api-key", help="启用 X-API-Key 校验")
    serve.add_argument("--cors-origin", action="append", help="允许的跨域来源，可重复")
    serve.add_argument("--concurrency", type=int, help="并发生成上限")

    ui = subparsers.add_parser(
        "ui", parents=[common, model_group, rag_group], help="启动 Gradio 演示界面"
    )
    ui.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    ui.add_argument("--host")
    ui.add_argument("--port", type=int)
    ui.add_argument("--share", action="store_true", help="生成 Gradio 公网链接")

    diagnose = subparsers.add_parser(
        "diagnose", parents=[common, model_group, rag_group], help="对单张影像执行诊断"
    )
    diagnose.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    diagnose.add_argument("--image", required=True, help="影像路径")
    diagnose.add_argument("--prompt", help="提示词")
    diagnose.add_argument("--json", action="store_true", help="以 JSON 输出")

    query = subparsers.add_parser(
        "rag-query", parents=[common, rag_group], help="只检索知识库，不加载模型"
    )
    query.add_argument("--query", required=True)
    query.add_argument("--top-k", type=int, default=5)

    evaluate = subparsers.add_parser(
        "evaluate", parents=[common, model_group, rag_group], help="在评估集上运行基准测试"
    )
    evaluate.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    evaluate.add_argument("--dataset", required=True, help="评估集 JSONL")
    evaluate.add_argument("--out-dir", default="reports", help="报告输出目录")
    evaluate.add_argument("--limit", type=int, help="只跑前 N 条")

    deid = subparsers.add_parser(
        "deid", parents=[common], help="对 DICOM 做去标识化并另存副本"
    )
    deid.add_argument("--input", required=True)
    deid.add_argument("--output", required=True)

    subparsers.add_parser(
        "doctor", parents=[common, model_group, rag_group], help="部署前体检：环境/显存/模型/索引"
    )

    agent = subparsers.add_parser("agent", help="M1 有界工具循环 Agent")
    agent_sub = agent.add_subparsers(dest="agent_command", required=True)
    agent_run = agent_sub.add_parser(
        "run",
        parents=[common, model_group, rag_group],
        help="对单张影像运行 Agent（规则 / 脚本 / Fake Planner）",
    )
    agent_run.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    agent_run.add_argument("--image", required=True, help="影像路径")
    agent_run.add_argument("--prompt", help="用户问题")
    agent_run.add_argument("--modality", help="实际检查模态，例如 CT / MRI")
    agent_run.add_argument(
        "--profile",
        choices=["local", "hybrid", "cloud"],
        help="部署形态：local 全本地 / hybrid 本地影像+API 文本 Planner / cloud API VLM",
    )
    agent_run.add_argument(
        "--planner", choices=["rule", "fake", "scripted", "llm"], help="Planner 类型，默认按配置"
    )
    agent_run.add_argument(
        "--no-fallback",
        action="store_true",
        help="LLM Planner 失败时直接判失败，不调用 RulePlanner（仅 --planner llm 有效）",
    )
    agent_run.add_argument(
        "--script",
        help="脚本：逗号分隔工具名，或 JSON 列表，或脚本文件路径",
    )
    agent_run.add_argument("--trace-out", help="trace JSONL 输出路径")
    agent_run.add_argument(
        "--events",
        help="启用可恢复 Agent 会话：事件目录（如 data/workflow/agent_sessions）",
    )
    agent_run.add_argument(
        "--confirmation-mode",
        action="store_true",
        help="finalize 前暂停，等待人工确认/拒绝",
    )
    agent_run.add_argument(
        "--auto-confirm",
        action="store_true",
        help="配合 --confirmation-mode 自动确认，用于非交互演示",
    )
    agent_run.add_argument("--session-id", help="指定会话 ID；默认自动生成")
    agent_run.add_argument(
        "--out", help="运行产物目录：写入 result.json / report.md / trace.jsonl"
    )
    agent_run.add_argument(
        "--review",
        action="store_true",
        help="只生成 draft.md + review.json，等待医生复核（必须同时指定 --out）",
    )
    agent_run.add_argument(
        "--review-db",
        help="可选的复核队列 SQLite；开启后把 review.json 登记为待复核",
    )
    agent_run.add_argument("--json", action="store_true", help="以 JSON 输出完整结果")
    agent_run.add_argument("--max-steps", type=int, help="覆盖最大步数")
    agent_run.add_argument("--max-tool-calls", type=int, help="覆盖最大工具调用次数")
    agent_run.add_argument("--max-per-tool", type=int, help="覆盖单工具最大调用次数")

    agent_review = agent_sub.add_parser(
        "review",
        parents=[common],
        help="医生复核 agent run --review 生成的草稿",
    )
    agent_review.add_argument("--dir", required=True, help="agent run --review 的产物目录")
    decision_group = agent_review.add_mutually_exclusive_group(required=True)
    decision_group.add_argument("--approve", action="store_true", help="通过并生成 report.md")
    decision_group.add_argument("--reject", action="store_true", help="拒绝，不生成最终报告")
    agent_review.add_argument("--reviewer", required=True, help="复核医生姓名/工号")
    agent_review.add_argument("--note", default="", help="复核意见")
    agent_review.add_argument(
        "--report",
        help="医生修改后的报告文件；不传则使用 draft.md 原文（仅 --approve 有效）",
    )
    agent_review.add_argument("--json", action="store_true", help="以 JSON 输出复核记录")
    agent_review.add_argument("--db", help="可选复核队列 SQLite；同时更新队列状态")

    agent_reviews = agent_sub.add_parser(
        "reviews",
        parents=[common],
        help="查看复核队列：list / next / stats",
    )
    reviews_sub = agent_reviews.add_subparsers(dest="reviews_command", required=True)
    reviews_common = argparse.ArgumentParser(add_help=False)
    reviews_common.add_argument("--db", default="data/workflow/reviews.sqlite")
    reviews_common.add_argument("--json", action="store_true")
    reviews_list = reviews_sub.add_parser(
        "list", parents=[reviews_common], help="列出复核记录"
    )
    reviews_list.add_argument(
        "--status", choices=["awaiting_review", "approved", "rejected"], default=None
    )
    reviews_list.add_argument("--limit", type=int, default=20)
    reviews_sub.add_parser("next", parents=[reviews_common], help="取最早一条待复核")
    reviews_sub.add_parser("stats", parents=[reviews_common], help="队列统计")

    agent_sessions = agent_sub.add_parser(
        "sessions",
        parents=[common],
        help="列出事件会话（可恢复 / 可重放）",
    )
    agent_sessions.add_argument("--events", default="data/workflow/agent_sessions")
    agent_sessions.add_argument("--json", action="store_true", help="以 JSON 输出")

    agent_replay = agent_sub.add_parser(
        "replay",
        parents=[common],
        help="重建一次会话的 Action/Observation 轨迹并检查一致性",
    )
    agent_replay.add_argument("--events", default="data/workflow/agent_sessions")
    agent_replay.add_argument("--session", required=True, help="会话 ID")
    agent_replay.add_argument("--json", action="store_true", help="以 JSON 输出")

    case = subparsers.add_parser("case", help="M2 纵向病例工作流（LangGraph）")
    case_sub = case.add_subparsers(dest="case_command", required=True)
    case_common = argparse.ArgumentParser(add_help=False)
    case_common.add_argument("--manifest", help="病例 manifest JSON")
    case_common.add_argument("--db", help="病例注册表 SQLite 路径")
    case_common.add_argument("--artifacts-dir", help="每例产物目录")
    review_group = case_common.add_mutually_exclusive_group()
    review_group.add_argument(
        "--review", dest="review", action="store_true", help="本次运行强制人工复核"
    )
    review_group.add_argument(
        "--no-review", dest="review", action="store_false", help="跳过人工复核"
    )
    case_common.set_defaults(review=None)

    case_run = case_sub.add_parser(
        "run",
        parents=[common, model_group, rag_group, case_common],
        help="运行单个纵向病例",
    )
    case_run.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    case_run.add_argument("--case-id", required=True, help="manifest 中的 case_id")
    case_run.add_argument("--force", action="store_true", help="强制重跑并归档旧产物")
    case_run.add_argument("--json", action="store_true", help="以 JSON 输出")

    case_batch = case_sub.add_parser(
        "batch",
        parents=[common, model_group, rag_group, case_common],
        help="顺序运行 manifest 中的病例",
    )
    case_batch.add_argument("--mock", action="store_true", help="强制使用 mock 后端")
    case_batch.add_argument("--resume", action="store_true", help="从 checkpoint 继续")
    case_batch.add_argument("--force", action="store_true", help="强制重跑全部病例")
    case_batch.add_argument("--max-cases", type=int, help="最多处理多少例")
    case_batch.add_argument("--json", action="store_true", help="以 JSON 输出")

    case_review = case_sub.add_parser(
        "review",
        parents=[common, case_common],
        help="对 awaiting_review 的病例执行 approve/reject",
    )
    case_review.add_argument("--case-id", required=True)
    decision = case_review.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true", help="通过并生成最终报告")
    decision.add_argument("--reject", action="store_true", help="拒绝本次报告")
    case_review.add_argument("--reviewer", default="", help="复核人")
    case_review.add_argument("--note", default="", help="复核意见")
    case_review.add_argument("--json", action="store_true", help="以 JSON 输出")

    case_status = case_sub.add_parser(
        "status",
        parents=[common, case_common],
        help="查看单例或全部病例状态",
    )
    case_status.add_argument("--case-id", help="不传则列出全部")
    case_status.add_argument("--json", action="store_true", help="以 JSON 输出")

    return parser


def _configure_stdio() -> None:
    """Windows 控制台默认 GBK，报告里的 ``mm²`` 会直接抛 UnicodeEncodeError。

    不改变文件写入（始终 UTF-8），只让 stdout/stderr 在遇到控制台不支持的字符时
    用替换符而不是让整个命令失败；JSON 输出仍保持 UTF-8。
    """

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = _settings_from_args(args)
    except Exception as exc:
        parser.error(f"配置加载失败: {exc}")

    configure_logging(settings.log_level)
    handlers = {
        "index": _cmd_index,
        "serve": _cmd_serve,
        "ui": _cmd_ui,
        "diagnose": _cmd_diagnose,
        "rag-query": _cmd_rag_query,
        "evaluate": _cmd_evaluate,
        "deid": _cmd_deid,
        "doctor": _cmd_doctor,
        "agent": _cmd_agent,
        "case": _cmd_case,
    }
    try:
        return handlers[args.command](args, settings)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 2


# ---------------------------------------------------------------------- 配置
def _settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.load(getattr(args, "config", None))

    if getattr(args, "log_level", None):
        settings.log_level = args.log_level
    if getattr(args, "mock", False):
        settings.model.backend = "mock"
    if getattr(args, "backend", None):
        settings.model.backend = args.backend
    if getattr(args, "model_path", None):
        settings.model.name_or_path = args.model_path
    if getattr(args, "adapter_path", None):
        settings.model.adapter_path = args.adapter_path
    if getattr(args, "quantization", None):
        settings.model.quantization = args.quantization
    if getattr(args, "device_map", None):
        settings.model.device_map = args.device_map
    if getattr(args, "max_new_tokens", None):
        settings.model.max_new_tokens = args.max_new_tokens
    if getattr(args, "max_image_pixels", None):
        settings.model.max_image_pixels = args.max_image_pixels

    if getattr(args, "index_dir", None):
        settings.rag.index_dir = Path(args.index_dir)
    if getattr(args, "kb", None):
        settings.rag.kb_path = Path(args.kb)
    if getattr(args, "embedding_model", None):
        settings.rag.embedding_model = args.embedding_model
    if getattr(args, "no_rag", False):
        settings.rag.enabled = False

    if getattr(args, "host", None):
        settings.server.host = args.host
    if getattr(args, "port", None):
        settings.server.port = args.port
    if getattr(args, "api_key", None):
        settings.server.api_key = args.api_key
    if getattr(args, "cors_origin", None):
        settings.server.cors_origins = list(args.cors_origin)
    if getattr(args, "concurrency", None):
        settings.server.concurrency = args.concurrency

    if getattr(args, "planner", None):
        settings.agent.planner = args.planner
    if getattr(args, "profile", None):
        settings.deployment.profile = args.profile
    if getattr(args, "max_steps", None):
        settings.agent.max_steps = args.max_steps
    if getattr(args, "max_tool_calls", None):
        settings.agent.max_tool_calls = args.max_tool_calls
    if getattr(args, "max_per_tool", None):
        settings.agent.max_per_tool = args.max_per_tool

    if getattr(args, "db", None):
        settings.workflow.db_path = Path(args.db)
    if getattr(args, "artifacts_dir", None):
        settings.workflow.artifacts_dir = Path(args.artifacts_dir)

    return settings.validate()


# ---------------------------------------------------------------------- 命令
def _cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.rag.engine import RagEngine

    store = RagEngine.build_index(
        settings.rag, kb_path=args.kb, index_dir=args.index_dir, rebuild=args.rebuild
    )
    stats = store.stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from medvlm.server.app import create_app

    app = create_app(settings)
    print(f"MedVLM 服务启动于 http://{settings.server.host}:{settings.server.port}")
    print(f"模型后端: {settings.model.backend}（真实模型需 medvlm[vl] 与 GPU）")
    print("接口文档: /docs    健康检查: /health")
    uvicorn.run(app, host=settings.server.host, port=settings.server.port, log_level="info")
    return 0


def _cmd_ui(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.server.ui import launch_ui

    launch_ui(settings, share=args.share)
    return 0


def _cmd_diagnose(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.factory import build_pipeline
    from medvlm.imaging import load_image

    pipeline = build_pipeline(settings)
    image = load_image(args.image, max_pixels=settings.model.max_image_pixels)
    result = pipeline.diagnose(image, args.prompt)

    if args.json:
        print(
            json.dumps(
                {
                    "success": True,
                    "diagnosis": result.diagnosis,
                    "references": [ref.model_dump() for ref in result.references],
                    "risk_flags": result.risk_flags,
                    "model": result.model,
                    "rag_enabled": result.rag_enabled,
                    "latency_ms": result.latency_ms,
                    "safe_mode": result.safe_mode,
                    "refusal_reason": result.refusal_reason,
                    "verification": result.verification,
                    "facts": result.facts,
                    "repairs": result.repairs,
                    "repaired": result.repaired,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(pipeline.render(result.to_markdown()))
    return 0


def _draft_provenance(
    result: Any,
    *,
    planner_name: str,
    session_id: str | None,
) -> dict[str, Any]:
    """草稿来源：复核台据此回答"这份诊断怎么来的"。"""

    return {
        "source": "agent_session" if session_id else "agent_run",
        "session_id": session_id,
        "planner": planner_name,
        "model": result.model,
        "version": __version__,
        "steps": [
            {
                "step": step.step,
                "action": (step.decision or {}).get("action"),
                # finalize/refuse 不是工具调用，tool 列留空，避免“finalize finalize”。
                "tool": (step.decision or {}).get("tool")
                if (step.decision or {}).get("action") == "tool"
                else None,
                "ok": None if not step.result else step.result.get("ok"),
                "summary": str((step.result or {}).get("summary") or "")[:120],
            }
            for step in result.steps
        ],
        "fact_keys": [fact.key for fact in result.facts],
        "trace_path": result.trace_path,
    }


def _cmd_agent(args: argparse.Namespace, settings: Settings) -> int:
    if args.agent_command == "review":
        return _cmd_agent_review(args)
    if args.agent_command == "reviews":
        return _cmd_agent_reviews(args)
    if args.agent_command == "sessions":
        return _cmd_agent_sessions(args)
    if args.agent_command == "replay":
        return _cmd_agent_replay(args)

    from medvlm.adapters import resolve_models
    from medvlm.agent import (
        AgentRuntime,
        LLMPlanner,
        RulePlanner,
        ScriptedPlanner,
        build_default_registry,
        parse_script,
    )
    from medvlm.factory import build_rag
    from medvlm.imaging import load_image
    from medvlm.models import create_model
    from medvlm.models.mock import MockVLM

    review = bool(getattr(args, "review", False))
    if review and not getattr(args, "out", None):
        raise ValueError("--review 需要同时指定 --out（草稿与复核记录目录）")

    profile = settings.deployment.profile
    if settings.model.backend == "mock" and profile != "local":
        raise ValueError("mock 后端只能用于 local profile；hybrid/cloud 需要真实模型")

    image = load_image(args.image, max_pixels=settings.model.max_image_pixels)
    # cloud 下 Reporter 走 API，不需要把本地 VLM 加载一遍；model 仅作为运行时占位。
    model = MockVLM(name="cloud-placeholder") if profile == "cloud" else create_model(settings.model)
    rag = build_rag(settings) if settings.rag.enabled else None
    registry = build_default_registry()
    bundle = resolve_models(settings, model)
    if profile == "cloud":
        # cloud 下 Reporter 就是运行时的视觉模型；占位对象只用于构造 bundle。
        model = bundle.reporter

    planner_name = settings.agent.planner
    if getattr(args, "no_fallback", False) and planner_name != "llm":
        raise ValueError("--no-fallback 只能和 --planner llm 一起使用")
    if planner_name in {"fake", "scripted"}:
        raw_script = args.script or "imaging.quality,imaging.measure,safety.red_flags,finalize"
        planner = ScriptedPlanner(parse_script(raw_script))
    elif planner_name == "llm":
        planner = LLMPlanner(
            bundle.planner or model,
            registry,
            allow_fallback=not getattr(args, "no_fallback", False),
        )
    else:
        planner = RulePlanner()

    runtime = AgentRuntime(
        model,
        rag,
        settings,
        planner=planner,
        registry=registry,
        reporter=bundle.reporter,
    )
    from uuid import uuid4

    request_id = f"cli-{uuid4().hex[:10]}"
    out_dir = Path(args.out) if getattr(args, "out", None) else None
    if args.trace_out:
        trace_path = Path(args.trace_out)
    elif out_dir is not None:
        trace_path = out_dir / "trace.jsonl"
    else:
        trace_path = Path(settings.agent.trace_dir) / f"agent-{request_id}.jsonl"
    session_id: str | None = None
    if getattr(args, "events", None):
        from medvlm.agent import AgentController, ControllerState, EventStore

        event_store = EventStore(Path(args.events))
        controller = AgentController(
            runtime,
            event_store,
            session_id=getattr(args, "session_id", None),
            confirmation_mode=bool(getattr(args, "confirmation_mode", False)),
        )
        controller.start(
            image,
            args.prompt or "",
            modality=args.modality,
            request_id=request_id,
        )
        session_id = controller.session_id
        try:
            while controller.state is ControllerState.RUNNING:
                outcome = controller.step()
                if outcome is not None and outcome.requires_confirmation:
                    decision = outcome.decision
                    print(
                        f"待确认：{decision.tool or decision.action} "
                        f"{decision.arguments if decision else {}}",
                        file=sys.stderr,
                    )
                    if getattr(args, "auto_confirm", False):
                        controller.confirm()
                    else:
                        answer = input("确认生成最终报告？[y/N] ").strip().lower()
                        if answer in {"y", "yes"}:
                            controller.confirm()
                        else:
                            controller.reject("operator rejected finalize")
                            print(
                                "已驳回：Agent 会按意见重写一版再请求确认。",
                                file=sys.stderr,
                            )
        finally:
            controller.save()
            result = controller.result()
            controller.close()
        print(
            f"会话：{controller.session_id}；事件：{event_store.session_dir(controller.session_id)}",
            file=sys.stderr,
        )
    else:
        result = runtime.run(
            image,
            args.prompt,
            modality=args.modality,
            request_id=request_id,
            trace_path=trace_path,
        )

    review_record = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if review:
            if result.status != "completed":
                raise ValueError(
                    f"--review 只支持 completed 结果，当前为 {result.status}；未生成草稿"
                )
            from medvlm.review import create_review

            review_record = create_review(
                out_dir,
                report=result.report,
                image=str(args.image),
                prompt=args.prompt,
                model=result.model,
                profile=settings.deployment.profile,
                request_id=result.request_id,
                review_id=result.request_id,
                trace_path=result.trace_path,
                facts=[fact.to_dict() for fact in result.facts],
                verification=result.verification,
                safe_mode=result.safe_mode,
                provenance=_draft_provenance(
                    result,
                    planner_name=planner_name,
                    session_id=session_id,
                ),
            )
            if getattr(args, "review_db", None):
                from medvlm.review_store import ReviewStore

                with ReviewStore(args.review_db) as store:
                    store.register(
                        review_record,
                        out_dir=out_dir,
                        case_id=result.request_id,
                        latency_ms=result.latency_ms,
                        result_path=out_dir / "result.json",
                    )
            print(
                f"草稿已写入 {out_dir / 'draft.md'}；等待医生复核（review.json）",
                file=sys.stderr,
            )
        else:
            (out_dir / "report.md").write_text(result.report + "\n", encoding="utf-8")
        print(f"运行产物已写入: {out_dir}", file=sys.stderr)

    payload = result.to_dict()
    if review_record is not None:
        payload["review"] = review_record
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(result.to_markdown())
        if review_record is not None:
            print(
                f"\n> 草稿待复核：`{out_dir / 'draft.md'}` ｜ "
                f"`python -m medvlm agent review --dir {out_dir} --approve --reviewer <姓名>`"
            )
    return 0 if result.status in {"completed", "refused"} else 1


def _cmd_agent_review(args: argparse.Namespace) -> int:
    from medvlm.review import approve_review, reject_review

    out_dir = Path(args.dir)
    note = getattr(args, "note", "") or ""
    if args.reject and getattr(args, "report", None):
        raise ValueError("--report 只能与 --approve 一起使用")

    if args.approve:
        edited = None
        report_path = getattr(args, "report", None)
        if report_path:
            path = Path(report_path)
            if not path.is_file():
                raise FileNotFoundError(f"找不到医生修改后的报告：{path}")
            edited = path.read_text(encoding="utf-8").strip()
            if not edited:
                raise ValueError(f"医生修改后的报告为空：{path}")
        record = approve_review(
            out_dir,
            reviewer=args.reviewer,
            note=note,
            report=edited,
        )
    else:
        record = reject_review(out_dir, reviewer=args.reviewer, note=note)

    if getattr(args, "db", None):
        from medvlm.review_store import ReviewStore

        review_id = str(record.get("review_id") or record.get("request_id") or out_dir.name)
        with ReviewStore(args.db) as store:
            store.decide(
                review_id,
                status=record["status"],
                reviewer=record["reviewer"],
                note=record.get("note") or "",
            )

    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=2))
    else:
        print(
            f"复核状态: {record['status']} ｜ reviewer: {record['reviewer']} ｜ "
            f"报告: {record.get('final_path') or '未生成'}"
        )
    return 0


def _cmd_agent_reviews(args: argparse.Namespace) -> int:
    from medvlm.review_store import ReviewStore

    with ReviewStore(args.db) as store:
        if args.reviews_command == "stats":
            payload: object = store.stats()
        elif args.reviews_command == "next":
            payload = store.next_pending()
        else:
            payload = store.list(
                status=getattr(args, "status", None),
                limit=getattr(args, "limit", 20),
            )

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.reviews_command == "stats":
        assert isinstance(payload, dict)
        print(
            f"total={payload['total']} awaiting={payload['awaiting_review']} "
            f"approved={payload['approved']} rejected={payload['rejected']} "
            f"approval_rate={payload['approval_rate']:.1%} "
            f"mean_latency={payload['mean_latency_ms']:.0f}ms"
        )
        return 0
    if payload is None:
        print("没有待复核记录")
        return 0
    rows = payload if isinstance(payload, list) else [payload]
    for row in rows:
        print(
            f"{row['review_id']}  {row['status']:<16}  {row['group_name'] or '-':<12}  "
            f"{row['decision'] or '-':<8}  {row['reviewer'] or '-'}  {row['out_dir']}"
        )
    return 0



def _cmd_agent_sessions(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from medvlm.agent import EventStore, build_trajectory

    store = EventStore(Path(args.events))
    rows = []
    for session_id in store.session_ids():
        trajectory = build_trajectory(store.list(session_id))
        rows.append(
            {
                "session_id": session_id,
                "state": trajectory.state or "unknown",
                "status": trajectory.status or "-",
                "steps": len(trajectory.steps),
                "events": trajectory.event_count,
                "ok": trajectory.ok,
            }
        )
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print(f"没有事件会话：{args.events}")
        return 0
    print(f"{'session':<32}  {'state':<22}  {'status':<14}  steps  events  ok")
    for row in rows:
        print(
            f"{row['session_id']:<32}  {row['state']:<22}  {row['status']:<14}  "
            f"{row['steps']:>5}  {row['events']:>6}  {row['ok']}"
        )
    return 0


def _cmd_agent_replay(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from medvlm.agent import EventStore, load_trajectory

    store = EventStore(Path(args.events))
    if args.session not in store.session_ids():
        print(f"没有这个会话：{args.session}（--events {args.events}）")
        return 2
    trajectory = load_trajectory(store, args.session)
    if args.json:
        print(json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2))
        return 0 if trajectory.ok else 1

    print(
        f"会话 {trajectory.session_id}  state={trajectory.state or 'unknown'}  "
        f"status={trajectory.status or '-'}  events={trajectory.event_count}"
    )
    for step in trajectory.steps:
        action = step.action
        tool = action.tool if action.type == "tool" else "-"
        head = f"#{step.index + 1:<2} {action.type:<8} {tool or '-':<18}"
        if step.rejected:
            print(f"{head} rejected")
            continue
        observation = step.observation
        if observation is None:
            print(f"{head} <no observation>")
            continue
        detail = observation.error or observation.summary
        print(
            f"{head} ok={observation.ok!s:<5} {observation.latency_ms:>7.1f}ms  "
            f"{detail[:80]}"
        )
        if step.confirmed:
            print(f"{'':<6}confirmed by reviewer")
    if trajectory.problems:
        print("问题：")
        for problem in trajectory.problems:
            print(f"  - {problem}")
        return 1
    print("轨迹一致")
    return 0


def _cmd_case(args: argparse.Namespace, settings: Settings) -> int:
    try:
        from medvlm.workflow import CaseRunner
        from medvlm.workflow.store import find_case, load_manifest
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的友好提示
        raise RuntimeError(
            "M2 工作流需要可选依赖：pip install -e '.[workflow]'"
        ) from exc

    command = args.case_command
    runner: CaseRunner
    if command in {"run", "batch"}:
        from medvlm.factory import build_rag
        from medvlm.models import create_model

        model = create_model(settings.model)
        rag = build_rag(settings) if settings.rag.enabled else None
        runner = CaseRunner(settings, model=model, rag=rag)
    else:
        runner = CaseRunner(settings, rag=None)

    try:
        if command == "run":
            specs = load_manifest(args.manifest)
            spec = find_case(specs, args.case_id)
            payload = runner.run_case(spec, review=args.review, force=args.force)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_case_summary(payload))
                if payload.get("report"):
                    print("\n" + str(payload["report"]))
            return 1 if payload.get("status") == "failed" else 0

        if command == "batch":
            specs = load_manifest(args.manifest)
            summary = runner.run_batch(
                specs,
                resume=args.resume,
                force=args.force,
                review=args.review,
                max_cases=args.max_cases,
            )
            if args.json:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                for item in summary["results"]:
                    print(_format_case_summary(item))
                print(
                    "汇总: total={total} completed={completed} refused={refused} "
                    "rejected={rejected} failed={failed} awaiting={awaiting_review} "
                    "skipped={skipped}".format(**summary)
                )
            return 1 if summary["failed"] else 0

        if command == "review":
            decision = "approve" if args.approve else "reject"
            payload = runner.review_case(
                args.case_id,
                decision,
                reviewer=args.reviewer,
                note=args.note,
            )
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_case_summary(payload))
            return 1 if payload.get("status") == "failed" else 0

        if command == "status":
            payload = runner.status(args.case_id)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            elif isinstance(payload, list):
                if not payload:
                    print("暂无病例。")
                for item in payload:
                    print(_format_case_summary(item))
            else:
                print(_format_case_summary(payload))
            return 0

        raise ValueError(f"未知 case 子命令: {command}")  # pragma: no cover
    finally:
        runner.close()


def _format_case_summary(payload: dict) -> str:
    if not isinstance(payload, dict):
        return str(payload)
    parts = [
        str(payload.get("case_id") or "?"),
        str(payload.get("status") or "?"),
    ]
    if payload.get("patient_id"):
        parts.append(f"patient={payload['patient_id']}")
    if payload.get("attempts") is not None:
        parts.append(f"attempts={payload['attempts']}")
    if payload.get("safe_mode"):
        parts.append("safe_mode")
    review = payload.get("review") or {}
    if review:
        parts.append(f"review={review.get('decision')}")
    if payload.get("error"):
        parts.append(f"error={payload['error']}")
    return "  ".join(parts)


def _cmd_rag_query(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.factory import build_rag

    engine = build_rag(settings)
    if engine is None:
        raise ValueError("RAG 已被禁用")
    hits = engine.retrieve(args.query, top_k=args.top_k)
    if not hits:
        print("未检索到相关条目。")
        return 0
    for index, hit in enumerate(hits, start=1):
        print(f"[{index}] {hit.document.title}  ({hit.document.source}, score={hit.score:.3f})")
        print(f"    {hit.document.text[:200]}...")
    return 0


def _cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.evaluate import load_cases, run_benchmark, to_markdown
    from medvlm.factory import build_pipeline

    dataset_path = Path(args.dataset)
    cases = load_cases(dataset_path)
    pipeline = build_pipeline(settings)
    report = run_benchmark(pipeline, cases, base_dir=dataset_path.parent, limit=args.limit)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report["generated_at"].replace(":", "").replace("-", "")
    json_path = out_dir / f"eval-{stamp}.json"
    md_path = out_dir / f"eval-{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")

    print(to_markdown(report))
    print(f"报告已写入: {json_path} / {md_path}")
    return 0 if report["failed"] == 0 else 1


def _cmd_deid(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.dicom import anonymized_copy

    removed = anonymized_copy(args.input, args.output)
    print(f"已生成去标识化副本: {args.output}")
    print(f"移除 PHI 字段 {len(removed)} 个: {', '.join(removed) if removed else '(无)'}")
    return 0


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    from medvlm.doctor import collect

    checks = collect(settings)
    for check in checks:
        print(check.render())
    failed = [check for check in checks if not check.ok]
    if failed:
        print(f"\n{len(failed)} 项未通过，请按提示修复后再启动服务。")
        return 2
    print("\n体检通过，可以启动服务。")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

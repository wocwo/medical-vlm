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

    return parser


def main(argv: list[str] | None = None) -> int:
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
    }
    try:
        return handlers[args.command](args, settings)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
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

"""Gradio 演示界面（可选依赖）。

界面只做“输入输出编排”，所有业务逻辑仍然走 ``DiagnosisPipeline``，
避免出现“Web 端行为和 API 不一致”的经典问题。
"""

from __future__ import annotations

import logging
from typing import Any

from medvlm.config import Settings

logger = logging.getLogger(__name__)

PROMPT_TEMPLATES = {
    "综合分析": "请分析这张医学影像，给出影像所见、鉴别诊断与建议。",
    "影像所见": "请只描述这张影像中的客观所见，不要给出诊断。",
    "鉴别诊断": "基于这张影像，列出可能的鉴别诊断及支持/反对的影像征象。",
    "结构化报告": "请按「检查部位 / 影像所见 / 印象 / 建议」输出结构化报告。",
}


def build_ui(settings: Settings, pipeline: Any | None = None):
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise RuntimeError("需要 gradio：pip install 'medvlm[ui]'") from exc

    if pipeline is None:
        from medvlm.factory import build_pipeline

        pipeline = build_pipeline(settings)

    def diagnose(image, prompt: str, use_rag: bool, max_tokens: int, temperature: float):
        if image is None:
            return "请先上传影像。", "", ""
        result = pipeline.diagnose(
            image,
            prompt,
            use_rag=use_rag,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        references = "\n".join(
            f"- **[{index}] {ref.title}**（{ref.source}，相似度 {ref.score:.2f}）\n  {ref.excerpt}"
            for index, ref in enumerate(result.references, start=1)
        ) or "_未检索到参考资料_"
        meta = (
            f"- 模型：`{result.model}`\n"
            f"- RAG：{'启用' if result.rag_enabled else '关闭'}\n"
            f"- 耗时：{result.latency_ms:.0f} ms\n"
            f"- 风险提示：{('、'.join(result.risk_flags)) or '无'}"
        )
        return result.to_markdown(), references, meta

    def rag_query(query: str, top_k: int):
        if pipeline.rag is None:
            return "_RAG 未启用_"
        refs = pipeline.rag_query(query, top_k=int(top_k))
        if not refs:
            return "_未检索到结果_"
        return "\n".join(
            f"### [{index}] {ref.title}\n- 来源：{ref.source}\n- 相似度：{ref.score:.3f}\n\n{ref.excerpt}\n"
            for index, ref in enumerate(refs, start=1)
        )

    with gr.Blocks(title="MedVLM", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# MedVLM · 医学影像辅助分析\n"
            "> ⚠️ **研究原型，非医疗器械**。输出仅供研究与教学参考，不能用于临床诊断。"
        )
        with gr.Tab("影像诊断"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="pil", label="上传影像（JPEG/PNG 等）", height=360)
                    template = gr.Dropdown(
                        choices=list(PROMPT_TEMPLATES), value="综合分析", label="提示词模板"
                    )
                    prompt_input = gr.Textbox(
                        value=PROMPT_TEMPLATES["综合分析"], label="提示词", lines=3
                    )
                    use_rag = gr.Checkbox(value=settings.rag.enabled, label="启用知识库检索")
                    with gr.Accordion("高级参数", open=False):
                        max_tokens = gr.Slider(64, 2048, value=512, step=64, label="最大生成 Token")
                        temperature = gr.Slider(0.0, 1.5, value=0.3, step=0.1, label="温度")
                    run_button = gr.Button("生成报告", variant="primary")
                with gr.Column():
                    report_output = gr.Markdown("等待生成…")
                    meta_output = gr.Markdown()
            references_output = gr.Markdown()
            template.change(lambda name: PROMPT_TEMPLATES.get(name, ""), template, prompt_input)
            run_button.click(
                diagnose,
                inputs=[image_input, prompt_input, use_rag, max_tokens, temperature],
                outputs=[report_output, references_output, meta_output],
            )
        with gr.Tab("知识库检索"):
            query_input = gr.Textbox(label="检索内容", placeholder="例如：脑出血 CT 表现")
            top_k = gr.Slider(1, 10, value=5, step=1, label="返回条数")
            query_button = gr.Button("检索")
            query_output = gr.Markdown()
            query_button.click(rag_query, [query_input, top_k], query_output)
        gr.Markdown(
            "### 使用边界\n"
            "- 上传的影像应已去除患者身份信息；本项目不会主动上传数据到第三方。\n"
            "- 危险信号（如剧烈头痛、意识障碍）请立即就医，不要等待模型结果。"
        )
    return demo


def launch_ui(settings: Settings, *, share: bool = False) -> None:
    demo = build_ui(settings)
    demo.queue().launch(
        server_name=settings.server.host,
        server_port=settings.server.port,
        share=share,
        show_error=True,
    )

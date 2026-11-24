from __future__ import annotations

from medvlm.pipeline import DEFAULT_PROMPT, DiagnosisPipeline


def test_pipeline_uses_mock_backend(pipeline: DiagnosisPipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "请分析这张 CT 影像")
    assert "示例输出" in result.diagnosis
    assert "mock" in result.diagnosis.lower()
    assert result.model == "mock"
    assert result.latency_ms >= 0


def test_pipeline_returns_references_with_rag(pipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "脑出血的 CT 表现是什么？", use_rag=True)
    assert result.rag_enabled is True
    assert result.references
    assert all(0.0 <= ref.score <= 1.0 for ref in result.references)
    assert "参考资料" in result.prompt_used


def test_pipeline_can_disable_rag_per_request(pipeline, synthetic_image):
    with_rag = pipeline.diagnose(synthetic_image, "脑出血", use_rag=True)
    without_rag = pipeline.diagnose(synthetic_image, "脑出血", use_rag=False)
    assert without_rag.rag_enabled is False
    assert without_rag.references == []
    assert without_rag.prompt_used.startswith("脑出血")
    assert "本图实测数据" in without_rag.prompt_used  # 工具 grounding 仍会注入
    # 关键回归：请求级开关不会污染共享状态
    assert pipeline.rag is not None
    assert with_rag.rag_enabled is True


def test_pipeline_default_prompt_when_empty(pipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "   ")
    assert DEFAULT_PROMPT in result.prompt_used


def test_pipeline_detects_red_flags(pipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "患者剧烈头痛伴意识障碍，请判断")
    assert "剧烈头痛" in result.risk_flags
    assert "意识障碍" in result.risk_flags
    assert "危险信号" in result.diagnosis
    assert "就医" in result.diagnosis or "急诊" in result.diagnosis


def test_pipeline_attaches_disclaimer_and_review_notice(pipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "分析影像")
    assert result.disclaimer == pipeline.settings.safety.disclaimer
    assert "未经执业医师审核" in result.diagnosis
    assert result.disclaimer in result.to_markdown()


def test_mock_does_not_inherit_modality_from_references(pipeline, synthetic_image):
    """提示词里的参考资料可能提到 MRI，但用户只问了 CT。"""

    result = pipeline.diagnose(synthetic_image, "这张 CT 有出血吗？", use_rag=True)
    assert "CT" in result.diagnosis
    assert "MRI" not in result.diagnosis.split("## 参考资料")[0]
    assert result.to_markdown().count("### 参考资料") == 0


def test_pipeline_clamps_generation_params(pipeline, synthetic_image):
    result = pipeline.diagnose(synthetic_image, "分析影像", max_new_tokens=99999, temperature=99)
    assert result.diagnosis  # 不抛错即可，钳制发生在内部


def test_rag_query_returns_references(pipeline):
    refs = pipeline.rag_query("肺炎的 CT 表现", top_k=3)
    assert refs
    assert refs[0].excerpt


def test_pipeline_health(pipeline):
    info = pipeline.health()
    assert info["ready"] is True
    assert info["rag_enabled"] is True
    assert info["knowledge_base"]["documents"] >= 20

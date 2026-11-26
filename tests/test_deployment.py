"""部署 profile、Ports 与 API adapter 的契约测试。"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from PIL import Image

from medvlm.adapters import openai_compat
from medvlm.adapters.mock import MockTextModel
from medvlm.adapters.openai_compat import (
    ApiError,
    OpenAICompatTextModel,
    OpenAICompatVisionModel,
    _post_json,
)
from medvlm.adapters.router import resolve_models
from medvlm.agent import AgentRuntime, LLMPlanner, ScriptedPlanner, parse_script
from medvlm.agent.state import AgentContext, AgentState
from medvlm.config import PROJECT_ROOT, DeploymentSettings, Settings
from medvlm.models.mock import MockVLM
from medvlm.privacy import deidentify_text


class _Response:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _deployment(**overrides) -> DeploymentSettings:
    values = {
        "profile": "hybrid",
        "image_upload": "never",
        "text_upload": "deidentified",
        "api_base_url": "https://api.example/v1",
        "api_model": "test-model",
    }
    values.update(overrides)
    return DeploymentSettings(**values)


# ------------------------------------------------------------------ privacy
def test_deidentify_removes_phi_but_keeps_clinical_numbers():
    text = (
        "患者姓名：张三，电话13800138000，邮箱zhang@example.com，"
        "身份证110101199001011234；CT 值 80 HU，面积 233 mm²。"
    )
    redacted = deidentify_text(text)

    assert "张三" not in redacted
    assert "13800138000" not in redacted
    assert "zhang@example.com" not in redacted
    assert "110101199001011234" not in redacted
    assert "80 HU" in redacted
    assert "233 mm²" in redacted
    assert "[NAME]" in redacted


# ------------------------------------------------------------------ config
def test_local_profile_rejects_uploads():
    with pytest.raises(ValueError, match="local profile"):
        DeploymentSettings(image_upload="allowed").validate()


def test_hybrid_profile_requires_api_model_and_text_policy():
    with pytest.raises(ValueError, match="api_model"):
        DeploymentSettings(profile="hybrid", text_upload="deidentified").validate()
    with pytest.raises(ValueError, match="text_upload"):
        _deployment(text_upload="none", api_model="m").validate()


def test_hybrid_profile_cannot_upload_images():
    with pytest.raises(ValueError, match="image_upload=never"):
        _deployment(image_upload="allowed").validate()


def test_cloud_profile_requires_explicit_image_upload():
    with pytest.raises(ValueError, match="image_upload=allowed"):
        _deployment(profile="cloud", image_upload="never").validate()
    with pytest.raises(ValueError, match="text_upload"):
        _deployment(profile="cloud", image_upload="allowed", text_upload="none").validate()
    _deployment(profile="cloud", image_upload="allowed").validate()


def test_default_settings_still_validate_as_local():
    settings = Settings().validate()
    assert settings.deployment.profile == "local"
    assert settings.deployment.image_upload == "never"


def test_hybrid_example_config_loads():
    settings = Settings.load(PROJECT_ROOT / "configs" / "serve.hybrid.example.yaml")
    assert settings.deployment.profile == "hybrid"
    assert settings.deployment.image_upload == "never"
    assert settings.deployment.text_upload == "deidentified"
    assert settings.agent.planner == "llm"


# ------------------------------------------------------------------ router
def test_local_profile_never_builds_api_planner():
    local = MockVLM()
    bundle = resolve_models(Settings(), local)

    assert bundle.profile == "local"
    assert bundle.planner is None
    assert bundle.reporter is local


def test_hybrid_profile_uses_api_text_and_local_reporter():
    local = MockVLM()
    settings = Settings(deployment=_deployment())
    bundle = resolve_models(settings, local)

    assert bundle.profile == "hybrid"
    assert bundle.planner is not None
    assert bundle.planner.name == "api:test-model"
    assert bundle.reporter is local
    assert bundle.planner.transform is deidentify_text


def test_cloud_profile_uses_api_for_planner_and_reporter():
    local = MockVLM()
    settings = Settings(deployment=_deployment(profile="cloud", image_upload="allowed"))
    bundle = resolve_models(settings, local)

    assert bundle.profile == "cloud"
    assert bundle.reporter is not local
    assert bundle.reporter.name == "api-vlm:test-model"


# ------------------------------------------------------------------ API adapter
def test_text_adapter_sends_transformed_prompt_and_bearer_token(monkeypatch):
    captured: dict = {}
    monkeypatch.setenv("TEST_API_KEY", "secret-token")

    def fake_post(url, payload, *, headers, timeout_s, max_retries):
        captured.update(url=url, payload=payload, headers=headers)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(openai_compat, "_post_json", fake_post)
    settings = _deployment()
    settings.api_key_env = "TEST_API_KEY"
    model = OpenAICompatTextModel(settings, transform=deidentify_text)

    result = model.complete("患者姓名：张三，CT 值 80 HU", max_new_tokens=64)

    assert result == "ok"
    assert captured["url"] == "https://api.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-token"
    assert captured["payload"]["max_tokens"] == 64
    assert "张三" not in captured["payload"]["messages"][0]["content"]
    assert "80 HU" in captured["payload"]["messages"][0]["content"]


def test_vision_adapter_encodes_image_and_redacts_text(monkeypatch):
    captured: dict = {}

    def fake_post(url, payload, *, headers, timeout_s, max_retries):
        captured.update(url=url, payload=payload)
        return {"choices": [{"message": {"content": "report"}}]}

    monkeypatch.setattr(openai_compat, "_post_json", fake_post)
    settings = _deployment(profile="cloud", image_upload="allowed")
    model = OpenAICompatVisionModel(settings, transform=deidentify_text)

    result = model.generate(Image.new("RGB", (8, 8), (0, 0, 0)), "患者姓名：张三")

    assert result == "report"
    content = captured["payload"]["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert "张三" not in content[0]["text"]
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_post_json_does_not_retry_4xx(monkeypatch):
    calls = []

    def fail(request, timeout):  # noqa: ANN001
        calls.append(request)
        raise urllib.error.HTTPError(
            request.full_url, 400, "bad request", {}, io.BytesIO(b'{"error":"bad"}')
        )

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", fail)

    with pytest.raises(ApiError, match="HTTP 400"):
        _post_json("https://api.example/v1/chat/completions", {"x": 1}, max_retries=2)
    assert len(calls) == 1


def test_post_json_retries_5xx(monkeypatch):
    calls = []

    def flaky(request, timeout):  # noqa: ANN001
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 503, "unavailable", {}, io.BytesIO(b"busy")
            )
        return _Response({"ok": True})

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)

    result = _post_json("https://api.example/v1/chat/completions", {"x": 1}, max_retries=2)

    assert result == {"ok": True}
    assert len(calls) == 2


# ------------------------------------------------------------------ planner port
def test_llm_planner_uses_text_complete_without_image():
    state = AgentState(
        AgentContext(
            image=Image.new("RGB", (32, 32), (0, 0, 0)),
            question="CT 有出血吗？",
            settings=Settings(),
            model=MockVLM(),
        )
    )
    model = MockTextModel(['{"action":"tool","tool":"imaging.quality","arguments":{}}'])
    planner = LLMPlanner(model)

    decision = planner.decide(state)

    assert decision.tool == "imaging.quality"
    assert model.prompts
    assert "当前允许动作" in model.prompts[0]


# ------------------------------------------------------------------ reporter port
class RecordingVision:
    name = "recording-vision"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, image, prompt, **kwargs):  # noqa: ANN001, ANN003
        self.prompts.append(prompt)
        return "图像显示高密度影，建议结合临床复核。"


def test_runtime_uses_reporter_instead_of_planner_model():
    image = Image.open(
        PROJECT_ROOT / "data" / "eval" / "hallucination" / "images" / "syn-abn-001.png"
    ).convert("RGB")
    reporter = RecordingVision()
    runtime = AgentRuntime(
        MockVLM(),
        None,
        Settings(),
        planner=ScriptedPlanner(
            parse_script("imaging.quality,imaging.measure,finalize")
        ),
        reporter=reporter,
    )

    result = runtime.run(image, "这张 CT 有没有出血？", modality="CT")

    assert result.status in {"completed", "refused"}
    assert reporter.prompts
    assert "syn-abn-001" not in reporter.prompts[0]

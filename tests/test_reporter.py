"""Deployment profile decides which model reads the image."""

from __future__ import annotations

from medvlm.config import Settings
from medvlm.models.mock import MockVLM
from medvlm.models.reporter import create_reporter


def _cloud_settings() -> Settings:
    settings = Settings()
    settings.deployment.profile = "cloud"
    settings.deployment.api_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    settings.deployment.api_model = "qwen3-vl-plus"
    settings.deployment.image_upload = "allowed"
    settings.deployment.text_upload = "deidentified"
    return settings


def test_cloud_profile_uses_the_api_reporter_without_loading_weights(monkeypatch) -> None:
    settings = _cloud_settings()
    monkeypatch.setenv("MEDVLM_API_KEY", "sk-test")

    reporter = create_reporter(settings)

    assert reporter.name == "api-vlm:qwen3-vl-plus"


def test_cloud_profile_does_not_need_the_mock_backend(monkeypatch) -> None:
    settings = _cloud_settings()
    settings.model.backend = "mock"  # 占位配置不应影响云端 Reporter
    monkeypatch.setenv("MEDVLM_API_KEY", "sk-test")

    assert create_reporter(settings).name.startswith("api-vlm:")


def test_local_profile_keeps_the_local_backend() -> None:
    settings = Settings()

    reporter = create_reporter(settings)

    assert isinstance(reporter, MockVLM)

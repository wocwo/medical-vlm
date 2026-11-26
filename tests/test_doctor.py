from __future__ import annotations

from pathlib import Path

from medvlm.config import DeploymentSettings
from medvlm.doctor import (
    Check,
    check_deployment,
    check_disk,
    check_index,
    check_model_files,
    estimate_vram_gb,
)


def test_check_render_marks_failures():
    ok = Check("cuda", True, "free=3.2GB").render()
    bad = Check("cuda", False, "no cuda", "install cuda torch").render()
    assert "OK" in ok
    assert "FAIL" in bad
    assert "install cuda torch" in bad


def test_model_files_missing(settings):
    settings.model.name_or_path = "does/not/exist"
    assert check_model_files(settings).ok is False


def test_model_files_incomplete(tmp_path: Path, settings):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    settings.model.name_or_path = str(model)
    check = check_model_files(settings)
    assert check.ok is False
    assert "safetensors" in check.detail


def test_model_files_ok(tmp_path: Path, settings):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model-00001-of-00001.safetensors").write_bytes(b"0" * 1024)
    settings.model.name_or_path = str(model)
    check = check_model_files(settings)
    assert check.ok is True
    assert "1 个分片" in check.detail


def test_estimate_vram_scales_with_quantization(tmp_path: Path, settings):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model-00001-of-00001.safetensors").write_bytes(b"0" * (2 * 1024**3))
    settings.model.name_or_path = str(model)

    settings.model.quantization = "none"
    bf16 = estimate_vram_gb(settings)
    settings.model.quantization = "4bit"
    int4 = estimate_vram_gb(settings)

    assert int4 < bf16
    assert int4 < 2.0


def test_index_check_auto_build(settings):
    settings.rag.auto_build_index = True
    assert check_index(settings).ok is True


def test_index_check_missing_without_auto_build(settings):
    settings.rag.auto_build_index = False
    settings.rag.index_dir = settings.rag.index_dir / "missing"
    check = check_index(settings)
    assert check.ok is False
    assert "medvlm index" in check.hint


def test_disk_check(settings):
    assert check_disk(settings).ok is True


def test_deployment_local_is_ready(settings):
    check = check_deployment(settings)
    assert check.ok is True
    assert "local" in check.detail


def test_deployment_hybrid_requires_api_key(settings, monkeypatch):
    settings.deployment = DeploymentSettings(
        profile="hybrid",
        text_upload="deidentified",
        api_model="test-model",
    )
    monkeypatch.delenv(settings.deployment.api_key_env, raising=False)
    check = check_deployment(settings)
    assert check.ok is False
    assert settings.deployment.api_key_env in check.detail

    monkeypatch.setenv(settings.deployment.api_key_env, "secret")
    assert check_deployment(settings).ok is True


def test_cloud_profile_skips_local_weights(tmp_path: Path, settings):
    settings.deployment = DeploymentSettings(
        profile="cloud",
        image_upload="allowed",
        text_upload="allowed",
        api_model="test-model",
    )
    settings.model.name_or_path = str(tmp_path / "missing")
    assert check_model_files(settings).ok is True

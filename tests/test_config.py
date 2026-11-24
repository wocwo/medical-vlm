from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from medvlm.config import PROJECT_ROOT, Settings, resolve_path


def test_defaults_validate():
    settings = Settings().validate()
    assert settings.model.backend == "mock"
    assert settings.rag.enabled is True
    assert settings.safety.disclaimer


def test_yaml_overrides_defaults(tmp_path: Path):
    config = tmp_path / "serve.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {"backend": "mock", "max_new_tokens": 128},
                "rag": {"top_k": 2, "min_score": 0.6},
                "server": {"port": 9999, "cors_origins": ["http://localhost:3000"]},
            }
        ),
        encoding="utf-8",
    )
    settings = Settings.load(config, env={})
    assert settings.model.max_new_tokens == 128
    assert settings.rag.top_k == 2
    assert settings.rag.min_score == 0.6
    assert settings.server.port == 9999
    assert settings.server.cors_origins == ["http://localhost:3000"]


def test_yaml_null_stays_none(tmp_path: Path):
    config = tmp_path / "serve.yaml"
    config.write_text(
        yaml.safe_dump({"model": {"backend": "mock", "adapter_path": None}}), encoding="utf-8"
    )
    settings = Settings.load(config, env={})
    assert settings.model.adapter_path is None


def test_env_overrides_yaml(tmp_path: Path):
    config = tmp_path / "serve.yaml"
    config.write_text(yaml.safe_dump({"rag": {"top_k": 2}}), encoding="utf-8")
    settings = Settings.load(
        config,
        env={
            "MEDVLM_RAG_TOP_K": "7",
            "MEDVLM_MODEL_BACKEND": "mock",
            "MEDVLM_SERVER_API_KEY": "secret",
            "MEDVLM_RAG_ENABLED": "false",
        },
    )
    assert settings.rag.top_k == 7
    assert settings.server.api_key == "secret"
    assert settings.rag.enabled is False


def test_legacy_env_names_still_work():
    settings = Settings.load(
        env={
            "MODEL_PATH": "local/model",
            "LOAD_IN_4BIT": "true",
            "RAG_STORE_PATH": "tmp/index",
        }
    )
    assert settings.model.name_or_path == "local/model"
    assert settings.model.quantization == "4bit"
    assert str(settings.rag.index_dir).replace("\\", "/") == "tmp/index"


def test_unknown_key_rejected(tmp_path: Path):
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump({"model": {"unknown": 1}}), encoding="utf-8")
    with pytest.raises(ValueError):
        Settings.load(config)


def test_invalid_backend_rejected():
    settings = Settings()
    settings.model.backend = "gpt-9"
    with pytest.raises(ValueError):
        settings.validate()


def test_resolve_path_falls_back_to_project_root():
    resolved = resolve_path("data/kb/seed_kb.jsonl", must_exist=True)
    assert resolved.exists()
    assert resolved.is_absolute()


def test_to_dict_serialises_paths():
    data = Settings().to_dict()
    assert isinstance(data["rag"]["index_dir"], str)
    assert data["model"]["backend"] == "mock"


def test_project_root_contains_pyproject():
    assert (PROJECT_ROOT / "pyproject.toml").exists()

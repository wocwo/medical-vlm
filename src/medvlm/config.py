"""配置系统：默认值 → YAML 文件 → 环境变量（MEDVLM_<SECTION>_<FIELD>）。

设计目标
--------
1. 单一来源：所有可调参数都在这三个 dataclass 里，CLI / 服务 / 测试共用。
2. 无魔法：不依赖 python-dotenv 之类的隐式行为，环境变量与 YAML 的优先级明确。
3. 可测试：``Settings.load()`` 是纯函数，便于在测试里构造最小配置。

环境变量示例::

    MEDVLM_MODEL_BACKEND=qwen2_5_vl
    MEDVLM_MODEL_NAME_OR_PATH=models/pretrained/Qwen2.5-VL-3B-Instruct
    MEDVLM_RAG_TOP_K=5
    MEDVLM_SERVER_API_KEY=secret
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from medvlm import DISCLAIMER

# 项目根目录（可编辑安装时指向仓库根；打包安装时仅用于兜底查找数据文件）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_PREFIX = "MEDVLM"

ENV_OVERRIDES: Mapping[str, str] = {
    # 常见的旧变量名 → 新变量名，方便从旧版脚本迁移
    "MODEL_PATH": "MEDVLM_MODEL_NAME_OR_PATH",
    "ADAPTER_PATH": "MEDVLM_MODEL_ADAPTER_PATH",
    "LOAD_IN_4BIT": "MEDVLM_MODEL_QUANTIZATION",
    "RAG_ENABLED": "MEDVLM_RAG_ENABLED",
    "RAG_STORE_PATH": "MEDVLM_RAG_INDEX_DIR",
}

TRUE_VALUES = {"1", "true", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "no", "n", "off", ""}
NONE_VALUES = {"none", "null", "~"}

RED_FLAG_TERMS = [
    "剧烈头痛",
    "意识障碍",
    "昏迷",
    "抽搐",
    "呼吸困难",
    "胸痛",
    "大出血",
    "活动性出血",
    "视物模糊",
    "肢体无力",
    "言语不清",
    "高热不退",
]


@dataclass
class ModelSettings:
    """推理后端配置。"""

    backend: str = "mock"  # mock | qwen2_5_vl
    name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    adapter_path: str | None = None
    dtype: str = "bfloat16"  # bfloat16 | float16 | float32 | auto
    device_map: str = "auto"
    quantization: str = "none"  # none | 4bit | 8bit
    max_new_tokens: int = 512
    temperature: float = 0.3
    top_p: float = 0.9
    do_sample: bool = False
    max_image_pixels: int = 25_000_000
    generate_timeout_s: float = 120.0

    def validate(self) -> None:
        if self.backend not in {"mock", "qwen2_5_vl"}:
            raise ValueError(f"未知模型后端: {self.backend!r}（可选 mock / qwen2_5_vl）")
        if self.quantization not in {"none", "4bit", "8bit"}:
            raise ValueError(f"未知量化方式: {self.quantization!r}")
        if self.dtype not in {"bfloat16", "float16", "float32", "auto"}:
            raise ValueError(f"未知 dtype: {self.dtype!r}")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须为正数")


@dataclass
class RAGSettings:
    """检索增强配置。"""

    enabled: bool = True
    index_dir: Path = Path("data/index/seed")
    kb_path: Path = Path("data/kb/medvlm_kb.jsonl")
    # hashing = 纯 NumPy 的字符/词哈希向量，离线可用且确定性；也可传 sentence-transformers 模型名
    embedding_model: str = "hashing"
    embedding_dim: int = 2048
    top_k: int = 3
    min_score: float = 0.15
    # 混合检索权重：0 = 纯向量，1 = 纯词面覆盖
    hybrid_alpha: float = 0.5
    max_context_chars: int = 2400
    max_excerpt_chars: int = 600
    auto_build_index: bool = True

    def validate(self) -> None:
        if self.top_k <= 0:
            raise ValueError("rag.top_k 必须为正数")
        if not 0.0 <= self.min_score <= 1.0:
            raise ValueError("rag.min_score 必须在 [0, 1] 区间")
        if not 0.0 <= self.hybrid_alpha <= 1.0:
            raise ValueError("rag.hybrid_alpha 必须在 [0, 1] 区间")
        if self.embedding_model == "hashing" and self.embedding_dim <= 0:
            raise ValueError("rag.embedding_dim 必须为正数")


@dataclass
class ServerSettings:
    """HTTP 服务配置。"""

    host: str = "127.0.0.1"
    port: int = 8080
    # 默认不开放跨域；需要前端联调时显式配置，避免 "*" + credentials 的经典问题
    cors_origins: list[str] = field(default_factory=list)
    api_key: str | None = None
    max_upload_mb: float = 10.0
    concurrency: int = 2
    request_timeout_s: float = 180.0

    def validate(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("server.port 必须在 1-65535 之间")
        if self.concurrency <= 0:
            raise ValueError("server.concurrency 必须为正数")
        if self.max_upload_mb <= 0:
            raise ValueError("server.max_upload_mb 必须为正数")


@dataclass
class SafetySettings:
    """安全与合规相关配置。"""

    disclaimer: str = DISCLAIMER
    append_disclaimer: bool = True
    require_review_notice: bool = True
    # 规则校验 + 质量闸门；失败降级为事实清单（safe_mode）
    verify_enabled: bool = True
    # 校验失败先做定向修复（删/降级），仍失败才 safe_mode
    repair_enabled: bool = True
    red_flag_terms: list[str] = field(default_factory=lambda: list(RED_FLAG_TERMS))

    def validate(self) -> None:
        if not self.disclaimer.strip():
            raise ValueError("safety.disclaimer 不能为空")


@dataclass
class AgentSettings:
    """M1 有界工具循环配置。"""

    planner: str = "rule"  # rule | fake | scripted | llm
    max_steps: int = 12
    max_tool_calls: int = 16
    max_per_tool: int = 3
    max_wall_time_s: float = 180.0
    # 单个工具的墙钟上限；超时返回 tool_timeout，而不是让一步卡死整个会话
    tool_timeout_s: float = 20.0
    # 报告比普通问答长；2B 模型在 128 token 下常被截断
    report_max_tokens: int = 256
    # LLM Planner 的 JSON 决策通常比报告短
    planner_max_tokens: int = 160
    trace_dir: Path = Path("reports/traces")

    def validate(self) -> None:
        if self.planner not in {"rule", "fake", "scripted", "llm"}:
            raise ValueError(
                f"未知 planner: {self.planner!r}（可选 rule / fake / scripted / llm）"
            )
        if self.max_steps <= 0:
            raise ValueError("agent.max_steps 必须为正数")
        if self.max_tool_calls <= 0:
            raise ValueError("agent.max_tool_calls 必须为正数")
        if self.max_per_tool <= 0:
            raise ValueError("agent.max_per_tool 必须为正数")
        if self.max_wall_time_s <= 0:
            raise ValueError("agent.max_wall_time_s 必须为正数")
        if self.tool_timeout_s <= 0:
            raise ValueError("agent.tool_timeout_s 必须为正数")
        if self.report_max_tokens <= 0:
            raise ValueError("agent.report_max_tokens 必须为正数")
        if self.planner_max_tokens <= 0:
            raise ValueError("agent.planner_max_tokens 必须为正数")


@dataclass
class WorkflowSettings:
    """M2 纵向病例工作流配置。"""

    db_path: Path = Path("data/workflow/cases.sqlite")
    checkpoint_path: Path = Path("data/workflow/checkpoints.sqlite")
    review_db_path: Path = Path("data/workflow/reviews.sqlite")
    artifacts_dir: Path = Path("reports/cases")
    max_attempts: int = 3
    review_required: bool = False
    max_cases: int = 20

    def validate(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("workflow.max_attempts 必须为正数")
        if self.max_cases <= 0:
            raise ValueError("workflow.max_cases 必须为正数")


@dataclass
class StorageSettings:
    """关系库存储：默认 SQLite，`mysql` 时所有表落到 DSN 指定的库。"""

    backend: str = "sqlite"  # sqlite | mysql
    mysql_dsn: str = ""  # mysql://user:pass@127.0.0.1:3306/medvlm

    def validate(self) -> None:
        if self.backend not in {"sqlite", "mysql"}:
            raise ValueError("storage.backend 只能是 sqlite 或 mysql")
        if self.backend == "mysql" and not self.mysql_dsn:
            raise ValueError("storage.backend=mysql 时必须配置 storage.mysql_dsn")


@dataclass
class AuthSettings:
    """账号与会话令牌。"""

    enabled: bool = True
    seed_demo: bool = True
    token_ttl_hours: float = 12.0
    doctor_invite_code: str = "MEDVLM-DOCTOR"
    demo_doctor: str = "doctor"
    demo_doctor_password: str = "doctor-demo"
    demo_patient: str = "patient"
    demo_patient_password: str = "patient-demo"

    def validate(self) -> None:
        if self.token_ttl_hours <= 0:
            raise ValueError("auth.token_ttl_hours 必须为正数")
        if not self.demo_doctor or not self.demo_patient:
            raise ValueError("auth.demo_doctor / demo_patient 不能为空")


@dataclass
class DeploymentSettings:
    """部署形态与数据边界。

    ``local``：
        全部本地，不读 API key，不允许任何上传。
    ``hybrid``：
        本地 Reporter 读影像，API 只接收脱敏文本事实；图像绝不出本地。
    ``cloud``：
        Planner 和 Reporter 都可以走 API；必须显式允许图像上传。
    """

    profile: str = "local"  # local | hybrid | cloud
    image_upload: str = "never"  # never | allowed
    text_upload: str = "none"  # none | deidentified | allowed
    api_base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "MEDVLM_API_KEY"
    api_model: str = ""
    api_timeout_s: float = 60.0
    api_max_retries: int = 2

    def validate(self) -> None:
        if self.profile not in {"local", "hybrid", "cloud"}:
            raise ValueError(
                f"未知 deployment.profile: {self.profile!r}（可选 local / hybrid / cloud）"
            )
        if self.image_upload not in {"never", "allowed"}:
            raise ValueError("deployment.image_upload 只能是 never 或 allowed")
        if self.text_upload not in {"none", "deidentified", "allowed"}:
            raise ValueError(
                "deployment.text_upload 只能是 none / deidentified / allowed"
            )
        if self.api_timeout_s <= 0:
            raise ValueError("deployment.api_timeout_s 必须为正数")
        if self.api_max_retries < 0:
            raise ValueError("deployment.api_max_retries 不能为负数")

        if self.profile == "local":
            if self.image_upload != "never" or self.text_upload != "none":
                raise ValueError("local profile 不允许上传图像或文本")
            return

        if not self.api_base_url.strip():
            raise ValueError(f"{self.profile} profile 需要 deployment.api_base_url")
        if not self.api_model.strip():
            raise ValueError(f"{self.profile} profile 需要 deployment.api_model")
        if not self.api_key_env.strip():
            raise ValueError("deployment.api_key_env 不能为空")

        if self.profile == "hybrid":
            if self.image_upload != "never":
                raise ValueError("hybrid profile 必须设置 image_upload=never")
            if self.text_upload == "none":
                raise ValueError("hybrid profile 需要 text_upload=deidentified 或 allowed")
        if self.profile == "cloud":
            if self.image_upload != "allowed":
                raise ValueError("cloud profile 必须显式设置 image_upload=allowed")
            if self.text_upload == "none":
                raise ValueError("cloud profile 需要 text_upload=deidentified 或 allowed")


@dataclass
class Settings:
    """应用总配置。"""

    model: ModelSettings = field(default_factory=ModelSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    server: ServerSettings = field(default_factory=ServerSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    workflow: WorkflowSettings = field(default_factory=WorkflowSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    auth: AuthSettings = field(default_factory=AuthSettings)
    deployment: DeploymentSettings = field(default_factory=DeploymentSettings)
    log_level: str = "INFO"
    seed: int = 42

    def validate(self) -> Settings:
        for section in (
            self.model,
            self.rag,
            self.server,
            self.safety,
            self.agent,
            self.workflow,
            self.storage,
            self.auth,
            self.deployment,
        ):
            section.validate()
        return self

    @classmethod
    def load(cls, path: str | Path | None = None, *, env: Mapping[str, str] | None = None) -> Settings:
        """加载配置：默认值 → YAML → 环境变量。"""

        settings = cls()
        env = dict(os.environ if env is None else env)

        config_path = path or env.get(f"{ENV_PREFIX}_CONFIG")
        if config_path:
            config_file = Path(config_path)
            if not config_file.exists():
                raise FileNotFoundError(f"配置文件不存在: {config_file}")
            with config_file.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            if not isinstance(data, Mapping):
                raise ValueError(f"配置文件顶层必须是映射: {config_file}")
            _apply_mapping(settings, data)

        _apply_env(settings, env)
        return settings.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": _as_dict(self.model),
            "rag": _as_dict(self.rag),
            "server": _as_dict(self.server),
            "safety": _as_dict(self.safety),
            "agent": _as_dict(self.agent),
            "workflow": _as_dict(self.workflow),
            "storage": _as_dict(self.storage),
            "auth": _as_dict(self.auth),
            "deployment": _as_dict(self.deployment),
            "log_level": self.log_level,
            "seed": self.seed,
        }


def resolve_path(path: str | Path, *, must_exist: bool = False) -> Path:
    """把相对路径解析成绝对路径：先看当前目录，再回退到仓库根目录。"""

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    fallback = (PROJECT_ROOT / candidate).resolve()
    if fallback.exists() or not must_exist:
        return fallback
    raise FileNotFoundError(f"找不到路径: {path}（已尝试 {candidate} 与 {fallback}）")


def _as_dict(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _as_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list):
        return [_as_dict(item) for item in obj]
    return obj


def _apply_mapping(obj: Any, mapping: Mapping[str, Any]) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in mapping.items():
        if key not in known:
            raise ValueError(f"未知配置项: {type(obj).__name__}.{key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, Mapping):
            _apply_mapping(current, value)
        else:
            setattr(obj, key, _coerce(value, current))


def _apply_env(settings: Settings, env: Mapping[str, str]) -> None:
    # 兼容旧变量名
    for old, new in ENV_OVERRIDES.items():
        value = env.get(old)
        if value is None:
            continue
        section, _, name = new[len(ENV_PREFIX) + 1 :].lower().partition("_")
        target = getattr(settings, section)
        if not hasattr(target, name):
            continue
        if old == "LOAD_IN_4BIT":
            enabled = _coerce(value, True)
            target.quantization = "4bit" if enabled else "none"
        else:
            setattr(target, name, _coerce(value, getattr(target, name)))

    for section_field in fields(settings):
        section_name = section_field.name
        current = getattr(settings, section_name)
        if is_dataclass(current):
            for field_ in fields(current):
                key = f"{ENV_PREFIX}_{section_name.upper()}_{field_.name.upper()}"
                if key in env:
                    setattr(current, field_.name, _coerce(env[key], getattr(current, field_.name)))
        else:
            key = f"{ENV_PREFIX}_{section_name.upper()}"
            if key in env:
                setattr(settings, section_name, _coerce(env[key], current))


def _coerce(value: Any, like: Any) -> Any:
    """按目标字段的“当前值类型”做转换，避免引入额外的 pydantic-settings 依赖。"""

    if value is None:
        # YAML 里的 null 必须保持 None，不能变成字符串 "None"
        return None

    annotation = type(like) if like is not None else str
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in NONE_VALUES and _is_nullable(like):
            return None
        value = stripped

    if isinstance(like, bool) or annotation is bool:
        if isinstance(value, bool):
            return value
        lowered = str(value).strip().lower()
        if lowered in TRUE_VALUES:
            return True
        if lowered in FALSE_VALUES:
            return False
        raise ValueError(f"无法解析布尔值: {value!r}")

    if isinstance(like, int) and not isinstance(like, bool):
        return int(value)
    if isinstance(like, float):
        return float(value)
    if isinstance(like, Path):
        return Path(str(value))
    if isinstance(like, list):
        if isinstance(value, str):
            items = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, (list, tuple)):
            items = [str(item).strip() for item in value]
        else:
            raise ValueError(f"无法解析列表: {value!r}")
        return [str(item) for item in items]
    if like is None:
        # 原本是 None 的字段（如 api_key / adapter_path）：保留字符串
        return str(value)
    return str(value)


def _is_nullable(like: Any) -> bool:
    return like is None

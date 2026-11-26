"""OpenAI-compatible HTTP adapters.

不依赖 openai SDK：医院内网常见 vLLM / Azure / 网关都兼容
``POST {base}/chat/completions``，用标准库即可，减少供应链和离线安装负担。
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from PIL import Image

from medvlm.config import DeploymentSettings


class ApiError(RuntimeError):
    """API 调用失败（网络、鉴权、响应格式）。"""


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_headers = {"Content-Type": "application/json", **(headers or {})}
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url, data=body, headers=request_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ApiError("API 响应不是 JSON 对象")
            return parsed
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            last_error = ApiError(f"HTTP {exc.code}: {detail}")
            if 400 <= exc.code < 500:
                raise last_error from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = ApiError(f"网络错误: {exc}")
        except json.JSONDecodeError as exc:
            raise ApiError(f"API 返回非 JSON: {exc}") from exc

        if attempt < max_retries:
            time.sleep(0.2 * (attempt + 1))

    raise last_error or ApiError("API 调用失败")


def _content_text(payload: dict[str, Any]) -> str:
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ApiError("API 响应缺少 choices[0].message.content") from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
        ]
        return "\n".join(part for part in parts if part)
    raise ApiError("API 响应 content 格式不支持")


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class OpenAICompatTextModel:
    """文本 Planner 的 HTTP adapter。"""

    def __init__(
        self,
        settings: DeploymentSettings,
        *,
        transform: Callable[[str], str] | None = None,
        name: str | None = None,
    ) -> None:
        self.settings = settings
        self.transform = transform
        self.name = name or f"api:{settings.api_model}"
        self._endpoint = _endpoint(settings.api_base_url)

    def _headers(self) -> dict[str, str]:
        api_key = os.environ.get(self.settings.api_key_env, "").strip()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:
        text = self.transform(prompt) if self.transform is not None else prompt
        payload = {
            "model": self.settings.api_model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_new_tokens,
            "temperature": temperature if do_sample else 0.0,
            "top_p": top_p,
        }
        response = _post_json(
            self._endpoint,
            payload,
            headers=self._headers(),
            timeout_s=self.settings.api_timeout_s,
            max_retries=self.settings.api_max_retries,
        )
        return _content_text(response)


class OpenAICompatVisionModel:
    """云端 Reporter 的 HTTP adapter（图像会以 data URL 上传）。"""

    def __init__(
        self,
        settings: DeploymentSettings,
        *,
        transform: Callable[[str], str] | None = None,
        name: str | None = None,
    ) -> None:
        self.settings = settings
        self.transform = transform
        self.name = name or f"api-vlm:{settings.api_model}"
        self._endpoint = _endpoint(settings.api_base_url)

    def _headers(self) -> dict[str, str]:
        api_key = os.environ.get(self.settings.api_key_env, "").strip()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:
        text = self.transform(prompt) if self.transform is not None else prompt
        content = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": _image_data_url(image)}},
        ]
        payload = {
            "model": self.settings.api_model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": temperature if do_sample else 0.0,
            "top_p": top_p,
        }
        response = _post_json(
            self._endpoint,
            payload,
            headers=self._headers(),
            timeout_s=self.settings.api_timeout_s,
            max_retries=self.settings.api_max_retries,
        )
        return _content_text(response)


__all__ = [
    "ApiError",
    "OpenAICompatTextModel",
    "OpenAICompatVisionModel",
    "_content_text",
    "_endpoint",
    "_image_data_url",
    "_post_json",
]

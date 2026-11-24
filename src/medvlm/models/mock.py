"""确定性 mock 后端。

用途：
* 没有 GPU / 没有模型权重时，仍能跑通 HTTP 服务、RAG、评估、前端联调；
* 测试里作为可预测的替身，避免 CI 依赖大模型。

**它不具备任何真实视觉理解能力**，输出里必须显著标注这一点，
否则很容易被误当成模型效果（原项目的 demo 图 + 假指标就有这个风险）。
"""

from __future__ import annotations

import re

from PIL import Image

from medvlm.imaging import image_stats


class MockVLM:
    """返回结构化、可复现的占位报告。"""

    def __init__(self, name: str = "mock", *, delay_s: float = 0.0) -> None:
        self.name = name
        self.delay_s = delay_s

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
        if self.delay_s:
            import time

            time.sleep(self.delay_s)

        stats = image_stats(image)
        # 只从「用户问题」段落推断检查类型：提示词里还包含检索到的参考资料，
        # 那些资料可能提到 MRI/超声，直接全量匹配会串味。
        question = _user_question(prompt)
        modalities = _find_modalities(question)
        references = _parse_references(prompt)

        lines = [
            "【示例输出 · mock 后端】",
            "本结果由 MockVLM 生成，用于验证服务链路，**不包含任何真实视觉理解或医学判断**。",
            "",
            "## 影像所见",
            f"- 输入尺寸：{int(stats['width'])}×{int(stats['height'])}，灰度均值 {stats['mean']:.2f}，"
            f"标准差 {stats['std']:.2f}。",
            f"- 暗区占比 {stats['dark_ratio']:.1%}，亮区占比 {stats['bright_ratio']:.1%}。",
            f"- 提示词推断的检查类型：{modalities or '未识别'}。",
            "",
            "## 鉴别诊断",
            "- mock 后端不具备影像学推理能力，无法给出鉴别诊断。",
            "",
            "## 建议",
            "- 接入真实视觉语言模型后重新推理；本输出仅用于接口与流程联调。",
        ]
        if references:
            lines += ["", "## 参考资料"]
            lines += [
                f"- [{index}] {title}（{source}）"
                for index, (title, source) in enumerate(references, start=1)
            ]
        return "\n".join(lines)


def _user_question(prompt: str) -> str:
    match = re.search(r"用户问题：(.+?)(?:\n|$)", prompt, flags=re.DOTALL)
    return match.group(1).strip() if match else prompt


def _find_modalities(prompt: str) -> str:
    mapping = {
        "CT": ("CT", "ct", "计算机断层"),
        "MRI": ("MRI", "MR", "磁共振"),
        "X-ray": ("X-ray", "X线", "DR", "胸片"),
        "超声": ("超声", "US", "ultrasound"),
        "病理": ("病理", "HE", "切片"),
    }
    found = [name for name, keys in mapping.items() if any(key in prompt for key in keys)]
    return "、".join(found)


def _parse_references(prompt: str) -> list[tuple[str, str]]:
    """从 RAG 提示词里解析出编号条目，模拟“带引用的回答”。"""

    pattern = re.compile(r"\[(\d+)\] 标题：(.+?)\n来源：(.+?)\n", re.MULTILINE)
    return [(m.group(2).strip(), m.group(3).strip()) for m in pattern.finditer(prompt)]

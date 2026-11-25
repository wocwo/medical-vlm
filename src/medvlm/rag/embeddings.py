"""可插拔的文本向量化后端。

默认实现 ``HashingEmbedder`` 只依赖 NumPy：

* 对中文按“单字 + 相邻二字”切分，对英文按词切分；
* 使用带符号的哈希把 token 映射到固定维度，再做 L2 归一化。

它的检索质量当然不如 BGE 这类语义模型，但胜在**离线、确定、零下载**，
让项目在没有任何模型权重、没有 GPU 的机器上也能跑通端到端流程和测试。
生产/论文场景请切到 ``sentence-transformers`` 后端。
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD_RE = re.compile(rf"[{_CJK}]|[a-zA-Z]+|[0-9]+(?:\.[0-9]+)?")

# 中文虚词/高频字与英文停用词：它们在余弦相似度里只贡献噪声
STOPWORDS = {
    "的", "了", "是", "在", "有", "和", "与", "及", "或", "等", "这", "那", "其", "为",
    "着", "过", "也", "都", "就", "而", "并", "但", "如", "何", "什", "么", "怎",
    "样", "哪", "些", "个", "我", "你", "他", "她", "它", "们", "吗", "呢", "吧", "啊",
    "请", "帮", "张", "下", "上", "中", "内", "外", "可", "以", "不", "没", "说", "依", "据",
    # 报告套话里的高频单字：「征象」「显示」「图像」几乎每条知识都有，匹配上不代表相关
    "征", "象", "明", "显", "见", "影", "像", "图", "观", "察", "描", "述",
    # 报告类套话，几乎出现在每条知识里，对检索没有区分度
    "表现", "征象", "说明", "依据", "特点", "处理", "检查", "显示", "可见",
    "什么", "怎么", "如何", "是否", "可以", "需要", "请问", "帮我", "一下",
    "这张", "那张", "有没", "没有", "怎样",
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "by", "as", "at", "from", "this", "that", "these", "those",
    "it", "its", "can", "could", "should", "would", "may", "might", "do", "does", "did",
}

UNIGRAM_WEIGHT = 1.0
BIGRAM_WEIGHT = 2.0

# 分词规则一旦变化（停用表、组词方式），已有索引的向量就与新查询不再同分布。
# 把它写进 manifest，加载时强制校验，避免“悄悄用旧索引检索”。
TOKENIZER_VERSION = 2


@runtime_checkable
class Embedder(Protocol):
    """最小接口：名字、维度、批量编码。"""

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - protocol
        ...


class HashingEmbedder:
    """纯 NumPy 的确定性哈希向量（类似 fastText 的 char-ngram + hashing trick）。"""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim 必须为正数")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            weights: dict[str, float] = {}
            for token, weight in _tokenize(text):
                counts[token] = counts.get(token, 0) + 1
                weights[token] = weight
            for token, count in counts.items():
                index, sign = _hash(token, self.dim)
                # sqrt-TF × 词类型权重：二字词组比单字更具区分度
                matrix[row, index] += sign * weights[token] * (1.0 + np.log(count))
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """语义向量后端（需要 ``pip install 'medvlm[embed]'``）。"""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # ImportError 之外，torch 的 DLL 问题也可能抛 OSError
            raise ImportError(
                "使用语义向量需要可用的 sentence-transformers：pip install 'medvlm[embed]'"
            ) from exc
        self.model_name = model_name
        self.name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def create_embedder(name: str = "hashing", *, dim: int = 512, device: str | None = None) -> Embedder:
    """工厂：``hashing`` 或任意 sentence-transformers 模型名。"""

    if name in {"hashing", ""}:
        return HashingEmbedder(dim=dim)
    return SentenceTransformerEmbedder(name, device=device)


def informative_tokens(text: str) -> list[str]:
    """与向量化一致的分词结果（去掉停用词），用于混合检索的词面覆盖率。"""

    return [token for token, _ in _tokenize(text)]


def _tokenize(text: str) -> list[tuple[str, float]]:
    """中文单字 + 相邻二字（仅相邻且都不是停用字）+ 英文/数字词。

    两个容易踩的坑，这里都显式处理：

    * 标点/空格必须打断“相邻”关系，否则会拼出 ``象请``、``气怎`` 这类假词；
    * 停用字不参与组词，否则 ``有出``、``张头`` 会污染检索。
    """

    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[tuple[str, float]] = []
    previous_cjk: str | None = None
    last_end: int | None = None

    for match in _WORD_RE.finditer(normalized):
        if last_end is not None and match.start() != last_end:
            previous_cjk = None
        unit = match.group(0)
        last_end = match.end()

        if _is_cjk(unit):
            is_content = unit not in STOPWORDS
            if is_content:
                tokens.append((f"c:{unit}", UNIGRAM_WEIGHT))
            if (
                is_content
                and previous_cjk is not None
                and previous_cjk not in STOPWORDS
                and f"{previous_cjk}{unit}" not in STOPWORDS
            ):
                tokens.append((f"b:{previous_cjk}{unit}", BIGRAM_WEIGHT))
            previous_cjk = unit
        else:
            if unit not in STOPWORDS:
                tokens.append((f"w:{unit}", UNIGRAM_WEIGHT))
            previous_cjk = None
    return tokens


def _is_cjk(char: str) -> bool:
    return bool(re.fullmatch(rf"[{_CJK}]", char))


def _hash(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    sign = 1.0 if digest[0] & 1 else -1.0
    return value % dim, sign

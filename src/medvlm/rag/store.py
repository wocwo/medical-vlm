"""向量索引的持久化与检索。

存储格式刻意选了“可读、可 diff”的组合，而不是直接 pickle FAISS 对象：

.. code-block:: text

    data/index/seed/
    ├── manifest.json      # 维度、embedder、数量、构建时间
    ├── documents.jsonl    # 一条文档一行，便于人工抽查与代码审查
    └── vectors.npy        # float32，L2 归一化后的矩阵

这样做的原因：
* pickle 反序列化等于执行任意代码，公开项目里不应默认这么做；
* 索引与文档分文件存放时，一旦数量/维度对不上会静默错位，这里用 manifest 强校验；
* 小规模知识库（几万条以内）用 NumPy 矩阵乘法足够快，少一个编译依赖。

需要更大规模时再加 FAISS 后端即可，接口不变。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from medvlm.rag.embeddings import TOKENIZER_VERSION, Embedder, informative_tokens
from medvlm.rag.kb import KBDocument

MANIFEST_VERSION = 2
MANIFEST_FILE = "manifest.json"
DOCUMENTS_FILE = "documents.jsonl"
VECTORS_FILE = "vectors.npy"


class IndexMismatchError(RuntimeError):
    """索引与当前 embedder / 维度不匹配，需要重建。"""


@dataclass(frozen=True)
class Hit:
    document: KBDocument
    score: float


class VectorStore:
    """内存中的向量库 + 磁盘持久化。"""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        dim: int,
        embedder_name: str,
        documents: Sequence[KBDocument] | None = None,
        vectors: np.ndarray | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.dim = int(dim)
        self.embedder_name = embedder_name
        self._documents: list[KBDocument] = list(documents or [])
        if vectors is None:
            self._vectors = np.zeros((0, self.dim), dtype=np.float32)
        else:
            self._vectors = np.asarray(vectors, dtype=np.float32)
        # 词面 token 集合用于混合检索（不落盘，加载时按文档重建）
        self._token_sets: list[set[str]] = [
            set(informative_tokens(_embedding_text(document))) for document in self._documents
        ]
        self._title_sets: list[set[str]] = [
            set(informative_tokens(document.title)) for document in self._documents
        ]
        self._idf: dict[str, float] = {}
        self._unknown_idf: float = 1.0
        self._rebuild_idf()
        self._validate_shapes()

    # ------------------------------------------------------------------ 构建
    @classmethod
    def exists(cls, index_dir: str | Path) -> bool:
        directory = Path(index_dir)
        return all(
            (directory / name).exists() for name in (MANIFEST_FILE, DOCUMENTS_FILE, VECTORS_FILE)
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> VectorStore:
        directory = Path(index_dir)
        manifest_path = directory / MANIFEST_FILE
        if not manifest_path.exists():
            raise FileNotFoundError(f"索引不存在: {directory}（先运行 `medvlm index`）")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != MANIFEST_VERSION:
            raise IndexMismatchError(
                f"索引版本不兼容: {manifest.get('version')} != {MANIFEST_VERSION}，请重建索引"
            )
        if manifest.get("tokenizer") != TOKENIZER_VERSION:
            raise IndexMismatchError(
                f"索引由旧分词器（{manifest.get('tokenizer')}）构建，当前为 {TOKENIZER_VERSION}；"
                "请运行 `medvlm index --rebuild`"
            )

        documents = [
            KBDocument(**json.loads(line))
            for line in (directory / DOCUMENTS_FILE).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors = np.load(directory / VECTORS_FILE)
        store = cls(
            directory,
            dim=int(manifest["dim"]),
            embedder_name=str(manifest["embedder"]),
            documents=documents,
            vectors=vectors,
        )
        if manifest.get("count") not in (None, len(documents)):
            raise IndexMismatchError("索引 manifest 记录的数量与实际文档数不一致，请重建索引")
        return store

    @classmethod
    def build(
        cls,
        index_dir: str | Path,
        documents: Iterable[KBDocument],
        embedder: Embedder,
        *,
        rebuild: bool = False,
    ) -> VectorStore:
        directory = Path(index_dir)
        if cls.exists(directory) and not rebuild:
            store = cls.load(directory)
            if store.embedder_name == embedder.name and store.dim == embedder.dim:
                added = store.add(documents, embedder)
                if added:
                    store.save()
                return store
            if not rebuild:
                raise IndexMismatchError(
                    f"已有索引使用 {store.embedder_name}/{store.dim} 维，"
                    f"与当前 {embedder.name}/{embedder.dim} 维不一致；请加 --rebuild"
                )

        store = cls(directory, dim=embedder.dim, embedder_name=embedder.name)
        store.add(documents, embedder)
        store.save()
        return store

    # ------------------------------------------------------------------ 写入
    def add(self, documents: Iterable[KBDocument], embedder: Embedder) -> int:
        """增量插入；按 ``id`` 去重（幂等）。返回真正新增的条数。"""

        if embedder.dim != self.dim:
            raise IndexMismatchError(
                f"embedder 维度 {embedder.dim} 与索引维度 {self.dim} 不一致"
            )
        existing = {doc.id for doc in self._documents}
        pending: list[KBDocument] = []
        for document in documents:
            document.ensure_id()
            if document.id in existing:
                continue
            existing.add(document.id)
            pending.append(document)
        if not pending:
            return 0

        vectors = embedder.encode([_embedding_text(doc) for doc in pending])
        if vectors.shape != (len(pending), self.dim):
            raise IndexMismatchError(
                f"embedder 输出形状 {vectors.shape} 与预期 {(len(pending), self.dim)} 不符"
            )
        self._documents.extend(pending)
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._token_sets.extend(
            set(informative_tokens(_embedding_text(document))) for document in pending
        )
        self._title_sets.extend(set(informative_tokens(document.title)) for document in pending)
        self._rebuild_idf()
        return len(pending)

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            self.index_dir / DOCUMENTS_FILE,
            "\n".join(doc.model_dump_json() for doc in self._documents) + ("\n" if self._documents else ""),
        )
        _atomic_write_bytes(self.index_dir / VECTORS_FILE, _npy_bytes(self._vectors))
        manifest = {
            "version": MANIFEST_VERSION,
            "tokenizer": TOKENIZER_VERSION,
            "dim": self.dim,
            "embedder": self.embedder_name,
            "count": len(self._documents),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_write_text(
            self.index_dir / MANIFEST_FILE,
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )

    # ------------------------------------------------------------------ 查询
    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
        query_text: str | None = None,
        lexical_weight: float = 0.5,
    ) -> list[Hit]:
        """向量相似度 + 词面覆盖率的混合检索。

        纯余弦在短查询上分数普遍偏低，绝对阈值很难定；加入“查询词被文档覆盖的比例”
        后，阈值才对「这张 CT 有出血吗」这类短句稳定，同时保留语义向量的泛化能力。
        """

        if not self._documents:
            return []
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise IndexMismatchError(f"查询向量维度 {query.shape[0]} != 索引维度 {self.dim}")

        scores = self._vectors @ query
        if query_text:
            query_tokens = set(informative_tokens(query_text))
            # 分母包含“知识库里没有的词”：如果问句里大半内容库里根本没有，
            # 说明知识库覆盖不了这个问题，覆盖率就应当低，而不是被匹配上的少数词撑高。
            mass = sum(self._idf.get(token, self._unknown_idf) for token in query_tokens)
            if mass > 0:
                # 标题命中比正文命中更能说明主题相关，按字段加权（类似 BM25F 的思路）
                coverage = np.array(
                    [
                        (
                            0.7 * _idf_mass(query_tokens & body_tokens, self._idf)
                            + 0.3 * _idf_mass(query_tokens & title_tokens, self._idf)
                        )
                        / mass
                        for body_tokens, title_tokens in zip(
                            self._token_sets, self._title_sets, strict=False
                        )
                    ],
                    dtype=np.float32,
                )
                weight = min(1.0, max(0.0, lexical_weight))
                scores = (1.0 - weight) * scores + weight * coverage
        order = np.argsort(-scores)
        hits: list[Hit] = []
        for index in order:
            score = float(scores[int(index)])
            if score < min_score:
                break
            hits.append(Hit(document=self._documents[int(index)], score=min(1.0, max(0.0, score))))
            if len(hits) >= top_k:
                break
        return hits

    # ------------------------------------------------------------------ 元信息
    def stats(self) -> dict:
        return {
            "documents": len(self._documents),
            "dim": self.dim,
            "embedder": self.embedder_name,
            "index_dir": str(self.index_dir),
        }

    def _rebuild_idf(self) -> None:
        """用当前知识库的文档频率估算 IDF，供混合检索加权。"""

        df: dict[str, int] = {}
        for tokens in self._token_sets:
            for token in tokens:
                df[token] = df.get(token, 0) + 1
        total = max(1, len(self._token_sets))
        self._idf = {
            token: math.log((total + 1) / (count + 0.5)) + 1.0 for token, count in df.items()
        }
        values = sorted(self._idf.values())
        # 知识库里没出现过的词按中位数 IDF 计权：既不算“无关紧要”，也不至于让分数归零
        self._unknown_idf = values[len(values) // 2] if values else 1.0

    def _validate_shapes(self) -> None:
        if self._vectors.ndim != 2 or self._vectors.shape[1] != self.dim:
            raise IndexMismatchError(
                f"向量矩阵形状 {self._vectors.shape} 与维度 {self.dim} 不符"
            )
        if self._vectors.shape[0] != len(self._documents):
            raise IndexMismatchError(
                f"向量条数 {self._vectors.shape[0]} 与文档条数 {len(self._documents)} 不一致"
            )


def _embedding_text(document: KBDocument) -> str:
    """标题参与向量化：医疗查询里“脑出血”这类标题词往往是最强信号。"""

    return f"{document.title}\n{document.text}"


def _idf_mass(tokens: Iterable[str], idf: dict[str, float]) -> float:
    """一组 token 的 IDF 权重和（未知 token 按 1.0 计）。"""

    return sum(idf.get(token, 1.0) for token in tokens)


def _npy_bytes(array: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)

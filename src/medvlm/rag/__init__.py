"""RAG 子包：文档加载、向量化、索引、检索。"""

from medvlm.rag.embeddings import HashingEmbedder, SentenceTransformerEmbedder, create_embedder
from medvlm.rag.engine import RagEngine, RagIndexMissingError, SYSTEM_INSTRUCTIONS
from medvlm.rag.kb import KBDocument, load_documents
from medvlm.rag.store import Hit, IndexMismatchError, VectorStore

__all__ = [
    "KBDocument",
    "Hit",
    "HashingEmbedder",
    "IndexMismatchError",
    "RagEngine",
    "RagIndexMissingError",
    "SYSTEM_INSTRUCTIONS",
    "SentenceTransformerEmbedder",
    "VectorStore",
    "create_embedder",
    "load_documents",
]

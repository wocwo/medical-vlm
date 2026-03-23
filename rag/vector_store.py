"""
RAG向量存储模块
支持FAISS和Chroma向量数据库
"""
import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import numpy as np
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalVectorStore:
    """医学知识库向量存储"""
    
    def __init__(
        self,
        store_path: str = "rag/vector_store/medical_kb",
        embedding_model: str = "BAAI/bge-large-zh-v1.5",
        device: str = "cuda",
        backend: str = "faiss",  # "faiss" or "chroma"
    ):
        """
        初始化向量存储
        
        Args:
            store_path: 向量存储路径
            embedding_model: 文本嵌入模型
            device: 运行设备
            backend: 向量数据库后端 (faiss/chroma)
        """
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self.device = device
        self.backend = backend
        
        self.embedding_model = None
        self.vector_db = None
        self.documents: List[Dict] = []
        
        # 初始化embedding模型
        self._init_embedding_model()
        
        # 尝试加载已存在的索引
        self._load_index()
    
    def _init_embedding_model(self):
        """初始化文本嵌入模型"""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"加载Embedding模型: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device
            )
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            logger.info(f"Embedding维度: {self.embedding_dim}")
        except ImportError:
            raise ImportError("请安装sentence-transformers: pip install sentence-transformers")
    
    def _load_index(self):
        """加载已存在的向量索引"""
        index_file = self.store_path / f"index_{self.backend}.pkl"
        docs_file = self.store_path / "documents.json"
        
        if index_file.exists() and docs_file.exists():
            logger.info(f"加载已有索引: {index_file}")
            
            with open(index_file, 'rb') as f:
                self.vector_db = pickle.load(f)
            
            with open(docs_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            
            logger.info(f"已加载 {len(self.documents)} 条文档")
        else:
            logger.info("未找到已有索引，将创建新索引")
            self.vector_db = None
            self.documents = []
    
    def _init_faiss_index(self):
        """初始化FAISS索引"""
        try:
            import faiss
            
            # 创建FAISS索引 (使用内积作为相似度度量)
            self.vector_db = faiss.IndexFlatIP(self.embedding_dim)
            
            # 如果GPU可用，使用GPU加速
            if self.device == "cuda" and faiss.get_num_gpus() > 0:
                logger.info("使用GPU加速FAISS")
                res = faiss.StandardGpuResources()
                self.vector_db = faiss.index_cpu_to_gpu(res, 0, self.vector_db)
            
            return self.vector_db
        except ImportError:
            logger.warning("FAISS未安装，将使用CPU版")
            raise
    
    def _init_chroma_index(self):
        """初始化Chroma索引"""
        try:
            import chromadb
            from chromadb.config import Settings
            
            client = chromadb.Client(Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=str(self.store_path / "chroma_db")
            ))
            
            self.vector_db = client.get_or_create_collection(
                name="medical_knowledge",
                metadata={"hnsw:space": "cosine"}
            )
            
            return self.vector_db
        except ImportError:
            raise ImportError("请安装chromadb: pip install chromadb")
    
    def add_documents(
        self,
        documents: List[Dict[str, str]],
        batch_size: int = 32,
    ):
        """
        添加文档到向量存储
        
        Args:
            documents: 文档列表，每项包含 {"content": "...", "metadata": {...}}
            batch_size: 批处理大小
        """
        if not documents:
            logger.warning("文档列表为空")
            return
        
        logger.info(f"添加 {len(documents)} 条文档到向量存储")
        
        # 提取文本内容
        texts = [doc["content"] for doc in documents]
        
        # 生成embeddings
        logger.info("生成文本嵌入...")
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True,  # 归一化以便使用内积
                show_progress_bar=False,
            )
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        
        # 添加到向量数据库
        if self.backend == "faiss":
            self._add_to_faiss(embeddings, documents)
        elif self.backend == "chroma":
            self._add_to_chroma(embeddings, documents)
        
        # 更新文档列表
        start_idx = len(self.documents)
        for i, doc in enumerate(documents):
            doc["id"] = start_idx + i
            self.documents.append(doc)
        
        logger.info(f"成功添加 {len(documents)} 条文档")
    
    def _add_to_faiss(self, embeddings: np.ndarray, documents: List[Dict]):
        """添加到FAISS索引"""
        import faiss
        
        if self.vector_db is None:
            self._init_faiss_index()
        
        # FAISS需要float32
        embeddings = embeddings.astype('float32')
        
        # 检查是否有GPU支持
        try:
            if self.device == "cuda" and faiss.get_num_gpus() > 0:
                # 如果是GPU索引，需要先转到CPU
                if hasattr(faiss, 'index_gpu_to_cpu'):
                    self.vector_db = faiss.index_gpu_to_cpu(self.vector_db)
                
                self.vector_db.add(embeddings)
                
                # 转回GPU
                res = faiss.StandardGpuResources()
                self.vector_db = faiss.index_cpu_to_gpu(res, 0, self.vector_db)
            else:
                self.vector_db.add(embeddings)
        except AttributeError:
            # faiss-cpu版本直接添加
            self.vector_db.add(embeddings)
    
    def _add_to_chroma(self, embeddings: np.ndarray, documents: List[Dict]):
        """添加到Chroma索引"""
        if self.vector_db is None:
            self._init_chroma_index()
        
        ids = [str(len(self.documents) + i) for i in range(len(documents))]
        texts = [doc["content"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        
        self.vector_db.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> List[Dict]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回最相关的k个结果
            threshold: 相似度阈值
            
        Returns:
            相关文档列表
        """
        if self.vector_db is None or len(self.documents) == 0:
            logger.warning("向量数据库为空，请先添加文档")
            return []
        
        # 生成查询embedding
        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        
        if self.backend == "faiss":
            return self._search_faiss(query_embedding, top_k, threshold)
        elif self.backend == "chroma":
            return self._search_chroma(query, top_k, threshold)
        
        return []
    
    def _search_faiss(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        threshold: float,
    ) -> List[Dict]:
        """使用FAISS检索"""
        import faiss
        
        query_embedding = query_embedding.astype('float32')
        
        # 搜索
        scores, indices = self.vector_db.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS返回-1表示无结果
                continue
            if score < threshold:
                continue
            
            doc = self.documents[idx].copy()
            doc["score"] = float(score)
            doc["rank"] = len(results) + 1
            results.append(doc)
        
        return results
    
    def _search_chroma(
        self,
        query: str,
        top_k: int,
        threshold: float,
    ) -> List[Dict]:
        """使用Chroma检索"""
        results = self.vector_db.query(
            query_texts=[query],
            n_results=top_k,
        )
        
        formatted_results = []
        for i in range(len(results["ids"][0])):
            score = 1 - results["distances"][0][i]  # Chroma使用距离，转换为相似度
            if score < threshold:
                continue
            
            doc = {
                "id": int(results["ids"][0][i]),
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": score,
                "rank": len(formatted_results) + 1,
            }
            formatted_results.append(doc)
        
        return formatted_results
    
    def save(self):
        """保存索引和文档"""
        self.store_path.mkdir(parents=True, exist_ok=True)
        
        # 保存文档
        docs_file = self.store_path / "documents.json"
        with open(docs_file, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        
        # 保存向量索引
        if self.backend == "faiss":
            index_file = self.store_path / "index_faiss.pkl"
            import faiss
            # 如果有GPU支持且是GPU索引，转CPU后保存
            if self.device == "cuda" and hasattr(faiss, 'index_gpu_to_cpu') and faiss.get_num_gpus() > 0:
                try:
                    cpu_index = faiss.index_gpu_to_cpu(self.vector_db)
                except:
                    cpu_index = self.vector_db
            else:
                cpu_index = self.vector_db
            with open(index_file, 'wb') as f:
                pickle.dump(cpu_index, f)
        
        logger.info(f"索引已保存到: {self.store_path}")
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "total_documents": len(self.documents),
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim,
            "backend": self.backend,
            "store_path": str(self.store_path),
        }


def create_vector_store(
    knowledge_base_path: str,
    store_path: str = "rag/vector_store/medical_kb",
    embedding_model: str = "BAAI/bge-large-zh-v1.5",
    backend: str = "faiss",
) -> MedicalVectorStore:
    """
    从知识库文件创建向量存储
    
    Args:
        knowledge_base_path: 知识库JSON文件路径
        store_path: 向量存储保存路径
        embedding_model: 嵌入模型
        backend: 后端类型
        
    Returns:
        MedicalVectorStore实例
    """
    # 加载知识库
    with open(knowledge_base_path, 'r', encoding='utf-8') as f:
        knowledge_base = json.load(f)
    
    # 创建向量存储
    store = MedicalVectorStore(
        store_path=store_path,
        embedding_model=embedding_model,
        backend=backend,
    )
    
    # 添加文档
    store.add_documents(knowledge_base)
    
    # 保存
    store.save()
    
    return store

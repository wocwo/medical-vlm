"""
RAG增强的VLM推理模型
结合医学知识库和视觉语言模型
"""
import os
from pathlib import Path
from typing import Optional, Union, List, Dict
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


try:
    from model_loader import MedicalVLM, load_model
except ImportError:
    from inference.model_loader import MedicalVLM, load_model

try:
    from rag.rag_engine import MedicalRAGEngine, RAGConfig
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from rag.rag_engine import MedicalRAGEngine, RAGConfig


class RAGMedicalVLM:
    """RAG增强的医疗VLM"""
    
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        rag_enabled: bool = True,
        rag_store_path: str = "rag/vector_store/medical_kb",
        rag_top_k: int = 3,
        rag_threshold: float = 0.5,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str = "auto",
    ):
        """
        初始化RAG增强的VLM
        
        Args:
            model_path: 基础模型路径
            adapter_path: LoRA适配器路径
            rag_enabled: 是否启用RAG
            rag_store_path: RAG向量存储路径
            rag_top_k: 检索文档数
            rag_threshold: 相似度阈值
            load_in_4bit: 4bit量化
            load_in_8bit: 8bit量化
            device: 运行设备
        """
        logger.info("=" * 60)
        logger.info("初始化RAG增强医疗VLM")
        logger.info("=" * 60)
        
        # 加载VLM模型
        logger.info(f"加载VLM模型: {model_path}")
        self.vlm = load_model(
            model_path=model_path,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            device=device,
        )
        
        # 初始化RAG引擎
        self.rag_enabled = rag_enabled
        self.rag_engine = None
        
        if rag_enabled:
            logger.info(f"初始化RAG引擎: {rag_store_path}")
            rag_config = RAGConfig(
                enabled=True,
                top_k=rag_top_k,
                threshold=rag_threshold,
            )
            
            try:
                self.rag_engine = MedicalRAGEngine(
                    vector_store_path=rag_store_path,
                    config=rag_config,
                )
                stats = self.rag_engine.get_knowledge_summary()
                logger.info(f"RAG知识库: {stats.get('total_documents', 0)} 条文档")
            except Exception as e:
                logger.error(f"RAG初始化失败: {e}")
                logger.warning("将禁用RAG功能，仅使用VLM")
                self.rag_enabled = False
        
        logger.info("初始化完成!")
    
    def diagnose_with_rag(
        self,
        image: Union[Image.Image, str, Path],
        prompt: str = "请详细描述这张医学图像，并给出诊断分析。",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        return_rag_info: bool = True,
    ) -> Dict:
        """
        RAG增强的诊断
        
        Args:
            image: 医学图像
            prompt: 用户查询
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top-p采样
            return_rag_info: 是否返回RAG检索信息
            
        Returns:
            包含诊断结果和RAG信息的字典
        """
        # Step 1: RAG检索
        retrieved_docs = []
        enhanced_prompt = prompt
        
        if self.rag_enabled and self.rag_engine:
            logger.info("执行RAG检索...")
            retrieved_docs = self.rag_engine.retrieve(query=prompt)
            
            if retrieved_docs:
                logger.info(f"检索到 {len(retrieved_docs)} 条相关文档")
                # 构建增强提示词
                enhanced_prompt = self.rag_engine.build_prompt(
                    query=prompt,
                    retrieved_docs=retrieved_docs,
                )
            else:
                logger.info("未检索到相关文档，使用原始提示词")
        
        # Step 2: VLM生成
        logger.info("生成诊断报告...")
        diagnosis = self.vlm.generate(
            image=image,
            prompt=enhanced_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        
        # Step 3: 构建结果
        result = {
            "diagnosis": diagnosis,
            "prompt_used": enhanced_prompt if self.rag_enabled else prompt,
            "rag_enabled": self.rag_enabled,
        }
        
        if return_rag_info and self.rag_enabled:
            rag_info = self.rag_engine.enhance_diagnosis(
                original_diagnosis=diagnosis,
                query=prompt,
                retrieved_docs=retrieved_docs,
            )
            result["rag_info"] = rag_info
        
        return result
    
    def chat_with_rag(
        self,
        image: Union[Image.Image, str, Path],
        messages: List[Dict],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        return_rag_info: bool = False,
    ) -> Dict:
        """
        RAG增强的多轮对话
        
        Args:
            image: 医学图像
            messages: 对话历史
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            return_rag_info: 是否返回RAG信息
            
        Returns:
            包含回复和RAG信息的字典
        """
        # 获取最后一条用户消息
        last_user_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user_msg = msg.get("content", "")
                break
        
        # 对最后一条消息进行RAG增强
        if last_user_msg and self.rag_enabled:
            retrieved_docs = self.rag_engine.retrieve(query=last_user_msg)
            if retrieved_docs:
                enhanced_prompt = self.rag_engine.build_prompt(
                    query=last_user_msg,
                    retrieved_docs=retrieved_docs,
                )
                # 替换最后一条消息
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        msg["content"] = enhanced_prompt
                        break
        
        # 使用VLM生成回复
        response = self.vlm.chat(
            image=image,
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        result = {
            "response": response,
            "rag_enabled": self.rag_enabled,
        }
        
        if return_rag_info and self.rag_enabled:
            result["retrieved_docs"] = retrieved_docs if 'retrieved_docs' in locals() else []
        
        return result
    
    def get_system_info(self) -> Dict:
        """获取系统信息"""
        info = {
            "vlm_model": self.vlm.model_path,
            "rag_enabled": self.rag_enabled,
        }
        
        if self.rag_enabled and self.rag_engine:
            info["rag_status"] = self.rag_engine.get_knowledge_summary()
        
        return info


def load_rag_model(
    model_path: str,
    adapter_path: Optional[str] = None,
    rag_enabled: bool = True,
    rag_store_path: str = "rag/vector_store/medical_kb",
    **kwargs
) -> RAGMedicalVLM:
    """
    便捷函数：加载RAG增强的VLM模型
    
    Example:
        >>> model = load_rag_model(
        ...     model_path="models/merged/qwen2.5-vl-7b-medical",
        ...     rag_enabled=True,
        ... )
        >>> result = model.diagnose_with_rag(image, "分析这张CT")
        >>> print(result["diagnosis"])
        >>> print(result["rag_info"]["references"])
    """
    return RAGMedicalVLM(
        model_path=model_path,
        adapter_path=adapter_path,
        rag_enabled=rag_enabled,
        rag_store_path=rag_store_path,
        **kwargs
    )

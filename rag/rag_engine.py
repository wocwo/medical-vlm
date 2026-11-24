"""
RAG引擎 - 将检索增强集成到医学诊断中
"""
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """RAG配置"""
    enabled: bool = True
    top_k: int = 3
    threshold: float = 0.5
    max_context_length: int = 2000
    template: str = "medical"  # medical / default


class MedicalRAGEngine:
    """医学RAG引擎"""
    
    def __init__(
        self,
        vector_store_path: str = "rag/vector_store/medical_kb",
        config: Optional[RAGConfig] = None,
    ):
        """
        初始化RAG引擎
        
        Args:
            vector_store_path: 向量存储路径
            config: RAG配置
        """
        self.config = config or RAGConfig()
        self.vector_store = None
        
        if self.config.enabled:
            self._init_vector_store(vector_store_path)
    
    def _init_vector_store(self, store_path: str):
        """初始化向量存储"""
        try:
            from rag.vector_store import MedicalVectorStore
            
            self.vector_store = MedicalVectorStore(store_path=store_path)
            stats = self.vector_store.get_stats()
            logger.info(f"RAG向量存储初始化完成: {stats['total_documents']} 条文档")
        except Exception as e:
            logger.error(f"初始化向量存储失败: {e}")
            logger.warning("RAG功能将不可用")
            self.config.enabled = False
    
    def retrieve(
        self,
        query: str,
        image_description: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        检索相关医学知识
        
        Args:
            query: 用户查询
            image_description: 图像描述 (可选)
            
        Returns:
            相关文档列表
        """
        if not self.config.enabled or self.vector_store is None:
            return []
        
        # 构建检索查询
        if image_description:
            search_query = f"{query} {image_description}"
        else:
            search_query = query
        
        # 检索
        results = self.vector_store.search(
            query=search_query,
            top_k=top_k or self.config.top_k,
            threshold=self.config.threshold,
        )
        
        return results
    
    def build_prompt(
        self,
        query: str,
        retrieved_docs: List[Dict],
        include_citations: bool = True,
    ) -> str:
        """
        构建增强提示词
        
        Args:
            query: 原始查询
            retrieved_docs: 检索到的文档
            include_citations: 是否包含引用标记
            
        Returns:
            增强后的提示词
        """
        if not retrieved_docs:
            return query
        
        # 构建上下文
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            content = doc["content"]
            if include_citations:
                source = doc.get("metadata", {}).get("source", "Unknown")
                context_parts.append(f"[{i}] {content}\n   (来源: {source})")
            else:
                context_parts.append(f"[{i}] {content}")
        
        context = "\n\n".join(context_parts)
        
        # 根据模板构建提示词
        if self.config.template == "medical":
            enhanced_prompt = f"""以下是相关的医学参考资料：

{context}

---

基于以上参考资料，请回答以下问题：
{query}

请注意：
1. 结合参考资料和图像进行综合分析
2. 如果参考资料与图像不符，以图像为准
3. 说明诊断依据
"""
        else:
            enhanced_prompt = f"""参考信息：

{context}

---

问题：{query}
"""
        
        return enhanced_prompt
    
    def enhance_diagnosis(
        self,
        original_diagnosis: str,
        query: str,
        retrieved_docs: List[Dict],
    ) -> Dict:
        """
        增强诊断结果
        
        Args:
            original_diagnosis: 原始诊断结果
            query: 原始查询
            retrieved_docs: 检索到的文档
            
        Returns:
            增强后的诊断结果
        """
        # 提取参考信息
        references = []
        for doc in retrieved_docs:
            ref = {
                "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                "source": doc.get("metadata", {}).get("source", "Unknown"),
                "similarity": round(doc.get("score", 0), 3),
            }
            references.append(ref)
        
        return {
            "original_diagnosis": original_diagnosis,
            "enhanced": len(retrieved_docs) > 0,
            "references_used": len(retrieved_docs),
            "references": references,
            "rag_query": query,
        }
    
    def get_knowledge_summary(self) -> Dict:
        """获取知识库摘要"""
        if self.vector_store is None:
            return {"status": "not_initialized", "total_documents": 0}
        
        stats = self.vector_store.get_stats()
        stats["status"] = "ready"
        return stats


class MultimodalRAG:
    """多模态RAG - 结合图像和文本检索"""
    
    def __init__(
        self,
        vector_store_path: str = "rag/vector_store/medical_kb",
        config: Optional[RAGConfig] = None,
    ):
        self.text_rag = MedicalRAGEngine(vector_store_path, config)
        self.config = config or RAGConfig()
    
    def analyze_image_and_retrieve(
        self,
        image_analysis: str,
        user_query: str,
    ) -> Tuple[str, List[Dict]]:
        """
        结合图像分析和用户查询进行检索
        
        Args:
            image_analysis: 图像分析结果 (可以是预生成的描述)
            user_query: 用户问题
            
        Returns:
            (增强提示词, 检索结果)
        """
        # 构建综合查询
        combined_query = f"{user_query} 图像显示: {image_analysis}"
        
        # 检索
        retrieved_docs = self.text_rag.retrieve(
            query=combined_query,
            image_description=image_analysis,
        )
        
        # 构建增强提示词
        enhanced_prompt = self.text_rag.build_prompt(
            query=user_query,
            retrieved_docs=retrieved_docs,
        )
        
        return enhanced_prompt, retrieved_docs


def create_default_knowledge_base(output_path: str = "rag/knowledge_base/medical_kb.json"):
    """创建默认医学知识库"""
    knowledge_base = [
        {
            "content": "脑出血(ICH)的CT表现：急性期(0-3天)呈高密度影，CT值60-80HU，边界清晰，形态不规则，周围可见低密度水肿带。亚急性期(4天-2周)密度逐渐降低。慢性期(>2周)呈低密度囊腔。常见部位：基底节区(50-60%)、丘脑、脑叶、脑干、小脑。",
            "metadata": {"source": "放射学诊断学", "category": "脑部疾病", "keywords": ["脑出血", "CT", "高密度"], "language": "zh"}
        },
        {
            "content": "脑肿瘤CT诊断要点：胶质瘤呈低密度或等密度，边界不清，可有钙化，增强后不均匀强化。脑膜瘤呈等或稍高密度，边界清晰，广基底与硬脑膜相连，明显均匀强化，可见脑膜尾征。转移瘤多位于灰白质交界区，小病灶大水肿，环形强化。",
            "metadata": {"source": "神经影像学", "category": "脑部肿瘤", "keywords": ["脑肿瘤", "胶质瘤", "脑膜瘤", "转移瘤"], "language": "zh"}
        },
        {
            "content": "脑梗死CT分期：超急性期(<6h)可能正常或灰白质分界模糊；急性期(6h-3d)低密度灶，脑沟消失，脑回肿胀；亚急性期(3d-3w)低密度更明显，占位效应减轻；慢性期(>3w)脑软化灶，脑萎缩。MRI-DWI在超急性期即可显示高信号。",
            "metadata": {"source": "脑血管疾病影像学", "category": "脑血管病", "keywords": ["脑梗死", "缺血", "CT", "低密度"], "language": "zh"}
        },
        {
            "content": "肺结节CT评估(Lung-RADS)：1类-阴性；2类-良性，恶性率<1%；3类-可能良性，恶性率1-2%；4A类-低度怀疑恶性，恶性率5-15%；4B类-中度怀疑恶性，恶性率>15%；4X类-有其他可疑征象；S类-需要增加其他检查。",
            "metadata": {"source": "胸部影像学指南", "category": "肺部疾病", "keywords": ["肺结节", "肺癌", "CT", "Lung-RADS"], "language": "zh"}
        },
        {
            "content": "肺炎CT表现：细菌性肺炎呈大叶或段实变，空气支气管征阳性。病毒性肺炎呈双侧磨玻璃影，小叶间隔增厚。支原体肺炎呈支气管血管束周围分布的小叶中心结节和树芽征。真菌感染可见晕征、反晕征。",
            "metadata": {"source": "胸部影像学", "category": "肺部感染", "keywords": ["肺炎", "实变", "磨玻璃影"], "language": "zh"}
        },
        {
            "content": "肝血管瘤CT表现：平扫呈低密度，边界清晰。动脉期边缘结节状强化，门脉期向心性填充，延迟期呈等或高密度(快进慢出)。病灶>3cm时中心可有纤维瘢痕，不强化。MRI T2WI呈明显高信号(灯泡征)。",
            "metadata": {"source": "腹部影像学", "category": "肝脏疾病", "keywords": ["肝血管瘤", "肝脏", "CT增强"], "language": "zh"}
        },
        {
            "content": "肝癌(HCC)CT诊断：平扫呈低密度或不均匀密度。动脉期明显强化(快进)，门脉期和延迟期强化程度下降(快出)。可有假包膜，延迟期呈环形强化。门静脉癌栓形成是重要的恶性征象。AFP>400ng/ml支持诊断。",
            "metadata": {"source": "肿瘤影像学", "category": "肝脏肿瘤", "keywords": ["肝癌", "HCC", "肝硬化", "AFP"], "language": "zh"}
        },
        {
            "content": "骨折X线/CT诊断：完全骨折可见骨折线、骨皮质中断、骨小梁断裂。不完全骨折仅见骨皮质皱褶或成角。移位程度用骨折远端相对于近端描述：横向移位、纵向移位、成角、旋转。合并症：血管神经损伤、脂肪栓塞、感染。",
            "metadata": {"source": "骨与关节影像学", "category": "骨折", "keywords": ["骨折", "骨皮质", "移位", "创伤"], "language": "zh"}
        },
        {
            "content": "椎间盘突出CT/MRI表现：椎间盘组织超出椎体终板边缘。中央型突出压迫硬膜囊，旁中央型压迫神经根，侧方型位于椎间孔处，极外侧型在椎间孔外侧。MRI T2WI髓核呈低信号提示退变(黑间盘)。",
            "metadata": {"source": "脊柱影像学", "category": "脊柱疾病", "keywords": ["椎间盘突出", "神经根", "MRI", "腰痛"], "language": "zh"}
        },
        {
            "content": "垂体瘤MRI表现：微腺瘤(<10mm)T1WI等或低信号，T2WI多变，增强后延迟强化。大腺瘤(≥10mm)可向上压迫视交叉(双颞侧偏盲)，向两侧侵犯海绵窦。垂体卒中表现为瘤内出血信号，急性期T1WI高信号。",
            "metadata": {"source": "神经影像学", "category": "垂体疾病", "keywords": ["垂体瘤", "MRI", "内分泌", "视野缺损"], "language": "zh"}
        },
        {
            "content": "Intracranial Hemorrhage on CT: Acute blood appears hyperdense (60-80 HU) due to hemoglobin concentration. Subacute blood (3-14 days) becomes isodense as hemoglobin breaks down. Chronic blood (>14 days) appears hypodense as it liquefies into a CSF-like cavity. Common locations: basal ganglia (hypertensive), lobar (amyloid angiopathy in elderly), subarachnoid (aneurysm).",
            "metadata": {"source": "Radiology Textbook", "category": "Brain", "keywords": ["hemorrhage", "CT", "hyperdense", "stroke"], "language": "en"}
        },
        {
            "content": "Pulmonary Embolism CT Angiography: Filling defect in pulmonary arteries, surrounded by contrast material. Direct signs: complete occlusion, partial filling defect, rail track sign. Indirect signs: Westermark sign (oligemia), Fleischner sign (dilated artery with abrupt cutoff), wedge-shaped peripheral opacity (infarction). RV strain indicates severity.",
            "metadata": {"source": "Chest Radiology", "category": "Pulmonary Vascular", "keywords": ["pulmonary embolism", "CTA", "filling defect"], "language": "en"}
        },
        {
            "content": "Renal Cell Carcinoma (RCC) CT Features: Clear cell RCC (70-80%) shows intense heterogeneous enhancement, may have central necrosis. Papillary RCC shows homogeneous mild enhancement. Chromophobe RCC shows relatively homogeneous enhancement with central scar. Collecting duct RCC is rare, infiltrative, poor prognosis. T staging based on tumor size, venous invasion, adrenal/renal sinus fat invasion.",
            "metadata": {"source": "Genitourinary Radiology", "category": "Kidney Tumors", "keywords": ["renal cell carcinoma", "RCC", "kidney", "CT"], "language": "en"}
        },
        {
            "content": "Breast Cancer Mammography Features: Masses with irregular shape, spiculated margins, high density are suspicious. Microcalcifications: fine linear/branching (suspicious), coarse heterogeneous (intermediate), round/punctate (benign). Architectural distortion without prior surgery is suspicious. Asymmetry vs focal asymmetry vs developing asymmetry.",
            "metadata": {"source": "Breast Imaging", "category": "Breast", "keywords": ["breast cancer", "mammography", "microcalcifications"], "language": "en"}
        },
        {
            "content": "肠梗阻CT诊断：机械性梗阻可见移行带，近端肠管扩张(>3cm小肠，>6cm结肠)，远端肠管塌陷。闭袢性梗阻呈C形或U形扩张肠袢，系膜血管呈漩涡征。绞窄性肠梗阻可见肠壁强化减弱、肠系膜水肿/出血、腹水。麻痹性肠梗阻整个肠道均匀扩张，无移行带。",
            "metadata": {"source": "腹部影像学", "category": "肠道疾病", "keywords": ["肠梗阻", "CT", "扩张", "移行带"], "language": "zh"}
        },
        {
            "content": "主动脉夹层CTA表现：内膜片分隔真假两腔，真腔通常较小、血流快、增强早，假腔较大、血流慢、增强延迟或有血栓。DeBakey分型：I型累及升主动脉和降主动脉，II型局限于升主动脉，III型局限于降主动脉。Stanford分型：A型累及升主动脉，B型不累及。",
            "metadata": {"source": "血管影像学", "category": "血管疾病", "keywords": ["主动脉夹层", "CTA", "内膜片", "真假腔"], "language": "zh"}
        },
        {
            "content": "甲状腺结节TI-RADS分级：1级-正常甲状腺；2级-良性，恶性率0%；3级-可能良性，恶性率<5%；4A级-低度可疑恶性，5-10%；4B级-中度可疑，10-50%；4C级-高度可疑，50-85%；5级-高度提示恶性，>85%；6级-活检证实的恶性。特征：实性、低回声、不规则边界、微钙化、纵横比>1。",
            "metadata": {"source": "超声影像学", "category": "甲状腺", "keywords": ["甲状腺结节", "TI-RADS", "超声", "微钙化"], "language": "zh"}
        },
        {
            "content": "膝关节半月板损伤MRI表现：正常半月板所有序列呈低信号。撕裂表现为线状高信号延伸至关节面。纵向撕裂沿长轴，水平撕裂分层，放射状撕裂垂直于长轴，桶柄样撕裂为纵向撕裂伴碎片移位。半月板囊肿提示退变或撕裂。",
            "metadata": {"source": "骨关节MRI", "category": "膝关节", "keywords": ["半月板", "MRI", "撕裂", "膝关节"], "language": "zh"}
        },
        {
            "content": "胆囊结石超声表现：强回声光团，后方伴声影，随体位改变移动。胆固醇结石多呈强回声，胆色素结石回声较弱。充满型结石时胆囊无回声区消失，呈WES征(囊壁+结石+声影)。胆囊息肉呈中等回声，不移动，无声影，>10mm需警惕恶变。",
            "metadata": {"source": "超声影像学", "category": "胆道系统", "keywords": ["胆囊结石", "超声", "强回声", "声影"], "language": "zh"}
        },
        {
            "content": "急性胰腺炎CT分级(Balthazar分级)：A级-正常胰腺；B级-胰腺局限性或弥漫性肿大；C级-胰腺异常伴胰周炎症；D级-单发积液；E级-多发或胰腺外积液。坏死程度：无坏死0分，<30%坏死2分，30-50%坏死4分，>50%坏死6分。CT严重指数(CTSI)=Balthazar分级+坏死评分。",
            "metadata": {"source": "腹部影像学", "category": "胰腺疾病", "keywords": ["急性胰腺炎", "CT", "Balthazar", "坏死"], "language": "zh"}
        },
    ]
    
    # 保存知识库
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, ensure_ascii=False, indent=2)
    
    logger.info(f"默认知识库已创建: {output_path} ({len(knowledge_base)} 条)")
    return output_path

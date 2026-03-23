"""
医疗VLM评估指标
"""
import re
import numpy as np
from typing import List, Dict, Tuple
from collections import Counter


def calculate_bleu(hypothesis: str, reference: str, n: int = 4) -> float:
    """
    计算BLEU分数 (简化版)
    
    Args:
        hypothesis: 生成的文本
        reference: 参考文本
        n: 最大n-gram
        
    Returns:
        BLEU分数 (0-1)
    """
    def get_ngrams(text, n):
        tokens = text.lower().split()
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    
    hypothesis = hypothesis.lower()
    reference = reference.lower()
    
    # 计算n-gram精度
    precisions = []
    for i in range(1, n+1):
        hyp_ngrams = Counter(get_ngrams(hypothesis, i))
        ref_ngrams = Counter(get_ngrams(reference, i))
        
        matches = sum((hyp_ngrams & ref_ngrams).values())
        total = sum(hyp_ngrams.values())
        
        if total == 0:
            precisions.append(0)
        else:
            precisions.append(matches / total)
    
    # 几何平均
    if min(precisions) > 0:
        geo_mean = np.exp(np.mean([np.log(p) for p in precisions]))
    else:
        geo_mean = 0
    
    # 简短惩罚
    hyp_len = len(hypothesis.split())
    ref_len = len(reference.split())
    if hyp_len > ref_len:
        bp = 1
    else:
        bp = np.exp(1 - ref_len / hyp_len) if hyp_len > 0 else 0
    
    return geo_mean * bp


def calculate_rouge_l(hypothesis: str, reference: str) -> float:
    """
    计算ROUGE-L分数 (最长公共子序列)
    
    Args:
        hypothesis: 生成的文本
        reference: 参考文本
        
    Returns:
        ROUGE-L F1分数
    """
    def lcs_length(x, y):
        m, n = len(x), len(y)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if x[i-1] == y[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = reference.lower().split()
    
    lcs = lcs_length(hyp_tokens, ref_tokens)
    
    if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    precision = lcs / len(hyp_tokens) if hyp_tokens else 0
    recall = lcs / len(ref_tokens) if ref_tokens else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def extract_medical_entities(text: str) -> Dict[str, List[str]]:
    """
    提取医学实体 (简单规则版)
    
    Args:
        text: 医疗文本
        
    Returns:
        实体字典
    """
    entities = {
        "anatomy": [],
        "findings": [],
        "disease": [],
    }
    
    # 解剖部位关键词
    anatomy_keywords = [
        "brain", "liver", "lung", "heart", "kidney", "spleen", "pancreas",
        "脑", "肝", "肺", "心", "肾", "脾", "胰腺",
        "cerebral", "abdominal", "thoracic", "cranial",
    ]
    
    # 发现/征象关键词
    finding_keywords = [
        "lesion", "mass", "tumor", "hemorrhage", "edema", "fracture",
        "病灶", "肿块", "肿瘤", "出血", "水肿", "骨折",
        "hyperdense", "hypodense", "enhancement", "calcification",
    ]
    
    # 疾病关键词
    disease_keywords = [
        "cancer", "carcinoma", "inflammation", "infection", "aneurysm",
        "癌", "炎症", "感染", "动脉瘤",
        "pneumonia", "tuberculosis", "metastasis", "stenosis",
    ]
    
    text_lower = text.lower()
    
    for keyword in anatomy_keywords:
        if keyword in text_lower:
            entities["anatomy"].append(keyword)
    
    for keyword in finding_keywords:
        if keyword in text_lower:
            entities["findings"].append(keyword)
    
    for keyword in disease_keywords:
        if keyword in text_lower:
            entities["disease"].append(keyword)
    
    return entities


def calculate_entity_overlap(hypothesis: str, reference: str) -> Dict[str, float]:
    """
    计算医学实体重叠度
    
    Args:
        hypothesis: 生成的文本
        reference: 参考文本
        
    Returns:
        各类实体的召回率
    """
    hyp_entities = extract_medical_entities(hypothesis)
    ref_entities = extract_medical_entities(reference)
    
    results = {}
    for entity_type in ["anatomy", "findings", "disease"]:
        hyp_set = set(hyp_entities[entity_type])
        ref_set = set(ref_entities[entity_type])
        
        if len(ref_set) == 0:
            results[f"{entity_type}_recall"] = 1.0 if len(hyp_set) == 0 else 0.0
        else:
            overlap = len(hyp_set & ref_set)
            results[f"{entity_type}_recall"] = overlap / len(ref_set)
    
    return results


def evaluate_medical_report(
    hypothesis: str,
    reference: str,
) -> Dict[str, float]:
    """
    综合评估医学报告
    
    Args:
        hypothesis: 生成的报告
        reference: 参考报告
        
    Returns:
        各项评估指标
    """
    results = {
        "bleu": calculate_bleu(hypothesis, reference),
        "rouge_l": calculate_rouge_l(hypothesis, reference),
    }
    
    # 实体重叠度
    entity_scores = calculate_entity_overlap(hypothesis, reference)
    results.update(entity_scores)
    
    # 平均实体召回率
    entity_recalls = [v for k, v in entity_scores.items() if k.endswith("_recall")]
    results["avg_entity_recall"] = np.mean(entity_recalls) if entity_recalls else 0
    
    return results


def batch_evaluate(
    hypotheses: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    批量评估
    
    Args:
        hypotheses: 生成的报告列表
        references: 参考报告列表
        
    Returns:
        平均评估指标
    """
    assert len(hypotheses) == len(references), "Length mismatch"
    
    all_scores = {
        "bleu": [],
        "rouge_l": [],
        "anatomy_recall": [],
        "findings_recall": [],
        "disease_recall": [],
        "avg_entity_recall": [],
    }
    
    for hyp, ref in zip(hypotheses, references):
        scores = evaluate_medical_report(hyp, ref)
        for key in all_scores:
            all_scores[key].append(scores[key])
    
    # 计算平均值
    avg_scores = {key: np.mean(values) for key, values in all_scores.items()}
    
    return avg_scores


if __name__ == "__main__":
    # 测试
    hyp = "The brain CT shows a hyperdense lesion in the right frontal lobe, consistent with hemorrhage."
    ref = "The CT scan of the brain reveals a hyperdense area in the right frontal lobe indicating intracranial hemorrhage."
    
    scores = evaluate_medical_report(hyp, ref)
    print("Evaluation Results:")
    for metric, score in scores.items():
        print(f"  {metric}: {score:.4f}")

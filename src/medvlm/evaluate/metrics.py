"""医学报告评估指标。

**这里修掉了原项目一个致命 bug**：原实现对中英文都直接用 ``text.split()`` 分词，
中文句子没有空格，于是 hypothesis/reference 都只有 1 个 token，BLEU/ROUGE 恒为 0——
而 README 里却写着「BLEU-4 0.35-0.45」，属于自相矛盾。

现在改为：
* 中文按**字**切分（医学中文里单字+双字词信息量足够，且无需分词模型）；
* 英文/数字按词切分，中文标点忽略；
* BLEU 加平滑，单句短文本也能得到有意义的分数；
* 实体召回增加了**否定词检测**：「未见出血」不应算作命中「出血」。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

_TOKEN_RE = re.compile(r"[a-zA-Z]+|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]")

NEGATION_CUES = (
    "未见",
    "未出现",
    "未发现",
    "无明显",
    "没有",
    "未见明显",
    "排除",
    "不支持",
    "阴性",
    "not ",
    "no ",
    "without ",
    "negative for ",
)

ANATOMY_TERMS = (
    "脑", "大脑", "小脑", "脑干", "基底节", "丘脑", "垂体", "脑室",
    "肺", "气管", "支气管", "胸膜", "纵隔", "心脏", "主动脉",
    "肝", "胆囊", "胆管", "胰腺", "脾", "肾", "肾上腺", "输尿管", "膀胱",
    "胃", "小肠", "结肠", "直肠", "腹膜", "肠管",
    "甲状腺", "乳腺", "前列腺", "子宫", "卵巢",
    "脊柱", "椎体", "椎间盘", "脊髓", "膝关节", "半月板", "股骨", "胫骨", "肱骨",
    "brain", "liver", "lung", "kidney", "heart", "aorta", "pancreas", "spleen",
    "thyroid", "breast", "prostate", "spine", "knee", "femur",
)

FINDING_TERMS = (
    "高密度影", "低密度影", "等密度", "混杂密度",
    "磨玻璃影", "实变", "结节", "肿块", "占位", "钙化", "强化", "环形强化",
    "水肿", "出血", "梗死", "缺血", "坏死", "囊变", "积液", "积气",
    "气胸", "胸腔积液", "心包积液", "腹水", "扩张", "狭窄", "闭塞", "血栓",
    "骨折", "骨皮质中断", "移位", "脱位", "骨质破坏", "骨膜反应",
    "结石", "声影", "强回声", "低回声", "无回声",
    "肺不张", "支气管充气征", "晕征", "树芽征", "内膜片", "真假腔",
    "hyperdense", "hypodense", "mass", "nodule", "consolidation",
    "effusion", "edema", "hemorrhage", "fracture", "calcification",
    "enhancement", "thrombus", "stenosis", "dilation",
)

DISEASE_TERMS = (
    "脑出血", "脑梗死", "脑缺血", "脑肿瘤", "胶质瘤", "脑膜瘤", "转移瘤",
    "垂体瘤", "动脉瘤", "血管畸形", "多发性硬化",
    "肺炎", "肺结核", "肺癌", "肺栓塞", "慢性阻塞性肺疾病", "肺结节",
    "肝癌", "肝血管瘤", "肝硬化", "肝转移瘤", "胆管癌",
    "胰腺炎", "胰腺癌", "胆囊结石", "胆囊炎", "肠梗阻", "阑尾炎", "憩室炎",
    "肾细胞癌", "肾结石", "尿路感染",
    "甲状腺结节", "甲状腺癌", "乳腺癌", "前列腺癌",
    "椎间盘突出", "椎管狭窄", "半月板撕裂", "韧带损伤", "骨关节炎",
    "主动脉夹层", "冠心病", "心肌梗死",
    "pneumonia", "cancer", "carcinoma", "metastasis", "hemorrhage",
    "infarction", "aneurysm", "dissection", "embolism", "fracture",
)

CATEGORIES = {
    "anatomy": ANATOMY_TERMS,
    "findings": FINDING_TERMS,
    "disease": DISEASE_TERMS,
}


def tokenize(text: str) -> list[str]:
    """中英混排的轻量分词：中文单字 + 英文/数字词。"""

    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text or "")]


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(
    hypothesis: str,
    reference: str,
    *,
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    """单句 BLEU（加性平滑）。返回 0-1。"""

    hyp_tokens = tokenize(hypothesis)
    ref_tokens = tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return 0.0

    log_sum = 0.0
    effective_orders = 0
    for n in range(1, max_n + 1):
        hyp_ngrams = _ngrams(hyp_tokens, n)
        if not hyp_ngrams:
            # 句子比 n 还短时，更高阶 n-gram 不存在，不参与几何平均
            break
        ref_ngrams = _ngrams(ref_tokens, n)
        matches = sum((hyp_ngrams & ref_ngrams).values())
        total = sum(hyp_ngrams.values())
        if smooth and n > 1:
            precision = (matches + 1.0) / (total + 1.0)
        else:
            precision = matches / total if total else 0.0
        if precision <= 0:
            return 0.0
        log_sum += math.log(precision)
        effective_orders += 1

    if effective_orders == 0:
        return 0.0
    brevity = min(1.0, math.exp(1 - len(ref_tokens) / max(1, len(hyp_tokens))))
    return math.exp(log_sum / effective_orders) * brevity


def rouge_l(hypothesis: str, reference: str) -> float:
    """ROUGE-L F1（基于 token 的最长公共子序列）。"""

    hyp_tokens = tokenize(hypothesis)
    ref_tokens = tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return 0.0

    # 滚动数组，O(min(m,n)) 空间
    previous = [0] * (len(ref_tokens) + 1)
    for hyp_token in hyp_tokens:
        current = [0]
        for j, ref_token in enumerate(ref_tokens, start=1):
            if hyp_token == ref_token:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def extract_entities(text: str) -> dict[str, set[str]]:
    """抽取解剖部位/征象/疾病关键词；否定语境下的提及不计入。"""

    lowered = (text or "").lower()
    result: dict[str, set[str]] = {category: set() for category in CATEGORIES}
    for category, terms in CATEGORIES.items():
        for term in terms:
            for match in re.finditer(re.escape(term.lower()), lowered):
                if not _is_negated(lowered, match.start()):
                    result[category].add(term)
    return result


def entity_recall(hypothesis: str, reference: str) -> dict[str, float]:
    """以参考报告为金标准，计算各类实体召回率。"""

    hyp_entities = extract_entities(hypothesis)
    ref_entities = extract_entities(reference)
    scores: dict[str, float] = {}
    for category in CATEGORIES:
        ref_set = ref_entities[category]
        hyp_set = hyp_entities[category]
        if not ref_set:
            # 参考报告里没有该类实体时，召回率没有定义，按 1.0 处理避免虚低
            scores[f"{category}_recall"] = 1.0
        else:
            scores[f"{category}_recall"] = len(hyp_set & ref_set) / len(ref_set)
    return scores


def evaluate_report(hypothesis: str, reference: str) -> dict[str, float]:
    """单条报告的综合指标。"""

    recalls = entity_recall(hypothesis, reference)
    hyp_len = len(tokenize(hypothesis))
    ref_len = len(tokenize(reference))
    metrics = {
        "bleu": round(sentence_bleu(hypothesis, reference), 4),
        "rouge_l": round(rouge_l(hypothesis, reference), 4),
        **{key: round(value, 4) for key, value in recalls.items()},
        "entity_recall_macro": round(
            sum(recalls.values()) / max(1, len(recalls)), 4
        ),
        "length_ratio": round(hyp_len / ref_len, 4) if ref_len else 0.0,
    }
    return metrics


def batch_evaluate(
    hypotheses: Iterable[str],
    references: Iterable[str],
) -> dict[str, float]:
    hypotheses = list(hypotheses)
    references = list(references)
    if len(hypotheses) != len(references):
        raise ValueError(f"长度不一致: {len(hypotheses)} != {len(references)}")
    if not hypotheses:
        return {}

    totals: dict[str, float] = {}
    for hypothesis, reference in zip(hypotheses, references, strict=False):
        for key, value in evaluate_report(hypothesis, reference).items():
            totals[key] = totals.get(key, 0.0) + value
    return {key: round(total / len(hypotheses), 4) for key, total in totals.items()}


def _is_negated(text: str, start: int, window: int = 8) -> bool:
    prefix = text[max(0, start - window) : start]
    return any(cue in prefix for cue in NEGATION_CUES)

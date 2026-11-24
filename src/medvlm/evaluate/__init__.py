"""评估子包：指标与离线基准。"""

from medvlm.evaluate.benchmark import EvalCase, load_cases, run_benchmark, to_markdown
from medvlm.evaluate.metrics import batch_evaluate, evaluate_report, sentence_bleu, tokenize

__all__ = [
    "EvalCase",
    "batch_evaluate",
    "evaluate_report",
    "load_cases",
    "run_benchmark",
    "sentence_bleu",
    "to_markdown",
    "tokenize",
]

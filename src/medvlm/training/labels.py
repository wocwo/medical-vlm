"""Report-level labels for chest X-ray findings.

The HuggingFace IU X-Ray mirror only contains free-text findings.  A naive
keyword match turns ``no pleural effusion`` into a positive case, which makes
the training set look far more abnormal than it is.  This module keeps the
labeling deliberately small and auditable:

* split the report into sentences;
* look for a fixed vocabulary of findings;
* treat a mention as negative when a negation cue occurs shortly before (or
  after) it, and as uncertain for ``cannot exclude`` / ``possible`` wording;
* ``history of`` mentions are not current findings.

It is not a clinical NLP system.  It exists to make sampling and the smoke-test
gate honest, and every batch should still be spot-checked by a human.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Finding families used for sampling and for the error analysis in the docs.
CATEGORY_TERMS: dict[str, tuple[str, ...]] = {
    "pleural_effusion": ("pleural effusion", "effusion"),
    "pneumothorax": ("pneumothorax",),
    "consolidation": ("consolidation",),
    "opacity": ("opacity", "opacities", "infiltrate", "infiltration"),
    "pneumonia": ("pneumonia", "pneumonitis"),
    "edema": ("pulmonary edema", "edema"),
    "atelectasis": ("atelectasis",),
    "cardiomegaly": ("cardiomegaly", "enlarged heart", "heart size is enlarged"),
    "nodule": ("nodule", "nodules"),
    "mass": ("mass", "masses"),
    "fracture": ("fracture", "fractures"),
    "lesion": ("lesion", "lesions"),
}

NEGATION_CUES = (
    "no",
    "without",
    "negative for",
    "free of",
    "clear of",
    "no evidence of",
    "no definite",
    "unremarkable",
    "resolved",
    "absent",
    "not seen",
    "not identified",
)

UNCERTAIN_CUES = (
    "cannot exclude",
    "can not exclude",
    "possible",
    "could be",
    "may be",
    "may represent",
    "suspicious for",
    "equivocal",
    "questionable",
)

NON_CURRENT_CUES = ("history of", "prior", "previous", "status post")

_SENTENCE_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+|;\s*")
_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class ReportLabels:
    """Auditable summary of one report."""

    label: str
    categories: tuple[str, ...] = ()
    negated: tuple[str, ...] = ()
    uncertain: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "categories": list(self.categories),
            "negated": list(self.negated),
            "uncertain": list(self.uncertain),
            "evidence": list(self.evidence),
        }


def _sentences(text: str) -> list[str]:
    text = text.replace("\r", "\n").strip()
    if not text:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def _window_before(text: str, start: int, words: int = 8) -> str:
    prefix = text[:start]
    tokens = _WORD_RE.findall(prefix.lower())
    return " ".join(tokens[-words:])


def _window_after(text: str, end: int, words: int = 4) -> str:
    suffix = text[end:]
    tokens = _WORD_RE.findall(suffix.lower())
    return " ".join(tokens[:words])


def _contains_cue(window: str, cues: tuple[str, ...]) -> bool:
    # Pad so a cue at the edge still matches as a whole phrase.
    padded = f" {window} "
    return any(f" {cue} " in padded for cue in cues)


def classify_report(text: str) -> ReportLabels:
    """Return a coarse normal/abnormal/uncertain label for one report."""

    sentences = _sentences(text)
    positive: list[str] = []
    negated: list[str] = []
    uncertain: list[str] = []
    evidence: list[str] = []

    for sentence in sentences:
        lowered = sentence.lower()
        for category, terms in CATEGORY_TERMS.items():
            for term in terms:
                for match in re.finditer(re.escape(term), lowered):
                    before = _window_before(lowered, match.start())
                    after = _window_after(lowered, match.end())
                    if _contains_cue(before, NON_CURRENT_CUES):
                        continue
                    if _contains_cue(before, UNCERTAIN_CUES):
                        uncertain.append(category)
                        evidence.append(sentence)
                        continue
                    if _contains_cue(before, NEGATION_CUES) or _contains_cue(
                        after, ("is absent", "are absent", "not seen", "not identified")
                    ):
                        negated.append(category)
                        continue
                    positive.append(category)
                    evidence.append(sentence)

    # Preserve order while removing duplicates.
    positive = list(dict.fromkeys(positive))
    negated = list(dict.fromkeys(negated))
    uncertain = list(dict.fromkeys(uncertain))
    evidence = list(dict.fromkeys(evidence))

    if positive:
        label = "abnormal"
    elif uncertain:
        label = "uncertain"
    else:
        label = "normal"

    return ReportLabels(
        label=label,
        categories=tuple(positive),
        negated=tuple(negated),
        uncertain=tuple(uncertain),
        evidence=tuple(evidence),
    )


def template_hash(text: str) -> str:
    """Hash the report skeleton, ignoring numbers and punctuation.

    Two normal reports that differ only by a measurement should share a hash;
    this is what lets the sampler cap repeated templates.
    """

    normalized = text.lower()
    normalized = re.sub(r"\[redacted\]|\bxxxx\b", " ", normalized)
    normalized = re.sub(r"\d+(?:\.\d+)?", " ", normalized)
    normalized = re.sub(r"[^a-z ]+", " ", normalized)
    normalized = " ".join(normalized.split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "CATEGORY_TERMS",
    "NEGATION_CUES",
    "NON_CURRENT_CUES",
    "UNCERTAIN_CUES",
    "ReportLabels",
    "classify_report",
    "template_hash",
]

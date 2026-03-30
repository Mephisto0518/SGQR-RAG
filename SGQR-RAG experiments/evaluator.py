"""Evaluation module for RAQR experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List


@dataclass
class MethodMetrics:
    total: int = 0
    hit: int = 0
    reciprocal_rank_sum: float = 0.0
    primary_weighted_answer_coverage_sum: float = 0.0

    def add(
        self,
        success: bool,
        reciprocal_rank: float = 0.0,
        primary_weighted_answer_coverage: float = 0.0,
    ) -> None:
        self.total += 1
        if success:
            self.hit += 1
        self.reciprocal_rank_sum += reciprocal_rank
        self.primary_weighted_answer_coverage_sum += primary_weighted_answer_coverage

    @property
    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return self.hit / self.total

    @property
    def recall(self) -> float:
        if self.total == 0:
            return 0.0
        return self.hit / self.total

    @property
    def mrr(self) -> float:
        if self.total == 0:
            return 0.0
        return self.reciprocal_rank_sum / self.total

    @property
    def pwac(self) -> float:
        if self.total == 0:
            return 0.0
        return self.primary_weighted_answer_coverage_sum / self.total


@dataclass
class ExperimentRecord:
    query_id: int
    gold_document_id: int
    original_query: str
    standard_rewrite: str
    raqr_rewrite: str
    original_topk: List[int]
    standard_topk: List[int]
    raqr_topk: List[int]
    keyword_list: List[str]
    selected_path_tokens: List[str]
    original_ac_scores: List[int] = field(default_factory=list)
    standard_ac_scores: List[int] = field(default_factory=list)
    raqr_ac_scores: List[int] = field(default_factory=list)
    original_pwac_at_5: float = 0.0
    standard_pwac_at_5: float = 0.0
    raqr_pwac_at_5: float = 0.0
    gold_answer: str = ""
    original_answer: str = ""
    rewrite_answer: str = ""
    raqr_answer: str = ""


@dataclass
class ExperimentSummary:
    top_k: int
    metrics: Dict[str, MethodMetrics] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, m in self.metrics.items():
            out[f"{name}_accuracy@{self.top_k}"] = m.accuracy
            out[f"{name}_recall@{self.top_k}"] = m.recall
            out[f"{name}_mrr@{self.top_k}"] = m.mrr
            out[f"{name}_pwac@{self.top_k}"] = m.pwac
        return out


def _norm_ac(ac_score: int) -> float:
    """Normalize AC score (0-4) into [0, 1]."""
    ac = max(0, min(4, int(ac_score)))
    return float(ac) / 4.0


def _inv_log_discount(rank: int) -> float:
    """Inverse log discount used by secondary ranks (rank starts from 1)."""
    if rank <= 0:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _max_secondary(k: int = 5) -> float:
    """Maximum normalized secondary score when AC=4 for ranks 2..k."""
    if k <= 1:
        return 0.0
    return sum(_inv_log_discount(i) for i in range(2, k + 1))


def pwac_at_k(ac_scores: List[int], k: int = 5) -> float:
    """Primary-Weighted Answer Coverage at k (PWAC@k), normalized to [0, 1]."""
    k = max(1, int(k))
    top_scores = list(ac_scores or [])[:k]
    if len(top_scores) < k:
        top_scores.extend([0] * (k - len(top_scores)))

    ac1_norm = _norm_ac(top_scores[0]) if top_scores else 0.0

    secondary_raw = 0.0
    for rank in range(2, k + 1):
        ac_norm = _norm_ac(top_scores[rank - 1])
        secondary_raw += ac_norm * _inv_log_discount(rank)

    max_secondary = _max_secondary(k)
    secondary_norm = (secondary_raw / max_secondary) if max_secondary > 0 else 0.0
    return (0.7 * ac1_norm) + (0.3 * secondary_norm)


def average_pwac_at_k(records: List[ExperimentRecord], k: int = 5) -> float:
    """Aggregate PWAC@k across records from per-record AC scores (RAQR)."""
    if not records:
        return 0.0
    total = 0.0
    for r in records:
        if getattr(r, "raqr_pwac_at_5", None):
            total += float(r.raqr_pwac_at_5)
        else:
            total += pwac_at_k(getattr(r, "raqr_ac_scores", []), k=k)
    return total / len(records)


def average_pwac_at_k_by_method(records: List[ExperimentRecord], method: str, k: int = 5) -> float:
    """Aggregate PWAC@k for a specific method: original | standard | raqr."""
    if not records:
        return 0.0

    method = (method or "").strip().lower()
    if method == "original":
        pwac_field = "original_pwac_at_5"
        ac_field = "original_ac_scores"
    elif method == "standard":
        pwac_field = "standard_pwac_at_5"
        ac_field = "standard_ac_scores"
    else:
        pwac_field = "raqr_pwac_at_5"
        ac_field = "raqr_ac_scores"

    total = 0.0
    for r in records:
        p = float(getattr(r, pwac_field, 0.0) or 0.0)
        if p > 0.0:
            total += p
        else:
            total += pwac_at_k(getattr(r, ac_field, []), k=k)
    return total / len(records)


def hit_at_k(retrieved_doc_ids: List[int], gold_doc_id: int) -> bool:
    return gold_doc_id in retrieved_doc_ids


def reciprocal_rank_at_k(retrieved_doc_ids: List[int], gold_doc_id: int) -> float:
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id == gold_doc_id:
            return 1.0 / idx
    return 0.0


def evaluate_records(records: List[ExperimentRecord], top_k: int) -> ExperimentSummary:
    summary = ExperimentSummary(
        top_k=top_k,
        metrics={
            "original": MethodMetrics(),
            "rewrite": MethodMetrics(),
            "raqr": MethodMetrics(),
        },
    )

    for r in records:
        hit_original = hit_at_k(r.original_topk, r.gold_document_id)
        hit_rewrite = hit_at_k(r.standard_topk, r.gold_document_id)
        hit_raqr = hit_at_k(r.raqr_topk, r.gold_document_id)
        rr_original = reciprocal_rank_at_k(r.original_topk, r.gold_document_id)
        rr_rewrite = reciprocal_rank_at_k(r.standard_topk, r.gold_document_id)
        rr_raqr = reciprocal_rank_at_k(r.raqr_topk, r.gold_document_id)
        pwac_original = (
            float(r.original_pwac_at_5)
            if getattr(r, "original_pwac_at_5", 0.0)
            else pwac_at_k(getattr(r, "original_ac_scores", []), k=top_k)
        )
        pwac_standard = (
            float(r.standard_pwac_at_5)
            if getattr(r, "standard_pwac_at_5", 0.0)
            else pwac_at_k(getattr(r, "standard_ac_scores", []), k=top_k)
        )
        pwac_raqr = (
            float(r.raqr_pwac_at_5)
            if getattr(r, "raqr_pwac_at_5", 0.0)
            else pwac_at_k(getattr(r, "raqr_ac_scores", []), k=top_k)
        )

        summary.metrics["original"].add(hit_original, rr_original, pwac_original)
        summary.metrics["rewrite"].add(hit_rewrite, rr_rewrite, pwac_standard)
        summary.metrics["raqr"].add(hit_raqr, rr_raqr, pwac_raqr)

    return summary

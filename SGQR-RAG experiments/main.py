"""Main entry for RAQR experiment.

Usage example:
python main.py

Required paths are configured in raqr_experiment/user_config.py
or passed via CLI arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from data_loader import (
    default_data_paths,
    load_documents_from_manual,
    load_queries_from_manual_qas,
)
from evaluator import (
    ExperimentRecord,
)
from keyword_extractor import KeywordExtractor, KeywordExtractorConfig
from query_rewriter import QueryRewriter, RewriterConfig
from retriever import DenseRetriever

try:
    from user_config import (
        MAIN_DOC_QUERY_AC_CACHE_PATH,
        MAIN_EMBEDDING_CACHE_PATH,
        MAIN_OUTPUT_RECORDS_PATH,
        MANUAL_PATH,
        MANUAL_QAS_PATH,
    )
except Exception:
    MANUAL_PATH = ""
    MANUAL_QAS_PATH = ""
    MAIN_EMBEDDING_CACHE_PATH = ""
    MAIN_OUTPUT_RECORDS_PATH = ""
    MAIN_DOC_QUERY_AC_CACHE_PATH = ""


INTENT_CANDIDATES = [
    "model_function",
    "display_location",
    "activation_condition",
    "deactivation_condition",
    "engagement_logic",
    "operational_procedure",
    "parameter_limit",
    "definition_or_meaning",
    "comparison_or_difference",
    "troubleshooting_or_exception",
]

PREFIX_ENTROPY_THRESHOLD = 1.0
MAX_GATED_EXPANSION_TERMS = 2


def _detect_answer_type_prefix(query: str) -> str:
    """Detect leading WH-style question type and map to retrieval prefix."""
    q = (query or "").strip().lower()
    if not q:
        return ""
    m = re.match(r"^(what|where|when|why|how|which|who)\b", q)
    if not m:
        return ""
    return f"[{m.group(1).upper()}]"


def _prepend_answer_type_prefix(query: str, prefix: str) -> str:
    text = (query or "").strip()
    p = (prefix or "").strip()
    if not text or not p:
        return text
    if re.match(r"^\[[A-Z]+\]\s+", text):
        return text
    return f"{p} {text}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAQR retrieval experiment")
    parser.add_argument(
        "--manual-path",
        type=str,
        default=(MANUAL_PATH or "").strip(),
        help="Path to manual.json",
    )
    parser.add_argument(
        "--qa-path",
        type=str,
        default=(MANUAL_QAS_PATH or "").strip(),
        help="Path to manual_QAs.json",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k for retrieval")
    parser.add_argument(
        "--keyword-method",
        type=str,
        default="keybert",
        choices=["simple", "tfidf", "keybert"],
    )
    parser.add_argument(
        "--rewrite-provider",
        type=str,
        default="qwen",
        choices=["qwen", "openai", "openrouter", "noop"],
        help="Set noop for offline baseline.",
    )
    parser.add_argument(
        "--rewrite-model",
        type=str,
        default="qwen3-8b",
        help=(
            "LLM model name for rewrite provider. OpenRouter examples: "
            "mistralai/ministral-8b-2512 (Ministral 8B), "
            "google/gemma-2-9b-it (Gemma 2 9B)."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-m3",
        help="SentenceTransformer model used for retrieval.",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=4,
        help="Batch size for document embedding (lower to reduce RAM usage).",
    )
    parser.add_argument(
        "--embedding-max-seq-length",
        type=int,
        default=512,
        help="Max token length for embedding model to avoid OOM.",
    )
    parser.add_argument(
        "--doc-max-chars",
        type=int,
        default=4000,
        help="Max chars per document before embedding.",
    )
    parser.add_argument(
        "--embedding-cache-path",
        type=str,
        default=(MAIN_EMBEDDING_CACHE_PATH or "").strip(),
        help="Path to document embedding cache file (.npz).",
    )
    parser.add_argument(
        "--force-rebuild-embedding-cache",
        action="store_true",
        help="Force recomputing embeddings even if cache exists.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="If >0, only run the first N queries (useful for debugging).",
    )
    parser.add_argument(
        "--output-records",
        type=str,
        default=(MAIN_OUTPUT_RECORDS_PATH or "").strip(),
        help="Path to save per-query records.",
    )
    parser.add_argument(
        "--rewrite-concurrency",
        type=int,
        default=4,
        help="Concurrent async rewrite requests in stage 5.",
    )
    parser.add_argument(
        "--rewrite-execution-mode",
        type=str,
        default="async",
        choices=["async", "sync"],
        help="Use async or sync rewrite execution in stage 5.",
    )
    parser.add_argument(
        "--rewrite-timeout-seconds",
        type=float,
        default=45.0,
        help="Per-request timeout for rewrite API calls.",
    )
    parser.add_argument(
        "--enable-bertscore",
        action="store_true",
        default=True,
        help="Enable answer-level BERTScore against manual_QAs gold answers (default: enabled).",
    )
    parser.add_argument(
        "--disable-bertscore",
        action="store_false",
        dest="enable_bertscore",
        help="Disable BERTScore computation.",
    )
    parser.add_argument(
        "--bertscore-model",
        type=str,
        default="distilbert-base-uncased",
        help="Model name used by bert-score.",
    )
    parser.add_argument(
        "--pwac-provider",
        type=str,
        dest="pwac_provider",
        default="qwen",
        choices=["qwen", "openai", "openrouter", "noop"],
        help="LLM provider used for AC scoring (used by CARE).",
    )
    parser.add_argument(
        "--pwac-model",
        type=str,
        dest="pwac_model",
        default="qwen3-32b",
        help="LLM model used for AC passage scoring (used by CARE).",
    )
    parser.add_argument(
        "--pwac-concurrency",
        type=int,
        dest="pwac_concurrency",
        default=4,
        help="Concurrent requests for AC passage scoring.",
    )
    parser.add_argument(
        "--pwac-max-passage-chars",
        type=int,
        dest="pwac_max_passage_chars",
        default=1600,
        help="Max chars per passage for AC scoring prompt.",
    )
    parser.add_argument(
        "--enable-pwac",
        action="store_true",
        dest="enable_pwac",
        default=True,
        help="Enable AC scoring for CARE@5 (default: enabled).",
    )
    parser.add_argument(
        "--disable-pwac",
        action="store_false",
        dest="enable_pwac",
        help="Disable AC scoring for CARE@5.",
    )
    parser.add_argument(
        "--care-gamma",
        type=float,
        default=0.35,
        help="Rank decay exponent gamma in CARE.",
    )
    parser.add_argument(
        "--care-alpha",
        type=float,
        default=2.5,
        help="Non-linear aggregation exponent alpha in CARE.",
    )
    parser.add_argument(
        "--enable-path-token-injection",
        action="store_true",
        default=False,
        help="Enable path token injection. Default is disabled for ablation.",
    )
    parser.add_argument(
        "--enable-structure-enhancement",
        action="store_true",
        dest="enable_structure_enhancement",
        default=True,
        help="Enable structural rerank and path-token expansion together (default: enabled).",
    )
    parser.add_argument(
        "--disable-structure-enhancement",
        action="store_false",
        dest="enable_structure_enhancement",
        help="Disable structural rerank and path-token expansion together.",
    )
    parser.add_argument(
        "--enable-ac-rerank",
        action="store_true",
        dest="enable_ac_rerank",
        default=True,
        help="Enable AC-based reranking before MRR/CARE evaluation (default: enabled).",
    )
    parser.add_argument(
        "--disable-ac-rerank",
        action="store_false",
        dest="enable_ac_rerank",
        help="Disable AC-based reranking and keep original top-k order for evaluation.",
    )
    parser.add_argument(
        "--doc-query-ac-cache-path",
        type=str,
        default=(MAIN_DOC_QUERY_AC_CACHE_PATH or "").strip(),
        help="Persistent AC cache file for (query, doc) pairs.",
    )
    parser.add_argument(
        "--change-note",
        action="append",
        default=[],
        help="Append manual change note(s) to be written into output JSON.",
    )
    return parser.parse_args()


def _require_non_empty_path(path_value: str, arg_name: str) -> None:
    if str(path_value or "").strip():
        return
    raise ValueError(
        f"{arg_name} is empty. Fill it in raqr_experiment/user_config.py or pass {arg_name} via CLI."
    )


def _ids(results) -> List[int]:
    return [r.doc_id for r in results]


def _mrr_from_topk(records: List[ExperimentRecord], field_name: str) -> float:
    if not records:
        return 0.0
    rr_sum = 0.0
    for r in records:
        topk = getattr(r, field_name, []) or []
        rr = 0.0
        for idx, did in enumerate(topk, start=1):
            if did == r.gold_document_id:
                rr = 1.0 / idx
                break
        rr_sum += rr
    return rr_sum / len(records)


def _norm_ac(ac_score: int) -> float:
    ac = max(0, min(4, int(ac_score)))
    return float(ac) / 4.0


def _care_at_k(ac_scores: List[int], k: int = 5, gamma: float = 0.35, alpha: float = 2.5) -> float:
    k = max(1, int(k))
    g = max(0.0, float(gamma))
    a = max(0.0, float(alpha))

    top_scores = list(ac_scores or [])[:k]
    if len(top_scores) < k:
        top_scores.extend([0] * (k - len(top_scores)))

    weighted_sum = 0.0
    weight_sum = 0.0
    for i, ac in enumerate(top_scores):
        w = 1.0 / ((i + 1) ** g)
        weighted_sum += _norm_ac(ac) * w
        weight_sum += w

    x = (weighted_sum / weight_sum) if weight_sum > 0 else 0.0
    x = max(0.0, min(1.0, x))
    score = 1.0 - ((1.0 - x) ** a)
    return max(0.0, min(1.0, float(score)))


def _average_care_at_k_by_method(
    records: List[ExperimentRecord],
    method: str,
    k: int = 5,
    gamma: float = 0.35,
    alpha: float = 2.5,
) -> float:
    if not records:
        return 0.0

    method = (method or "").strip().lower()
    if method == "original":
        ac_field = "original_ac_scores"
    elif method == "standard":
        ac_field = "standard_ac_scores"
    else:
        ac_field = "raqr_ac_scores"

    total = 0.0
    for r in records:
        # Always recompute CARE from the current AC ranking order.
        total += _care_at_k(getattr(r, ac_field, []), k=k, gamma=gamma, alpha=alpha)
    return total / len(records)


def _stable_sort_topk_by_ac(
    topk_doc_ids: List[int],
    ac_scores: List[int],
) -> tuple[List[int], List[int]]:
    items: List[tuple[int, int, int]] = []
    for idx, did in enumerate(list(topk_doc_ids or [])):
        score = int(ac_scores[idx]) if idx < len(ac_scores or []) else -1
        items.append((idx, int(did), score))

    items_sorted = sorted(items, key=lambda x: x[2], reverse=True)
    sorted_doc_ids = [did for _, did, _ in items_sorted]
    sorted_scores = [score for _, _, score in items_sorted]
    return sorted_doc_ids, sorted_scores


def _apply_ac_rerank_to_records(records: List[ExperimentRecord]) -> None:
    for r in records:
        topk = list(getattr(r, "raqr_topk", []) or [])
        ac = list(getattr(r, "raqr_ac_scores", []) or [])
        reranked_topk, reranked_ac = _stable_sort_topk_by_ac(topk, ac)

        setattr(r, "raqr_topk_original", topk)
        setattr(r, "raqr_ac_scores_original", ac)
        setattr(r, "raqr_topk", reranked_topk)
        setattr(r, "raqr_ac_scores", reranked_ac)


def _extract_doc_title_from_text(doc_text: str) -> str:
    if not doc_text:
        return ""
    return doc_text.splitlines()[0].strip()


def _compute_bertscore(
    *,
    records: List[ExperimentRecord],
    model_name: str,
) -> Dict[str, float] | None:
    try:
        from bert_score import score
    except Exception:
        print("[WARN] bert-score is not installed; skip BERTScore metrics.")
        return None

    refs = [r.gold_answer for r in records]
    cands_original = [r.original_answer for r in records]
    cands_rewrite = [r.rewrite_answer for r in records]
    cands_raqr = [r.raqr_answer for r in records]

    valid_idx = [i for i, ref in enumerate(refs) if isinstance(ref, str) and ref.strip()]
    if not valid_idx:
        print("[WARN] No non-empty gold answers found; skip BERTScore metrics.")
        return None

    refs = [refs[i] for i in valid_idx]
    cands_original = [cands_original[i] for i in valid_idx]
    cands_rewrite = [cands_rewrite[i] for i in valid_idx]
    cands_raqr = [cands_raqr[i] for i in valid_idx]

    if not refs:
        return None

    _, _, f1_original = score(
        cands_original,
        refs,
        lang="en",
        model_type=model_name,
        verbose=False,
    )
    _, _, f1_rewrite = score(
        cands_rewrite,
        refs,
        lang="en",
        model_type=model_name,
        verbose=False,
    )
    _, _, f1_raqr = score(
        cands_raqr,
        refs,
        lang="en",
        model_type=model_name,
        verbose=False,
    )

    return {
        "original_bertscore_f1": float(f1_original.mean().item()),
        "rewrite_bertscore_f1": float(f1_rewrite.mean().item()),
        "raqr_bertscore_f1": float(f1_raqr.mean().item()),
        "bertscore_sample_count": float(len(refs)),
    }


def _top1_doc_text(results: Sequence, doc_text_map: Dict[int, str]) -> str:
    if not results:
        return ""
    return doc_text_map.get(results[0].doc_id, "")


def _normalize_passage_for_pwac(text: str, max_chars: int) -> str:
    if not text:
        return ""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    max_chars = max(200, int(max_chars))
    return clean[:max_chars]


def _norm_text_for_cache(text: str) -> str:
    return " ".join((text or "").replace("\r", " ").replace("\n", " ").split()).strip().lower()


def _build_doc_query_ac_key(query: str, doc_id: int, gold_answer: str) -> str:
    base = f"q={_norm_text_for_cache(query)}\tdoc={int(doc_id)}\tg={_norm_text_for_cache(gold_answer)}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()


def _load_doc_query_ac_cache(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        items = dict(payload.get("items", {}) or {})
        cleaned: Dict[str, dict] = {}
        for k, v in items.items():
            if not isinstance(v, dict):
                continue
            if "ac" not in v:
                continue
            try:
                _ = int(v.get("ac", 0))
            except Exception:
                continue
            cleaned[str(k)] = v
        return cleaned
    except Exception:
        print(f"[WARN] Failed to load AC cache from {path}; start with empty cache.")
        return {}


def _save_doc_query_ac_cache(path: Path, items: Dict[str, dict]) -> None:
    payload = {
        "version": 1,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "size": int(len(items)),
        "items": items,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


async def _score_pwac_for_records_async(
    *,
    records: List[ExperimentRecord],
    doc_text_map: Dict[int, str],
    scorer: QueryRewriter,
    top_k: int,
    concurrency: int,
    max_passage_chars: int,
    persistent_ac_cache: Dict[str, dict],
) -> Dict[str, int]:
    sem = asyncio.Semaphore(max(1, concurrency))
    ac_cache: Dict[tuple[int, int], int] = {}
    stats = {
        "cache_hit_in_run": 0,
        "cache_hit_persistent": 0,
        "cache_miss_scored": 0,
    }

    async def _score_one(record: ExperimentRecord) -> None:
        async with sem:
            # Score both methods in one run and reuse AC for the same (query_id, doc_id).
            method_specs = [
                ("standard_topk", "standard_ac_scores", "standard_care_at_5"),
                ("raqr_topk", "raqr_ac_scores", "raqr_care_at_5"),
            ]
            for topk_field, ac_field, care_field in method_specs:
                top_ids = list(getattr(record, topk_field, []) or [])[: max(1, int(top_k))]
                ac_scores: List[int] = []
                for did in top_ids:
                    key = (int(record.query_id), int(did))
                    if key in ac_cache:
                        ac_scores.append(int(ac_cache[key]))
                        stats["cache_hit_in_run"] += 1
                        continue

                    p_key = _build_doc_query_ac_key(record.original_query, int(did), record.gold_answer)
                    p_item = persistent_ac_cache.get(p_key)
                    if isinstance(p_item, dict) and ("ac" in p_item):
                        ac_i = int(p_item.get("ac", 0))
                        ac_cache[key] = ac_i
                        ac_scores.append(ac_i)
                        stats["cache_hit_persistent"] += 1
                        continue

                    passage = _normalize_passage_for_pwac(
                        doc_text_map.get(did, ""),
                        max_chars=max_passage_chars,
                    )
                    ac = await scorer.score_passage_answer_coverage_async(
                        query=record.original_query,
                        passage=passage,
                        gold_answer=record.gold_answer,
                    )
                    ac_i = int(ac)
                    ac_cache[key] = ac_i
                    persistent_ac_cache[p_key] = {
                        "query": str(record.original_query),
                        "doc_id": int(did),
                        "gold_answer": str(record.gold_answer),
                        "ac": int(ac_i),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    ac_scores.append(ac_i)
                    stats["cache_miss_scored"] += 1

                setattr(record, ac_field, ac_scores)
                setattr(record, care_field, _care_at_k(ac_scores, k=top_k))

    tasks = [asyncio.create_task(_score_one(r)) for r in records]
    done_count = 0
    pbar = tqdm(total=len(tasks), desc="AC scoring for CARE", unit="query") if tqdm else None
    for fut in asyncio.as_completed(tasks):
        await fut
        done_count += 1
        if pbar is not None:
            pbar.update(1)
        elif done_count % 50 == 0 or done_count == len(tasks):
            print(f"[Progress] AC scored {done_count}/{len(tasks)} queries")
    if pbar is not None:
        pbar.close()

    return stats


def _score_pwac_for_records_sync(
    *,
    records: List[ExperimentRecord],
    doc_text_map: Dict[int, str],
    scorer: QueryRewriter,
    top_k: int,
    max_passage_chars: int,
    persistent_ac_cache: Dict[str, dict],
) -> Dict[str, int]:
    ac_cache: Dict[tuple[int, int], int] = {}
    stats = {
        "cache_hit_in_run": 0,
        "cache_hit_persistent": 0,
        "cache_miss_scored": 0,
    }
    iterator = records
    if tqdm is not None:
        iterator = tqdm(records, desc="AC scoring for CARE", unit="query")

    for i, record in enumerate(iterator, start=1):
        method_specs = [
            ("standard_topk", "standard_ac_scores", "standard_care_at_5"),
            ("raqr_topk", "raqr_ac_scores", "raqr_care_at_5"),
        ]
        for topk_field, ac_field, care_field in method_specs:
            top_ids = list(getattr(record, topk_field, []) or [])[: max(1, int(top_k))]
            ac_scores: List[int] = []
            for did in top_ids:
                key = (int(record.query_id), int(did))
                if key in ac_cache:
                    ac_scores.append(int(ac_cache[key]))
                    stats["cache_hit_in_run"] += 1
                    continue

                p_key = _build_doc_query_ac_key(record.original_query, int(did), record.gold_answer)
                p_item = persistent_ac_cache.get(p_key)
                if isinstance(p_item, dict) and ("ac" in p_item):
                    ac_i = int(p_item.get("ac", 0))
                    ac_cache[key] = ac_i
                    ac_scores.append(ac_i)
                    stats["cache_hit_persistent"] += 1
                    continue

                passage = _normalize_passage_for_pwac(
                    doc_text_map.get(did, ""),
                    max_chars=max_passage_chars,
                )
                ac = scorer.score_passage_answer_coverage(
                    query=record.original_query,
                    passage=passage,
                    gold_answer=record.gold_answer,
                )
                ac_i = int(ac)
                ac_cache[key] = ac_i
                persistent_ac_cache[p_key] = {
                    "query": str(record.original_query),
                    "doc_id": int(did),
                    "gold_answer": str(record.gold_answer),
                    "ac": int(ac_i),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
                ac_scores.append(ac_i)
                stats["cache_miss_scored"] += 1

            setattr(record, ac_field, ac_scores)
            setattr(record, care_field, _care_at_k(ac_scores, k=top_k))

        if tqdm is None and (i % 50 == 0 or i == len(records)):
            print(f"[Progress] AC scored {i}/{len(records)} queries")

    return stats


def _top_titles(results: Sequence, doc_title_map: Dict[int, str], top_n: int = 5) -> List[str]:
    out: List[str] = []
    for r in list(results)[: max(1, int(top_n))]:
        title = doc_title_map.get(r.doc_id, "").strip()
        if title:
            out.append(title)
    return out


def _title_nodes(title: str) -> List[str]:
    parts = [p.strip() for p in (title or "").split(">") if p.strip()]
    return parts


def _prefix_path_entropy_by_level(
    top_titles: List[str],
) -> Dict[int, float]:
    paths = [_title_nodes(t) for t in top_titles]
    paths = [p for p in paths if p]
    if not paths:
        return {}

    k = max(1, len(paths))
    max_depth = max(len(p) for p in paths)
    out: Dict[int, float] = {}

    for level in range(1, max_depth + 1):
        prefixes: List[tuple[str, ...]] = []
        for p in paths:
            upto = min(level, len(p))
            prefixes.append(tuple(n.strip().lower() for n in p[:upto]))

        counts = Counter(prefixes)
        h = 0.0
        for c in counts.values():
            prob = float(c) / float(k)
            h -= prob * float(np.log2(max(1e-12, prob)))
        out[level] = h

    return out


def _select_entropy_gated_path_terms(
    *,
    query: str,
    top_titles: List[str],
    entropy_threshold: float = PREFIX_ENTROPY_THRESHOLD,
    max_terms: int = MAX_GATED_EXPANSION_TERMS,
) -> List[str]:
    """Select up to two structural terms from l* and l*-1 using prefix-path entropy gating."""
    if not top_titles:
        return []

    ent_by_level = _prefix_path_entropy_by_level(top_titles)
    if not ent_by_level:
        return []

    l_star = 0
    for level in sorted(ent_by_level.keys(), reverse=True):
        if ent_by_level[level] <= float(entropy_threshold):
            l_star = level
            break

    if l_star <= 0:
        return []

    top1_path = _title_nodes(top_titles[0])
    if not top1_path:
        return []

    q_norm = _norm_text_for_cache(query)
    selected: List[str] = []
    seen = set()

    for level in (l_star, l_star - 1):
        if level <= 0 or level > len(top1_path):
            continue
        token = top1_path[level - 1].strip()
        if not token:
            continue
        if QueryRewriter._is_generic_path_token(token):
            continue

        token_norm = _norm_text_for_cache(token)
        if token_norm and token_norm in q_norm:
            continue
        if token_norm in seen:
            continue

        seen.add(token_norm)
        selected.append(token)
        if len(selected) >= max(1, int(max_terms)):
            break

    return selected


def _has_unresolved_reference(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in [" it ", " its ", " they ", " these ", " those ", " this ", " that "])


def _title_entropy(top_titles: List[str]) -> float:
    buckets: Dict[str, int] = {}
    for title in top_titles:
        nodes = _title_nodes(title)
        if not nodes:
            continue
        key = nodes[0].lower()
        buckets[key] = buckets.get(key, 0) + 1
    total = sum(buckets.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in buckets.values():
        p = c / total
        ent -= p * np.log2(max(1e-12, p))
    return float(ent)


def _build_doc_structure_bias(
    *,
    retriever: DenseRetriever,
    doc_title_map: Dict[int, str],
    anchor_terms: List[str],
    prior_terms: List[str],
) -> np.ndarray:
    doc_ids = retriever.get_doc_ids()
    bias = np.zeros((len(doc_ids),), dtype=np.float32)
    if not doc_ids:
        return bias

    terms = [t.strip().lower() for t in (anchor_terms + prior_terms) if (t or "").strip()]
    if not terms:
        return bias

    term_set = set(terms)
    for i, did in enumerate(doc_ids):
        nodes = _title_nodes(doc_title_map.get(did, ""))
        if not nodes:
            continue
        s = 0.0
        for depth, node in enumerate(nodes, start=1):
            n = node.lower()
            for t in term_set:
                if t in n or n in t:
                    # Prefer deeper structural matches.
                    s += 1.0 + 0.15 * float(depth)
        bias[i] = float(s)
    return bias


def _build_evaluation_report(summary_dict: Dict[str, float], top_k: int) -> Dict[str, Dict[str, float] | int]:
    def _pick(prefix: str, metric: str) -> float:
        return float(summary_dict.get(f"{prefix}_{metric}@{top_k}", 0.0))

    return {
        "top_k": int(top_k),
        "methods": {
            "original": {
                "accuracy": _pick("original", "accuracy"),
                "recall": _pick("original", "recall"),
                "mrr": _pick("original", "mrr"),
            },
            "standard_rewrite": {
                "accuracy": _pick("rewrite", "accuracy"),
                "recall": _pick("rewrite", "recall"),
                "mrr": _pick("rewrite", "mrr"),
            },
            "improved_raqr": {
                "accuracy": _pick("raqr", "accuracy"),
                "recall": _pick("raqr", "recall"),
                "mrr": _pick("raqr", "mrr"),
            },
        },
    }


async def _process_queries_async(
    *,
    queries,
    extractor: KeywordExtractor,
    raqr_rewriter: QueryRewriter,
    retriever: DenseRetriever,
    doc_title_map: Dict[int, str],
    top_k: int,
    concurrency: int,
    enable_structure_enhancement: bool,
):
    """Async pipeline: concurrent contextual rewrite, then entropy-gated structural expansion."""
    records: List[ExperimentRecord] = []

    # Stage A: concurrent standard/contextual rewrite only (network-bound).
    sem = asyncio.Semaphore(max(1, concurrency))
    rewrite_cache: Dict[str, str] = {}

    def _cache_key(item) -> str:
        h = "\n".join(item.conversation_history or [])
        return f"{item.query}\n---\n{h}"

    async def _rewrite_one(item):
        key = _cache_key(item)
        if key in rewrite_cache:
            return item.query_id, rewrite_cache[key]

        async with sem:
            rewritten = await raqr_rewriter.rewrite_contextual_query_async(
                item.query,
                item.conversation_history,
            )
            rewritten = (rewritten or "").strip() or item.query
            rewrite_cache[key] = rewritten
            return item.query_id, rewritten

    rewrite_tasks = [asyncio.create_task(_rewrite_one(item)) for item in queries]
    rewritten_map: Dict[int, str] = {}
    pbar = tqdm(total=len(rewrite_tasks), desc="RAQR rewrites", unit="query") if tqdm else None
    done_count = 0
    for fut in asyncio.as_completed(rewrite_tasks):
        qid, text = await fut
        rewritten_map[qid] = text
        done_count += 1
        if pbar is not None:
            pbar.update(1)
        elif done_count % 50 == 0 or done_count == len(rewrite_tasks):
            print(f"[Progress] Rewrote {done_count}/{len(rewrite_tasks)} queries")
    if pbar is not None:
        pbar.close()

    # Stage B: deterministic retrieval + structure-aware rerank (keeps session prior semantics).
    current_session = -1
    session_topic_terms: Dict[int, List[str]] = {}
    iterator = queries
    if tqdm is not None:
        iterator = tqdm(queries, desc="RAQR retrieval", unit="query")

    for i, item in enumerate(iterator, start=1):
        keywords = extractor.extract(item.query)
        if not item.conversation_history:
            current_session += 1

        standard_rewrite = rewritten_map.get(item.query_id, item.query)

        # Initial retrieval with completion-based query q_comp.
        pre_res = retriever.retrieve(standard_rewrite, top_k=top_k)
        selected_path_tokens: List[str] = []
        final_rewrite = standard_rewrite
        if bool(enable_structure_enhancement):
            pre_titles = _top_titles(pre_res, doc_title_map, top_n=top_k)
            selected_path_tokens = _select_entropy_gated_path_terms(
                query=standard_rewrite,
                top_titles=pre_titles,
                entropy_threshold=PREFIX_ENTROPY_THRESHOLD,
                max_terms=MAX_GATED_EXPANSION_TERMS,
            )
            final_rewrite = raqr_rewriter.inject_path_tokens(standard_rewrite, selected_path_tokens)

        # Final retrieval with entropy-gated expanded query q_sgqr.
        raqr_res = retriever.retrieve(final_rewrite, top_k=top_k)

        if raqr_res:
            best_title = doc_title_map.get(raqr_res[0].doc_id, "")
            nodes = _title_nodes(best_title)
            if nodes:
                session_topic_terms[current_session] = nodes[-2:] if len(nodes) >= 2 else nodes

        records.append(
            ExperimentRecord(
                query_id=item.query_id,
                gold_document_id=item.gold_document_id,
                original_query=item.query,
                standard_rewrite=standard_rewrite,
                raqr_rewrite=final_rewrite,
                original_topk=[],
                standard_topk=_ids(pre_res),
                raqr_topk=_ids(raqr_res),
                keyword_list=keywords,
                selected_path_tokens=selected_path_tokens,
                gold_answer=item.gold_answer,
                original_answer="",
                rewrite_answer="",
                raqr_answer="",
            )
        )

        if tqdm is None and (i % 50 == 0 or i == len(queries)):
            print(f"[Progress] Retrieved {i}/{len(queries)} queries")

    return records


def _process_queries_sync(
    *,
    queries,
    extractor: KeywordExtractor,
    raqr_rewriter: QueryRewriter,
    retriever: DenseRetriever,
    doc_title_map: Dict[int, str],
    top_k: int,
    enable_structure_enhancement: bool,
):
    records: List[ExperimentRecord] = []
    current_session = -1
    session_topic_terms: Dict[int, List[str]] = {}

    iterator = queries
    if tqdm is not None:
        iterator = tqdm(queries, desc="RAQR queries", unit="query")

    for i, item in enumerate(iterator, start=1):
        keywords = extractor.extract(item.query)
        if not item.conversation_history:
            current_session += 1

        # Round 1: standard rewrite used for pronoun/ellipsis resolution only.
        standard_rewrite = raqr_rewriter.rewrite_contextual_query(
            item.query,
            item.conversation_history,
        )
        standard_rewrite = (standard_rewrite or "").strip() or item.query

        # Initial retrieval with completion-based query q_comp.
        pre_res = retriever.retrieve(standard_rewrite, top_k=top_k)

        selected_path_tokens: List[str] = []
        final_rewrite = standard_rewrite
        if bool(enable_structure_enhancement):
            pre_titles = _top_titles(pre_res, doc_title_map, top_n=top_k)
            selected_path_tokens = _select_entropy_gated_path_terms(
                query=standard_rewrite,
                top_titles=pre_titles,
                entropy_threshold=PREFIX_ENTROPY_THRESHOLD,
                max_terms=MAX_GATED_EXPANSION_TERMS,
            )
            final_rewrite = raqr_rewriter.inject_path_tokens(standard_rewrite, selected_path_tokens)

        # Final retrieval with entropy-gated expanded query q_sgqr.
        raqr_res = retriever.retrieve(final_rewrite, top_k=top_k)

        # Update session topic prior from current best title path (deeper nodes first).
        if raqr_res:
            best_title = doc_title_map.get(raqr_res[0].doc_id, "")
            nodes = _title_nodes(best_title)
            if nodes:
                session_topic_terms[current_session] = nodes[-2:] if len(nodes) >= 2 else nodes

        # Temporarily disabled answer generation for this retrieval-focused run.
        # original_answer = rewriter.generate_answer(
        #     item.query,
        #     item.conversation_history,
        #     _top1_doc_text(original_res, doc_text_map),
        # )
        # rewrite_answer = rewriter.generate_answer(
        #     item.query,
        #     item.conversation_history,
        #     _top1_doc_text(standard_res, doc_text_map),
        # )
        # raqr_answer = rewriter.generate_answer(
        #     item.query,
        #     item.conversation_history,
        #     _top1_doc_text(raqr_res, doc_text_map),
        # )
        original_answer = ""
        rewrite_answer = ""
        raqr_answer = ""

        records.append(
            ExperimentRecord(
                query_id=item.query_id,
                gold_document_id=item.gold_document_id,
                original_query=item.query,
                standard_rewrite=standard_rewrite,
                raqr_rewrite=final_rewrite,
                original_topk=[],
                standard_topk=_ids(pre_res),
                raqr_topk=_ids(raqr_res),
                keyword_list=keywords,
                selected_path_tokens=selected_path_tokens,
                gold_answer=item.gold_answer,
                original_answer=original_answer,
                rewrite_answer=rewrite_answer,
                raqr_answer=raqr_answer,
            )
        )

        if tqdm is None and (i % 50 == 0 or i == len(queries)):
            print(f"[Progress] Processed {i}/{len(queries)} queries")

    return records


def run_experiment(args: argparse.Namespace) -> None:
    _require_non_empty_path(args.manual_path, "--manual-path")
    _require_non_empty_path(args.qa_path, "--qa-path")
    _require_non_empty_path(args.output_records, "--output-records")
    if args.enable_pwac:
        _require_non_empty_path(args.doc_query_ac_cache_path, "--doc-query-ac-cache-path")

    print("[Stage 1/7] Loading documents and QA data...")
    documents = load_documents_from_manual(args.manual_path)
    queries = load_queries_from_manual_qas(args.qa_path)
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    print(f"[INFO] Loaded {len(queries)} queries and {len(documents)} documents.")
    doc_title_map: Dict[int, str] = {
        d.doc_id: _extract_doc_title_from_text(d.text) for d in documents
    }
    doc_text_map: Dict[int, str] = {d.doc_id: d.text for d in documents}

    print("[Stage 2/7] Initializing keyword extractor...")
    extractor = KeywordExtractor(
        KeywordExtractorConfig(method=args.keyword_method, max_keywords=5)
    )
    if args.keyword_method == "tfidf":
        print("[INFO] Fitting TF-IDF keyword extractor on document corpus...")
        extractor.fit([d.text for d in documents])

    print("[Stage 3/7] Initializing query rewriter...")
    print(
        f"[INFO] rewrite_provider={args.rewrite_provider}, "
        f"rewrite_mode={args.rewrite_execution_mode}, "
        f"rewrite_model={args.rewrite_model}"
    )
    print(f"[INFO] Current rewrite LLM model: {args.rewrite_model}")
    raqr_rewriter = QueryRewriter(
        RewriterConfig(
            provider=args.rewrite_provider,
            model_name=args.rewrite_model,
            request_timeout=args.rewrite_timeout_seconds,
        )
    )

    print("[Stage 4/7] Initializing retriever and preparing document index...")
    print(
        f"[INFO] embedding_model={args.embedding_model}, "
        f"cache_path={args.embedding_cache_path}, "
        f"force_rebuild_cache={args.force_rebuild_embedding_cache}"
    )
    retriever = DenseRetriever(
        model_name=args.embedding_model,
        max_seq_length=args.embedding_max_seq_length,
        doc_max_chars=args.doc_max_chars,
    )
    retriever.build_index(
        documents,
        batch_size=args.embedding_batch_size,
        cache_path=args.embedding_cache_path,
        force_rebuild=args.force_rebuild_embedding_cache,
    )
    print("[INFO] Document index is ready.")

    print("[Stage 5/7] Running query rewriting and retrieval...")
    print(
        f"[INFO] Ablation switches: structure_enhancement={args.enable_structure_enhancement}, "
        f"ac_rerank={args.enable_ac_rerank}"
    )
    if args.rewrite_execution_mode == "async":
        print(
            f"[INFO] Rewrite mode: async (concurrency={args.rewrite_concurrency}, "
            f"timeout={args.rewrite_timeout_seconds}s)"
        )
        print("[INFO] Session-aware structural rerank enabled; processing in deterministic order.")
        async def _run_async_pipeline():
            try:
                return await _process_queries_async(
                    queries=queries,
                    extractor=extractor,
                    raqr_rewriter=raqr_rewriter,
                    retriever=retriever,
                    doc_title_map=doc_title_map,
                    top_k=args.top_k,
                    concurrency=args.rewrite_concurrency,
                    enable_structure_enhancement=args.enable_structure_enhancement,
                )
            finally:
                await raqr_rewriter.aclose()

        records = asyncio.run(_run_async_pipeline())
    else:
        print(f"[INFO] Rewrite mode: sync (timeout={args.rewrite_timeout_seconds}s)")
        records = _process_queries_sync(
            queries=queries,
            extractor=extractor,
            raqr_rewriter=raqr_rewriter,
            retriever=retriever,
            doc_title_map=doc_title_map,
            top_k=args.top_k,
            enable_structure_enhancement=args.enable_structure_enhancement,
        )
        raqr_rewriter.close()

    print("[Stage 6/7] Aggregating metrics...")
    # summary = evaluate_records(records, top_k=args.top_k)
    # summary_dict = summary.as_dict()

    # Retrieval metrics (RAQR-only mode).
    # original_mrr = _mrr_from_topk(records, "original_topk")
    # standard_mrr = _mrr_from_topk(records, "standard_topk")
    regular_mrr = _mrr_from_topk(records, "standard_topk")
    raqr_mrr = _mrr_from_topk(records, "raqr_topk")
    care_regular = 0.0
    care_raqr = 0.0

    if args.enable_pwac:
        print(
            f"[INFO] CARE scoring enabled (via AC): provider={args.pwac_provider}, "
            f"model={args.pwac_model}, concurrency={args.pwac_concurrency}"
        )
        print(f"[INFO] Current AC LLM model: {args.pwac_model}")
        cache_path = Path(args.doc_query_ac_cache_path)
        persistent_ac_cache = _load_doc_query_ac_cache(cache_path)
        cache_size_before = len(persistent_ac_cache)
        print(f"[INFO] Loaded doc-query AC cache: {cache_path.resolve()} (size={cache_size_before})")
        pwac_scorer = QueryRewriter(
            RewriterConfig(
                provider=args.pwac_provider,
                model_name=args.pwac_model,
                request_timeout=args.rewrite_timeout_seconds,
            )
        )
        ac_cache_stats = {
            "cache_hit_in_run": 0,
            "cache_hit_persistent": 0,
            "cache_miss_scored": 0,
        }
        if args.rewrite_execution_mode == "async":
            async def _run_pwac_async():
                try:
                    return await _score_pwac_for_records_async(
                        records=records,
                        doc_text_map=doc_text_map,
                        scorer=pwac_scorer,
                        top_k=5,
                        concurrency=args.pwac_concurrency,
                        max_passage_chars=args.pwac_max_passage_chars,
                        persistent_ac_cache=persistent_ac_cache,
                    )
                finally:
                    await pwac_scorer.aclose()

            ac_cache_stats = asyncio.run(_run_pwac_async())
        else:
            ac_cache_stats = _score_pwac_for_records_sync(
                records=records,
                doc_text_map=doc_text_map,
                scorer=pwac_scorer,
                top_k=5,
                max_passage_chars=args.pwac_max_passage_chars,
                persistent_ac_cache=persistent_ac_cache,
            )
            pwac_scorer.close()

        cache_size_after = len(persistent_ac_cache)
        if cache_size_after != cache_size_before:
            _save_doc_query_ac_cache(cache_path, persistent_ac_cache)
            print(
                f"[INFO] AC cache updated: +{cache_size_after - cache_size_before}, "
                f"new size={cache_size_after}"
            )
        else:
            if not cache_path.exists():
                _save_doc_query_ac_cache(cache_path, persistent_ac_cache)
                print(f"[INFO] AC cache created at: {cache_path.resolve()} (size=0)")
            else:
                print(f"[INFO] AC cache reused without new entries (size={cache_size_after})")

        print(
            "[INFO] AC cache stats: "
            f"in_run_hits={ac_cache_stats.get('cache_hit_in_run', 0)}, "
            f"persistent_hits={ac_cache_stats.get('cache_hit_persistent', 0)}, "
            f"new_scored={ac_cache_stats.get('cache_miss_scored', 0)}"
        )

        care_regular = _average_care_at_k_by_method(
            records,
            method="standard",
            k=5,
            gamma=args.care_gamma,
            alpha=args.care_alpha,
        )

        if args.enable_ac_rerank:
            _apply_ac_rerank_to_records(records)
        raqr_mrr = _mrr_from_topk(records, "raqr_topk")
        care_raqr = _average_care_at_k_by_method(
            records,
            method="raqr",
            k=5,
            gamma=args.care_gamma,
            alpha=args.care_alpha,
        )
    else:
        print("[WARN] CARE scoring is disabled; AC rerank and CARE metrics will be 0.0")

    mrr_summary = {
        f"regular_qr_mrr@{args.top_k}": regular_mrr,
        f"raqr_mrr@{args.top_k}": raqr_mrr,
        "regular_qr_care_at_5": care_regular,
        "raqr_care_at_5": care_raqr,
    }

    modifications = {
        "raqr_only_mode": True,
        "dual_mode_regular_vs_raqr": True,
        "standard_rewrite_for_context_completion": True,
        "semantic_query_rewriting": "prefix_entropy_gated_structural_expansion",
        "structure_enhancement_enabled": bool(args.enable_structure_enhancement),
        "structure_used_for": (
            "query_expansion_after_prefix_entropy_gating"
            if args.enable_structure_enhancement
            else "disabled"
        ),
        "structure_trigger": (
            "deepest_prefix_level_with_entropy_leq_tau"
            if args.enable_structure_enhancement
            else "disabled"
        ),
        "structure_entropy_threshold_tau": float(PREFIX_ENTROPY_THRESHOLD),
        "structure_max_expansion_levels": int(MAX_GATED_EXPANSION_TERMS),
        "ac_rerank_enabled": bool(args.enable_ac_rerank),
        "session_topic_prior": "enabled",
        "answer_type_recognition_prefix": "disabled",
        "chunking_strategy": "title_preserved_sentence_complete",
        "doc_query_ac_cache_path": str(Path(args.doc_query_ac_cache_path).resolve()),
    }
    change_notes = list(args.change_note or [])
    change_notes.append(
        "pipeline: single-run dual scoring for Regular QR (no path expansion/no AC rerank) and RAQR"
    )

    print("\n=== Retrieval Metrics ===")
    for k, v in mrr_summary.items():
        print(f"{k}: {v:.4f}")

    # evaluation_report = _build_evaluation_report(summary_dict, top_k=args.top_k)
    evaluation_report = {
        "top_k": int(args.top_k),
        "methods": {
            # "original": {
            #     "mrr": float(mrr_summary.get(f"original_mrr@{args.top_k}", 0.0)),
            #     "care": float(mrr_summary.get("original_care_at_5", 0.0)),
            # },
            # "standard_rewrite": {
            #     "mrr": float(mrr_summary.get(f"standard_mrr@{args.top_k}", 0.0)),
            #     "care": float(mrr_summary.get("standard_care_at_5", 0.0)),
            # },
            "improved_raqr": {
                "mrr": float(mrr_summary.get(f"raqr_mrr@{args.top_k}", 0.0)),
                "care": float(mrr_summary.get("raqr_care_at_5", 0.0)),
            },
            "regular_qr": {
                "mrr": float(mrr_summary.get(f"regular_qr_mrr@{args.top_k}", 0.0)),
                "care": float(mrr_summary.get("regular_qr_care_at_5", 0.0)),
            },
        },
    }

    # Temporarily disable answer-level BERTScore in this run mode.
    # bertscore_dict = {
    #     "enabled": bool(args.enable_bertscore),
    # }
    # if args.enable_bertscore:
    #     print("\n=== BERTScore (Generated Answer vs Gold Answer) ===")
    #     metrics = _compute_bertscore(
    #         records=records,
    #         model_name=args.bertscore_model,
    #     )
    #     if metrics is not None:
    #         bertscore_dict.update({"status": "ok", **metrics})
    #         for k, v in metrics.items():
    #             print(f"{k}: {v:.4f}")
    #     else:
    #         bertscore_dict.update(
    #             {
    #                 "status": "skipped",
    #                 "reason": "bert-score not installed or no valid gold answers",
    #             }
    #         )
    # else:
    #     bertscore_dict.update({"status": "disabled"})
    bertscore_dict = {
        "enabled": False,
        "status": "disabled_for_mrr_only_mode",
    }

    print("[Stage 7/7] Saving experiment records...")
    base_out_path = Path(args.output_records)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = base_out_path.with_name(
        f"{base_out_path.stem}_{timestamp}{base_out_path.suffix or '.json'}"
    )
    payload = {
        "summary": mrr_summary,
        "evaluation_report": evaluation_report,
        "modifications": modifications,
        "change_notes": change_notes,
        "bertscore": bertscore_dict,
        "records": [r.__dict__ for r in records],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n[Done] Saved experiment records to: {out_path.resolve()}")


if __name__ == "__main__":
    run_experiment(parse_args())

"""Generate method-specific answers from cached retrieval results and score with LLM rubric.

Features:
1) Supports evaluating any subset of methods: original, standard, raqr.
2) For each selected method, stably reranks top-k docs by method AC scores (desc).
   Ties preserve original relative order.
3) Generates concise pilot-friendly answers from retrieved context.
4) Evaluates answers with LLM rubric and reports:
   - Overall method scores
   - Segmented method scores for LDS / ESS / RNS (from manual_QAs.json)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from data_loader import load_documents_from_manual, load_queries_from_manual_qas
from query_rewriter import QueryRewriter, RewriterConfig

try:
    from user_config import (
        ANSWER_EVAL_INPUT_RECORDS_PATH,
        ANSWER_EVAL_OUTPUT_JSON_PATH,
        MANUAL_PATH,
        MANUAL_QAS_PATH,
    )
except Exception:
    ANSWER_EVAL_INPUT_RECORDS_PATH = ""
    ANSWER_EVAL_OUTPUT_JSON_PATH = ""
    MANUAL_PATH = ""
    MANUAL_QAS_PATH = ""


DEFAULT_INPUT_RECORDS = (ANSWER_EVAL_INPUT_RECORDS_PATH or "").strip()
CONTEXT_TOP_N = 2
VALID_METHODS = {"original", "standard", "raqr"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate answers from retrieval records and evaluate with LLM rubric"
    )
    parser.add_argument(
        "--input-records",
        type=str,
        default=str(DEFAULT_INPUT_RECORDS),
        help="Path to cached experiment records JSON",
    )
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
    parser.add_argument(
        "--methods",
        type=str,
        default="raqr",
        help="Comma-separated methods to evaluate: original,standard,raqr",
    )
    parser.add_argument(
        "--answer-provider",
        type=str,
        default="qwen",
        choices=["qwen", "openai", "noop"],
        help="LLM provider for answer generation",
    )
    parser.add_argument(
        "--answer-model",
        type=str,
        default="qwen2.5-7b-Instruct",
        help="LLM model for answer generation",
    )
    parser.add_argument(
        "--answer-concurrency",
        type=int,
        default=8,
        help="Concurrent requests for answer generation",
    )
    parser.add_argument(
        "--eval-provider",
        type=str,
        default="qwen",
        choices=["qwen", "openai", "noop"],
        help="LLM provider for answer quality evaluation",
    )
    parser.add_argument(
        "--eval-model",
        type=str,
        default="qwen2.5-7b-Instruct",
        help="LLM model for answer quality evaluation",
    )
    parser.add_argument(
        "--eval-concurrency",
        type=int,
        default=8,
        help="Concurrent requests for LLM evaluation",
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=45.0,
        help="Per-request timeout for answer generation/evaluation",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=2200,
        help="Max chars for final concatenated context sent to LLM",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="If >0, process first N records only",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=(ANSWER_EVAL_OUTPUT_JSON_PATH or "").strip(),
        help="Output JSON path",
    )
    return parser.parse_args()


def _parse_methods(methods_text: str) -> List[str]:
    raw = [x.strip().lower() for x in (methods_text or "").split(",") if x.strip()]
    if not raw:
        return ["raqr"]

    out: List[str] = []
    seen = set()
    for m in raw:
        if m not in VALID_METHODS:
            raise ValueError(
                f"Unsupported method: {m}. Use comma-separated subset of: {sorted(VALID_METHODS)}"
            )
        if m in seen:
            continue
        seen.add(m)
        out.append(m)
    return out


def _load_records(path: str | Path, max_queries: int = 0) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = list(payload.get("records", []) or [])
    if max_queries > 0:
        rows = rows[:max_queries]
    return rows


def _require_non_empty_path(path_value: str, arg_name: str) -> None:
    if str(path_value or "").strip():
        return
    raise ValueError(
        f"{arg_name} is empty. Fill it in raqr_experiment/user_config.py or pass {arg_name} via CLI."
    )


def _build_gold_answer_map(qa_path: str | Path) -> Dict[int, str]:
    items = load_queries_from_manual_qas(qa_path)
    return {int(it.query_id): str(it.gold_answer or "") for it in items}


def _stable_sort_topk_by_ac(
    topk_doc_ids: List[int],
    ac_scores: List[int],
) -> Tuple[List[int], List[int]]:
    items: List[Tuple[int, int, int]] = []
    for idx, did in enumerate(list(topk_doc_ids or [])):
        score = int(ac_scores[idx]) if idx < len(ac_scores or []) else -1
        items.append((idx, int(did), score))

    items_sorted = sorted(items, key=lambda x: x[2], reverse=True)
    sorted_doc_ids = [did for _, did, _ in items_sorted]
    sorted_scores = [score for _, _, score in items_sorted]
    return sorted_doc_ids, sorted_scores


def _merge_context_from_doc_ids(
    doc_ids: List[int],
    doc_text_map: Dict[int, str],
    *,
    max_docs: int,
    max_chars: int,
) -> str:
    blocks: List[str] = []
    for rank, did in enumerate((doc_ids or [])[: max(1, int(max_docs))], start=1):
        text = (doc_text_map.get(int(did), "") or "").strip()
        if not text:
            continue
        blocks.append(f"[DOC#{rank} id={did}]\n{text}")
    merged = "\n\n".join(blocks).strip()
    return merged[: max(300, int(max_chars))]


def _fallback_answer_from_context(context: str) -> str:
    if not context:
        return ""
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    return lines[1] if len(lines) > 1 else (lines[0] if lines else "")


def _build_pilot_brief_prompt(query: str, history: List[str], context: str) -> str:
    history_text = "\n".join(history or []) if history else "(empty)"
    return (
        "You are an aviation assistant for line pilots.\n"
        "Answer the current question using ONLY the provided manual context and history.\n"
        "Rules:\n"
        "- Keep the answer very short for quick cockpit reading: 1-2 sentences only.\n"
        "- Use direct operational wording.\n"
        "- If context is insufficient, state the closest supported fact briefly.\n"
        "- Do not invent details outside context.\n"
        "- Output answer text only.\n\n"
        f"Current question:\n{query}\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"Manual context:\n{context}\n"
    )


def _method_query_text(row: dict, method: str) -> str:
    original = str(row.get("original_query", "") or "").strip()
    standard = str(row.get("standard_rewrite", "") or "").strip() or original
    raqr = str(row.get("raqr_rewrite", "") or "").strip() or standard

    if method == "original":
        return original
    if method == "standard":
        return standard
    return raqr


def _method_fields(method: str) -> Tuple[str, str]:
    return f"{method}_topk", f"{method}_ac_scores"


async def _generate_for_record_async(
    row: dict,
    *,
    methods: List[str],
    answerer: QueryRewriter,
    history_map: Dict[int, List[str]],
    gold_answer_map: Dict[int, str],
    doc_text_map: Dict[int, str],
    max_context_chars: int,
) -> dict:
    query_id = int(row.get("query_id", -1))
    history = list(history_map.get(query_id, []))

    original_query = str(row.get("original_query", "")).strip()
    standard_rewrite = str(row.get("standard_rewrite", "")).strip()
    raqr_rewrite = str(row.get("raqr_rewrite", "")).strip()

    answers: Dict[str, str] = {}
    retrieval: Dict[str, dict] = {}
    metrics: Dict[str, Optional[dict]] = {}

    for method in methods:
        topk_field, ac_field = _method_fields(method)
        topk = list(row.get(topk_field, []) or [])
        ac_scores = list(row.get(ac_field, []) or [])

        reranked_topk, reranked_scores = _stable_sort_topk_by_ac(topk, ac_scores)
        reranked_context = _merge_context_from_doc_ids(
            reranked_topk,
            doc_text_map,
            max_docs=CONTEXT_TOP_N,
            max_chars=max_context_chars,
        )

        prompt_query = _method_query_text(row, method)
        prompt = _build_pilot_brief_prompt(prompt_query, history, reranked_context)
        answer = await answerer._generate_async(
            prompt,
            _fallback_answer_from_context(reranked_context),
        )

        answers[method] = str(answer or "").strip()
        metrics[method] = None
        retrieval[method] = {
            f"{method}_topk_original": topk,
            f"{method}_ac_scores_original": ac_scores,
            f"{method}_topk_reranked_by_ac": reranked_topk,
            f"{method}_ac_scores_reranked": reranked_scores,
            "used_top_n": CONTEXT_TOP_N,
            "used_doc_ids": reranked_topk[:CONTEXT_TOP_N],
        }

    gold_answer = gold_answer_map.get(query_id, "") or str(row.get("gold_answer", ""))

    return {
        "query_id": query_id,
        "query": {
            "original": original_query,
            "standard_rewrite": standard_rewrite,
            "raqr_rewrite": raqr_rewrite,
        },
        "reference": {
            "gold_answer": gold_answer,
        },
        "retrieval": retrieval,
        "answers": answers,
        "metrics": metrics,
    }


async def _generate_answers_async(
    rows: List[dict],
    *,
    methods: List[str],
    answerer: QueryRewriter,
    history_map: Dict[int, List[str]],
    gold_answer_map: Dict[int, str],
    doc_text_map: Dict[int, str],
    max_context_chars: int,
    concurrency: int,
) -> List[dict]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _guarded(row: dict) -> dict:
        async with sem:
            return await _generate_for_record_async(
                row,
                methods=methods,
                answerer=answerer,
                history_map=history_map,
                gold_answer_map=gold_answer_map,
                doc_text_map=doc_text_map,
                max_context_chars=max_context_chars,
            )

    tasks = [asyncio.create_task(_guarded(r)) for r in rows]
    out: List[dict] = []
    pbar = tqdm(total=len(tasks), desc="Answer generation", unit="query") if tqdm else None
    done = 0
    for fut in asyncio.as_completed(tasks):
        out.append(await fut)
        done += 1
        if pbar is not None:
            pbar.update(1)
        elif done % 50 == 0 or done == len(tasks):
            print(f"[Progress] Generated answers {done}/{len(tasks)}")
    if pbar is not None:
        pbar.close()

    out.sort(key=lambda x: int(x.get("query_id", 0)))
    return out


def _build_eval_prompt(question: str, gold_answer: str, candidate_answer: str) -> str:
    return (
        "You are an evaluator for QA quality in aviation manuals.\n"
        "Evaluate the candidate answer against the standard answer and question.\n"
        "Scoring dimensions (integer only, 0-5):\n"
        "1) correctness: factual correctness\n"
        "5=fully correct, 4=mostly correct minor inaccuracy, 3=partially correct missing key facts, "
        "2=small amount correct, 1=mostly wrong, 0=completely wrong\n"
        "2) completeness: coverage of key points\n"
        "5=all key points, 4=most key points, 3=partial, 2=insufficient, 1=almost none, 0=no answer\n"
        "3) relevance: how directly it answers the question\n"
        "5=fully answers, 4=mostly answers, 3=related but indirect, 2=weak relation, 1=almost irrelevant, 0=irrelevant\n"
        "Final score formula: 0.5*correctness + 0.35*completeness + 0.15*relevance.\n"
        "Output strictly as JSON with keys: correctness, completeness, relevance.\n\n"
        f"Question:\n{question}\n\n"
        f"Standard answer:\n{gold_answer}\n\n"
        f"Candidate answer:\n{candidate_answer}\n"
    )


def _parse_eval_json(raw: str) -> Dict[str, float]:
    text = (raw or "").strip()
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None

    def _pick(name: str) -> int:
        if isinstance(obj, dict) and name in obj:
            try:
                return int(float(obj.get(name, 0)))
            except Exception:
                pass
        m = re.search(rf"{name}\D*(-?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if not m:
            return 0
        try:
            return int(float(m.group(1)))
        except Exception:
            return 0

    c = max(0, min(5, _pick("correctness")))
    comp = max(0, min(5, _pick("completeness")))
    rel = max(0, min(5, _pick("relevance")))
    final = (0.5 * c) + (0.35 * comp) + (0.15 * rel)
    return {
        "correctness": float(c),
        "completeness": float(comp),
        "relevance": float(rel),
        "final_score": float(final),
    }


async def _evaluate_one_method_async(
    *,
    evaluator: QueryRewriter,
    question: str,
    gold_answer: str,
    candidate_answer: str,
) -> Dict[str, float]:
    prompt = _build_eval_prompt(question, gold_answer, candidate_answer)
    fallback = '{"correctness":0,"completeness":0,"relevance":0}'
    raw = await evaluator._generate_async(prompt, fallback)
    return _parse_eval_json(raw)


async def _evaluate_answers_async(
    *,
    records: List[dict],
    methods: List[str],
    evaluator: QueryRewriter,
    concurrency: int,
) -> None:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _score_one(rec: dict) -> None:
        async with sem:
            q = rec.get("query", {}) or {}
            ref = rec.get("reference", {}) or {}
            answers = rec.get("answers", {}) or {}
            metrics = rec.get("metrics", {}) or {}
            gold = str(ref.get("gold_answer", "") or "")

            for method in methods:
                candidate = str(answers.get(method, "") or "")
                question = ""
                if method == "original":
                    question = str(q.get("original", "") or "")
                elif method == "standard":
                    question = str(q.get("standard_rewrite", "") or q.get("original", "") or "")
                else:
                    question = str(
                        q.get("raqr_rewrite", "")
                        or q.get("standard_rewrite", "")
                        or q.get("original", "")
                        or ""
                    )

                metrics[method] = await _evaluate_one_method_async(
                    evaluator=evaluator,
                    question=question,
                    gold_answer=gold,
                    candidate_answer=candidate,
                )

            rec["metrics"] = metrics

    tasks = [asyncio.create_task(_score_one(r)) for r in records]
    pbar = tqdm(total=len(tasks), desc="LLM evaluation", unit="query") if tqdm else None
    done = 0
    for fut in asyncio.as_completed(tasks):
        await fut
        done += 1
        if pbar is not None:
            pbar.update(1)
        elif done % 50 == 0 or done == len(tasks):
            print(f"[Progress] Evaluated {done}/{len(tasks)}")
    if pbar is not None:
        pbar.close()


def _aggregate_method(records: List[dict], method: str) -> Dict[str, float]:
    total = 0
    c_sum = 0.0
    comp_sum = 0.0
    rel_sum = 0.0
    final_sum = 0.0

    for rec in records:
        m = ((rec.get("metrics", {}) or {}).get(method, {}) or {})
        if not m:
            continue
        total += 1
        c_sum += float(m.get("correctness", 0.0) or 0.0)
        comp_sum += float(m.get("completeness", 0.0) or 0.0)
        rel_sum += float(m.get("relevance", 0.0) or 0.0)
        final_sum += float(m.get("final_score", 0.0) or 0.0)

    if total == 0:
        return {
            "count": 0,
            "correctness": 0.0,
            "completeness": 0.0,
            "relevance": 0.0,
            "final_score": 0.0,
        }

    return {
        "count": total,
        "correctness": c_sum / total,
        "completeness": comp_sum / total,
        "relevance": rel_sum / total,
        "final_score": final_sum / total,
    }


def _count_queries_in_sessions(sessions: List[dict]) -> int:
    total = 0
    for s in sessions:
        if not isinstance(s, dict):
            continue
        q = s.get("Queries", [])
        if isinstance(q, list):
            total += len(q)
    return total


def _build_dataset_ranges(qa_path: str | Path) -> List[Tuple[str, int, int]]:
    with open(qa_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    order = ["LDS", "ESS", "RNS"]
    out: List[Tuple[str, int, int]] = []
    cur = 0
    for name in order:
        sessions = raw.get(name, [])
        if not isinstance(sessions, list):
            sessions = []
        cnt = _count_queries_in_sessions(sessions)
        out.append((name, cur, cur + cnt))
        cur += cnt
    return out


def _segment_records(records: List[dict], start: int, end: int) -> List[dict]:
    out: List[dict] = []
    for rec in records:
        try:
            qid = int(rec.get("query_id", -1))
        except Exception:
            continue
        if start <= qid < end:
            out.append(rec)
    return out


def _aggregate_by_segment(
    records: List[dict],
    methods: List[str],
    ranges: List[Tuple[str, int, int]],
) -> Dict[str, dict]:
    segments: Dict[str, dict] = {}
    for name, start, end in ranges:
        seg_rows = _segment_records(records, start, end)
        method_scores = {m: _aggregate_method(seg_rows, m) for m in methods}
        segments[name] = {
            "query_start": int(start),
            "query_end_exclusive": int(end),
            "record_count": len(seg_rows),
            "methods": method_scores,
        }
    return segments


def _infer_available_methods(rows: List[dict], requested: List[str]) -> List[str]:
    out: List[str] = []
    for m in requested:
        topk_field = f"{m}_topk"
        exists = any(topk_field in row for row in rows)
        if exists:
            out.append(m)
    return out


def run() -> None:
    args = parse_args()
    _require_non_empty_path(args.input_records, "--input-records")
    _require_non_empty_path(args.manual_path, "--manual-path")
    _require_non_empty_path(args.qa_path, "--qa-path")
    _require_non_empty_path(args.output_json, "--output-json")
    requested_methods = _parse_methods(args.methods)

    print("[Stage 1/4] Loading records, manual, and QA answers...")
    rows = _load_records(args.input_records, max_queries=args.max_queries)
    available_methods = _infer_available_methods(rows, requested_methods)
    if not available_methods:
        raise RuntimeError(
            "No selected methods are available in input records. "
            f"requested={requested_methods}"
        )

    documents = load_documents_from_manual(args.manual_path)
    q_items = load_queries_from_manual_qas(args.qa_path)
    history_map: Dict[int, List[str]] = {int(q.query_id): list(q.conversation_history) for q in q_items}
    gold_answer_map = _build_gold_answer_map(args.qa_path)
    doc_text_map: Dict[int, str] = {d.doc_id: d.text for d in documents}
    dataset_ranges = _build_dataset_ranges(args.qa_path)
    print(
        f"[INFO] records={len(rows)}, documents={len(documents)}, qa_items={len(q_items)}, "
        f"methods={available_methods}"
    )

    print("[Stage 2/4] Generating concise pilot-friendly answers...")
    answerer = QueryRewriter(
        RewriterConfig(
            provider=args.answer_provider,
            model_name=args.answer_model,
            request_timeout=args.request_timeout_seconds,
        )
    )

    async def _run_generate() -> List[dict]:
        try:
            return await _generate_answers_async(
                rows,
                methods=available_methods,
                answerer=answerer,
                history_map=history_map,
                gold_answer_map=gold_answer_map,
                doc_text_map=doc_text_map,
                max_context_chars=args.max_context_chars,
                concurrency=args.answer_concurrency,
            )
        finally:
            await answerer.aclose()

    results = asyncio.run(_run_generate())

    print("[Stage 3/4] Evaluating answers with LLM rubric...")
    evaluator = QueryRewriter(
        RewriterConfig(
            provider=args.eval_provider,
            model_name=args.eval_model,
            request_timeout=args.request_timeout_seconds,
        )
    )

    async def _run_eval() -> None:
        try:
            await _evaluate_answers_async(
                records=results,
                methods=available_methods,
                evaluator=evaluator,
                concurrency=args.eval_concurrency,
            )
        finally:
            await evaluator.aclose()

    asyncio.run(_run_eval())

    overall = {m: _aggregate_method(results, m) for m in available_methods}
    segmented = _aggregate_by_segment(results, available_methods, dataset_ranges)

    llm_evaluation = {
        "status": "ok",
        "formula": "0.5*correctness + 0.35*completeness + 0.15*relevance",
        "scale": "0-5",
        "methods_overall": overall,
        "methods_by_dataset": segmented,
    }

    print("[Stage 4/4] Saving JSON report...")
    base = Path(args.output_json)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = base.with_name(f"{base.stem}_{ts}{base.suffix or '.json'}")

    payload = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_records": str(Path(args.input_records).resolve()),
            "manual_path": str(Path(args.manual_path).resolve()),
            "qa_path": str(Path(args.qa_path).resolve()),
        },
        "settings": {
            "selected_methods": available_methods,
            "answer_provider": args.answer_provider,
            "answer_model": args.answer_model,
            "answer_concurrency": int(args.answer_concurrency),
            "eval_provider": args.eval_provider,
            "eval_model": args.eval_model,
            "eval_concurrency": int(args.eval_concurrency),
            "context_top_n": CONTEXT_TOP_N,
            "max_context_chars": int(args.max_context_chars),
            "pilot_brief_answer_required": True,
            "rerank_rule": "stable sort by method_ac_scores desc; ties keep original order",
            "dataset_segmentation": "manual_QAs order LDS->ESS->RNS",
        },
        "llm_evaluation": llm_evaluation,
        "aggregate": {
            "record_count": len(results),
            "methods_final_score": {
                m: float(overall[m].get("final_score", 0.0)) for m in available_methods
            },
        },
        "records": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n=== Overall Method Scores ===")
    for method in available_methods:
        s = overall.get(method, {})
        print(
            f"{method}: final={float(s.get('final_score', 0.0)):.4f}, "
            f"correctness={float(s.get('correctness', 0.0)):.4f}, "
            f"completeness={float(s.get('completeness', 0.0)):.4f}, "
            f"relevance={float(s.get('relevance', 0.0)):.4f}"
        )

    print("\n=== Segmented Final Scores (LDS/ESS/RNS) ===")
    for name in ["LDS", "ESS", "RNS"]:
        seg = segmented.get(name, {})
        print(f"[{name}] count={int(seg.get('record_count', 0))}")
        ms = seg.get("methods", {}) or {}
        for method in available_methods:
            fs = float(((ms.get(method, {}) or {}).get("final_score", 0.0) or 0.0))
            print(f"  - {method}: final={fs:.4f}")

    print(f"\n[Done] Saved report to: {out_path.resolve()}")


if __name__ == "__main__":
    run()

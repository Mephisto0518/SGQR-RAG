"""Generate answers from original/standard retrieval results and score with LLM rubric.

Uses input records with `original_topk` and `standard_topk` to build contexts (top-2 only),
generates concise pilot-friendly answers, then asks an LLM to score each answer against the
gold answer on:
- correctness (0-5)
- completeness (0-5)
- relevance (0-5)

Final score = 0.5 * correctness + 0.35 * completeness + 0.15 * relevance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from data_loader import load_documents_from_manual, load_queries_from_manual_qas
from query_rewriter import QueryRewriter, RewriterConfig

try:
    from user_config import (
        BERTSCORE_INPUT_RECORDS_PATH,
        BERTSCORE_OUTPUT_JSON_PATH,
        MANUAL_PATH,
        MANUAL_QAS_PATH,
    )
except Exception:
    BERTSCORE_INPUT_RECORDS_PATH = ""
    BERTSCORE_OUTPUT_JSON_PATH = ""
    MANUAL_PATH = ""
    MANUAL_QAS_PATH = ""


DEFAULT_INPUT_RECORDS = (BERTSCORE_INPUT_RECORDS_PATH or "").strip()
CONTEXT_TOP_N = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate original/standard answers and evaluate with LLM rubric"
    )
    parser.add_argument(
        "--input-records",
        type=str,
        default=str(DEFAULT_INPUT_RECORDS),
        help="Path to experiment records JSON with original_topk/standard_topk",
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
        help="Per-request timeout for answer generation",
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
        default=(BERTSCORE_OUTPUT_JSON_PATH or "").strip(),
        help="Output JSON path",
    )
    return parser.parse_args()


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


async def _generate_for_record_async(
    row: dict,
    *,
    answerer: QueryRewriter,
    history_map: Dict[int, List[str]],
    gold_answer_map: Dict[int, str],
    doc_text_map: Dict[int, str],
    max_context_chars: int,
) -> dict:
    query_id = int(row.get("query_id", -1))
    original_query = str(row.get("original_query", "")).strip()
    standard_rewrite = str(row.get("standard_rewrite", "")).strip() or original_query
    history = list(history_map.get(query_id, []))

    original_ctx = _merge_context_from_doc_ids(
        list(row.get("original_topk", []) or []),
        doc_text_map,
        max_docs=CONTEXT_TOP_N,
        max_chars=max_context_chars,
    )
    standard_ctx = _merge_context_from_doc_ids(
        list(row.get("standard_topk", []) or []),
        doc_text_map,
        max_docs=CONTEXT_TOP_N,
        max_chars=max_context_chars,
    )

    original_prompt = _build_pilot_brief_prompt(original_query, history, original_ctx)
    standard_prompt = _build_pilot_brief_prompt(standard_rewrite, history, standard_ctx)

    original_answer = await answerer._generate_async(
        original_prompt,
        _fallback_answer_from_context(original_ctx),
    )
    standard_answer = await answerer._generate_async(
        standard_prompt,
        _fallback_answer_from_context(standard_ctx),
    )

    gold_answer = gold_answer_map.get(query_id, "") or str(row.get("gold_answer", ""))

    return {
        "query_id": query_id,
        "query": {
            "original": original_query,
            "standard_rewrite": standard_rewrite,
        },
        "reference": {
            "gold_answer": gold_answer,
        },
        "retrieval": {
            "original_topk": list(row.get("original_topk", []) or []),
            "standard_topk": list(row.get("standard_topk", []) or []),
            "used_top_n": CONTEXT_TOP_N,
            "original_used_doc_ids": list(row.get("original_topk", []) or [])[:CONTEXT_TOP_N],
            "standard_used_doc_ids": list(row.get("standard_topk", []) or [])[:CONTEXT_TOP_N],
        },
        "answer": {
            "original_answer": str(original_answer or "").strip(),
            "standard_answer": str(standard_answer or "").strip(),
        },
        "metrics": {
            "original_eval": None,
            "standard_eval": None,
        },
    }


async def _generate_answers_async(
    rows: List[dict],
    *,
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


async def _evaluate_answer_async(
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
    evaluator: QueryRewriter,
    concurrency: int,
) -> None:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _score_one(rec: dict) -> None:
        async with sem:
            q = rec.get("query", {}) or {}
            ref = rec.get("reference", {}) or {}
            a = rec.get("answer", {}) or {}
            question_original = str(q.get("original", "") or "")
            question_standard = str(q.get("standard_rewrite", "") or "")
            gold = str(ref.get("gold_answer", "") or "")
            original_answer = str(a.get("original_answer", "") or "")
            standard_answer = str(a.get("standard_answer", "") or "")

            original_eval = await _evaluate_answer_async(
                evaluator=evaluator,
                question=question_original,
                gold_answer=gold,
                candidate_answer=original_answer,
            )
            standard_eval = await _evaluate_answer_async(
                evaluator=evaluator,
                question=question_standard,
                gold_answer=gold,
                candidate_answer=standard_answer,
            )

            rec["metrics"] = {
                "original_eval": original_eval,
                "standard_eval": standard_eval,
            }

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


def _aggregate_method(records: List[dict], method_key: str) -> Dict[str, float]:
    total = 0
    c_sum = 0.0
    comp_sum = 0.0
    rel_sum = 0.0
    final_sum = 0.0
    for rec in records:
        m = ((rec.get("metrics", {}) or {}).get(method_key, {}) or {})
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


def run() -> None:
    args = parse_args()
    _require_non_empty_path(args.input_records, "--input-records")
    _require_non_empty_path(args.manual_path, "--manual-path")
    _require_non_empty_path(args.qa_path, "--qa-path")
    _require_non_empty_path(args.output_json, "--output-json")

    print("[Stage 1/4] Loading records, manual, and QA answers...")
    rows = _load_records(args.input_records, max_queries=args.max_queries)
    documents = load_documents_from_manual(args.manual_path)
    q_items = load_queries_from_manual_qas(args.qa_path)
    history_map: Dict[int, List[str]] = {int(q.query_id): list(q.conversation_history) for q in q_items}
    gold_answer_map = _build_gold_answer_map(args.qa_path)
    doc_text_map: Dict[int, str] = {d.doc_id: d.text for d in documents}
    print(f"[INFO] records={len(rows)}, documents={len(documents)}, qa_items={len(q_items)}")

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
                evaluator=evaluator,
                concurrency=args.eval_concurrency,
            )
        finally:
            await evaluator.aclose()

    asyncio.run(_run_eval())

    original_summary = _aggregate_method(results, "original_eval")
    standard_summary = _aggregate_method(results, "standard_eval")

    llm_evaluation = {
        "status": "ok",
        "formula": "0.5*correctness + 0.35*completeness + 0.15*relevance",
        "scale": "0-5",
        "original": original_summary,
        "standard_rewrite": standard_summary,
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
            "answer_provider": args.answer_provider,
            "answer_model": args.answer_model,
            "answer_concurrency": int(args.answer_concurrency),
            "eval_provider": args.eval_provider,
            "eval_model": args.eval_model,
            "eval_concurrency": int(args.eval_concurrency),
            "context_top_n": CONTEXT_TOP_N,
            "max_context_chars": int(args.max_context_chars),
            "pilot_brief_answer_required": True,
        },
        "llm_evaluation": llm_evaluation,
        "aggregate": {
            "record_count": len(results),
            "original_final_score": float(original_summary.get("final_score", 0.0)),
            "standard_final_score": float(standard_summary.get("final_score", 0.0)),
        },
        "records": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[Done] Saved report to: {out_path.resolve()}")


if __name__ == "__main__":
    run()

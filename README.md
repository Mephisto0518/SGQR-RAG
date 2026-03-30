# SGQR-RAG

This folder is a clean, shareable copy of the core SGQR/RAQR pipeline and required raw data.

## Included Content

- Core retrieval/rewrite pipeline:
  - `raqr_experiment/main.py`
  - `raqr_experiment/data_loader.py`
  - `raqr_experiment/keyword_extractor.py`
  - `raqr_experiment/query_rewriter.py`
  - `raqr_experiment/retriever.py`
  - `raqr_experiment/evaluator.py`
- LLM answer generation and scoring scripts:
  - `raqr_experiment/answer_evaluation.py`
  - `raqr_experiment/bertscore_from_original_standard.py`
- Raw data:
  - `manual.json`
  - `manual_QAs.json`
  - `manual_context_ids_chains.json`

## Security and Path Cleanup

All API keys have been removed from code defaults.
All script default paths have been moved to one editable config file:

- `raqr_experiment/user_config.py`

You must fill this file before running scripts.

## What to Fill in `raqr_experiment/user_config.py`

- API keys:
  - `DASHSCOPE_API_KEY`
  - `QWEN_API_KEY`
  - `OPENAI_API_KEY`
  - `OPENROUTER_API_KEY`
  - Optional OpenRouter metadata:
    - `OPENROUTER_SITE_URL`
    - `OPENROUTER_APP_NAME`

- Paths:
  - `MANUAL_PATH`
  - `MANUAL_QAS_PATH`
  - `MAIN_EMBEDDING_CACHE_PATH`
  - `MAIN_OUTPUT_RECORDS_PATH`
  - `MAIN_DOC_QUERY_AC_CACHE_PATH`
  - `ANSWER_EVAL_INPUT_RECORDS_PATH`
  - `ANSWER_EVAL_OUTPUT_JSON_PATH`
  - `BERTSCORE_INPUT_RECORDS_PATH`
  - `BERTSCORE_OUTPUT_JSON_PATH`

If a required path is empty, scripts will raise a clear error telling you to fill `raqr_experiment/user_config.py` or pass the path via CLI arguments.

## Run

From this folder (`SGQR-RAG`):

```bash
cd raqr_experiment
python main.py
```

Answer generation + scoring:

```bash
python answer_evaluation.py
```

Original vs standard scoring:

```bash
python bertscore_from_original_standard.py
```

## Note

Only files inside this copied `SGQR-RAG` folder were modified.
Original project files outside this folder were not changed.

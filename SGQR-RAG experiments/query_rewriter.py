"""Query rewriting module.

Supports:
- no-op rewrite (local-only)
- OpenAI chat API rewrite
- DashScope OpenAI-compatible Qwen rewrite (recommended for this RAQR project)

RAQR mode adds explicit keyword preservation constraints in prompt.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import requests
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    from user_config import (
        DASHSCOPE_API_KEY,
        OPENAI_API_KEY,
        OPENROUTER_API_KEY,
        OPENROUTER_APP_NAME,
        OPENROUTER_SITE_URL,
        QWEN_API_KEY,
    )
except Exception:
    DASHSCOPE_API_KEY = ""
    QWEN_API_KEY = ""
    OPENAI_API_KEY = ""
    OPENROUTER_API_KEY = ""
    OPENROUTER_SITE_URL = ""
    OPENROUTER_APP_NAME = ""


@dataclass
class RewriterConfig:
    provider: str = "qwen"  # qwen | openai | openrouter | noop
    model_name: str = "qwen3-32b"
    qwen_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    openrouter_api_base: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.0
    max_tokens: int = 128
    request_timeout: float = 45.0


class QueryRewriter:
    def __init__(self, config: Optional[RewriterConfig] = None):
        self.config = config or RewriterConfig()
        self._warned_no_api_key = False
        self._warned_provider_failure = False
        self._sync_qwen_client = None
        self._sync_openai_client = None
        self._sync_openrouter_client = None
        self._async_qwen_client = None
        self._async_openai_client = None
        self._async_openrouter_client = None

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return (
            "429" in text
            or "limit_requests" in text
            or "rate limit" in text
            or "too many requests" in text
        )

    @staticmethod
    def _retry_backoff_seconds(attempt: int) -> float:
        # 0->1.0s, 1->2.0s, 2->4.0s, capped at 8s.
        return min(8.0, 1.0 * (2 ** max(0, attempt)))

    @staticmethod
    def _extract_choice_text(resp: Any) -> str:
        """Best-effort extraction for OpenAI/OpenRouter chat response content."""
        try:
            choices = getattr(resp, "choices", None)
            if not choices:
                return ""
            msg = getattr(choices[0], "message", None)
            if msg is None:
                return ""

            content = getattr(msg, "content", None)
            if isinstance(content, str):
                return content.strip()

            # Some providers return structured content blocks.
            if isinstance(content, list):
                chunks: List[str] = []
                for part in content:
                    if isinstance(part, str):
                        if part.strip():
                            chunks.append(part.strip())
                        continue
                    if isinstance(part, dict):
                        for k in ("text", "content", "output_text"):
                            v = part.get(k)
                            if isinstance(v, str) and v.strip():
                                chunks.append(v.strip())
                                break
                        continue
                    txt = getattr(part, "text", None)
                    if isinstance(txt, str) and txt.strip():
                        chunks.append(txt.strip())
                return " ".join(chunks).strip()

            # Fallback to cast for SDK object-like content.
            if content is not None:
                s = str(content).strip()
                return s
        except Exception:
            return ""
        return ""

    async def aclose(self) -> None:
        """Close async clients when experiment exits."""
        for client in (self._async_qwen_client, self._async_openai_client, self._async_openrouter_client):
            if client is None:
                continue
            try:
                await client.close()
            except Exception:
                pass
        self._async_qwen_client = None
        self._async_openai_client = None
        self._async_openrouter_client = None

    def close(self) -> None:
        """Close sync clients when experiment exits."""
        for client in (self._sync_qwen_client, self._sync_openai_client, self._sync_openrouter_client):
            if client is None:
                continue
            try:
                client.close()
            except Exception:
                pass
        self._sync_qwen_client = None
        self._sync_openai_client = None
        self._sync_openrouter_client = None

    def rewrite_standard(self, query: str, history: List[str]) -> str:
        prompt = self._build_standard_prompt(query=query, history=history)
        return self._generate(prompt, query)

    async def rewrite_standard_async(self, query: str, history: List[str]) -> str:
        prompt = self._build_standard_prompt(query=query, history=history)
        return await self._generate_async(prompt, query)

    def rewrite_contextual_query(self, query: str, history: List[str]) -> str:
        """Resolve omitted referents in multi-turn query using conversation history."""
        prompt = self._build_contextual_query_prompt(query=query, history=history)
        return self._generate(prompt, query)

    async def rewrite_contextual_query_async(self, query: str, history: List[str]) -> str:
        """Async version of contextual ellipsis recovery rewrite."""
        prompt = self._build_contextual_query_prompt(query=query, history=history)
        return await self._generate_async(prompt, query)

    def rewrite_question_to_statement(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
    ) -> str:
        prompt = self._build_question_to_statement_prompt(
            query=query,
            history=history,
            keywords=keywords,
        )
        return self._generate(prompt, query)

    async def rewrite_question_to_statement_async(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
    ) -> str:
        prompt = self._build_question_to_statement_prompt(
            query=query,
            history=history,
            keywords=keywords,
        )
        return await self._generate_async(prompt, query)

    def detect_intent(self, query: str, history: List[str], intent_candidates: List[str]) -> str:
        prompt = self._build_intent_prompt(
            query=query,
            history=history,
            intent_candidates=intent_candidates,
        )
        raw = self._generate(prompt, intent_candidates[0] if intent_candidates else "general_definition")
        return self._normalize_intent(raw, intent_candidates)

    async def detect_intent_async(
        self,
        query: str,
        history: List[str],
        intent_candidates: List[str],
    ) -> str:
        prompt = self._build_intent_prompt(
            query=query,
            history=history,
            intent_candidates=intent_candidates,
        )
        fallback = intent_candidates[0] if intent_candidates else "general_definition"
        raw = await self._generate_async(prompt, fallback)
        return self._normalize_intent(raw, intent_candidates)

    def rewrite_with_intent_and_keywords(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        intent: str,
    ) -> str:
        prompt = self._build_intent_keyword_rewrite_prompt(
            query=query,
            history=history,
            keywords=keywords,
            intent=intent,
        )
        return self._generate(prompt, query)

    async def rewrite_with_intent_and_keywords_async(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        intent: str,
    ) -> str:
        prompt = self._build_intent_keyword_rewrite_prompt(
            query=query,
            history=history,
            keywords=keywords,
            intent=intent,
        )
        return await self._generate_async(prompt, query)

    def enforce_declarative_sentence(self, text: str, fallback_text: str = "") -> str:
        """Force output into a declarative sentence; fallback to standard rewrite when needed."""
        candidate = (text or "").strip()
        fallback = (fallback_text or "").strip()

        if not candidate:
            candidate = fallback

        if self._looks_like_question(candidate):
            prompt = self._build_declarative_enforce_prompt(candidate, fallback)
            forced = self._generate(prompt, fallback or candidate)
            candidate = (forced or "").strip() or fallback or candidate

        candidate = self._normalize_declarative_text(candidate)
        if not candidate:
            candidate = self._normalize_declarative_text(fallback)
        return candidate

    async def enforce_declarative_sentence_async(self, text: str, fallback_text: str = "") -> str:
        """Async version for enforcing declarative output with fallback."""
        candidate = (text or "").strip()
        fallback = (fallback_text or "").strip()

        if not candidate:
            candidate = fallback

        if self._looks_like_question(candidate):
            prompt = self._build_declarative_enforce_prompt(candidate, fallback)
            forced = await self._generate_async(prompt, fallback or candidate)
            candidate = (forced or "").strip() or fallback or candidate

        candidate = self._normalize_declarative_text(candidate)
        if not candidate:
            candidate = self._normalize_declarative_text(fallback)
        return candidate

    def score_passage_answer_coverage(
        self,
        *,
        query: str,
        passage: str,
        gold_answer: str = "",
    ) -> int:
        """Score passage answer coverage on a 0-4 scale for PWAC@5."""
        prompt = self._build_answer_coverage_prompt(
            query=query,
            passage=passage,
            gold_answer=gold_answer,
        )
        raw = self._generate(prompt, "0")
        return self._parse_answer_coverage_score(raw)

    async def score_passage_answer_coverage_async(
        self,
        *,
        query: str,
        passage: str,
        gold_answer: str = "",
    ) -> int:
        """Async scoring version for passage answer coverage (0-4)."""
        prompt = self._build_answer_coverage_prompt(
            query=query,
            passage=passage,
            gold_answer=gold_answer,
        )
        raw = await self._generate_async(prompt, "0")
        return self._parse_answer_coverage_score(raw)

    def generate_answer(self, query: str, history: List[str], context: str) -> str:
        prompt = self._build_answer_prompt(query=query, history=history, context=context)
        fallback = self._fallback_answer_from_context(context)
        return self._generate(prompt, fallback)

    async def generate_answer_async(self, query: str, history: List[str], context: str) -> str:
        prompt = self._build_answer_prompt(query=query, history=history, context=context)
        fallback = self._fallback_answer_from_context(context)
        return await self._generate_async(prompt, fallback)

    def rewrite_raqr(self, query: str, history: List[str], keywords: List[str]) -> str:
        prompt = self._build_raqr_prompt(query=query, history=history, keywords=keywords)
        return self._generate(prompt, query)

    def rewrite_raqr_candidate(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        rejected_rewrites: Optional[List[str]] = None,
    ) -> str:
        """Generate one RAQR candidate with optional feedback from rejected rewrites."""
        prompt = self._build_raqr_prompt(
            query=query,
            history=history,
            keywords=keywords,
            rejected_rewrites=rejected_rewrites or [],
        )
        return self._generate(prompt, query)

    async def rewrite_raqr_candidate_async(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        rejected_rewrites: Optional[List[str]] = None,
    ) -> str:
        """Async version for generating one RAQR candidate."""
        prompt = self._build_raqr_prompt(
            query=query,
            history=history,
            keywords=keywords,
            rejected_rewrites=rejected_rewrites or [],
        )
        return await self._generate_async(prompt, query)

    def _generate(self, prompt: str, fallback_query: str) -> str:
        provider = self.config.provider.lower()
        if provider == "noop":
            return fallback_query

        if provider == "qwen":
            return self._generate_with_qwen(prompt, fallback_query)

        if provider == "openai":
            return self._generate_with_openai(prompt, fallback_query)

        if provider == "openrouter":
            return self._generate_with_openrouter(prompt, fallback_query)

        raise ValueError("Unsupported provider. Use qwen, openai, openrouter or noop.")

    async def _generate_async(self, prompt: str, fallback_query: str) -> str:
        provider = self.config.provider.lower()
        if provider == "noop":
            return fallback_query

        if provider == "qwen":
            return await self._generate_with_qwen_async(prompt, fallback_query)

        if provider == "openai":
            return await self._generate_with_openai_async(prompt, fallback_query)

        if provider == "openrouter":
            return await self._generate_with_openrouter_async(prompt, fallback_query)

        raise ValueError("Unsupported provider. Use qwen, openai, openrouter or noop.")

    def _generate_with_qwen(self, prompt: str, fallback_query: str) -> str:
        api_key = (
            os.getenv("DASHSCOPE_API_KEY", "").strip()
            or os.getenv("QWEN_API_KEY", "").strip()
            or (DASHSCOPE_API_KEY or "").strip()
            or (QWEN_API_KEY or "").strip()
        )
        if not api_key:
            raise RuntimeError("No DASHSCOPE_API_KEY/QWEN_API_KEY found for Qwen provider")

        model_name = self.config.model_name
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a query rewriting assistant for retrieval systems. "
                    "Only output a rewritten query sentence, no explanations."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        if self._sync_qwen_client is None:
            from openai import OpenAI

            self._sync_qwen_client = OpenAI(
                api_key=api_key,
                base_url=self.config.qwen_api_base,
                timeout=max(1.0, float(self.config.request_timeout)),
            )

        max_retries = 3
        last_error: Optional[str] = None
        for attempt in range(max_retries + 1):
            try:
                resp = self._sync_qwen_client.chat.completions.create(
                    model=model_name,
                    temperature=self.config.temperature,
                    max_tokens=max(1, min(int(self.config.max_tokens), 16384)),
                    messages=messages,
                    extra_body={"enable_thinking": False},
                )
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError(f"Empty response from qwen model={model_name}")
                return text
            except Exception as exc:
                last_error = str(exc)
                if self._is_rate_limit_error(exc) and attempt < max_retries:
                    wait_s = self._retry_backoff_seconds(attempt)
                    print(
                        f"[Rewriter][WARN] Qwen rate-limited (model={model_name}), "
                        f"retry in {wait_s:.1f}s ({attempt + 1}/{max_retries})."
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(
                    f"Qwen rewrite failed (model={model_name}). Last error: {last_error}"
                ) from exc

        raise RuntimeError(f"Qwen rewrite failed unexpectedly (model={model_name}).")

    async def _generate_with_qwen_async(self, prompt: str, fallback_query: str) -> str:
        api_key = (
            os.getenv("DASHSCOPE_API_KEY", "").strip()
            or os.getenv("QWEN_API_KEY", "").strip()
            or (DASHSCOPE_API_KEY or "").strip()
            or (QWEN_API_KEY or "").strip()
        )
        if not api_key:
            raise RuntimeError("No DASHSCOPE_API_KEY/QWEN_API_KEY found for Qwen provider")

        try:
            from openai import AsyncOpenAI
        except Exception as exc:
            raise RuntimeError(f"Failed to import AsyncOpenAI: {exc}") from exc

        model_name = self.config.model_name
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a query rewriting assistant for retrieval systems. "
                    "Only output a rewritten query sentence, no explanations."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        if self._async_qwen_client is None:
            self._async_qwen_client = AsyncOpenAI(
                api_key=api_key,
                base_url=self.config.qwen_api_base,
                timeout=max(1.0, float(self.config.request_timeout)),
            )

        max_retries = 3
        last_error: Optional[str] = None
        for attempt in range(max_retries + 1):
            try:
                resp = await self._async_qwen_client.chat.completions.create(
                    model=model_name,
                    temperature=self.config.temperature,
                    max_tokens=max(1, min(int(self.config.max_tokens), 16384)),
                    messages=messages,
                    extra_body={"enable_thinking": False},
                )
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError(f"Empty response from qwen model={model_name}")
                return text
            except Exception as exc:
                last_error = str(exc)
                if self._is_rate_limit_error(exc) and attempt < max_retries:
                    wait_s = self._retry_backoff_seconds(attempt)
                    print(
                        f"[Rewriter][WARN] Async Qwen rate-limited (model={model_name}), "
                        f"retry in {wait_s:.1f}s ({attempt + 1}/{max_retries})."
                    )
                    await asyncio.sleep(wait_s)
                    continue
                raise RuntimeError(
                    f"Async Qwen rewrite failed (model={model_name}). Last error: {last_error}"
                ) from exc

        raise RuntimeError(f"Async Qwen rewrite failed unexpectedly (model={model_name}).")

    def _generate_with_openai(self, prompt: str, fallback_query: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip() or (OPENAI_API_KEY or "").strip()
        if not api_key:
            raise RuntimeError("No OPENAI_API_KEY found for OpenAI provider")

        try:
            from openai import OpenAI

            if self._sync_openai_client is None:
                self._sync_openai_client = OpenAI(
                    api_key=api_key,
                    timeout=max(1.0, float(self.config.request_timeout)),
                )
            resp = self._sync_openai_client.chat.completions.create(
                model=self.config.model_name,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a query rewriting assistant for retrieval systems. "
                            "Only output a rewritten query sentence, no explanations."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError(f"Empty response from openai model={self.config.model_name}")
            return text
        except Exception as exc:
            raise RuntimeError(
                f"OpenAI rewrite failed (model={self.config.model_name}). Last error: {exc}"
            ) from exc

    async def _generate_with_openai_async(self, prompt: str, fallback_query: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip() or (OPENAI_API_KEY or "").strip()
        if not api_key:
            raise RuntimeError("No OPENAI_API_KEY found for OpenAI provider")

        try:
            from openai import AsyncOpenAI

            if self._async_openai_client is None:
                self._async_openai_client = AsyncOpenAI(
                    api_key=api_key,
                    timeout=max(1.0, float(self.config.request_timeout)),
                )
            resp = await self._async_openai_client.chat.completions.create(
                model=self.config.model_name,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a query rewriting assistant for retrieval systems. "
                            "Only output a rewritten query sentence, no explanations."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError(f"Empty response from openai model={self.config.model_name}")
            return text
        except Exception as exc:
            raise RuntimeError(
                f"Async OpenAI rewrite failed (model={self.config.model_name}). Last error: {exc}"
            ) from exc

    def _generate_with_openrouter(self, prompt: str, fallback_query: str) -> str:
        api_key = (
            os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or (OPENROUTER_API_KEY or "").strip()
            or (OPENAI_API_KEY or "").strip()
        )
        if not api_key:
            raise RuntimeError("No OPENROUTER_API_KEY found for OpenRouter provider")

        try:
            from openai import OpenAI

            if self._sync_openrouter_client is None:
                default_headers = {
                    "HTTP-Referer": (
                        os.getenv("OPENROUTER_SITE_URL", "").strip()
                        or (OPENROUTER_SITE_URL or "").strip()
                        or "https://localhost"
                    ),
                    "X-Title": (
                        os.getenv("OPENROUTER_APP_NAME", "").strip()
                        or (OPENROUTER_APP_NAME or "").strip()
                        or "raqr_experiment"
                    ),
                }
                self._sync_openrouter_client = OpenAI(
                    api_key=api_key,
                    base_url=self.config.openrouter_api_base,
                    timeout=max(1.0, float(self.config.request_timeout)),
                    default_headers=default_headers,
                )
            model_name = self.config.model_name

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a query rewriting assistant for retrieval systems. "
                        "Only output a rewritten query sentence, no explanations."
                    ),
                },
                {"role": "user", "content": prompt},
            ]

            max_retries = 3
            last_error: Optional[str] = None
            for attempt in range(max_retries + 1):
                try:
                    resp = self._sync_openrouter_client.chat.completions.create(
                        model=model_name,
                        temperature=self.config.temperature,
                        max_tokens=max(1, min(int(self.config.max_tokens), 16384)),
                        messages=messages,
                    )
                    text = self._extract_choice_text(resp)
                    if text:
                        return text

                    finish_reason = ""
                    try:
                        finish_reason = str(getattr(resp.choices[0], "finish_reason", "") or "")
                    except Exception:
                        finish_reason = ""
                    raise RuntimeError(
                        f"Empty response from openrouter model={model_name}, finish_reason={finish_reason or 'unknown'}"
                    )
                except Exception as exc:
                    last_error = str(exc)
                    if attempt < max_retries:
                        wait_s = self._retry_backoff_seconds(attempt)
                        print(
                            f"[Rewriter][WARN] OpenRouter retry (model={model_name}) in {wait_s:.1f}s "
                            f"({attempt + 1}/{max_retries}), reason: {last_error}"
                        )
                        time.sleep(wait_s)
                        continue
                    raise RuntimeError(
                        f"OpenRouter rewrite failed (model={model_name}). Last error: {last_error}"
                    ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"OpenRouter rewrite failed (model={self.config.model_name}). Last error: {exc}"
            ) from exc

    async def _generate_with_openrouter_async(self, prompt: str, fallback_query: str) -> str:
        api_key = (
            os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or (OPENROUTER_API_KEY or "").strip()
            or (OPENAI_API_KEY or "").strip()
        )
        if not api_key:
            raise RuntimeError("No OPENROUTER_API_KEY found for OpenRouter provider")

        try:
            from openai import AsyncOpenAI

            if self._async_openrouter_client is None:
                default_headers = {
                    "HTTP-Referer": (
                        os.getenv("OPENROUTER_SITE_URL", "").strip()
                        or (OPENROUTER_SITE_URL or "").strip()
                        or "https://localhost"
                    ),
                    "X-Title": (
                        os.getenv("OPENROUTER_APP_NAME", "").strip()
                        or (OPENROUTER_APP_NAME or "").strip()
                        or "raqr_experiment"
                    ),
                }
                self._async_openrouter_client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=self.config.openrouter_api_base,
                    timeout=max(1.0, float(self.config.request_timeout)),
                    default_headers=default_headers,
                )
            model_name = self.config.model_name

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a query rewriting assistant for retrieval systems. "
                        "Only output a rewritten query sentence, no explanations."
                    ),
                },
                {"role": "user", "content": prompt},
            ]

            max_retries = 3
            last_error: Optional[str] = None
            for attempt in range(max_retries + 1):
                try:
                    resp = await self._async_openrouter_client.chat.completions.create(
                        model=model_name,
                        temperature=self.config.temperature,
                        max_tokens=max(1, min(int(self.config.max_tokens), 16384)),
                        messages=messages,
                    )
                    text = self._extract_choice_text(resp)
                    if text:
                        return text

                    finish_reason = ""
                    try:
                        finish_reason = str(getattr(resp.choices[0], "finish_reason", "") or "")
                    except Exception:
                        finish_reason = ""
                    raise RuntimeError(
                        f"Empty response from openrouter model={model_name}, finish_reason={finish_reason or 'unknown'}"
                    )
                except Exception as exc:
                    last_error = str(exc)
                    if attempt < max_retries:
                        wait_s = self._retry_backoff_seconds(attempt)
                        print(
                            f"[Rewriter][WARN] Async OpenRouter retry (model={model_name}) in {wait_s:.1f}s "
                            f"({attempt + 1}/{max_retries}), reason: {last_error}"
                        )
                        await asyncio.sleep(wait_s)
                        continue
                    raise RuntimeError(
                        f"Async OpenRouter rewrite failed (model={model_name}). Last error: {last_error}"
                    ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Async OpenRouter rewrite failed (model={self.config.model_name}). Last error: {exc}"
            ) from exc

    def _dashscope_chat_once(
        self,
        *,
        api_key: str,
        model_name: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        url = f"{self.config.qwen_api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": max(1, min(int(max_tokens), 16384)),
            "stream": False,
            # In DashScope compatibility mode, non-stream requests should disable thinking.
            "enable_thinking": False,
        }

        resp = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=max(1.0, float(self.config.request_timeout)),
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"DashScope API error: {resp.status_code} {resp.text}")

        data = resp.json()
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message") or {}
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
        return ""

    @staticmethod
    def _format_history(history: List[str]) -> str:
        if not history:
            return "(empty)"
        return "\n".join([f"- {h}" for h in history])

    def _build_standard_prompt(self, query: str, history: List[str]) -> str:
        return (
            "Rewrite the following query so that it can be understood without "
            "conversation history. Keep meaning unchanged and concise.\n\n"
            f"Original query:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n\n"
            "Output only the rewritten query."
        )

    def _build_question_to_statement_prompt(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
    ) -> str:
        keyword_line = ", ".join(keywords) if keywords else "(none)"
        return (
            "Convert the current user question into a retrieval-friendly declarative phrase.\n"
            "Goal: preserve domain terms but replace interrogative wording with intent-bearing nouns.\n"
            "Mapping guidance (use when applicable):\n"
            "- when -> condition, timing, trigger\n"
            "- why -> reason, purpose, rationale\n"
            "- how -> operation, procedure, mechanism, method\n"
            "- what -> definition, function, meaning\n"
            "- where -> location, display location, position\n"
            "- who -> role, responsible actor\n"
            "- which -> selection criteria, option\n"
            "- can/does/is/are -> capability, status, requirement\n"
            "Requirements:\n"
            "- Keep technical terms and entities unchanged.\n"
            f"- Preserve key terms: [{keyword_line}].\n"
            "- Output only one short declarative phrase or sentence.\n\n"
            f"Current question:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n"
        )

    def _build_contextual_query_prompt(self, query: str, history: List[str]) -> str:
        return (
            "Rewrite the current user question into a fully specified standalone question using conversation history.\n"
            "Requirements:\n"
            "- Resolve omitted referents (e.g., it/this/that/one/these) with explicit domain entities from history.\n"
            "- Keep the original intent unchanged.\n"
            "- Keep aviation terms precise and do not add unsupported facts.\n"
            "- Output only one rewritten question sentence.\n\n"
            f"Current question:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n"
        )

    @staticmethod
    def _normalize_intent(raw_intent: str, intent_candidates: List[str]) -> str:
        text = (raw_intent or "").strip().lower()
        if not text:
            return intent_candidates[0] if intent_candidates else "general_definition"

        # Match exact candidate first.
        for cand in intent_candidates:
            if text == cand.lower():
                return cand

        # Then allow contains matching for robust model outputs.
        for cand in intent_candidates:
            c = cand.lower()
            if c in text or text in c:
                return cand

        return intent_candidates[0] if intent_candidates else "general_definition"

    def _build_intent_prompt(
        self,
        query: str,
        history: List[str],
        intent_candidates: List[str],
    ) -> str:
        intents = ", ".join(intent_candidates) if intent_candidates else "general_definition"
        return (
            "Classify the intent of the current aviation QA turn.\n"
            "Choose exactly one label from the intent list and output only that label.\n\n"
            f"Intent list: [{intents}]\n\n"
            f"Current question:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n"
        )

    def _build_intent_keyword_rewrite_prompt(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        intent: str,
    ) -> str:
        keyword_line = ", ".join(keywords) if keywords else "(none)"
        return (
            "Rewrite the current question for retrieval while preserving key terms.\n"
            "Requirements:\n"
            f"- Intent to express: {intent}\n"
            f"- Must preserve these keywords if relevant: [{keyword_line}]\n"
            "- Keep aviation terminology unchanged.\n"
            "- Keep the rewrite concise and self-contained.\n"
            "- Output must be a declarative sentence (no question form, no '?').\n"
            "- Output only one rewritten query sentence.\n\n"
            f"Current question:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n"
        )

    def _build_declarative_enforce_prompt(self, text: str, fallback_text: str = "") -> str:
        fb = (fallback_text or "").strip()
        fallback_block = f"Fallback candidate:\n{fb}\n\n" if fb else ""
        return (
            "Rewrite the input into one concise declarative retrieval query sentence.\n"
            "Hard constraints:\n"
            "- Do NOT use interrogative form.\n"
            "- Do NOT output question marks.\n"
            "- Keep technical terms unchanged.\n"
            "- Output exactly one sentence only.\n\n"
            f"Input text:\n{text}\n\n"
            f"{fallback_block}"
            "Output only the declarative sentence."
        )

    @staticmethod
    def _looks_like_question(text: str) -> bool:
        t = (text or "").strip().lower()
        if not t:
            return False
        if "?" in t:
            return True
        starters = (
            "what ", "where ", "when ", "why ", "how ", "which ", "who ",
            "is ", "are ", "can ", "does ", "do ", "did ", "could ", "would ",
            "should ", "has ", "have ", "had ",
        )
        return t.startswith(starters)

    @staticmethod
    def _normalize_declarative_text(text: str) -> str:
        t = (text or "").strip()
        if not t:
            return ""
        t = t.replace("?", "").strip()
        if t and t[-1] not in ".!":
            t = f"{t}."
        return t

    @staticmethod
    def _fallback_answer_from_context(context: str) -> str:
        if not context:
            return ""
        lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
        if not lines:
            return ""
        return lines[1] if len(lines) > 1 else lines[0]

    def _build_answer_prompt(self, query: str, history: List[str], context: str) -> str:
        return (
            "Answer the user's current question based only on the provided manual context and conversation history.\n"
            "Rules:\n"
            "- If context is insufficient, answer with the closest supported fact and keep it concise.\n"
            "- Do not invent details outside the provided context.\n"
            "- Output only the answer text.\n\n"
            f"Current question:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n\n"
            f"Manual context:\n{context}\n"
        )

    def _build_answer_coverage_prompt(self, query: str, passage: str, gold_answer: str = "") -> str:
        gold_part = ""
        if (gold_answer or "").strip():
            gold_part = (
                "Reference answer (optional, for calibration only):\n"
                f"{gold_answer.strip()}\n\n"
            )

        return (
            "Evaluate how much the passage contributes to answering the question.\n"
            "Return exactly one integer from 0 to 4 only.\n"
            "Scoring rubric:\n"
            "0 = irrelevant\n"
            "1 = related concept mentioned but cannot answer\n"
            "2 = partial answer information\n"
            "3 = mostly answers the question\n"
            "4 = fully answers the question\n\n"
            f"Question:\n{query}\n\n"
            f"{gold_part}"
            f"Passage:\n{passage}\n\n"
            "Output format: one number only (0/1/2/3/4)."
        )

    @staticmethod
    def _parse_answer_coverage_score(raw: str) -> int:
        text = (raw or "").strip()
        if not text:
            return 0
        m = re.search(r"[0-4]", text)
        if not m:
            return 0
        return int(m.group(0))

    @staticmethod
    def extract_path_tokens(title: str) -> List[str]:
        """Parse hierarchical title path into clean tokens.

        Example:
        AUTOFLIGHT>Autoflight System Operating Modes>Vertical Modes>Pitch (PTCH) Mode>Deselection>
        -> [AUTOFLIGHT, Autoflight System Operating Modes, Vertical Modes, Pitch (PTCH) Mode]
        """
        parts = [p.strip() for p in (title or "").split(">") if p.strip()]
        if len(parts) <= 1:
            return parts
        # Ignore the final leaf node by default (e.g. Deselection), keep structural path.
        return parts[:-1]

    def collect_path_tokens_from_titles(self, titles: List[str]) -> Dict[str, tuple[int, int]]:
        """Collect token frequency and max depth from retrieved top title paths."""
        stats: Dict[str, tuple[int, int]] = {}
        for title in titles:
            path_tokens = self.extract_path_tokens(title)
            for depth, token in enumerate(path_tokens, start=1):
                t = token.strip()
                if not t:
                    continue
                prev_freq, prev_depth = stats.get(t, (0, 0))
                stats[t] = (prev_freq + 1, max(prev_depth, depth))
        return stats

    @staticmethod
    def _is_generic_path_token(token: str) -> bool:
        t = (token or "").strip().lower()
        generic = {
            "general",
            "system description",
            "controls and indications",
            "operation",
            "operations",
            "selection",
            "deselection",
            "typical example figure",
            "figure",
            "mode",
            "modes",
            "system",
            "description",
            "manual",
        }
        return t in generic

    @staticmethod
    def select_relevant_path_tokens(query: str, path_tokens: List[str], max_tokens: int = 3) -> List[str]:
        """Select query-relevant path tokens with a lightweight lexical rule."""
        q = (query or "").lower()
        scored: List[tuple[int, str]] = []

        for token in path_tokens:
            t = token.strip()
            if not t:
                continue
            words = [w for w in t.lower().replace("(", " ").replace(")", " ").split() if w]
            overlap = sum(1 for w in words if w in q)
            # Prefer tokens with lexical overlap, then shorter/clearer tokens.
            if overlap > 0:
                scored.append((overlap, t))

        scored.sort(key=lambda x: (-x[0], len(x[1])))
        selected = [t for _, t in scored[:max_tokens]]

        # Fallback: if nothing overlaps, still inject top structural hints.
        if not selected:
            selected = path_tokens[:max_tokens]
        return selected

    def select_path_tokens_from_top_titles(
        self,
        query: str,
        retrieved_titles: List[str],
        max_tokens: int = 2,
    ) -> List[str]:
        """Select path tokens from top retrieved titles with frequency and overlap filtering.

        Rules:
        1) Exclude tokens that appear only once across top title paths.
        2) Exclude tokens already present in query text.
        3) Keep up to max_tokens highest-frequency tokens.
        """
        stats = self.collect_path_tokens_from_titles(retrieved_titles)
        if not stats:
            return []

        q = (query or "").lower()
        candidates: List[tuple[str, int, int]] = []
        for token, (f, depth) in stats.items():
            if f <= 1:
                continue
            if token.lower() in q:
                continue
            if self._is_generic_path_token(token):
                continue
            # Prefer more specific path nodes (deeper than section-level tokens).
            if depth < 3:
                continue
            candidates.append((token, f, depth))

        if not candidates:
            # Relax depth constraint if no candidate survives.
            for token, (f, depth) in stats.items():
                if f <= 1:
                    continue
                if token.lower() in q:
                    continue
                if self._is_generic_path_token(token):
                    continue
                candidates.append((token, f, depth))

        if not candidates:
            return []

        # Rank by frequency first, then depth (more specific), then shorter label.
        candidates.sort(key=lambda x: (-x[1], -x[2], len(x[0])))
        return [t for t, _, _ in candidates[: max(1, max_tokens)]]

    def select_structural_terms_for_rerank(
        self,
        query: str,
        retrieved_titles: List[str],
        max_terms: int = 3,
    ) -> List[str]:
        """Select high-signal structural terms for reranking, not for query rewriting."""
        stats = self.collect_path_tokens_from_titles(retrieved_titles)
        if not stats:
            return []

        q = (query or "").lower()
        candidates: List[tuple[str, int, int, int]] = []
        for token, (freq, depth) in stats.items():
            t = token.strip()
            if not t:
                continue
            if self._is_generic_path_token(t):
                continue

            # Prefer terms that are not already explicitly present in query.
            novelty = 0 if t.lower() in q else 1
            candidates.append((t, freq, depth, novelty))

        if not candidates:
            return []

        # Prioritize novelty first, then structural depth and support frequency.
        candidates.sort(key=lambda x: (-x[3], -x[2], -x[1], len(x[0])))
        out: List[str] = []
        seen = set()
        for t, _, _, _ in candidates:
            k = t.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(t)
            if len(out) >= max(1, int(max_terms)):
                break
        return out

    def select_deepest_path_terms_for_query_expansion(
        self,
        query: str,
        retrieved_titles: List[str],
        max_terms: int = 3,
        top_n_titles: int = 2,
    ) -> List[str]:
        """Select deep structural entities from reranked top titles for query expansion.

        Strategy:
        1) Only inspect top_n_titles reranked titles.
        2) Prefer deeper path nodes from each title (up to 2 nodes per title).
        3) Skip generic tokens and tokens already present in query text.
        """
        if not retrieved_titles:
            return []

        q = (query or "").lower()
        candidates: List[tuple[int, int, str]] = []
        limit_titles = max(1, int(top_n_titles))

        for rank, title in enumerate(retrieved_titles[:limit_titles]):
            nodes = self.extract_path_tokens(title)
            if not nodes:
                continue

            per_title_count = 0
            for depth, token in reversed(list(enumerate(nodes, start=1))):
                t = token.strip()
                if not t:
                    continue
                if self._is_generic_path_token(t):
                    continue
                if t.lower() in q:
                    continue

                candidates.append((depth, rank, t))
                per_title_count += 1
                if per_title_count >= 2:
                    break

        if not candidates:
            return []

        # Prefer deeper nodes first, then higher-ranked titles, then concise labels.
        candidates.sort(key=lambda x: (-x[0], x[1], len(x[2])))

        out: List[str] = []
        seen = set()
        for _, _, token in candidates:
            k = token.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(token)
            if len(out) >= max(1, int(max_terms)):
                break
        return out

    @staticmethod
    def inject_path_tokens(query: str, path_tokens: List[str]) -> str:
        """Inject selected path tokens into rewritten query."""
        tokens = [t.strip() for t in path_tokens if t and t.strip()]
        if not tokens:
            return query
        return f"{query} {' '.join(tokens)}".strip()

    def _build_raqr_prompt(
        self,
        query: str,
        history: List[str],
        keywords: List[str],
        rejected_rewrites: Optional[List[str]] = None,
    ) -> str:
        keyword_line = ", ".join(keywords) if keywords else "(none)"
        rejected_rewrites = rejected_rewrites or []
        rejected_block = ""
        if rejected_rewrites:
            rejected_text = "\n".join([f"- {r}" for r in rejected_rewrites[-3:]])
            rejected_block = (
                "Previously rejected rewrites (too far from original semantics):\n"
                f"{rejected_text}\n"
                "Generate a different rewrite that stays closer to the original wording.\n\n"
            )

        return (
            "Rewrite the query to make it self-contained for retrieving aviation manual documents.\n"
            "Important:\n"
            "- Keep the key aviation terms.\n"
            "- You may add contextual information from the dialogue history.\n"
            "- Do not change the technical terminology.\n"
            f"Keywords: [{keyword_line}]\n\n"
            f"{rejected_block}"
            f"Original query:\n{query}\n\n"
            f"Conversation history:\n{self._format_history(history)}\n\n"
            "Output only the rewritten query."
        )

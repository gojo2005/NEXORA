"""
This file manages centralized LLM integration for NEXORA.
It creates reusable Groq and Gemini model instances so that
all specialized agents can access configured AI models.
"""
from __future__ import annotations

from functools import lru_cache

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq

from app.config import settings


@lru_cache(maxsize=1)
def get_text_llm() -> ChatGroq:
    """Create and return the Groq text-based LLM."""

    api_key = settings.GROQ_API_KEY.get_secret_value()

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from the .env.nexora file."
        )

    return ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=api_key,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=1
    )


def get_vision_llm() -> ChatGroq | GeminiVision:
    """Select the configured vision client independently of text generation."""
    if settings.VISION_PROVIDER == "gemini":
        return get_gemini_llm()
    return _groq_vision(settings.GROQ_VISION_MODEL)


@lru_cache(maxsize=1)
def _groq_vision(model: str) -> ChatGroq:
    api_key = settings.GROQ_API_KEY.get_secret_value()
    if not api_key:
        raise ValueError("GROQ_API_KEY is required for Groq vision.")
    return ChatGroq(
        model=model,
        api_key=api_key,
        reasoning_effort="none" if model == "qwen/qwen3.8-27b" else None,
        max_tokens=min(settings.VISION_MAX_OUTPUT_TOKENS, settings.LLM_MAX_TOKENS),
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=0
    )


class GeminiVision:
    """Small REST adapter so optional vision needs no additional SDK."""

    def invoke(self, messages: list[HumanMessage]) -> AIMessage:
        prompt, image = messages[0].content
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}:generateContent",
            headers={"x-goog-api-key": settings.GOOGLE_API_KEY.get_secret_value()},
            json={
                "contents": [{"parts": [
                    {"text": prompt["text"]},
                    {"inline_data": {"mime_type": "image/jpeg",
                                     "data": image["image_url"]["url"].split(",", 1)[1]}},
                ]}],
                "generationConfig": {"maxOutputTokens": settings.VISION_MAX_OUTPUT_TOKENS},
            },
            timeout=settings.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        candidate = response.json()["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise RuntimeError("Incomplete Gemini result.")
        return AIMessage(content=" ".join(p.get("text", "") for p in candidate["content"]["parts"]))


def get_gemini_llm() -> GeminiVision:
    if not settings.GOOGLE_API_KEY:
        raise ValueError("Gemini vision is not configured.")
    return GeminiVision()

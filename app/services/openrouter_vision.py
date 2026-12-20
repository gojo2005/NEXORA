"""Free-only OpenRouter image requests for the existing paced vision pipeline."""

import re

import httpx
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings


class OpenRouterVision:
    """Use image input to restrict routing to multimodal endpoints."""

    def invoke(self, messages: list[HumanMessage]) -> AIMessage:
        model = settings.OPENROUTER_VISION_MODEL
        if model != "openrouter/free" and not re.fullmatch(r"[\w.-]+/[\w.-]+:free", model):
            raise ValueError("Only free OpenRouter models are allowed.")
        key = settings.OPENROUTER_API_KEY.get_secret_value().strip()
        if not key:
            raise ValueError("OpenRouter vision is not configured.")
        response = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": messages[0].content}],
                "max_tokens": min(settings.VISION_MAX_OUTPUT_TOKENS, settings.LLM_MAX_TOKENS),
                "provider": {"max_price": {"prompt": 0, "completion": 0, "image": 0, "request": 0}},
            },
            timeout=settings.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("error") or not data.get("model") or not data.get("choices"):
            raise RuntimeError("OpenRouter returned no usable vision result.")
        choice = data["choices"][0]
        if choice.get("error") or choice.get("finish_reason") in {"error", "content_filter", "length"}:
            raise RuntimeError("OpenRouter vision generation failed.")
        return AIMessage(
            content=choice["message"]["content"],
            response_metadata={"model_name": data["model"], "upstream_provider": data.get("provider")},
        )

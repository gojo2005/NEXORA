"""Stream public answer text while collecting it for citation validation."""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.streaming.models import EventType
from app.streaming.progress import emit_progress


def stream_llm_answer(
    llm: BaseChatModel,
    messages: Sequence[BaseMessage],
    research_id: str
) -> str:
    """Stream LLM text and return the complete answer."""

    chunks: list[str] = []

    for chunk in llm.stream(messages):

        content = chunk.content

        if isinstance(content, str):

            text = content

        elif isinstance(content, list):

            # Only forward public text from provider content blocks.
            text = "".join(
                block if isinstance(block, str) else block["text"]
                for block in content
                if isinstance(block, str) or (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            )

        else:

            continue

        if not text:

            continue

        chunks.append(text)

        emit_progress(
            research_id=research_id,
            event_type=EventType.ANSWER_CHUNK,
            data={
                "text": text,
                "provisional": True
            }
        )

    answer = "".join(chunks)

    if not answer.strip():

        raise RuntimeError(
            "LLM returned an empty streaming response."
        )

    return answer

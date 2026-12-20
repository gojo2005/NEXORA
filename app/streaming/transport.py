"""
This file manages SSE transport for NEXORA.
It delivers streaming events, sends periodic heartbeats
and cleans up execution when the client disconnects.
"""

import asyncio

from contextlib import suppress
from collections.abc import AsyncIterator

from anyio import CancelScope
from fastapi.responses import StreamingResponse
from starlette.types import Send

from app.streaming.models import StreamingEvent

from app.streaming.encoder import (
    encode_sse,
    create_heartbeat
)


HEARTBEAT_INTERVAL = 15


class ResearchStreamingResponse(StreamingResponse):
    """Close the SSE iterator even if the client disconnects during send."""

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


async def stream_sse(
    events: AsyncIterator[StreamingEvent]
) -> AsyncIterator[str]:
    """Deliver research events with periodic SSE heartbeats."""

    iterator = aiter(events)

    pending_task = None

    try:

        pending_task = asyncio.create_task(
            anext(iterator)
        )

        while True:

            completed, _ = await asyncio.wait(
                {pending_task},
                timeout=HEARTBEAT_INTERVAL
            )

            if not completed:

                # Keep the connection alive without
                # cancelling the ongoing research.

                yield create_heartbeat()

                continue

            try:

                event = pending_task.result()

            except StopAsyncIteration:

                pending_task = None

                break

            pending_task = None

            yield encode_sse(event)

            pending_task = asyncio.create_task(
                anext(iterator)
            )

    finally:

        # Cancel outstanding work when the stream closes.

        if pending_task is not None:

            pending_task.cancel()

            with CancelScope(shield=True), suppress(
                asyncio.CancelledError,
                StopAsyncIteration
            ):

                await pending_task

        # Close the underlying asynchronous generator.

        close = getattr(iterator, "aclose", None)

        if close is not None:

            with CancelScope(shield=True):
                await close()

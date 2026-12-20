"""Public connection settings for the independent backend."""

import os
from urllib.parse import urlsplit

import httpx


def web_url(value: str) -> bool:
    if not value or any(c.isspace() or not c.isprintable() or c == "\\" for c in value):
        return False
    try:
        url = urlsplit(value)
        return bool(
            url.scheme in {"http", "https"} and url.hostname
            and url.username is None and url.port != 0
        )
    except ValueError:
        return False


def base_url(value: str) -> str:
    value = value.strip().rstrip("/")
    if not web_url(value) or "?" in value or "#" in value:
        raise ValueError("Enter an HTTP or HTTPS address without credentials, query or fragment.")
    if urlsplit(value).scheme != "https" and urlsplit(value).hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Remote NEXORA connections require HTTPS.")
    return value


DEFAULT_URL = "http://127.0.0.1:8000"
BACKEND = os.getenv("NEXORA_API_URL", DEFAULT_URL)
TIMEOUT = httpx.Timeout(30, connect=4)
PROCESS_TIMEOUT = httpx.Timeout(1200, connect=5)
STREAM_TIMEOUT = httpx.Timeout(90, connect=5)

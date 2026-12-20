"""HTTP-only interface to NEXORA. POST requests are never replayed."""

from collections.abc import Iterator
from hashlib import sha256
from urllib.parse import quote

import httpx

from frontend.config import PROCESS_TIMEOUT, STREAM_TIMEOUT, TIMEOUT, base_url
from frontend.sse_client import APIError, parse_events


def segment(identifier: str) -> str:
    if not identifier or identifier in {".", ".."}:
        raise APIError("Select a valid record.")
    return quote(identifier, safe="")


def check(response: httpx.Response) -> None:
    if response.is_success:
        return
    messages = {
        401: "This anonymous session has expired. Reopen the overview for a new session.",
        429: ("Server at capacity. Try again shortly." if response.headers.get("Retry-After") == "10"
              else "Request or provider rate limit reached. Check usage and try again later."),
        503: "Provider unavailable. Check Pinecone and model settings.",
        400: "Check the request. For uploads, use a readable, unencrypted PDF within the displayed limits.",
        404: "Record not found. Refresh the list to see available records.",
        409: "Action unavailable. Check the run status or remove workspace documents first.",
        413: "Upload exceeds the backend size limit.",
        422: "Check your query length, workspace and options.",
        500: "The backend could not complete this operation. Check its status and research history."
    }
    raise APIError(messages.get(response.status_code, f"Request failed (HTTP {response.status_code})."))


class API:
    def __init__(self, url: str):
        self.url = base_url(url)
        self.headers: dict[str, str] = {}
        self.expires_at = 0

    def start_session(self, address: str | None) -> None:
        """Keep the API cookie in this Streamlit session, never in the page."""
        hint = sha256(address.encode()).hexdigest() if isinstance(address, str) and address else ""
        try:
            response = httpx.request("POST", self.url + "/sessions", timeout=90,
                                     headers={"X-Nexora-Visitor": hint}, trust_env=False)
            check(response)
            secret = response.cookies["nexora_session"]
            self.expires_at = int(response.json()["expires_at"])
            self.headers = {"Cookie": "nexora_session=" + secret}
        except httpx.HTTPError:
            raise APIError("Cannot reach NEXORA. Try again shortly.") from None
        except (KeyError, TypeError, ValueError):
            raise APIError("Unable to open an anonymous session.") from None

    def _check(self, response: httpx.Response) -> None:
        if response.status_code == 401:
            self.expires_at = 0
        check(response)

    def _request(self, method, path, *, binary=False, timeout=TIMEOUT, **kwargs):
        try:
            response = httpx.request(
                method, self.url + path, timeout=timeout, headers=self.headers, trust_env=False, **kwargs
            )
            self._check(response)
            if binary:
                return response.content
            if response.status_code != 204:
                return response.json()
        except httpx.TimeoutException:
            raise APIError("Request timed out. Check history before repeating a submission.") from None
        except httpx.HTTPError:
            raise APIError("Cannot reach NEXORA. Check the service status and try again later.") from None
        except ValueError:
            raise APIError("The backend returned an unreadable response.") from None

    def providers(self):
        return self._request("GET", "/providers", timeout=90)

    def health(self):
        return self._request("GET", "/health", timeout=3)

    def research(self, payload):
        return self._request("POST", "/research", json=payload, timeout=PROCESS_TIMEOUT)

    def stream(self, payload: dict) -> Iterator[dict]:
        try:
            with httpx.stream(
                "POST", self.url + "/research/stream", json=payload, trust_env=False,
                timeout=STREAM_TIMEOUT, headers={**self.headers, "Accept": "text/event-stream"}
            ) as response:
                self._check(response)
                if not response.headers.get("content-type", "").startswith("text/event-stream"):
                    raise APIError("The backend returned an unexpected stream format.")
                yield from parse_events(response.iter_lines())
        except httpx.HTTPError:
            raise APIError("Stream disconnected. Check the library before submitting again.") from None

    def workspaces(self):
        items = []
        while True:
            batch = self._request("GET", "/workspaces", params={"limit": 100, "offset": len(items)})
            items.extend(batch)
            if len(batch) < 100:
                return items

    def workspace(self, uid):
        return self._request("GET", "/workspaces/" + segment(uid))

    def save_workspace(self, name, description, uid=None):
        path = "/workspaces" + ("/" + segment(uid) if uid else "")
        return self._request("PATCH" if uid else "POST", path,
                             json={"name": name.strip(), "description": description})

    def delete_workspace(self, uid):
        return self._request("DELETE", "/workspaces/" + segment(uid))

    def documents(self, uid):
        return self._request("GET", "/documents/" + segment(uid))

    def upload(self, uid, file, ocr, vision):
        return self._request(
            "POST", "/documents/upload", timeout=PROCESS_TIMEOUT,
            data={"workspace_id": uid, "enable_ocr": ocr, "enable_vision": vision},
            files={"file": (file.name, file, "application/pdf")}
        )

    def delete_document(self, uid):
        return self._request("DELETE", "/documents/" + segment(uid))

    def retrieve(self, uid, query, top_k, rerank, expand):
        return self._request("POST", "/documents/retrieve", timeout=PROCESS_TIMEOUT, json={
            "workspace_id": uid, "query": query, "top_k": top_k,
            "use_reranking": rerank, "expand_parents": expand
        })

    def history(self, **filters):
        params = {k: v for k, v in filters.items() if v is not None}
        return self._request("GET", "/research/history", params=params)

    def record(self, uid):
        return self._request("GET", "/research/history/" + segment(uid))

    def response(self, uid):
        return self._request("GET", "/research/history/" + segment(uid) + "/response")

    def delete_record(self, uid):
        return self._request("DELETE", "/research/history/" + segment(uid))

    def stats(self):
        return self._request("GET", "/research/cache/stats")

    def cleanup(self):
        return self._request("POST", "/research/cache/cleanup")

    def clear(self, workspace=None):
        path = "/research/cache"
        if workspace:
            path += "/workspace/" + segment(workspace)
        return self._request("DELETE", path)

    def report(self, uid):
        return self._request("GET", "/reports/" + segment(uid))

    def download(self, uid: str, kind: str) -> bytes:
        if kind not in {"pdf", "markdown"}:
            raise APIError("Unsupported export format.")
        data = self._request("GET", f"/reports/{segment(uid)}/{kind}", binary=True,
                             timeout=PROCESS_TIMEOUT)
        if not data or (kind == "pdf" and not data.startswith(b"%PDF-")):
            raise APIError("The exported file was invalid.")
        return data

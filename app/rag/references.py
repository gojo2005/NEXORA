"""Match published identifiers rather than detector ordinals or prose mentions."""

import re


_PAGE = re.compile(r"\b(?:pages?|pp?\.)\s*#?\s*(\d{1,6})\b", re.I)
_FIGURE = re.compile(r"\bfig(?:ure)?s?\.?\s*#?\s*(\d+(?:\.\d+)?[a-z]?)\b", re.I)
_TABLE_ID = r"(?:[a-z]?\d+(?:\.\d+)?[a-z]?|[ivxlcdm]+)\b"
_TABLE = re.compile(r"\b(?:tables?|tab\.)\s*#?\s*(" + _TABLE_ID + ")", re.I)
_NEXT = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)(" + _TABLE_ID + ")", re.I)


def table_labels(text: str) -> list[str]:
    labels = []
    for match in _TABLE.finditer(text):
        labels.append(match[1].casefold())
        while len(labels) < 12 and (match := _NEXT.match(text, match.end())):
            labels.append(match[1].casefold())
    return list(dict.fromkeys(labels))[:12]


def figure_caption(text: str) -> str | None:
    match = _FIGURE.match(text.lstrip())
    if match and text.lstrip()[match.end():].startswith((".", ":", "–", "—")):
        return match[1].casefold()
    return None


def published_table(item: dict) -> str:
    if item.get("modality") != "table":
        return ""
    return ((item.get("metadata") or {}).get("table_label") or "").casefold()


def caption_match(query: str, item: dict) -> bool:
    """A substantial caption phrase is stronger than an incidental table mention."""
    if item.get("modality") != "table":
        return False
    caption = (item.get("metadata") or {}).get("caption") or ""
    words = re.findall(r"\w+", _TABLE.sub("", caption).casefold())
    question = " " + " ".join(re.findall(r"\w+", query.casefold())) + " "
    return any(" " + " ".join(words[i:i+4]) + " " in question for i in range(len(words)-3))


def named_documents(query: str, documents: dict) -> set[str]:
    """Match only a stored filename or document ID, never a path from the question."""
    query = query.casefold()
    matched = {uid for uid, doc in documents.items()
               if re.search(r"(?<![\w.-])" + re.escape(doc["filename"].casefold()) + r"(?!\w)", query)
               or (len(uid) >= 16 and uid.casefold() in query)}
    if matched or re.search(r"\.pdf\b|\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", query):
        return matched
    stems = {uid for uid, doc in documents.items()
             if len(stem := doc["filename"].casefold().removesuffix(".pdf")) >= 8
             and re.search(r"(?<!\w)" + re.escape(stem) + r"(?!\w)", query)}
    return stems or set(documents)


def extract_requested_pages(query: str) -> list[int]:
    return list(dict.fromkeys(int(n) for n in _PAGE.findall(query) if int(n) > 0))


def figure_labels(text: str) -> set[str]:
    return set(_FIGURE.findall(text.casefold()))


def figure_match(item: dict, figures: set[str]) -> int:
    """Prefer caption lines over incidental cross-references."""
    if not figures:
        return 0
    text = item.get("text") or ""
    for line in text.splitlines():
        match = _FIGURE.match(line.lstrip())
        if match and match[1].casefold() in figures:
            return 2
    return int(bool(figures & figure_labels(text)))


def prioritize_references(items: list[dict], pages: list[int], figures: set[str],
                          tables: list[str] | None = None) -> list[dict]:
    """Promote the best match per requested page, preserving context in the other slots."""
    if tables:
        exact = {}
        rest = []
        for item in items:
            if pages and item.get("page") not in pages:
                continue
            label = published_table(item)
            if label in tables:
                key = (label, item.get("document_id"), item.get("page"))
                exact.setdefault(key, item)
            elif item.get("modality") != "table":
                rest.append(item)
        promoted = [v for label in tables for key, v in exact.items() if key[0] == label]
        if promoted and not figures:
            return promoted
        return promoted + prioritize_references(rest, pages, figures)

    best = {}
    for index, item in enumerate(items):
        page = item.get("page")
        if pages and page not in pages:
            continue
        score = figure_match(item, figures)
        if not pages and not score:
            continue
        key = page if pages else "figure"
        if key not in best or score > best[key][0]:
            best[key] = (score, index)
    promoted = [index for _, index in best.values()]
    return [items[i] for i in promoted] + [item for i, item in enumerate(items) if i not in promoted]

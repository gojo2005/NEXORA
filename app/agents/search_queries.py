"""Small, deterministic query helpers shared by planning and search workers."""

import re


_ACADEMIC_ONLY = re.compile(
    r"(?<!not )\b(?:only\s+(?:academic|scholarly)(?:\s+sources)?|"
    r"(?:academic|scholarly)\s+(?:sources|papers|literature)\s+only)\b", re.I
)
_ID = re.compile(r"\b(?:\d{4}\.\d{4,5}|[a-z][a-z.-]+/\d{7})(?:v\d+)?\b", re.I)
_QUOTED = re.compile(r"""(?:["“]([^"”\n]+)["”]|(?<!\w)['‘]([^'’\n]+)['’](?!\w))""")
_NAMED = re.compile(
    r"\b(?:paper|article|study)\s+(?:(?:titled|called|entitled)\s+)?"
    r"(?!on\b|about\b|by\b|from\b)(.+?)"
    r"(?=\s+by\b|\s+\(\d{4}\)|\s+using\b|,\s+(?:including|covering)\b|[.?]?$)", re.I
)
_FILLER = set("""
a about all an and are as at be by do does for from how in is it its of on or that the their this
to using what when where which who why with you please provide give write find search
gather retrieve explain summarize review compare discuss describe detailed concise
overview summary relevant information evidence research paper papers academic scholarly
sources only include including covering citations original
""".split())


def academic_only(query: str) -> bool:
    return bool(_ACADEMIC_ONLY.search(query))


def arxiv_id(text: str) -> str:
    matches = _ID.findall(text)
    return matches[0] if len(matches) == 1 else ""


def paper_title(text: str) -> str:
    """Recognize quoted titles and explicit 'paper Title by Author' requests."""
    quoted = _QUOTED.search(text)
    if quoted:
        if _QUOTED.search(text, quoted.end()) or re.search(
            r"\b(?:about|on|for|topic|keyword|term)\s*$",
            text[:quoted.start()], re.I
        ):
            return ""
        return (quoted[1] or quoted[2]).strip()
    named = _NAMED.search(text)
    if not named:
        named = re.search(
            r"^(?:summarize|explain|review)\s+(.+?)\s+by\s+[\w-]+\s+(?:et al\b|\(\d{4}\))",
            text, re.I
        )
    return named[1].strip() if named else ""


def paper_author(text: str) -> str:
    author = re.search(r"\bby\s+([\w-]+)(?=\s+et\s+al\b|\s+\(\d{4}\)|$)", text, re.I)
    return author[1] if author else ""


def paper_query(text: str) -> str:
    """Keep user-specified bibliographic anchors even if the planner omitted them."""
    identifier = arxiv_id(text)
    if identifier:
        return f"arXiv:{identifier}"
    title = paper_title(text)
    if not title:
        return ""
    author = paper_author(text)
    return f'"{title}"' + (f" by {author}" if author else "")


def keywords(text: str, limit: int = 10) -> str:
    words = re.findall(r"\w+(?:[.+-]\w+)*", text)
    terms = [word for word in words if word.casefold() not in _FILLER]
    return " ".join(list(dict.fromkeys(terms))[:limit])


def substantive(title: str, content: str) -> bool:
    """Discard missing data and provider placeholders before matching a topic."""
    body = content.strip().casefold().rstrip(".")
    return bool(title.strip()) and len(body.split()) >= 3 and body not in {
        "no abstract available", "no summary available", "no description available"
    }


def topic_overlap(query: str, title: str, content: str) -> bool:
    """Check for at least one non-numeric search term in a general result."""
    terms = set(re.findall(r"\w+", keywords(query).casefold()))
    terms = {word for word in terms if not word.isdecimal() and len(word) > 1}
    words = set(re.findall(r"\w+", (title + " " + content).casefold()))
    return bool(terms & words)

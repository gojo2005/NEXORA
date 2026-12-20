"""Recognize complete Markdown math without decoding JSON escapes a second time."""

import re
from collections.abc import Iterator

# Fenced and inline code are opaque, including an unfinished streaming fence.
_CODE = re.compile(
    r"^ {0,3}(?P<f>`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=f)[ \t]*$|\Z)"
    r"|(?P<i>`+)[^\n]*?(?P=i)(?!`)",
    re.MULTILINE | re.DOTALL,
)
_MATH = re.compile(
    r"(?<!\\)(?P<open>\\{1,2})\[(?P<bracket>.+?)(?P=open)\]"
    r"|(?<!\\)(?P<slash>\\{1,2})\((?P<paren>[^\n]+?)(?P=slash)\)"
    r"|(?<![\\$])\$\$(?P<block>.+?)(?<!\\)\$\$"
    r"|(?<![\\$])\$(?![ \n\r$])(?P<inline>(?:\\\$|[^$\n])+?)(?<![\\\s])\$(?![\d$])",
    re.DOTALL,
)
_DOUBLE_COMMAND = re.compile(
    r"(?<!\\)\\\\(?=(?:[dt]?frac|sqrt|text|mathrm|mathbf|mathbb|sum|prod|int|"
    r"alpha|beta|gamma|delta|theta|pi|sigma|infty|times|cdot|left|right|sin|cos|top)\b)"
)


def segments(source: str, *, raw_math: bool = False) -> Iterator[tuple[str, str]]:
    """Yield Markdown, verbatim code, and TeX bodies in their original order."""
    start = 0
    for code in _CODE.finditer(source):
        yield from _prose(source[start:code.start()], raw_math)
        yield "code", code[0]
        start = code.end()
    yield from _prose(source[start:], raw_math)


def _prose(text: str, raw_math: bool) -> Iterator[tuple[str, str]]:
    start = 0
    for match in _MATH.finditer(text):
        kind = match.lastgroup
        assert kind is not None
        body = match[kind].strip(" \r\n")
        if not body or kind == "bracket" and re.fullmatch(r"S\d+", body):
            continue
        if match.start() > start:
            yield "text", text[start:match.start()]
        # Preserve matrix row breaks. Repair only recognizable doubled commands.
        if raw_math:
            body = match[0]
        elif r"\begin" not in body:
            body = _DOUBLE_COMMAND.sub(lambda _: "\\", body)
            # Some model outputs already contain a control character in a command.
            body = re.sub(r"\x0crac(?=\s*\{)", lambda _: r"\frac", body)
            body = re.sub(r"\x09ext(?=\s*\{)", lambda _: r"\text", body)
        yield ("display" if kind in ("block", "bracket") else "inline"), body
        start = match.end()
    if start < len(text):
        yield "text", text[start:]


_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)


def normalize_table_breaks(source: str) -> str:
    """Flatten HTML line breaks only in Markdown table cells, outside code and TeX."""
    if not _BREAK.search(source):
        return source
    lines = source.split("\n")
    rows = set()
    for index, line in enumerate(lines):
        cells = line.strip().strip("|").split("|")
        if index and "|" in line and "|" in lines[index - 1] and all(
            re.fullmatch(r"\s*:?-+:?\s*", cell) for cell in cells
        ):
            rows.update((index - 1, index))
        elif index - 1 in rows and "|" in line:
            rows.add(index)

    parts = []
    line_number = 0
    for kind, value in segments(source, raw_math=True):
        if kind == "text":
            value = "\n".join(
                _BREAK.sub(" · ", line) if i in rows else line
                for i, line in enumerate(value.split("\n"), line_number)
            )
        parts.append(value)
        line_number += value.count("\n")
    return "".join(parts)


def math_markdown(source: str, *, frontend: bool = False, streaming: bool = False) -> str:
    """Use dollar delimiters for KaTeX and portable Markdown exports."""
    source = normalize_table_breaks(source)
    parts = []
    for kind, value in segments(source):
        if kind == "text" and frontend:
            if streaming and value and source.endswith(value):
                # Wait for the rest of a split TeX command before handing it to KaTeX.
                pending = re.search(r"(?<!\\)(?:\\{1,2}[(\[]|\$\$|\$(?=[^\d\s$]))", value)
                if pending:
                    value = value[:pending.start()] + "…"

            # Block remote images and HTML in untrusted prose, never inside code.
            value = value.replace("![", "&#33;[").replace("<", "&lt;")
            value = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", value)
        elif kind == "inline":
            value = "$" + value + "$"
        elif kind == "display":
            value = f"\n\n$$\n{value}\n$$\n\n"
        parts.append(value)
    return "".join(parts)

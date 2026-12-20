"""Reconstruct academic tables from local rules, captions and word alignment."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import median
import re

import pymupdf

_CAPTION = re.compile(r"^(?:table|tab\.)\s+([A-Z]?\d+(?:\.\d+)?[a-z]?|[IVXLCDM]+)(?:[.:–—-](?:\s|$)|$)", re.I)
_FIGURE = re.compile(r"^(?:figure|fig\.)\s*\d+[.:]", re.I)
_NUMBER = re.compile(r"^[<>≤≥~±+\-−]?\d[\d.,%±†‡*()eE+\-−]*[a-zA-Z]?$")


@dataclass
class Caption:
    rect: pymupdf.Rect
    label: str
    text: str


def captions(page: pymupdf.Page) -> list[Caption]:
    result = []
    for block in page.get_text("blocks"):
        text = block[4].strip()
        match = _CAPTION.match(text)
        if match or _FIGURE.match(text):
            result.append(Caption(pymupdf.Rect(block[:4]), match[1] if match else "",
                                  " ".join(text.split())[:700]))
    return result


def table_words(page: pymupdf.Page) -> list:
    """Recover superscript exponents lost when PyMuPDF joins scientific notation."""
    words = page.get_text("words")
    candidates = [i for i, w in enumerate(words) if re.search(r"[×x]10[−+-]?\d+$", w[4])]
    if not candidates:
        return words
    layout = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    exponents = {}
    for block in layout["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT and re.fullmatch(
                        r"[−+-]?\d+", span["text"]):
                    _, y, right, _ = span["bbox"]
                    exponents[round(right, 1), round(y, 1)] = span["text"]
    for i in candidates:
        word = words[i]
        exponent = exponents.get((round(word[2], 1), round(word[1], 1)))
        if exponent and word[4].endswith("10" + exponent):
            text = word[4][:-len(exponent)] + "^" + exponent
            words[i] = (*word[:4], text, *word[5:])
    return words


def nearby(rect: pymupdf.Rect, labels: list[Caption]) -> Caption | None:
    """Require an adjacent caption in the same column, including figure vetoes."""
    choices = []
    for cap in labels:
        other = cap.rect
        overlap = min(rect.x1, other.x1) - max(rect.x0, other.x0)
        gap = max(rect.y0 - other.y1, other.y0 - rect.y1)
        if -4 <= gap <= 32 and overlap >= .55 * min(rect.width, other.width):
            choices.append((abs(gap), cap))
    return min(choices, key=lambda pair: pair[0])[1] if choices else None


def _lines(words: list) -> list[list]:
    lines = []
    for word in sorted(words, key=lambda w: w[1]):
        if not lines or word[1] - lines[-1][0][1] > 2.5:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda w: w[0]) for line in lines]


def _groups(line: list) -> list[tuple]:
    """Join words within a cell, keeping wide inter-column spaces."""
    groups = []
    for x, y, right, bottom, text, *_ in line:
        if groups and x - groups[-1][2] < max(4, (bottom - y) * .65):
            prev = groups.pop()
            groups.append((prev[0], prev[1], right, bottom, prev[4] + " " + text))
        else:
            groups.append((x, y, right, bottom, text))
    return groups


def _aligned(rows: list[list], *, include_header: bool = False) -> bool:
    # Allow left-, center- or right-aligned values, but require repeated columns.
    if len(rows) < 3 or len(rows[0]) < 2 or any(len(r) != len(rows[0]) for r in rows):
        return False
    for column in zip(*(rows if include_header else rows[1:])):
        if all(max(xs) - min(xs) > 6 for xs in (
            [c[0] for c in column], [c[2] for c in column], [(c[0]+c[2])/2 for c in column]
        )):
            return False
    return True


def _bounds(rows: list) -> pymupdf.Rect:
    box = pymupdf.Rect()
    for row in rows:
        for cell in row:
            box |= pymupdf.Rect(cell[:4])
    return box


def _numeric_row(row: list) -> bool:
    return any(_NUMBER.match(c[4]) for c in row[1:])


def borderless(words: list, labels: list[Caption]):
    """Search above and below captions, without mixing adjacent text columns."""
    for cap in labels:
        if not cap.label:
            continue
        rect = cap.rect
        for direction in (-1, 1):
            edge = rect.y0 if direction < 0 else rect.y1
            # A short caption can be narrower than the table.
            margin = max(12, (240 - rect.width) / 2)
            nearby_words = [w for w in words if rect.x0 - margin <= (w[0]+w[2])/2 <= max(rect.x1 + margin, rect.x0 + 215)
                            and 0 < direction * ((w[1]+w[3])/2 - edge) < 450]
            rows = []
            for line in _lines(nearby_words)[::direction]:
                if abs(line[0][1] - edge) > 34:
                    break
                groups = _groups(line)
                if len(groups) < 2 or len(groups) > 20:
                    break
                if rows and direction > 0 and not _numeric_row(groups):
                    break
                rows.append(groups)
                if direction < 0 and not _numeric_row(groups):
                    break
                edge = line[0][1]
                if len(rows) >= 50:
                    break
            rows = rows[::direction]
            if len(rows) < 3:
                continue
            if len(rows[0]) + 1 == len(rows[1]):
                rows[0].insert(0, (*rows[1][0][:4], ""))
            if not _aligned(rows) or not all(map(_numeric_row, rows[1:])):
                continue
            box = _bounds(rows)
            if nearby(box, labels) == cap:
                yield box, [[c[4] for c in r] for r in rows], cap
                break

    # A compact, regular score matrix can lack a caption entirely. Require a
    # textual header and repeated named rows, so axis ticks alone never qualify.
    lines = [_groups(line) for line in _lines(words)]
    for i, header in enumerate(lines):
        if not 2 <= len(header) <= 20 or any(_NUMBER.match(c[4]) for c in header):
            continue
        rows = [header]
        for row in lines[i+1:i+101]:
            if (len(row) != len(header) or row[0][1]-rows[-1][0][1] > 30
                    or _NUMBER.match(row[0][4]) or not all(_NUMBER.match(c[4]) for c in row[1:])):
                break
            rows.append(row)
        if not _aligned(rows, include_header=True):
            continue
        box = _bounds(rows)
        cap = nearby(box, labels)
        if not cap or cap.label:
            yield box, [[c[4] for c in r] for r in rows], cap


def _cell_text(words: list) -> str:
    # Private-use bracket pieces in mathematical fonts are not cell values.
    lines = [" ".join(w[4] for w in line) for line in _lines(words)]
    clean = [re.sub(r"[\x00-\x1f\ue000-\uf8ff]", "", text).strip() for text in lines]
    return " ; ".join(filter(None, clean))


def _matrix(words: list, vertical: list, cuts: list, rect: pymupdf.Rect) -> list[list[str]]:
    """Join rule fragments, handling open sides, spanning cells and grouped rows."""
    inside = [w for w in words if rect.contains(((w[0]+w[2])/2, w[1]+1))]
    if not inside:
        return []
    # A single dividing rule may separate names from several aligned score columns.
    grouped = [_groups(line) for line in _lines(inside)]
    if _aligned(grouped) and len(grouped[0]) > len(vertical) + 1:
        return [[c[4] for c in r] for r in grouped]
    rows = []
    xs = [rect.x0, *sorted(vertical), rect.x1]
    height = median(w[3]-w[1] for w in inside)
    for top, bottom in zip(cuts, cuts[1:]):
        band = [w for w in inside if top <= w[1]+1 < bottom]
        if not band:
            continue
        active = [x for x, spans in vertical.items()
                  if any(a < bottom-1 and b > top+1 for a, b in spans)]
        boundaries = [rect.x0, *sorted(active), rect.x1]
        # Groups without horizontal separators often contain several data rows.
        lines = _lines(band)
        separate = len(lines) > 1 and all(
            sum(any(a <= (w[0]+w[2])/2 < b for w in line)
                for a, b in zip(boundaries, boundaries[1:])) >= max(2, len(active))
            for line in lines
        ) and all(b[0][1]-a[0][1] >= height*.8 for a, b in zip(lines, lines[1:]))
        for part in (lines if separate else [band]):
            row = [""] * (len(xs)-1)
            for a, b in zip(boundaries, boundaries[1:]):
                row[xs.index(a)] = _cell_text([w for w in part if a <= (w[0]+w[2])/2 < b])
            rows.append(row)
    if len(rows) > 2:
        # Combine a second header row that only fills missing headings.
        for i, row in enumerate(rows[1:], 1):
            if any(row) and all(not v or not rows[0][j] for j, v in enumerate(row)) and not any(
                    re.search(r"\d", v) for v in row):
                rows[0] = [a or b for a, b in zip(rows[0], row)]
                rows.pop(i)
                break
    return rows


def ruled(drawings: list, words: list, labels: list[Caption]):
    """Use repeated full-width rules to recover outer cells missed by find_tables."""
    horizontal = defaultdict(set)
    vertical = []
    for drawing in drawings:
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if abs(a.y-b.y) < .6 and abs(a.x-b.x) > 35:
                horizontal[tuple(sorted((round(a.x, 1), round(b.x, 1))))].add(round(a.y, 1))
            elif abs(a.x-b.x) < .6 and abs(a.y-b.y) >= 5:
                vertical.append((round(a.x, 1), min(a.y,b.y), max(a.y,b.y)))
    claimed = set()
    for (left, right), ys in sorted(horizontal.items(), key=lambda pair: min(pair[1])):
        if not 3 <= len(ys) <= 150:
            continue
        bands = [[]]
        for y in sorted(ys):
            if bands[-1] and any(bands[-1][-1] < c.rect.y0 < y and left < c.rect.x1 and right > c.rect.x0
                                 for c in labels):
                bands.append([])
            bands[-1].append(y)
        for cuts in bands:
            if len(cuts) < 3:
                continue
            rect = pymupdf.Rect(left, cuts[0], right, cuts[-1])
            cap = nearby(rect, [c for c in labels if c.label not in claimed])
            if not cap or not cap.label:
                continue
            columns = defaultdict(list)
            for x, top, bottom in vertical:
                if left+2 < x < right-2 and top < rect.y1 and bottom > rect.y0:
                    columns[x].append((top, bottom))
            if not 1 <= len(columns) <= 30:
                continue
            # Partial rules separate a spanning cell from a group of subcolumns.
            partial = [y for (a, b), levels in horizontal.items()
                       if left-1 <= a < b <= right+1 and b-a > .5 * rect.width
                       for y in levels if rect.y0 < y < rect.y1 and all(abs(y-c) > 2 for c in cuts)]
            if len(partial) > 100:
                continue
            rows = _matrix(words, columns, sorted(set(cuts + partial)), rect)
            if len(rows) >= 2 and sum(bool(v) for v in rows[0]) >= 2:
                claimed.add(cap.label)
                yield rect, rows, cap

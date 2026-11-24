"""Source-coordinate section, paragraph, table-row and speaker-turn boundaries."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class Section:
    start: int
    end: int
    heading: str
    breaks: tuple[int, ...]


def sections(text: str, source: str) -> Iterator[Section]:
    if not text:
        return
    # Several prose exports escaped every newline. Preserve the original byte-for-byte quote.
    escaped = "\n" not in text and text.count(r"\n") >= 2 and "```" not in text
    newline = r"\\n|\n" if escaped else r"\n"
    lines = [0, *(m.end() for m in re.finditer(newline, text)), len(text)]
    start, heading, breaks = 0, "", []
    for left, right in pairwise(lines):
        line = text[left:right].removesuffix(r"\n").strip()
        header = re.match(r"^#{1,6}\s+(.+)", line)
        if left > start and (header or left - start >= 4200):
            yield Section(start, left, heading, tuple(breaks))
            start, breaks = left, []
        if header:
            heading = header[1][:140]
        # A line is a natural turn in chat, a table row, or a paragraph in wiki exports.
        if line and source not in ("slack", "gmail") and "|" not in line:
            breaks.extend(
                left + m.end() for m in re.finditer(r"(?<=[.!?])\s+", text[left:right])
            )
        if right > left:
            breaks.append(right)
    if start < len(text):
        yield Section(start, len(text), heading, tuple(breaks))


def child_ranges(
    section: Section, text: str, size: int, overlap: int
) -> Iterator[tuple[int, int]]:
    start = section.start
    while start < section.end:
        limit = min(start + size, section.end)
        end = limit
        boundary = bisect_right(section.breaks, limit) - 1
        if (
            limit < section.end
            and boundary >= 0
            and section.breaks[boundary] > start + size // 2
        ):
            end = section.breaks[boundary]
        elif limit < section.end:
            word = text.rfind(" ", start + size // 2, limit)
            if word > start:
                end = word + 1
        yield start, end
        if end == section.end:
            break
        # Prefer whole trailing sentences, with at most the requested shared characters.
        floor = max(start + 1, end - overlap)
        next_break = bisect_left(section.breaks, floor)
        start = (
            section.breaks[next_break]
            if next_break < len(section.breaks) and section.breaks[next_break] < end
            else floor
        )

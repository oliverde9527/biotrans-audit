"""Deterministic paragraph segmentation with immutable anchor IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    seg_id: str
    text: str
    # the whole document, so that an abbreviation defined in another paragraph can be read; no part of the identity
    doc_text: str = field(default="", compare=False, repr=False)


def segment_text(raw_text: str) -> list[Segment]:
    """Split raw text into non-empty paragraphs with immutable P001..Pnnn IDs."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    blocks = re.split(r"\n\s*\n+", normalized)
    segments: list[Segment] = []
    idx = 1
    for block in blocks:
        cleaned = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if not cleaned:
            continue
        segments.append(Segment(seg_id=f"P{idx:03d}", text=cleaned))
        idx += 1
    whole = "\n\n".join(s.text for s in segments)
    return [replace(s, doc_text=whole) for s in segments]


def segment_file(path: str | Path) -> list[Segment]:
    text = Path(path).read_text(encoding="utf-8")
    return segment_text(text)

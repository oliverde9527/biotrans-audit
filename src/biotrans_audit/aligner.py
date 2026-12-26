"""Fail-closed paragraph alignment verification layer.

Every source segment must map 1-to-1 to a non-empty target translation.
Any missing, duplicated, extra, or empty mapping raises AlignmentError and
refuses to run downstream claim auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .segmenter import Segment


class AlignmentError(RuntimeError):
    """Raised when source-to-target paragraph alignment is incomplete or inconsistent."""


@dataclass(frozen=True)
class AlignedPair:
    seg_id: str
    src_text: str
    tgt_text: str


def verify_alignment(
    src_segments: list[Segment],
    tgt_map: Mapping[str, str],
) -> list[AlignedPair]:
    """Assert 100% deterministic alignment coverage between source and target segments."""
    if not src_segments:
        raise AlignmentError("Source document produced zero segments; cannot audit.")

    src_ids = [s.seg_id for s in src_segments]
    if len(set(src_ids)) != len(src_ids):
        raise AlignmentError("Duplicate seg_id detected in source segments.")

    src_id_set = set(src_ids)
    tgt_id_set = set(tgt_map.keys())

    missing = [sid for sid in src_ids if sid not in tgt_id_set]
    extra = sorted(tgt_id_set - src_id_set)
    empty = [
        sid
        for sid in src_ids
        if sid in tgt_id_set and (not isinstance(tgt_map[sid], str) or not tgt_map[sid].strip())
    ]

    problems: list[str] = []
    if missing:
        problems.append(f"missing target segments: {missing}")
    if extra:
        problems.append(f"unexpected extra target segments: {extra}")
    if empty:
        problems.append(f"empty target translations: {empty}")

    if problems:
        raise AlignmentError("Alignment hard-fail — " + "; ".join(problems))

    return [
        AlignedPair(seg_id=seg.seg_id, src_text=seg.text, tgt_text=tgt_map[seg.seg_id].strip())
        for seg in src_segments
    ]

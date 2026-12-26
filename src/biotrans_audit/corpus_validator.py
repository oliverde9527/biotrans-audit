"""Step 3 acceptance validator for corpus manifest, glossary hygiene, and pre-flight claim census."""

from __future__ import annotations

import argparse
import collections
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .gate import HIGH_RISK_UNITS, extract_numbers
from .glossary import load_glossary, match_terms_in_text
from .ingest import ingest_document
from .provenance import sha256_file


@dataclass(frozen=True)
class ValidationSummary:
    ok: bool
    total_docs: int
    by_tier: dict[str, int]
    by_phase: dict[str, int]
    total_segments: int
    total_source_numbers: int
    total_source_units: int
    total_glossary_hits: int
    glossary_term_count: int
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_corpus_and_glossary(
    manifest_path: str | Path,
    glossary_path: str | Path,
    repo_root: str | Path | None = None,
) -> ValidationSummary:
    manifest_p = Path(manifest_path)
    glossary_p = Path(glossary_path)
    root = Path(repo_root) if repo_root else manifest_p.parent.parent

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Validate glossary hygiene
    raw_glo: dict[str, Any] = yaml.safe_load(glossary_p.read_text(encoding="utf-8"))
    raw_terms = raw_glo.get("terms") or []
    seen_term_ids: set[str] = set()
    for t in raw_terms:
        tid = str(t.get("id", ""))
        if not tid:
            errors.append("Glossary entry missing 'id'.")
        elif tid in seen_term_ids:
            errors.append(f"Duplicate glossary term id: {tid}")
        seen_term_ids.add(tid)

        if t.get("zh_forbidden") and "companion_en" not in t:
            errors.append(f"Glossary term {tid} has zh_forbidden but is missing companion_en anti-FP key.")
        if not t.get("source"):
            warnings.append(f"Glossary term {tid} missing 'source' attribution.")

    glossary_terms = load_glossary(glossary_p)

    # 2. Validate manifest & run pre-flight ingestion/claim census
    raw_manifest: dict[str, Any] = yaml.safe_load(manifest_p.read_text(encoding="utf-8"))
    docs = raw_manifest.get("documents") or []
    seen_doc_ids: set[str] = set()
    by_tier: collections.Counter[str] = collections.Counter()
    by_phase: collections.Counter[str] = collections.Counter()

    total_segments = 0
    total_numbers = 0
    total_units = 0
    total_glo_hits = 0

    for doc in docs:
        doc_id = str(doc.get("doc_id", ""))
        tier = str(doc.get("tier", "UNKNOWN"))
        phase = str(doc.get("phase", "UNKNOWN"))
        by_tier[tier] += 1
        by_phase[phase] += 1

        if not doc_id:
            errors.append("Manifest document missing 'doc_id'.")
            continue
        if doc_id in seen_doc_ids:
            errors.append(f"Duplicate doc_id in manifest: {doc_id}")
        seen_doc_ids.add(doc_id)

        source_url = str(doc.get("source_url", ""))
        if not source_url:
            errors.append(f"{doc_id}: missing source_url.")
        elif not doc_id.startswith("SMOKE-") and not (
            source_url.startswith("http://") or source_url.startswith("https://")
        ):
            errors.append(f"{doc_id}: non-smoke document has non-HTTP source_url '{source_url}'.")

        rel_path = doc.get("local_path", "")
        local_p = Path(rel_path)
        if not local_p.is_absolute():
            local_p = root / local_p

        if not local_p.exists():
            errors.append(f"{doc_id}: local_path does not exist: {local_p}")
            continue

        recorded_sha = doc.get("source_doc_sha256")
        if recorded_sha:
            actual_sha = sha256_file(local_p)
            if actual_sha != str(recorded_sha):
                errors.append(f"{doc_id}: source_doc_sha256 mismatch (manifest={recorded_sha[:12]}, actual={actual_sha[:12]}).")

        segs = ingest_document(local_p)
        if not segs:
            errors.append(f"{doc_id}: ingested zero segments from {local_p}.")
            continue

        total_segments += len(segs)
        for seg in segs:
            total_numbers += len(extract_numbers(seg.text, is_zh=False))
            for _u, src_pat, _tgt_pat in HIGH_RISK_UNITS:
                if src_pat.search(seg.text):
                    total_units += 1
            total_glo_hits += len(match_terms_in_text(seg.text, glossary_terms))

    return ValidationSummary(
        ok=len(errors) == 0,
        total_docs=len(docs),
        by_tier=dict(by_tier),
        by_phase=dict(by_phase),
        total_segments=total_segments,
        total_source_numbers=total_numbers,
        total_source_units=total_units,
        total_glossary_hits=total_glo_hits,
        glossary_term_count=len(glossary_terms),
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate BioTrans-Audit corpus manifest and glossary hygiene.")
    p.add_argument("--manifest", default="corpus/manifest.yaml")
    p.add_argument("--glossary", default="glossary/core_v0.5.yaml")
    p.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME")
    p.add_argument("--access-reason", default="")
    args = p.parse_args(argv)

    from .batch import find_repo_root
    from .split_guard import AccessGrant, guard_manifest
    grant = AccessGrant(tuple(args.allow_protected), args.access_reason) if args.allow_protected else None
    guard_manifest(args.manifest, find_repo_root(Path(args.manifest).resolve()), grant, entry="corpus_validator")
    summary = validate_corpus_and_glossary(args.manifest, args.glossary)
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0 if summary.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Veeva-style SHA-256 provenance hashing for reproducible audit reports (R-07 repo-relative paths)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(canonical.encode("utf-8"))


def sanitize_provenance_path(path: str | Path, repo_root: Path = REPO_ROOT) -> str:
    """Convert paths to POSIX repo-relative form; never leak drive letters or local usernames."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(repo_root.resolve())
        return rel.as_posix()
    except ValueError:
        return f"<external>/{p.name}"


@dataclass(frozen=True)
class ProvenanceBundle:
    """Three mandatory SHA-256 hashes proving what inputs produced an audit report."""

    source_doc_path: str
    source_doc_sha256: str
    glossary_path: str
    glossary_sha256: str
    model_runtime_config: dict[str, Any]
    model_runtime_sha256: str
    generated_at_utc: str

    @classmethod
    def build(
        cls,
        source_doc_path: str | Path,
        glossary_path: str | Path,
        model_runtime_config: dict[str, Any],
        repo_root: Path = REPO_ROOT,
    ) -> "ProvenanceBundle":
        src_p = Path(source_doc_path)
        glo_p = Path(glossary_path)
        return cls(
            source_doc_path=sanitize_provenance_path(src_p, repo_root=repo_root),
            source_doc_sha256=sha256_file(src_p),
            glossary_path=sanitize_provenance_path(glo_p, repo_root=repo_root),
            glossary_sha256=sha256_file(glo_p),
            model_runtime_config=model_runtime_config,
            model_runtime_sha256=sha256_json(model_runtime_config),
            generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

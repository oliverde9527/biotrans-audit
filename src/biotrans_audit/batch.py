"""Manifest-driven batch runner with SHA-256 segment caching, review CSV export, and TP/FP scoring."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from .aligner import AlignmentError, verify_alignment
from .gate import AuditReport, SEVERITY_HARD_FAIL, run_audit_gate
from .glossary import GlossaryTerm, load_glossary
from .html_report import write_html_report
from .ingest import ingest_document
from .provenance import ProvenanceBundle, sha256_bytes
from .segmenter import Segment
from .split_guard import AccessGrant, ProtectedSplitError, guard_manifest
from .translator import LocalModelConfig, TranslationError, load_model_profile, prompt_terms_for, translate_single_segment


def find_repo_root(start: str | Path) -> Path:
    """Project root = nearest ancestor containing pyproject.toml (remediation R08: manifests now live at
    corpus/splits/*.yaml, so 'manifest.parent.parent' resolved to corpus/ and produced corpus/corpus/seeds)."""
    p = Path(start).resolve()
    for cand in [p] + list(p.parents):
        if (cand / "pyproject.toml").exists():
            return cand
    return Path(start).resolve().parent.parent


@dataclass(frozen=True)
class BatchDocResult:
    doc_id: str
    tier: str
    status: str
    total_segments: int
    total_claims: int
    hard_fails: int
    warns: int
    cache_hits: int
    cache_misses: int
    json_path: str
    html_path: str


def _cache_file_path(cache_dir: Path, prov: ProvenanceBundle, seg: Segment) -> Path:
    key = sha256_bytes(
        f"{prov.source_doc_sha256}|{prov.glossary_sha256}|{prov.model_runtime_sha256}|{seg.seg_id}".encode("utf-8")
    )
    return cache_dir / prov.model_runtime_sha256[:12] / f"{key}.json"


def translate_with_cache(
    segments: list[Segment],
    glossary_terms: list[GlossaryTerm],
    config: LocalModelConfig,
    provenance: ProvenanceBundle,
    cache_dir: Path,
    mock_fn: Callable[[Segment, list[GlossaryTerm]], str] | None = None,
) -> tuple[dict[str, str], int, int]:
    """Translate segments with deterministic SHA-256 disk caching for crash-safe resume."""
    tgt_map: dict[str, str] = {}
    hits = 0
    misses = 0

    for seg in segments:
        cpath = _cache_file_path(cache_dir, provenance, seg)
        if cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            tgt_map[seg.seg_id] = str(cached["tgt_text"])
            hits += 1
        else:
            # TranslationError (timeout / request failure / empty response) propagates with its seg_id;
            # segments translated so far stay cached, so a re-run resumes where it stopped.
            clean_zh, trace = translate_single_segment(seg, glossary_terms, config, mock_fn=mock_fn)
            gate_terms, ref_terms = prompt_terms_for(seg, glossary_terms, config)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(
                json.dumps(
                    {"seg_id": seg.seg_id, "tgt_text": clean_zh, "thinking_trace": trace,
                     "prompt_terms": {"gate": [t.id for t in gate_terms], "reference": [t.id for t in ref_terms]}},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tgt_map[seg.seg_id] = clean_zh
            misses += 1

    return tgt_map, hits, misses


def export_review_csv(reports: list[tuple[str, str, AuditReport]], output_csv: str | Path) -> Path:
    """Export all HARD_FAIL and WARN findings into a human-annotation CSV (fill verdict=TP|FP)."""
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "doc_id",
        "tier",
        "seg_id",
        "rule",
        "severity",
        "message",
        "evidence",
        "src_text",
        "tgt_text",
        "verdict",  # Human fills: TP or FP
        "reviewer_note",
    ]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for doc_id, tier, report in reports:
            for seg in report.segments:
                for finding in seg.findings:
                    writer.writerow(
                        {
                            "doc_id": doc_id,
                            "tier": tier,
                            "seg_id": seg.seg_id,
                            "rule": finding.rule,
                            "severity": finding.severity,
                            "message": finding.message,
                            "evidence": finding.evidence,
                            "src_text": seg.src_text,
                            "tgt_text": seg.tgt_text,
                            "verdict": "",
                            "reviewer_note": "",
                        }
                    )
    return out


def score_review_csv(review_csv: str | Path, export_real_errors_jsonl: str | Path | None = None) -> dict[str, Any]:
    """Compute Gate Precision (TP / (TP + FP)) from a human-reviewed CSV and optionally archive confirmed TPs."""
    tp = 0
    fp = 0
    unlabeled = 0
    confirmed_tps: list[dict[str, str]] = []

    with Path(review_csv).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            verdict = (row.get("verdict") or "").strip().upper()
            if verdict == "TP":
                tp += 1
                confirmed_tps.append(dict(row))
            elif verdict == "FP":
                fp += 1
            else:
                unlabeled += 1

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None

    if export_real_errors_jsonl is not None and confirmed_tps:
        out_p = Path(export_real_errors_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as jf:
            for item in confirmed_tps:
                jf.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "tp": tp,
        "fp": fp,
        "unlabeled": unlabeled,
        "precision": precision,
        # FP/(TP+FP) is the false DISCOVERY rate (share of alarms that are wrong), not a false positive rate.
        "false_discovery_rate": (fp / (tp + fp)) if (tp + fp) > 0 else None,
    }


def run_batch(
    manifest_path: str | Path,
    glossary_path: str | Path,
    config: LocalModelConfig,
    output_dir: str | Path,
    repo_root: str | Path | None = None,
    tier_filter: str | None = None,
    mock_fn: Callable[[Segment, list[GlossaryTerm]], str] | None = None,
    access: AccessGrant | None = None,
    lock_files: tuple[str, ...] | None = None,
) -> list[BatchDocResult]:
    manifest_p = Path(manifest_path)
    root = Path(repo_root) if repo_root else find_repo_root(manifest_p)
    # Protected evaluation data (lock registries, hashes, doc ids): refuse before any source text is read
    # or any model is called, unless an explicit grant covers it (remediation R02/R08).
    from .split_guard import load_registry
    guard_manifest(manifest_p, root, access, registry=load_registry(root, lock_files) if lock_files else None)
    out_dir = Path(output_dir)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_manifest: dict[str, Any] = yaml.safe_load(manifest_p.read_text(encoding="utf-8"))
    docs = raw_manifest.get("documents") or []
    glossary_terms = load_glossary(glossary_path)

    results: list[BatchDocResult] = []
    report_tuples: list[tuple[str, str, AuditReport]] = []

    for doc in docs:
        tier = str(doc.get("tier", "UNKNOWN"))
        if tier_filter and tier != tier_filter:
            continue
        doc_id = str(doc["doc_id"])
        local_path = Path(doc["local_path"])
        if not local_path.is_absolute():
            local_path = root / local_path

        try:
            segments = ingest_document(local_path)
        except (OSError, RuntimeError, UnicodeDecodeError) as exc:
            results.append(BatchDocResult(doc_id=doc_id, tier=tier, status="PROCESSING_FAIL", total_segments=0,
                                          total_claims=0, hard_fails=0, warns=0, cache_hits=0, cache_misses=0,
                                          json_path="", html_path=f"error: {type(exc).__name__}: {exc}"[:300]))
            continue
        prov = ProvenanceBundle.build(local_path, glossary_path, config.runtime_metadata())
        try:
            tgt_map, hits, misses = translate_with_cache(
                segments=segments,
                glossary_terms=glossary_terms,
                config=config,
                provenance=prov,
                cache_dir=cache_dir,
                mock_fn=mock_fn,
            )
        except TranslationError as exc:
            results.append(BatchDocResult(doc_id=doc_id, tier=tier, status="TRANSLATION_FAIL", total_segments=len(segments),
                                          total_claims=0, hard_fails=0, warns=0, cache_hits=0, cache_misses=0,
                                          json_path="", html_path=f"error: {exc.summary()}"))
            continue
        try:
            aligned = verify_alignment(segments, tgt_map)
        except AlignmentError:
            results.append(
                BatchDocResult(
                    doc_id=doc_id,
                    tier=tier,
                    status="ALIGNMENT_FAIL",
                    total_segments=len(segments),
                    total_claims=0,
                    hard_fails=1,
                    warns=0,
                    cache_hits=hits,
                    cache_misses=misses,
                    json_path="",
                    html_path="",
                )
            )
            continue

        report = run_audit_gate(aligned, glossary_terms, prov)
        report_tuples.append((doc_id, tier, report))

        run_tag = config.profile_name.replace("/", "_")
        json_p = out_dir / run_tag / f"{doc_id}.audit.json"
        html_p = out_dir / run_tag / f"{doc_id}.audit.html"
        json_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        write_html_report(report, html_p, title=f"BioTrans-Audit [{doc_id}] ({tier})")

        results.append(
            BatchDocResult(
                doc_id=doc_id,
                tier=tier,
                status=report.status,
                total_segments=report.total_segments,
                total_claims=report.total_claims_checked,
                hard_fails=report.hard_fail_count,
                warns=report.warn_count,
                cache_hits=hits,
                cache_misses=misses,
                json_path=str(json_p),
                html_path=str(html_p),
            )
        )

    export_review_csv(report_tuples, out_dir / f"{config.profile_name}_review_queue.csv")
    write_batch_summary(results, out_dir / f"{config.profile_name.replace('/', '_')}_batch_summary.json")
    return results


JOB_FAILURE_STATUSES = ("PROCESSING_FAIL", "TRANSLATION_FAIL", "ALIGNMENT_FAIL")


def batch_exit_code(results: list[BatchDocResult]) -> int:
    """0 = every document processed, no HARD_FAIL; 1 = processed, at least one HARD_FAIL;
    2 = at least one document could not be processed or aligned (job failure, takes precedence);
    2 also when the manifest yields no documents at all."""
    if not results or any(r.status in JOB_FAILURE_STATUSES for r in results):
        return 2
    return 1 if any(r.status == SEVERITY_HARD_FAIL for r in results) else 0


def write_batch_summary(results: list[BatchDocResult], path: Path) -> dict[str, Any]:
    from collections import Counter as _C
    summary = {
        "documents": len(results),
        "by_status": dict(_C(r.status for r in results)),
        "failures": [{"doc_id": r.doc_id, "status": r.status,
                      "reason": (r.html_path if r.status in ("PROCESSING_FAIL", "TRANSLATION_FAIL") else "translation does not align 1:1 with source paragraphs")}
                     for r in results if r.status in JOB_FAILURE_STATUSES],
        "exit_code": batch_exit_code(results),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Manifest-driven batch runner for BioTrans-Audit.")
    p.add_argument("--manifest", default="corpus/manifest.yaml")
    p.add_argument("--glossary", default="glossary/core_v0.5.yaml")
    p.add_argument("--profiles-file", default="models/profiles.yaml")
    p.add_argument("--profile", default="qwen4-35b-a3b")
    p.add_argument("--tier", default=None, help="Filter by tier (CN_TOP20 | CN_500M | MNC_TOP50).")
    p.add_argument("--output-dir", default="outputs/batch")
    p.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME",
                   help="explicitly authorise a protected set named in a lock registry (repeatable)")
    p.add_argument("--access-reason", default="", help="pre-registered purpose; required with --allow-protected")
    args = p.parse_args(argv)

    import sys
    cfg = load_model_profile(args.profiles_file, args.profile)
    grant = AccessGrant(tuple(args.allow_protected), args.access_reason) if args.allow_protected else None
    res = run_batch(args.manifest, args.glossary, cfg, args.output_dir, tier_filter=args.tier, access=grant)
    for r in res:
        print(
            f"{r.doc_id} [{r.tier}] status={r.status} claims={r.total_claims} "
            f"hard_fails={r.hard_fails} warns={r.warns} cache={r.cache_hits}H/{r.cache_misses}M"
        )
    code = batch_exit_code(res)
    failures = [r for r in res if r.status in JOB_FAILURE_STATUSES]
    if failures:
        print(f"[BATCH FAILED] {len(failures)}/{len(res)} document(s) not processed:", file=sys.stderr)
        for r in failures:
            print(f"  {r.doc_id}: {r.status} {r.html_path if r.status in ('PROCESSING_FAIL', 'TRANSLATION_FAIL') else ''}".rstrip(), file=sys.stderr)
    elif not res:
        print("[BATCH FAILED] manifest produced no documents", file=sys.stderr)
    print(f"exit_code={code} (0 ok, 1 HARD_FAIL present, 2 job failure)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

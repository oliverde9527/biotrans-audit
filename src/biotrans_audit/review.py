"""Human review of held segments and final disposition (stage 3, item 1).

Flow:  gate alarm  ->  Arm-3 ledger (quarantined / pending_review)  ->  review worksheet  ->
       human decisions  ->  validated, hash-chained review log  ->  final disposition ledger.

  python -m biotrans_audit.review export --run-dir <ablation run dir>
  python -m biotrans_audit.review apply  --run-dir <ablation run dir> --decisions <filled worksheet or decisions JSON>

Decision vocabulary (per held segment):
  approve_as_is            release the machine translation unchanged. For a QUARANTINED (HARD_FAIL) segment this
                           is a gate override and needs a rationale (it records a gate false positive).
  approve_with_correction  release the reviewer's corrected translation. The correction is re-audited by the gate;
                           a correction that still has a HARD_FAIL is refused.
  reject                   do not release; rationale required.
Every decision needs a reviewer id, an error severity (none / minor / major / critical, using the
pre-registered protocol scale) and must reference the exact translation it judged (tgt_sha256), so a stale
worksheet cannot be applied to a re-translated segment.

Final states: released_auto (passed rules, never held), released_after_review, released_corrected, rejected,
undecided (held, no decision yet: NOT released), failed (document not processed). They reconcile with the
Arm-3 ledger totals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DECISIONS = ("approve_as_is", "approve_with_correction", "reject")
SEVERITIES = ("none", "minor", "major", "critical")


def _sha(b: bytes | str) -> str:
    return hashlib.sha256(b.encode("utf-8") if isinstance(b, str) else b).hexdigest()


def _ledger(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "arm3_release_ledger.json").read_text(encoding="utf-8"))


def _arm2_audit(run_dir: Path, doc_id: str) -> dict[str, Any] | None:
    hits = sorted(run_dir.glob(f"*_arm2_glossary/{doc_id}.audit.json"))
    return json.loads(hits[0].read_text(encoding="utf-8")) if hits else None


def export_review_worksheet(run_dir: str | Path, out: str | Path | None = None) -> Path:
    """One item per quarantined or pending_review segment of the Arm-2 output, with the evidence a reviewer needs."""
    run_dir = Path(run_dir)
    ledger_path = run_dir / "arm3_release_ledger.json"
    ledger = _ledger(run_dir)
    items = []
    for doc in ledger["ledger"]:
        held = [(s, "quarantined") for s in doc.get("quarantined", [])] + [(s, "pending_review") for s in doc.get("pending_review", [])]
        if not held:
            continue
        audit = _arm2_audit(run_dir, doc["doc_id"]) or {"segments": []}
        segs = {s["seg_id"]: s for s in audit["segments"]}
        for sid, state in held:
            seg = segs.get(sid, {})
            items.append({
                "item_id": f"{doc['doc_id']}#{sid}",
                "doc_id": doc["doc_id"], "seg_id": sid, "hold_state": state,
                "hold_reasons": doc.get("hold_reasons", {}).get(sid, []),
                "findings": [{k: f.get(k) for k in ("rule", "severity", "message", "requires_review")} for f in seg.get("findings", [])],
                "src_text": seg.get("src_text", ""), "tgt_text": seg.get("tgt_text", ""),
                "tgt_sha256": _sha(seg.get("tgt_text", "")),
                "decision": None, "corrected_translation": None, "error_severity": None, "error_category": None,
                "reviewer": None, "reviewed_at": None, "rationale": None,
            })
    ws = {"run_dir": str(run_dir), "ledger_sha256": _sha(ledger_path.read_bytes()),
          "created_at": datetime.now(timezone.utc).isoformat(), "decision_vocabulary": list(DECISIONS),
          "severity_scale": list(SEVERITIES), "items": items}
    out = Path(out) if out else run_dir / "review_worksheet.json"
    out.write_text(json.dumps(ws, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


class ReviewError(ValueError):
    pass


def _validate(d: dict[str, Any], item: dict[str, Any]) -> list[str]:
    errs = []
    if d.get("decision") not in DECISIONS:
        errs.append(f"decision must be one of {DECISIONS}")
    if not str(d.get("reviewer") or "").strip():
        errs.append("reviewer id is required")
    if d.get("error_severity") not in SEVERITIES:
        errs.append(f"error_severity must be one of {SEVERITIES}")
    if d.get("tgt_sha256") != item["tgt_sha256"]:
        errs.append("tgt_sha256 does not match the held translation (stale worksheet)")
    if d.get("decision") == "approve_with_correction" and not str(d.get("corrected_translation") or "").strip():
        errs.append("approve_with_correction needs corrected_translation")
    if d.get("decision") == "reject" and not str(d.get("rationale") or "").strip():
        errs.append("reject needs a rationale")
    if d.get("decision") == "approve_as_is" and item["hold_state"] == "quarantined" and not str(d.get("rationale") or "").strip():
        errs.append("overriding a HARD_FAIL needs a rationale")
    if d.get("decision") == "approve_as_is" and d.get("error_severity") in ("major", "critical"):
        errs.append("a translation judged major/critical cannot be approved as is")
    return errs


def _reaudit(item: dict[str, Any], corrected: str, glossary_path: Path) -> dict[str, Any]:
    from .aligner import verify_alignment
    from .gate import run_audit_gate
    from .glossary import load_glossary
    from .provenance import ProvenanceBundle
    from .segmenter import Segment

    prov = ProvenanceBundle.build(source_doc_path=glossary_path, glossary_path=glossary_path,
                                  model_runtime_config={"model": "human-correction"})
    rep = run_audit_gate(verify_alignment([Segment(item["seg_id"], item["src_text"])], {item["seg_id"]: corrected}),
                         load_glossary(glossary_path), prov)
    seg = rep.segments[0]
    return {"status": seg.status, "findings": [{"rule": f.rule, "severity": f.severity} for f in seg.findings]}


def apply_review_decisions(run_dir: str | Path, decisions: str | Path, glossary_path: str | Path,
                           worksheet: str | Path | None = None) -> dict[str, Any]:
    """Validate decisions against the worksheet, append them to a hash-chained review log and write
    final_disposition.json. Invalid decisions raise ReviewError and nothing is written."""
    run_dir = Path(run_dir)
    ws = json.loads(Path(worksheet or run_dir / "review_worksheet.json").read_text(encoding="utf-8"))
    if ws["ledger_sha256"] != _sha((run_dir / "arm3_release_ledger.json").read_bytes()):
        raise ReviewError("The Arm-3 ledger changed after the worksheet was exported; export a new worksheet.")
    raw = json.loads(Path(decisions).read_text(encoding="utf-8"))
    rows = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    items = {it["item_id"]: it for it in ws["items"]}
    decided, errors = {}, []
    for d in rows:
        if d.get("decision") is None:
            continue  # unfilled worksheet row: stays undecided
        iid = d.get("item_id")
        if iid not in items:
            errors.append(f"{iid}: not a held item of this run")
            continue
        if iid in decided:
            errors.append(f"{iid}: decided twice in one file")
            continue
        e = _validate(d, items[iid])
        if d.get("decision") == "approve_with_correction" and not e:
            re = _reaudit(items[iid], d["corrected_translation"], Path(glossary_path))
            d = dict(d, correction_reaudit=re)
            if re["status"] == "HARD_FAIL":
                e.append(f"corrected translation still fails the gate: {re['findings']}")
        if e:
            errors.append(f"{iid}: " + "; ".join(e))
        else:
            decided[iid] = d
    if errors:
        raise ReviewError("Review decisions rejected:\n  " + "\n  ".join(errors))

    log = run_dir / "review_log.jsonl"
    prev = "0" * 64
    if log.exists():
        lines = [ln for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev = json.loads(lines[-1])["entry_sha256"]
    with log.open("a", encoding="utf-8") as fh:
        for iid, d in decided.items():
            entry = {"item_id": iid, "decision": d["decision"], "error_severity": d["error_severity"],
                     "error_category": d.get("error_category"), "reviewer": d["reviewer"],
                     "reviewed_at": d.get("reviewed_at") or datetime.now(timezone.utc).isoformat(),
                     "rationale": d.get("rationale"), "tgt_sha256": d["tgt_sha256"],
                     "corrected_translation": d.get("corrected_translation"), "correction_reaudit": d.get("correction_reaudit"),
                     "prev_entry_sha256": prev}
            entry["entry_sha256"] = _sha(json.dumps(entry, ensure_ascii=False, sort_keys=True))
            prev = entry["entry_sha256"]
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return write_final_disposition(run_dir)


def verify_review_log(run_dir: str | Path) -> bool:
    prev = "0" * 64
    for ln in (Path(run_dir) / "review_log.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        e = json.loads(ln)
        body = {k: v for k, v in e.items() if k != "entry_sha256"}
        if e["prev_entry_sha256"] != prev or _sha(json.dumps(body, ensure_ascii=False, sort_keys=True)) != e["entry_sha256"]:
            return False
        prev = e["entry_sha256"]
    return True


def write_final_disposition(run_dir: str | Path) -> dict[str, Any]:
    """Combine the Arm-3 ledger with the LATEST logged decision per item."""
    run_dir = Path(run_dir)
    if (run_dir / "review_log.jsonl").exists() and not verify_review_log(run_dir):
        raise ReviewError("review_log.jsonl hash chain is broken; the log was edited.")
    latest = {}
    if (run_dir / "review_log.jsonl").exists():
        for ln in (run_dir / "review_log.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                e = json.loads(ln)
                latest[e["item_id"]] = e
    ledger = _ledger(run_dir)
    tot = {k: 0 for k in ("segments", "released_auto", "released_after_review", "released_corrected", "rejected", "undecided", "failed",
                          "documents", "failed_documents")}
    docs = []
    for doc in ledger["ledger"]:
        rows = []
        for sid in doc.get("released", []):
            rows.append({"seg_id": sid, "final_state": "released_auto"})
        for sid in doc.get("quarantined", []) + doc.get("pending_review", []):
            e = latest.get(f"{doc['doc_id']}#{sid}")
            state = {"approve_as_is": "released_after_review", "approve_with_correction": "released_corrected",
                     "reject": "rejected"}.get(e["decision"], "undecided") if e else "undecided"
            rows.append({"seg_id": sid, "final_state": state, "held_as": "quarantined" if sid in doc.get("quarantined", []) else "pending_review",
                         "decision_entry": e["entry_sha256"] if e else None, "reviewer": e["reviewer"] if e else None,
                         "error_severity": e["error_severity"] if e else None})
        for r in rows:
            tot[r["final_state"]] += 1
        tot["failed"] += int(doc.get("failed", 0) or 0)
        tot["segments"] += doc["segments"]
        tot["documents"] += 1
        tot["failed_documents"] += int(doc.get("status") in ("ALIGNMENT_FAIL", "PROCESSING_FAIL", "TRANSLATION_FAIL"))
        docs.append({"doc_id": doc["doc_id"], "segments": rows, "failed": doc.get("failed", 0)})
    released = tot["released_auto"] + tot["released_after_review"] + tot["released_corrected"]
    assert tot["segments"] == released + tot["rejected"] + tot["undecided"] + tot["failed"], "final disposition does not reconcile"
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "totals": tot, "released_total": released,
           "review_log_valid": verify_review_log(run_dir) if (run_dir / "review_log.jsonl").exists() else None,
           "documents": docs,
           "note": "undecided segments are held and NOT released; only released_* states may be delivered."}
    (run_dir / "final_disposition.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Human review worksheet and final disposition for an ablation run.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run-dir", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--run-dir", required=True)
    a.add_argument("--decisions", required=True)
    a.add_argument("--glossary", default="glossary/core_v0.5.yaml")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        print(export_review_worksheet(args.run_dir))
        return 0
    try:
        res = apply_review_decisions(args.run_dir, args.decisions, args.glossary)
    except ReviewError as exc:
        print(str(exc))
        return 2
    print(json.dumps(res["totals"], ensure_ascii=False))
    return 0 if res["totals"]["undecided"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())

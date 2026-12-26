"""Gate accuracy metrics, alarm density, clinical MQM (human-adjudicated only) and the three-arm ablation.

Remediation (R08-R12) changes vs v0.3:
* compute_gate_confusion_metrics: `false_alarm_rate` was FP/(TP+FP), which is the false DISCOVERY rate.
  It now reports false_discovery_rate = FP/(TP+FP) and false_positive_rate = FP/(FP+TN) (None when TN
  is not available).
* Gate alarms are no longer converted into "MQM". compute_gate_alarm_density() reports alarms per 1,000
  target characters with one alarm per (segment, rule); compute_clinical_mqm() is reserved for errors a
  human has adjudicated. A correct human translation scored 0/100 under the old provisional MQM because
  every unreviewed HARD_FAIL (all false positives there) cost 25 points.
* Arm 3 is a release POLICY applied to Arm 2's output, not a separate run. It now records, per
  document and segment, what was released, quarantined or failed, and reconciles the totals. Released
  text can still contain errors the rules do not cover; that residual must be measured by human review.
* Arm 1 vs Arm 2 is reported as a paired difference with a trial-family cluster bootstrap.
* The default split is the development split (train_pre2026). Protected sets are identified from the lock
  registries (split_guard.py) and need --allow-protected SET --access-reason; accesses are logged.
* Paths resolve from the project root, and each run writes into a fresh run directory.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from .batch import find_repo_root, run_batch
from .glossary import GlossaryTerm
from .segmenter import Segment
from .split_guard import AccessGrant, guard_manifest
from .stats import DocumentClaimSummary, cluster_bootstrap_rate, paired_cluster_bootstrap_diff
from .translator import LocalModelConfig, load_model_profile, verify_local_runtime

# Project configuration (not a published MQM standard): per-error weights, per 1,000 Chinese characters.
WEIGHT_CRITICAL = 25.0
WEIGHT_MAJOR = 5.0
WEIGHT_MINOR = 1.0
LOCKED_SPLITS = ("test_2026_h1", "val_2026_h2", "regulatory_labels_eval")


@dataclass(frozen=True)
class ClinicalMQMScore:
    total_zh_chars: int
    critical_errors: int
    major_errors: int
    minor_errors: int
    total_penalty_points: float
    penalty_per_1k_chars: float
    mqm_score_100: float
    note: str = "Project-configured MQM (weights 25/5/1, per 1,000 target characters, floored at 0). Use human-adjudicated errors only."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateConfusionMetrics:
    tp: int
    fp: int
    fn: int
    tn: int | None
    precision: float | None
    recall: float | None
    f1: float | None
    false_discovery_rate: float | None
    false_positive_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_clinical_mqm(
    total_zh_chars: int,
    critical_errors: int,
    major_errors: int,
    minor_errors: int = 0,
) -> ClinicalMQMScore:
    """Project-configured MQM from HUMAN-ADJUDICATED error counts (not from gate alarms)."""
    penalty = WEIGHT_CRITICAL * critical_errors + WEIGHT_MAJOR * major_errors + WEIGHT_MINOR * minor_errors
    denom = max(total_zh_chars, 1)
    per_1k = (penalty / denom) * 1000.0
    score = max(0.0, 100.0 - per_1k)
    return ClinicalMQMScore(
        total_zh_chars=total_zh_chars,
        critical_errors=critical_errors,
        major_errors=major_errors,
        minor_errors=minor_errors,
        total_penalty_points=penalty,
        penalty_per_1k_chars=round(per_1k, 4),
        mqm_score_100=round(score, 2),
    )


def compute_gate_confusion_metrics(tp: int, fp: int, fn: int, tn: int | None = None) -> GateConfusionMetrics:
    """Precision, recall, F1, false discovery rate FP/(TP+FP) and false positive rate FP/(FP+TN)."""
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    fdr = (fp / (tp + fp)) if (tp + fp) > 0 else None
    fpr = (fp / (fp + tn)) if (tn is not None and (fp + tn) > 0) else None
    r = lambda x: round(x, 4) if x is not None else None  # noqa: E731
    return GateConfusionMetrics(tp=tp, fp=fp, fn=fn, tn=tn, precision=r(precision), recall=r(recall), f1=r(f1),
                                false_discovery_rate=r(fdr), false_positive_rate=r(fpr))


def compute_gate_alarm_density(audit_json_paths: list[Path]) -> dict[str, Any]:
    """Gate alarms per 1,000 target characters, counting each (segment, rule, severity) once.
    This is a screening workload measure, NOT a quality score: alarms include false positives."""
    chars = hard = warn = raw = 0
    for jf in audit_json_paths:
        data = json.loads(Path(jf).read_text(encoding="utf-8"))
        for seg in data.get("segments") or []:
            chars += len(str(seg.get("tgt_text", "")))
            seen = set()
            for f in seg.get("findings") or []:
                raw += 1
                key = (f.get("rule"), f.get("severity"))
                if key in seen:
                    continue
                seen.add(key)
                if f.get("severity") == "HARD_FAIL":
                    hard += 1
                else:
                    warn += 1
    per1k = lambda n: round(n / max(chars, 1) * 1000, 3)  # noqa: E731
    return {"target_chars": chars, "hard_alarms": hard, "warn_alarms": warn, "raw_findings": raw,
            "hard_per_1k_chars": per1k(hard), "all_per_1k_chars": per1k(hard + warn)}


def _effective_manifest(manifests: list[Path], out_path: Path, max_docs: int | None) -> Path:
    if len(manifests) == 1 and max_docs is None:
        return manifests[0]
    data = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in manifests]
    documents = [doc for manifest in data for doc in manifest["documents"]]
    if len({doc["doc_id"] for doc in documents}) != len(documents):
        raise ValueError("ablation manifests contain duplicate document IDs")
    documents = documents[:max_docs]
    merged = dict(data[0]) if len(data) == 1 else {"split_name": "combined_evaluation"}
    merged.update(documents=documents, document_count=len(documents))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(merged, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path


def _summaries(results) -> list[DocumentClaimSummary]:
    return [DocumentClaimSummary(doc_id=r.doc_id, total_claims=r.total_claims, flagged_hard_fails=r.hard_fails,
                                 flagged_warns=r.warns) for r in results if r.status not in ("ALIGNMENT_FAIL", "PROCESSING_FAIL", "TRANSLATION_FAIL")]


def _trial_families(manifest_path: Path) -> dict[str, str]:
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    fam = {}
    for d in raw.get("documents") or []:
        fam[str(d["doc_id"])] = str(d.get("trial_family") or d.get("nct_id") or d["doc_id"])
    return fam


def _arm3_policy(results_arm2) -> dict[str, Any]:
    """Release policy on Arm 2 output (remediation R09, round 2):
    * a segment with any HARD_FAIL is quarantined;
    * a segment with any finding marked requires_review (high-risk WARN: invented sample size / dose,
      unverified arm-value links, unreadable 'respectively' pairing) is pending_review and is NOT released
      until a person reviews it;
    * other segments are released (released_with_warn lists those carrying only minor warnings);
    * documents that failed alignment / processing are failed.
    Totals reconcile: segments = released + pending_review + quarantined + failed."""
    ledger = []
    tot = {"segments": 0, "released": 0, "pending_review": 0, "quarantined": 0, "failed": 0, "documents": 0, "failed_documents": 0}
    for r in results_arm2:
        if r.status in ("ALIGNMENT_FAIL", "PROCESSING_FAIL", "TRANSLATION_FAIL") or not r.json_path:
            ledger.append({"doc_id": r.doc_id, "status": r.status, "segments": r.total_segments, "released": [],
                           "pending_review": [], "quarantined": [], "failed": r.total_segments,
                           "failure_reason": r.html_path if r.status in ("PROCESSING_FAIL", "TRANSLATION_FAIL") else r.status})
            tot["segments"] += r.total_segments
            tot["failed"] += r.total_segments
            tot["documents"] += 1
            tot["failed_documents"] += 1  # a document with unknown segment count (e.g. missing file) still counts here
            continue
        data = json.loads(Path(r.json_path).read_text(encoding="utf-8"))
        rel, pend, quar, minor, reasons = [], [], [], [], {}
        for seg in data["segments"]:
            fs = seg.get("findings") or []
            if seg["status"] == "HARD_FAIL":
                quar.append(seg["seg_id"])
                reasons[seg["seg_id"]] = sorted({f["rule"] for f in fs if f["severity"] == "HARD_FAIL"})
            elif any(f.get("requires_review") for f in fs):
                pend.append(seg["seg_id"])
                reasons[seg["seg_id"]] = sorted({f["rule"] for f in fs if f.get("requires_review")})
            else:
                rel.append(seg["seg_id"])
                if fs:
                    minor.append(seg["seg_id"])
        ledger.append({"doc_id": r.doc_id, "status": r.status, "segments": len(data["segments"]),
                       "released": rel, "pending_review": pend, "quarantined": quar, "failed": 0,
                       "released_with_minor_warn": minor, "hold_reasons": reasons})
        tot["segments"] += len(data["segments"])
        tot["documents"] += 1
        tot["released"] += len(rel)
        tot["pending_review"] += len(pend)
        tot["quarantined"] += len(quar)
    assert tot["segments"] == tot["released"] + tot["pending_review"] + tot["quarantined"] + tot["failed"], "arm3 ledger does not reconcile"
    return {"totals": tot, "ledger": ledger,
            "note": "Released segments passed the deterministic rules and carry no high-risk warning; residual errors outside rule "
                    "coverage and wrongly held correct segments must be measured by human review. pending_review segments may be "
                    "released only after a recorded human decision."}


def run_three_arm_ablation(
    split_manifest_path: str | Path | list[str | Path],
    glossary_path: str | Path,
    base_config: LocalModelConfig,
    output_dir: str | Path,
    repo_root: str | Path | None = None,
    max_docs: int | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    mock_fn: Callable[[Segment, list[GlossaryTerm]], str] | None = None,
    access: AccessGrant | None = None,
    verify_models_root: str | Path | None = None,
) -> dict[str, Any]:
    """Arm 1 (no glossary) vs Arm 2 (glossary in prompt) on the same split and model; Arm 3 = release
    policy applied to Arm 2. Every run writes into its own run directory under output_dir."""
    splits = [Path(p) for p in split_manifest_path] if isinstance(split_manifest_path, list) else [Path(split_manifest_path)]
    if not splits:
        raise ValueError("at least one ablation manifest is required")
    root = Path(repo_root) if repo_root else find_repo_root(splits[0])
    splits = [p if p.is_absolute() else root / p for p in splits]
    for split in splits:
        guard_manifest(split, root, access)  # before any directory, text or model is touched (R02/R08)
    if verify_models_root is not None:
        base_config = verify_local_runtime(base_config, verify_models_root)
    run_dir = Path(output_dir) / f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    eff_manifest = _effective_manifest(splits, run_dir / "_subset_manifest.yaml", max_docs)

    cfg_bare = dataclasses.replace(base_config, use_glossary=False, profile_name=f"{base_config.profile_name}_arm1_bare")
    cfg_glo = dataclasses.replace(base_config, use_glossary=True, profile_name=f"{base_config.profile_name}_arm2_glossary")
    res_bare = run_batch(eff_manifest, glossary_path, cfg_bare, run_dir, repo_root=root, mock_fn=mock_fn, access=access)
    res_glo = run_batch(eff_manifest, glossary_path, cfg_glo, run_dir, repo_root=root, mock_fn=mock_fn, access=access)

    docs_bare, docs_glo = _summaries(res_bare), _summaries(res_glo)
    failures = {"arm1": [(r.doc_id, r.status) for r in res_bare if r.status in ("ALIGNMENT_FAIL", "PROCESSING_FAIL", "TRANSLATION_FAIL")],
                "arm2": [(r.doc_id, r.status) for r in res_glo if r.status in ("ALIGNMENT_FAIL", "PROCESSING_FAIL", "TRANSLATION_FAIL")]}
    est_bare = cluster_bootstrap_rate(docs_bare, "hard_fail_rate", n_boot=n_boot, seed=seed) if docs_bare else None
    est_glo = cluster_bootstrap_rate(docs_glo, "hard_fail_rate", n_boot=n_boot, seed=seed) if docs_glo else None
    paired = (paired_cluster_bootstrap_diff(docs_bare, docs_glo, cluster_of=_trial_families(eff_manifest),
                                            n_boot=n_boot, seed=seed) if docs_bare and docs_glo else None)
    dens_bare = compute_gate_alarm_density([Path(r.json_path) for r in res_bare if r.json_path])
    dens_glo = compute_gate_alarm_density([Path(r.json_path) for r in res_glo if r.json_path])
    arm3 = _arm3_policy(res_glo)
    (run_dir / "arm3_release_ledger.json").write_text(json.dumps(arm3, ensure_ascii=False, indent=1), encoding="utf-8")

    def fmt(e):
        return "n/a" if e is None else f"{e.point_rate * 100:.2f}% [{e.ci_low * 100:.2f}%, {e.ci_high * 100:.2f}%]"

    t = arm3["totals"]
    md = [
        "### Three-arm ablation (gate alarms are screening signals, not error counts)",
        "",
        "| Arm | Configuration | Docs | Claims | HARD alarms | Alarm rate (95% doc-cluster CI) | Alarms / 1k chars (HARD / all) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Arm 1 | `use_glossary=False` | {len(docs_bare)} | {sum(d.total_claims for d in docs_bare)} | "
        f"{sum(d.flagged_hard_fails for d in docs_bare)} | {fmt(est_bare)} | {dens_bare['hard_per_1k_chars']} / {dens_bare['all_per_1k_chars']} |",
        f"| Arm 2 | `use_glossary=True` (`{base_config.prompt_style}`) | {len(docs_glo)} | {sum(d.total_claims for d in docs_glo)} | "
        f"{sum(d.flagged_hard_fails for d in docs_glo)} | {fmt(est_glo)} | {dens_glo['hard_per_1k_chars']} / {dens_glo['all_per_1k_chars']} |",
        f"| Arm 3 | release policy on Arm 2 output | {len(arm3['ledger'])} | — | — | segments: released {t['released']}, "
        f"pending review {t['pending_review']}, quarantined {t['quarantined']}, failed {t['failed']} (of {t['segments']}) | — |",
        "",
    ]
    if paired:
        md.append(f"Paired difference Arm 2 − Arm 1 in HARD-alarm rate: {paired.diff_b_minus_a * 100:+.2f} pp "
                  f"[{paired.ci_low * 100:+.2f}, {paired.ci_high * 100:+.2f}] over {paired.n_clusters} {paired.cluster_key} clusters.")
    md += [
        "",
        "> Arm 2 is prompted with the same glossary the gate checks, so fewer alarms partly reflects test alignment, "
        "not translation quality. Quality claims need independent human review (full error annotation of released "
        "and quarantined segments). Failures: " + json.dumps(failures, ensure_ascii=False),
    ]
    markdown = "\n".join(md)
    summary = {
        "base_profile": base_config.profile_name,
        "model_runtime": base_config.runtime_metadata(),
        "split_manifest": str(split_manifest_path) if not isinstance(split_manifest_path, list) else [str(p) for p in splits],
        "run_dir": str(run_dir),
        "arm1_bare_baseline": {"bootstrap": est_bare.to_dict() if est_bare else None, "alarm_density": dens_bare},
        "arm2_glossary_only": {"bootstrap": est_glo.to_dict() if est_glo else None, "alarm_density": dens_glo},
        "paired_arm2_minus_arm1": paired.to_dict() if paired else None,
        "arm3_release_policy": arm3["totals"],
        "failures": failures,
        "markdown": markdown,
    }
    (run_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "ablation_summary.md").write_text(markdown + "\n", encoding="utf-8")
    return summary


def _check_split_access_legacy(split: Path, allow_locked: bool, root: Path) -> None:  # superseded by split_guard
    name = split.stem
    if name in LOCKED_SPLITS:
        if not allow_locked:
            raise SystemExit(f"{split} is a locked evaluation split. Use --allow-protected SET --access-reason for a pre-registered final evaluation.")
        log = root / "outputs" / "locked_split_access.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now(timezone.utc).isoformat()}\t{name}\tmqm_eval\n")


def enforce_formal_run_readiness(root: Path, lock_rel: str = "runs/first_run.lock.json") -> None:
    """Refuse to start a formal protected run unless all five R-02 readiness gates pass (with live drift check)."""
    import importlib.util

    lock_path = root / lock_rel
    script_path = root / "scripts" / "freeze_run_config.py"
    if not lock_path.exists() or not script_path.exists():
        raise SystemExit(f"Formal run refused (R-02): missing lock or readiness checker ({lock_path}).")
    spec = importlib.util.spec_from_file_location("_biotrans_frc", script_path)
    assert spec and spec.loader
    frc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frc)
    is_ready, gates, blocking, drift = frc.evaluate_readiness(lock_path)
    if not is_ready:
        raise SystemExit(
            f"Formal run refused (R-02 readiness gates not satisfied): blocking={blocking}; "
            f"gates={gates}; drift={drift}"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Three-arm ablation on a split (development split by default).")
    p.add_argument("--split", action="append",
                   help="Defaults to the development split. Repeat for multiple manifests in one run. Protected sets need --allow-protected.")
    p.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME")
    p.add_argument("--access-reason", default="")
    p.add_argument("--glossary", default="glossary/core_v0.5.yaml")
    p.add_argument("--profiles-file", default="models/profiles.yaml")
    p.add_argument("--profile", default="index-translate-9b")
    p.add_argument("--verify-runtime", action="store_true", help="Verify loaded model, quantization and GGUF hashes before a development run")
    p.add_argument("--models-root", default=os.environ.get("BIOTRANS_MODELS_ROOT", ""))
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--output-dir", default="outputs/ablation")
    args = p.parse_args(argv)

    splits = [Path(p) for p in (args.split or ["corpus/splits/train_pre2026.yaml"])]
    root = find_repo_root(splits[0])
    grant = AccessGrant(tuple(args.allow_protected), args.access_reason) if args.allow_protected else None
    if grant is not None:
        enforce_formal_run_readiness(root)
    cfg = load_model_profile(root / args.profiles_file, args.profile)
    res = run_three_arm_ablation(split_manifest_path=splits if len(splits) > 1 else splits[0],
                                 glossary_path=root / args.glossary, base_config=cfg,
                                 output_dir=root / args.output_dir, repo_root=root, max_docs=args.max_docs, access=grant,
                                 verify_models_root=args.models_root if args.verify_runtime or grant else None)
    print(res["markdown"])
    # a document that could not be processed or aligned in either arm makes the run incomplete (R08)
    return 2 if (res["failures"]["arm1"] or res["failures"]["arm2"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())

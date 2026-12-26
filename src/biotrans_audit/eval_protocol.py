"""Execution of the pre-registered evaluation protocol (protocols/evaluation_protocol_v1.yaml).

  units_from_run()      strata + alarms per segment from a run's Arm-2 audit files, plus ledger denominators
  draw_sample()         census of alarmed strata, seeded random sample of released strata, inclusion probabilities
  adjudicate()          merge two independent annotations; an arbiter decides the disagreements
  cohen_kappa()         agreement on unit-level presence of a critical error (before arbitration)
  score()               alarm/error matching by rule-category map, Horvitz-Thompson precision / recall,
                        residual errors in the released set, all with stratified bootstrap intervals
Annotators must be blind to gate alarms; matching is done here, after adjudication.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from .stats import SampledUnit, stratified_gate_accuracy

SEV_ORDER = {"minor": 1, "major": 2, "critical": 3}
FAILED_STATUSES = {"PROCESSING_FAIL", "TRANSLATION_FAIL", "ALIGNMENT_FAIL"}
LEDGER_STRATA = {
    "released_clean": "released",
    "released_warn": "released",
    "review": "pending_review",
    "hard_fail": "quarantined",
}


def load_protocol(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ population
def units_from_run(run_dir: str | Path, arm_glob: str = "*_arm2_glossary") -> tuple[list[dict], dict[str, Any]]:
    """One unit per segment of the evaluated arm, with stratum and alarms; denominators from the Arm-3 ledger."""
    run_dir = Path(run_dir)
    ledger = json.loads((run_dir / "arm3_release_ledger.json").read_text(encoding="utf-8"))
    units = []
    missing = 0
    for audit in sorted(run_dir.glob(f"{arm_glob}/*.audit.json")):
        data = json.loads(audit.read_text(encoding="utf-8"))
        doc_id = audit.name.replace(".audit.json", "")
        for seg in data["segments"]:
            fs = seg.get("findings") or []
            if seg["status"] == "HARD_FAIL":
                stratum = "hard_fail"
            elif any(f.get("requires_review") for f in fs):
                stratum = "review"
            elif fs:
                stratum = "released_warn"
            else:
                stratum = "released_clean"
            empty = not str(seg.get("tgt_text", "")).strip()
            missing += int(empty)
            alarms = {}
            for f in fs:  # one alarm per rule per unit; keep the most severe
                if f["rule"] not in alarms or f["severity"] == "HARD_FAIL":
                    alarms[f["rule"]] = f["severity"]
            units.append({"unit_id": f"{doc_id}#{seg['seg_id']}", "doc_id": doc_id, "seg_id": seg["seg_id"], "stratum": stratum,
                          "alarms": alarms, "review_alarms": sorted({f["rule"] for f in fs if f.get("requires_review")
                                                                    and f["severity"] == "WARN"}),
                          "missing_translation": empty,
                          "src_len": len(seg["src_text"]) if isinstance(seg.get("src_text"), str) else None,
                          "tgt_len": len(seg["tgt_text"]) if isinstance(seg.get("tgt_text"), str) else None})
    t = ledger["totals"]
    denominators = {
        "documents_total": t.get("documents"), "documents_failed": t.get("failed_documents"),
        "segments_total": t["segments"], "segments_failed": t["failed"], "segments_missing_translation": missing,
        "segments_quarantined": t["quarantined"], "segments_pending_review": t.get("pending_review", 0),
        "segments_released": t["released"],
        "segments_released_warn": sum(1 for u in units if u["stratum"] == "released_warn"),
        "segments_released_clean": sum(1 for u in units if u["stratum"] == "released_clean"),
    }
    return units, denominators


def draw_sample(units: list[dict], protocol: dict[str, Any]) -> list[dict]:
    """Deterministic (seeded) sample with inclusion probabilities per protocol."""
    sp = protocol["sampling"]
    rng = random.Random(sp["seed"])
    by: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by[u["stratum"]].append(u)
    out = []
    for stratum, members in sorted(by.items()):
        members = sorted(members, key=lambda u: u["unit_id"])
        N = len(members)
        if stratum in sp["census_strata"]:
            n = min(N, sp["census_cap_per_stratum"])
        else:
            rule = sp["sampled_strata"][stratum]
            n = min(N, max(rule["n"], math.ceil(rule["min_fraction"] * N)))
        chosen = members if n == N else rng.sample(members, n)
        for u in chosen:
            out.append(dict(u, inclusion_prob=n / N if N else 1.0, stratum_size=N))
    return out


# ------------------------------------------------------------------ adjudication
def _overlap(a: list[int], b: list[int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _pair_unit(a: list[dict], b: list[dict]) -> list[int | None]:
    """For each A error, the index of its B mate (same category, overlapping source span) or None. Greedy, in order."""
    used_b: set[int] = set()
    mates: list[int | None] = []
    for ea in a:
        mate = next((j for j, eb in enumerate(b) if j not in used_b and eb["category"] == ea["category"]
                     and _overlap(ea["src_span"], eb["src_span"])), None)
        if mate is not None:
            used_b.add(mate)
        mates.append(mate)
    return mates


def adjudicate(ann_a: dict[str, list[dict]], ann_b: dict[str, list[dict]], arbiter: dict[str, dict]) -> dict[str, list[dict]]:
    """Errors reported by both reviewers (same unit, category, overlapping source span) are kept with the higher
    severity unless the arbiter rules otherwise; single-reviewer errors need an arbiter decision
    ({'keep': bool, 'severity': ...}) keyed '<unit_id>|<reviewer>|<error_id>'. A missing decision is an error."""
    final: dict[str, list[dict]] = {}
    missing_decisions = []
    for uid in sorted(set(ann_a) | set(ann_b)):
        a, b = list(ann_a.get(uid, [])), list(ann_b.get(uid, []))
        used_b = set()
        kept = []
        for ea, mate in zip(a, _pair_unit(a, b)):
            if mate is not None:
                used_b.add(mate)
                eb = b[mate]
                sev = max(ea["severity"], eb["severity"], key=SEV_ORDER.get)
                ruling = arbiter.get(f"{uid}|both|{ea['error_id']}")
                if ruling and "severity" in ruling:
                    sev = ruling["severity"]
                kept.append({"category": ea["category"], "severity": sev, "src_span": ea["src_span"], "source": "both"})
            else:
                key = f"{uid}|A|{ea['error_id']}"
                r = arbiter.get(key)
                if r is None:
                    missing_decisions.append(key)
                elif r["keep"]:
                    kept.append({"category": ea["category"], "severity": r.get("severity", ea["severity"]), "src_span": ea["src_span"], "source": "A+arbiter"})
        for j, eb in enumerate(b):
            if j in used_b:
                continue
            key = f"{uid}|B|{eb['error_id']}"
            r = arbiter.get(key)
            if r is None:
                missing_decisions.append(key)
            elif r["keep"]:
                kept.append({"category": eb["category"], "severity": r.get("severity", eb["severity"]), "src_span": eb["src_span"], "source": "B+arbiter"})
        final[uid] = kept
    if missing_decisions:
        raise ValueError(f"arbiter decisions missing for {len(missing_decisions)} single-reviewer error(s): {missing_decisions[:5]}")
    return final


def cohen_kappa(units: list[str], ann_a: dict[str, list[dict]], ann_b: dict[str, list[dict]], severity: str = "critical") -> float | None:
    xa = [any(e["severity"] == severity for e in ann_a.get(u, [])) for u in units]
    xb = [any(e["severity"] == severity for e in ann_b.get(u, [])) for u in units]
    n = len(units)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(xa, xb)) / n
    pa, pb = sum(xa) / n, sum(xb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


# ------------------------------------------------------------------ scoring
def _units_for(sample: list[dict], final: dict[str, list[dict]], cmap: dict[str, list[str]], severities: set[str],
               alarm_filter) -> list[SampledUnit]:
    out = []
    for u in sample:
        errs = [e for e in final.get(u["unit_id"], []) if e["severity"] in severities]
        alarms = {r: s for r, s in u["alarms"].items() if alarm_filter(u, r, s)}
        caught = sum(1 for e in errs if any(e["category"] in cmap.get(r, []) for r in alarms))
        # an alarm is true if it matches any adjudicated error of any severity
        all_errs = final.get(u["unit_id"], [])
        true_alarms = sum(1 for r in alarms if any(e["category"] in cmap.get(r, []) for e in all_errs))
        out.append(SampledUnit(u["unit_id"], u["stratum"], u["inclusion_prob"], errors=len(errs), errors_caught=caught,
                               alarms=len(alarms), alarms_true=true_alarms))
    return out


def _residual(sample: list[dict], final: dict[str, list[dict]], severities: set[str], n_boot: int, seed: int) -> dict[str, Any]:
    rel = [u for u in sample if u["stratum"] in ("released_warn", "released_clean")]
    if not rel:
        return {"estimate": None, "ci95": None, "sampled_units": 0}

    def est(xs):
        w = [1 / u["inclusion_prob"] for u in xs]
        errs = [sum(1 for e in final.get(u["unit_id"], []) if e["severity"] in severities) for u in xs]
        return sum(wi * ei for wi, ei in zip(w, errs)) / sum(w)

    by: dict[str, list[dict]] = defaultdict(list)
    for u in rel:
        by[u["stratum"]].append(u)
    rng = random.Random(seed)
    boots = sorted(est([s[rng.randrange(len(s))] for s in by.values() for _ in s]) for _ in range(n_boot))
    return {"estimate": round(est(rel), 4), "ci95": [round(boots[int(0.025 * (n_boot - 1))], 4), round(boots[int(0.975 * (n_boot - 1))], 4)],
            "sampled_units": len(rel), "unit": "errors per released segment"}


def _document_cluster_intervals(sample: list[dict], critical: list[SampledUnit], all_errors: list[SampledUnit],
                                hard: list[SampledUnit], review: list[SampledUnit], final: dict[str, list[dict]],
                                n_boot: int, seed: int) -> dict[str, Any]:
    """Resample whole evaluated documents within a group, holding the paragraph weights fixed."""
    doc_of = {u["unit_id"]: u["doc_id"] for u in sample}
    documents = sorted(set(doc_of.values()))
    contributions = {}
    for name, rows, numerator, denominator in (
        ("recall_critical", critical, "errors_caught", "errors"),
        ("recall_all_severities", all_errors, "errors_caught", "errors"),
        ("precision_hard_fail", hard, "alarms_true", "alarms"),
        ("precision_all_alarms", all_errors, "alarms_true", "alarms"),
        ("precision_review_alarms", review, "alarms_true", "alarms"),
    ):
        top, bottom = Counter(), Counter()
        for row in rows:
            doc = doc_of[row.unit_id]
            top[doc] += getattr(row, numerator) / row.inclusion_prob
            bottom[doc] += getattr(row, denominator) / row.inclusion_prob
        contributions[name] = (top, bottom)
    for severity in ("critical", "major"):
        top, bottom = Counter(), Counter()
        for unit in sample:
            if unit["stratum"] not in ("released_warn", "released_clean"):
                continue
            weight = 1 / unit["inclusion_prob"]
            doc = unit["doc_id"]
            top[doc] += weight * sum(e["severity"] == severity for e in final[unit["unit_id"]])
            bottom[doc] += weight
        contributions[f"residual_{severity}_released"] = (top, bottom)

    values = {name: [] for name in contributions}
    rng = random.Random(seed)
    if len(documents) >= 2:
        for _ in range(n_boot):
            drawn = rng.choices(documents, k=len(documents))
            for name, (top, bottom) in contributions.items():
                total = sum(bottom[doc] for doc in drawn)
                if total:
                    values[name].append(sum(top[doc] for doc in drawn) / total)
    metrics = {}
    for name, items in values.items():
        items.sort()
        last = len(items) - 1
        metrics[name] = {"ci95": [items[int(0.025 * last)], items[int(0.975 * last)]] if items else None,
                         "valid_replicates": len(items)}
    return {"documents_sampled": len(documents), "replicates": n_boot if len(documents) >= 2 else 0,
            "metrics": metrics}


def score(sample: list[dict], final: dict[str, list[dict]], protocol: dict[str, Any], denominators: dict[str, Any],
          kappa: float | None = None) -> dict[str, Any]:
    matching = protocol["alarm_error_matching"]
    cmap = matching["rule_category_map"]
    informational = set(matching.get("excluded_informational_rules", []))
    nb, seed = protocol["interval"]["replicates"], protocol["sampling"]["seed"]
    incomplete = [u["unit_id"] for u in sample if u["unit_id"] not in final]
    scored = [u for u in sample if u["unit_id"] in final]

    def is_scored_alarm(unit: dict, rule: str, severity: str) -> bool:
        return rule not in informational

    critical = _units_for(scored, final, cmap, {"critical"}, is_scored_alarm)
    all_errors = _units_for(scored, final, cmap, set(SEV_ORDER), is_scored_alarm)
    hard = _units_for(scored, final, cmap, set(SEV_ORDER),
                      lambda unit, rule, severity: is_scored_alarm(unit, rule, severity) and severity == "HARD_FAIL")
    review = _units_for(scored, final, cmap, set(SEV_ORDER),
                        lambda unit, rule, severity: is_scored_alarm(unit, rule, severity) and unit["stratum"] == "review"
                        and severity == "WARN" and rule in unit.get("review_alarms", ()))
    rec_crit = stratified_gate_accuracy(critical, n_boot=nb, seed=seed)
    rec_all = stratified_gate_accuracy(all_errors, n_boot=nb, seed=seed)
    prec_hard = stratified_gate_accuracy(hard, n_boot=nb, seed=seed)
    prec_review = stratified_gate_accuracy(review, n_boot=nb, seed=seed)
    return {
        "protocol_id": protocol["protocol_id"],
        "denominators": dict(denominators, units_sampled={s: sum(1 for u in sample if u["stratum"] == s) for s in sorted({u["stratum"] for u in sample})},
                             inclusion_prob={s: next(u["inclusion_prob"] for u in sample if u["stratum"] == s) for s in sorted({u["stratum"] for u in sample})},
                             units_with_incomplete_annotation=incomplete),
        "primary": {
            "recall_critical": {"estimate": rec_crit["recall"], "ci95": rec_crit["recall_ci95"]},
            "precision_hard_fail": {"estimate": prec_hard["precision"], "ci95": prec_hard["precision_ci95"]},
            "residual_critical_released": _residual(scored, final, {"critical"}, nb, seed),
        },
        "secondary": {
            "recall_all_severities": {"estimate": rec_all["recall"], "ci95": rec_all["recall_ci95"]},
            "precision_all_alarms": {"estimate": rec_all["precision"], "ci95": rec_all["precision_ci95"]},
            "precision_review_alarms": {"estimate": prec_review["precision"], "ci95": prec_review["precision_ci95"]},
            "residual_major_released": _residual(scored, final, {"major"}, nb, seed),
            "kappa_critical_presence": kappa,
        },
        "document_cluster_sensitivity": _document_cluster_intervals(scored, critical, all_errors, hard, review, final, nb, seed),
    }


# ------------------------------------------------------------------ analysis groups (never pooled)
class GroupingError(ValueError):
    """A unit belongs to no pre-registered analysis group, or to more than one."""


def analysis_groups(protocol: dict[str, Any], root: str | Path) -> dict[str, set[str]]:
    """Map each pre-registered analysis group to its doc_ids, read from the independence registry and the
    formal manifests: clinical_primary (13), clinical_sensitivity (7), regulatory (10). Groups must be disjoint."""
    root = Path(root)
    ind = yaml.safe_load((root / "corpus/splits/holdout_set_a_independence.yaml").read_text(encoding="utf-8"))
    clinical = yaml.safe_load((root / "corpus/splits/holdout_set_a.yaml").read_text(encoding="utf-8"))
    reg = yaml.safe_load((root / "corpus/splits/holdout_set_b.yaml").read_text(encoding="utf-8"))
    groups = {"clinical_primary": set(ind["primary_analysis"]), "clinical_sensitivity": set(ind["sensitivity_only"]),
              "regulatory": {d["doc_id"] for d in reg["documents"]}}
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if groups[a] & groups[b]:
                raise GroupingError(f"groups {a} and {b} overlap: {sorted(groups[a] & groups[b])}")
    clinical_docs = {row["doc_id"] for row in clinical["documents"]}
    if (groups["clinical_primary"] | groups["clinical_sensitivity"] != clinical_docs
            or len(clinical_docs) != clinical["document_count"]
            or len(groups["regulatory"]) != reg["document_count"]):
        raise GroupingError("analysis groups do not cover the registered manifests")
    return groups


def group_denominators(ledger: dict[str, Any], doc_ids: set[str], units: list[dict], expected_docs: set[str]) -> dict[str, Any]:
    """Per-group reconciliation from the Arm-3 ledger. Documents of the group that never reached the ledger
    (missing source, aborted run) are counted as failed, not silently dropped."""
    rows = [r for r in ledger["ledger"] if r["doc_id"] in doc_ids]
    seen = {r["doc_id"] for r in rows}
    gu = [u for u in units if u["doc_id"] in doc_ids]
    den = {
        "documents_expected": len(expected_docs),
        "documents_in_ledger": len(seen),
        "documents_missing_from_run": sorted(expected_docs - seen),
        "documents_failed": sorted(r["doc_id"] for r in rows if r.get("failed") or r["status"] in FAILED_STATUSES),
        "segments_total": sum(r.get("segments", 0) for r in rows),
        "segments_failed": sum(r.get("failed", 0) for r in rows),
        "segments_missing_translation": sum(1 for u in gu if u["missing_translation"]),
        "segments_quarantined": sum(len(r.get("quarantined", [])) for r in rows),
        "segments_pending_review": sum(len(r.get("pending_review", [])) for r in rows),
        "segments_released": sum(len(r.get("released", [])) for r in rows),
        "segments_released_warn": sum(1 for u in gu if u["stratum"] == "released_warn"),
        "segments_released_clean": sum(1 for u in gu if u["stratum"] == "released_clean"),
    }
    held = den["segments_quarantined"] + den["segments_pending_review"] + den["segments_released"] + den["segments_failed"]
    den["reconciles"] = held == den["segments_total"]
    return den


def score_by_group(units: list[dict], ledger: dict[str, Any], final: dict[str, list[dict]], protocol: dict[str, Any],
                   groups: dict[str, set[str]], kappa_by_group: dict[str, float | None] | None = None,
                   reviewer_annotations: tuple[dict[str, list[dict]], dict[str, list[dict]]] | None = None) -> dict[str, Any]:
    """Sample, reconcile and score each analysis group on its own sampling frame. A unit whose document is in
    no group is refused (GroupingError) rather than scored anywhere."""
    stray = sorted({u["doc_id"] for u in units} - set().union(*groups.values()))
    if stray:
        raise GroupingError(f"units from documents outside every analysis group: {stray[:5]}")
    out = {"protocol_id": protocol["protocol_id"], "pooled": False, "groups": {}}
    for i, (name, docs) in enumerate(groups.items()):
        gu = [u for u in units if u["doc_id"] in docs]
        den = group_denominators(ledger, docs, units, docs)
        if not gu:
            out["groups"][name] = {"denominators": den, "result": None, "note": "no units in this group"}
            continue
        proto = _group_protocol(protocol, i)
        sample = draw_sample(gu, proto)
        kappa = (kappa_by_group or {}).get(name)
        if reviewer_annotations is not None:
            ids = [u["unit_id"] for u in sample]
            for reviewer, annotations in zip(("A", "B"), reviewer_annotations):
                absent = sorted(set(ids) - annotations.keys())
                if absent:
                    raise GroupingError(f"{name}: reviewer {reviewer} is missing {len(absent)} sampled units: {absent[:10]}")
            kappa = cohen_kappa(ids, *reviewer_annotations)
        res = score(sample, {k: v for k, v in final.items() if k.split("#")[0] in docs}, proto, den,
                    kappa)
        out["groups"][name] = res
    return out


def _group_protocol(protocol: dict[str, Any], group_index: int) -> dict[str, Any]:
    return dict(protocol, sampling=dict(protocol["sampling"], seed=protocol["sampling"]["seed"] + group_index))


META_KEY = "_meta"


def split_meta(data: Any, protocol: dict[str, Any], label: str) -> dict[str, Any]:
    """Annotation, adjudication and arbiter files must declare the protocol they were made under
    ({"_meta": {"protocol_id": ..., "version": ...}}); a mismatch is refused. Returns the payload without the header."""
    if not isinstance(data, dict):
        raise GroupingError(f"{label} must be a JSON object")
    meta = data.get(META_KEY)
    if not isinstance(meta, dict):
        raise GroupingError(f"{label} has no {META_KEY} protocol header")
    if meta.get("protocol_id") != protocol["protocol_id"] or str(meta.get("version")) != str(protocol["version"]):
        raise GroupingError(f"{label} protocol version mismatch: file says {meta.get('protocol_id')}/{meta.get('version')}, "
                            f"protocol is {protocol['protocol_id']}/{protocol['version']}")
    return {k: v for k, v in data.items() if k != META_KEY}


def _check_span(span: Any, length: int | None, label: str) -> None:
    if (not isinstance(span, (list, tuple)) or len(span) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in span)):
        raise GroupingError(f"{label}: span must be two integers [start, end]")
    start, end = span
    if start < 0 or end <= start:
        raise GroupingError(f"{label}: span {list(span)} is negative, empty or inverted")
    if length is not None and end > length:
        raise GroupingError(f"{label}: span {list(span)} runs past the text length {length}")


def _validate_annotations(annotations: Any, identities: set[str], categories: set[str], label: str,
                          lengths: dict[str, tuple[int | None, int | None]] | None = None,
                          require_error_id: bool = False) -> None:
    """Every error needs a registered category and severity and a valid source span; reviewer files also need a
    unique error_id per unit. Spans are checked against the text length when the audit file carries the text."""
    if not isinstance(annotations, dict):
        raise GroupingError(f"{label} must be a JSON object keyed by unit ID")
    unknown = annotations.keys() - identities
    if unknown:
        raise GroupingError(f"{label} contains unknown units: {sorted(unknown)[:10]}")
    for unit_id, errors in annotations.items():
        if not isinstance(errors, list) or any(not isinstance(error, dict)
                or error.get("category") not in categories or error.get("severity") not in SEV_ORDER for error in errors):
            raise GroupingError(f"invalid {label} errors for {unit_id}")
        src_len, tgt_len = (lengths or {}).get(unit_id, (None, None))
        ids, seen = set(), set()
        for n, error in enumerate(errors):
            where = f"{label} {unit_id} error #{n + 1}"
            if require_error_id:
                error_id = error.get("error_id")
                if not isinstance(error_id, str) or not error_id.strip():
                    raise GroupingError(f"{where}: missing error_id")
                if error_id in ids:
                    raise GroupingError(f"{where}: duplicate error_id {error_id!r}")
                ids.add(error_id)
            if "src_span" not in error:
                raise GroupingError(f"{where}: missing src_span")
            _check_span(error["src_span"], src_len, where)
            if error.get("tgt_span") is not None:
                _check_span(error["tgt_span"], tgt_len, where + " tgt_span")
            key = (error["category"], tuple(error["src_span"]))
            if key in seen:
                raise GroupingError(f"{where}: duplicate error (same category and span)")
            seen.add(key)


def _validate_arbiter(arbiter: Any, a: dict[str, list[dict]], b: dict[str, list[dict]]) -> None:
    """Arbiter keys must point at real reviewer errors; single-reviewer rulings need a boolean keep."""
    if not isinstance(arbiter, dict):
        raise GroupingError("arbiter file must be a JSON object")
    # Map each full key to the concrete (side, unit, reviewer-error index) it names, with its pairing status.
    # Keys are never re-split: unit ids and error ids may contain '|'.
    targets: dict[str, set[tuple[str, str, int, bool]]] = defaultdict(set)
    for uid in set(a) | set(b):
        ea_list, eb_list = list(a.get(uid, [])), list(b.get(uid, []))
        mates = _pair_unit(ea_list, eb_list)
        paired_b = {m for m in mates if m is not None}
        for i, (ea, mate) in enumerate(zip(ea_list, mates)):
            targets[f"{uid}|A|{ea['error_id']}"].add(("A", uid, i, mate is not None))
            targets[f"{uid}|both|{ea['error_id']}"].add(("both", uid, i, mate is not None))
        for j, eb in enumerate(eb_list):
            targets[f"{uid}|B|{eb['error_id']}"].add(("B", uid, j, j in paired_b))
    real = {}
    for key, ruling in arbiter.items():
        hits = targets.get(key)
        if not hits:
            raise GroupingError(f"arbiter ruling for unknown error: {key}")
        if len(hits) > 1:
            raise GroupingError(f"arbiter key is ambiguous (matches {len(hits)} reviewer errors): {key}")
        side, _uid, _idx, is_paired = next(iter(hits))
        real[key] = side
        if side == "both" and not is_paired:
            raise GroupingError(f"both ruling on unpaired error: {key}")
        if side != "both" and is_paired:
            raise GroupingError(f"single-reviewer ruling on paired error (use '|both|' on the A id): {key}")
        if not isinstance(ruling, dict) or ("severity" in ruling and ruling["severity"] not in SEV_ORDER):
            raise GroupingError(f"arbiter ruling invalid: {key}")
        if real[key] != "both" and not isinstance(ruling.get("keep"), bool):
            raise GroupingError(f"arbiter ruling needs boolean keep: {key}")


def validate_formal_inputs(units: list[dict], ledger: dict[str, Any], final: dict[str, list[dict]],
                           protocol: dict[str, Any], groups: dict[str, set[str]]) -> None:
    """Reject partial or inconsistent input before computing any formal metric."""
    expected = set().union(*groups.values())
    rows = ledger["ledger"]
    doc_counts = Counter(row["doc_id"] for row in rows)
    missing, stray = expected - doc_counts.keys(), doc_counts.keys() - expected
    duplicates = sorted(doc for doc, count in doc_counts.items() if count != 1)
    if missing or stray or duplicates:
        raise GroupingError(f"ledger document coverage invalid: missing={sorted(missing)}, "
                            f"unexpected={sorted(stray)}, duplicated={duplicates}")

    actual: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    identities = set()
    for unit in units:
        unit_id = unit["unit_id"]
        if unit_id in identities or unit["doc_id"] not in expected:
            raise GroupingError(f"duplicate or unexpected audit unit: {unit_id}")
        identities.add(unit_id)
        actual[unit["doc_id"]][LEDGER_STRATA[unit["stratum"]]].append(unit["seg_id"])
        if unit["stratum"] == "released_warn":
            actual[unit["doc_id"]]["released_with_minor_warn"].append(unit["seg_id"])

    counts: Counter[str] = Counter()
    for row in rows:
        doc = row["doc_id"]
        is_failure = row["status"] in FAILED_STATUSES
        dispositions = ("released", "pending_review", "quarantined", "released_with_minor_warn")
        for bucket in dispositions:
            if Counter(row.get(bucket, [])) != Counter(actual[doc][bucket]):
                raise GroupingError(f"{doc}: ledger and Arm 2 audit disagree on {bucket}")
        succeeded = sum(len(row.get(bucket, [])) for bucket in dispositions[:3])
        failed = row.get("failed", 0)
        segments = row["segments"]
        if is_failure:
            valid = not succeeded and failed == segments and bool(row.get("failure_reason"))
        else:
            valid = succeeded > 0 and succeeded == segments and failed == 0
        if not valid:
            raise GroupingError(f"{doc}: ledger has no valid success or explicit failure disposition")
        counts.update(documents=1, failed_documents=int(is_failure), segments=segments, failed=failed,
                      **{bucket: len(row.get(bucket, [])) for bucket in dispositions[:3]})
    if any(ledger["totals"].get(key) != value for key, value in counts.items()):
        raise GroupingError("ledger totals disagree with document rows")
    if not units:
        raise GroupingError("no auditable segments remain after recorded document failures")

    matching = protocol["alarm_error_matching"]
    mapped = set(matching["rule_category_map"])
    informational = set(matching.get("excluded_informational_rules", []))
    rules = {rule for unit in units for rule in unit["alarms"]}
    unknown = rules - mapped - informational
    if unknown or mapped & informational:
        raise GroupingError(f"alarm scoring policy invalid: unmapped={sorted(unknown)}, "
                            f"both scored and excluded={sorted(mapped & informational)}")
    if any(unit["alarms"].get(rule) == "HARD_FAIL" for unit in units for rule in informational):
        raise GroupingError("an informational rule was emitted as HARD_FAIL")

    lengths = {u["unit_id"]: (u.get("src_len"), u.get("tgt_len")) for u in units}
    _validate_annotations(final, identities, set(protocol["categories"]), "adjudication", lengths)

    units_by_doc = defaultdict(list)
    for unit in units:
        units_by_doc[unit["doc_id"]].append(unit)
    for i, (name, docs) in enumerate(groups.items()):
        sample = draw_sample([unit for doc in docs for unit in units_by_doc[doc]], _group_protocol(protocol, i))
        incomplete = [u["unit_id"] for u in sample if u["unit_id"] not in final]
        if incomplete:
            raise GroupingError(f"{name}: adjudication missing for {len(incomplete)} sampled units: {incomplete[:10]}")
        for unit in sample:
            unit_id = unit["unit_id"]
            if unit["missing_translation"] and not any(error["category"] == "omission" and error["severity"] == "critical"
                                                       for error in final[unit_id]):
                raise GroupingError(f"{unit_id}: a missing translation requires a critical omission ruling")


def ledger_of(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "arm3_release_ledger.json").read_text(encoding="utf-8"))


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Formal scoring entry: python -m biotrans_audit.eval_protocol --run-dir <run> --reviewer-a a.json --reviewer-b b.json
    --arbiter arbiter.json [--adjudicated final.json] --out scores.json. The adjudication is always derived here from
    the reviewer files and the arbiter rulings; a single-reviewer error without a ruling refuses the run. An optional
    --adjudicated file is only cross-checked against the derived one (any unit differing refuses). Every audit unit
    must carry its source text so span bounds are enforced. Any refusal exits 2 and writes nothing."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--adjudicated", help="Optional cross-check only: JSON {unit_id: [errors]} that must equal the arbiter-derived result")
    ap.add_argument("--arbiter", help="Arbiter rulings JSON {'<unit>|A|B|both>|<error_id>': {keep, severity}}")
    ap.add_argument("--reviewer-a", required=True, help="Reviewer A JSON {unit_id: [errors]} before arbitration")
    ap.add_argument("--reviewer-b", required=True, help="Reviewer B JSON {unit_id: [errors]} before arbitration")
    ap.add_argument("--protocol", default="protocols/evaluation_protocol_v1.yaml")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if not a.arbiter:
            raise GroupingError("formal scoring needs --arbiter (the adjudication is derived here from the reviewer "
                                "files; --adjudicated alone is not accepted)")
        protocol = load_protocol(Path(a.root) / a.protocol)
        units, _ = units_from_run(a.run_dir)
        no_src = [u["unit_id"] for u in units if u.get("src_len") is None]
        if no_src:
            raise GroupingError(f"source text length missing (no src_text in the audit file) for {len(no_src)} "
                                f"unit(s), span bounds cannot be checked: {no_src[:10]}")
        ledger = ledger_of(a.run_dir)
        groups = analysis_groups(protocol, a.root)
        if Path(a.reviewer_a).resolve() == Path(a.reviewer_b).resolve():
            raise GroupingError("reviewer A and B must be separate annotation files")
        annotations = tuple(split_meta(_read_json(path), protocol, f"reviewer {name} file")
                            for name, path in (("A", a.reviewer_a), ("B", a.reviewer_b)))
        eligible_ids = {u["unit_id"] for u in units}
        lengths = {u["unit_id"]: (u.get("src_len"), u.get("tgt_len")) for u in units}
        for name, annotation in zip(("A", "B"), annotations):
            _validate_annotations(annotation, eligible_ids, set(protocol["categories"]), f"reviewer {name}",
                                  lengths, require_error_id=True)
        arbiter = split_meta(_read_json(a.arbiter), protocol, "arbiter file")
        _validate_arbiter(arbiter, *annotations)
        final = adjudicate(annotations[0], annotations[1], arbiter)
        validate_formal_inputs(units, ledger, final, protocol, groups)
        if a.adjudicated:
            given = split_meta(_read_json(a.adjudicated), protocol, "adjudication file")
            _validate_annotations(given, eligible_ids, set(protocol["categories"]), "adjudication file", lengths)

            def bag(errors):
                return Counter((e["category"], e["severity"], tuple(e["src_span"])) for e in errors)

            for uid in sorted(set(final) | set(given)):
                if bag(final.get(uid, [])) != bag(given.get(uid, [])):
                    raise GroupingError(f"--adjudicated disagrees with the arbiter-derived adjudication at unit {uid}")
        res = score_by_group(units, ledger, final, protocol, groups, reviewer_annotations=annotations)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"Formal scoring refused: {exc}", file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({g: (r.get("denominators") or {}) for g, r in res["groups"].items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

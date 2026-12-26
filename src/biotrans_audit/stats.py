"""Document-level Cluster Bootstrap statistical evaluation engine.

Why document-level cluster bootstrap?
Multiple numeric/terminology claims within the same clinical document share translation
context and style and are NOT independent observations. Therefore:
- Elementary unit of observation: verifiable claim item
- Resampling unit for 95% CI: whole document (cluster)
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DocumentClaimSummary:
    doc_id: str
    total_claims: int
    flagged_hard_fails: int
    flagged_warns: int


@dataclass(frozen=True)
class ClusterBootstrapEstimate:
    metric: str
    n_docs: int
    n_claims: int
    flagged_count: int
    point_rate: float
    ci_low: float
    ci_high: float
    n_boot: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cluster_bootstrap_rate(
    docs: list[DocumentClaimSummary],
    metric: str = "hard_fail_rate",
    n_boot: int = 2000,
    seed: int = 42,
) -> ClusterBootstrapEstimate:
    """Compute claim-level rate with document-level cluster bootstrap 95% CI."""
    if not docs:
        raise ValueError("Cannot compute cluster bootstrap on an empty document list.")

    def _flagged(d: DocumentClaimSummary) -> int:
        if metric == "hard_fail_rate":
            return d.flagged_hard_fails
        if metric == "any_alert_rate":
            return d.flagged_hard_fails + d.flagged_warns
        raise ValueError(f"Unsupported metric: {metric}")

    total_claims = sum(d.total_claims for d in docs)
    total_flagged = sum(_flagged(d) for d in docs)
    point_rate = (total_flagged / total_claims) if total_claims > 0 else 0.0

    rng = random.Random(seed)
    n_docs = len(docs)
    boot_rates: list[float] = []

    for _ in range(n_boot):
        sample = [docs[rng.randrange(n_docs)] for _ in range(n_docs)]
        s_claims = sum(d.total_claims for d in sample)
        s_flagged = sum(_flagged(d) for d in sample)
        boot_rates.append((s_flagged / s_claims) if s_claims > 0 else 0.0)

    boot_rates.sort()
    low_idx = max(0, int(0.025 * n_boot))
    high_idx = min(n_boot - 1, int(0.975 * n_boot))

    return ClusterBootstrapEstimate(
        metric=metric,
        n_docs=n_docs,
        n_claims=total_claims,
        flagged_count=total_flagged,
        point_rate=point_rate,
        ci_low=boot_rates[low_idx],
        ci_high=boot_rates[high_idx],
        n_boot=n_boot,
        seed=seed,
    )


def load_doc_summaries_from_dir(run_dir: str | Path) -> list[DocumentClaimSummary]:
    """Load *.audit.json files from a batch run directory into DocumentClaimSummary objects."""
    summaries: list[DocumentClaimSummary] = []
    for path in sorted(Path(run_dir).glob("*.audit.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        doc_id = path.name.replace(".audit.json", "")
        summaries.append(
            DocumentClaimSummary(
                doc_id=doc_id,
                total_claims=int(data["total_claims_checked"]),
                flagged_hard_fails=int(data["hard_fail_count"]),
                flagged_warns=int(data["warn_count"]),
            )
        )
    return summaries


def format_comparison_markdown(named_estimates: dict[str, ClusterBootstrapEstimate]) -> str:
    """Format multi-model cluster bootstrap estimates into an honest Markdown table."""
    lines = [
        "| Model Profile | Docs (Clusters) | Verifiable Claims | Flagged | Rate (Point) | 95% Cluster Bootstrap CI |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for name, est in named_estimates.items():
        lines.append(
            f"| `{name}` | {est.n_docs} | {est.n_claims} | {est.flagged_count} | "
            f"{est.point_rate * 100:.2f}% | [{est.ci_low * 100:.2f}%, {est.ci_high * 100:.2f}%] |"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ paired comparison (remediation R12)
@dataclass(frozen=True)
class PairedDifferenceEstimate:
    metric: str
    n_clusters: int
    n_docs: int
    rate_a: float
    rate_b: float
    diff_b_minus_a: float
    ci_low: float
    ci_high: float
    n_boot: int
    seed: int
    cluster_key: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_cluster_bootstrap_diff(
    docs_a: list[DocumentClaimSummary],
    docs_b: list[DocumentClaimSummary],
    cluster_of: dict[str, str] | None = None,
    metric: str = "hard_fail_rate",
    n_boot: int = 2000,
    seed: int = 42,
) -> PairedDifferenceEstimate:
    """Paired difference of claim-level rates between two arms run on the SAME documents.

    Resampling unit = cluster (trial family: documents that report the same trial, e.g. registry record,
    paper and label sharing an NCT id). Both arms reuse the same resampled index in every replicate, so
    the CI is for the paired difference, not two overlapping marginal CIs. Documents present in only one
    arm are dropped and counted in n_docs."""
    def flagged(d: DocumentClaimSummary) -> int:
        if metric == "hard_fail_rate":
            return d.flagged_hard_fails
        if metric == "any_alert_rate":
            return d.flagged_hard_fails + d.flagged_warns
        raise ValueError(f"Unsupported metric: {metric}")

    a = {d.doc_id: d for d in docs_a}
    b = {d.doc_id: d for d in docs_b}
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("No documents shared by both arms.")
    cluster_of = cluster_of or {}
    clusters: dict[str, list[str]] = {}
    for did in common:
        clusters.setdefault(cluster_of.get(did) or did, []).append(did)
    keys = sorted(clusters)

    def rates(sample_keys: list[str]) -> tuple[float, float]:
        ids = [did for k in sample_keys for did in clusters[k]]
        ca = sum(a[i].total_claims for i in ids)
        cb = sum(b[i].total_claims for i in ids)
        ra = sum(flagged(a[i]) for i in ids) / ca if ca else 0.0
        rb = sum(flagged(b[i]) for i in ids) / cb if cb else 0.0
        return ra, rb

    ra, rb = rates(keys)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        x, y = rates(s)
        diffs.append(y - x)
    diffs.sort()
    return PairedDifferenceEstimate(
        metric=metric, n_clusters=len(keys), n_docs=len(common), rate_a=ra, rate_b=rb, diff_b_minus_a=rb - ra,
        ci_low=diffs[max(0, int(0.025 * n_boot))], ci_high=diffs[min(n_boot - 1, int(0.975 * n_boot))],
        n_boot=n_boot, seed=seed, cluster_key="trial_family" if cluster_of else "doc_id",
    )


# ------------------------------------------------------------------ stratified precision / recall (remediation R11)
@dataclass(frozen=True)
class SampledUnit:
    """One human-annotated unit (e.g. a paragraph) drawn from a stratum with known inclusion probability.

    errors       = all translation errors a reviewer found in the unit (full annotation, not only alarms)
    errors_caught= of those, how many are matched to a gate alarm under the agreed alignment rule
    alarms       = gate alarms raised in the unit (after per-unit/rule de-duplication)
    alarms_true  = alarms the reviewer judged to point at a real error
    """
    unit_id: str
    stratum: str
    inclusion_prob: float
    errors: int
    errors_caught: int
    alarms: int
    alarms_true: int


def stratified_gate_accuracy(units: list[SampledUnit], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Horvitz-Thompson estimates of gate precision and recall from a stratified sample.

    Sample design (to be pre-registered): stratify units by alarm status (alarmed / clean), document type
    and severity; draw with known probabilities; annotate ALL errors in every drawn unit, alarmed or not.
    Recall needs errors in clean units AND missed errors inside alarmed units; precision needs adjudicated
    alarms. Each count is weighted by 1/inclusion_prob; the CI resamples units within strata."""
    if not units:
        raise ValueError("No sampled units.")
    for u in units:
        if not (0 < u.inclusion_prob <= 1):
            raise ValueError(f"{u.unit_id}: inclusion_prob must be in (0, 1].")
        if u.errors_caught > u.errors or u.alarms_true > u.alarms:
            raise ValueError(f"{u.unit_id}: caught/true counts exceed totals.")

    def est(sample: list[SampledUnit]) -> tuple[float | None, float | None, dict[str, float]]:
        w = [1.0 / u.inclusion_prob for u in sample]
        tot = {
            "errors": sum(wi * u.errors for wi, u in zip(w, sample)),
            "errors_caught": sum(wi * u.errors_caught for wi, u in zip(w, sample)),
            "alarms": sum(wi * u.alarms for wi, u in zip(w, sample)),
            "alarms_true": sum(wi * u.alarms_true for wi, u in zip(w, sample)),
        }
        rec = tot["errors_caught"] / tot["errors"] if tot["errors"] else None
        prec = tot["alarms_true"] / tot["alarms"] if tot["alarms"] else None
        return prec, rec, tot

    prec, rec, tot = est(units)
    strata: dict[str, list[SampledUnit]] = {}
    for u in units:
        strata.setdefault(u.stratum, []).append(u)
    rng = random.Random(seed)
    ps, rs = [], []
    for _ in range(n_boot):
        s = [st[rng.randrange(len(st))] for st in strata.values() for _ in st]
        p, r, _ = est(s)
        if p is not None:
            ps.append(p)
        if r is not None:
            rs.append(r)

    def ci(xs: list[float]) -> list[float] | None:
        if not xs:
            return None
        xs.sort()
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]

    return {
        "precision": prec, "precision_ci95": ci(ps),
        "recall": rec, "recall_ci95": ci(rs),
        "weighted_totals": tot,
        "n_units": len(units), "strata": {k: len(v) for k, v in strata.items()},
        "note": "Same unit and alignment rule for errors and alarms; weights = 1/inclusion_prob; CI resamples within strata.",
    }

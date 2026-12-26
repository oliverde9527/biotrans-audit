"""Protected-split guard for every evaluation entry point (remediation R02 / R08, round 2).

Protected data are identified from the LOCK REGISTRIES, not from file names:

  corpus/splits/split_lock.json        v1: train_pre2026 (development), test_2026_h1, val_2026_h2,
                                        regulatory_labels_eval (protected)
  corpus/splits/holdout_set_a_lock.json   candidate hold-out sets (e.g. HOLDOUT_SET_A), with per-document
                                        source / raw SHA-256
  corpus/splits_v2/split_lock_v2.json  v2: test_2026_h1, val_2026_h2 (protected); regulatory_labels_dev,
                                        train, pending/excluded lists (not protected)

A manifest under evaluation is protected if ANY of these holds (all checks use manifest metadata only, so
an unauthorised run is refused before a single source text is opened):
  * its bytes hash to a registered protected manifest (catches renamed copies);
  * it lists a doc_id, local_path or source hash that belongs to a protected set (catches subsets and edits);
  * it sits at a registered protected path but its hash differs from the lock (LOCK_MISMATCH: refused even
    with authorisation, because the locked content can no longer be guaranteed).

An authorised run must name every matched set (AccessGrant.set_names) and give a reason. The guard then
checks the manifest hash against the lock (for the registered file itself) and, for every protected
document it lists, the SHA-256 of the source file against the locked value; any mismatch refuses the run.
For metadata/hash-only workflows that must not open any source text, guard_manifest_metadata_only enforces
the exact same manifest-lock and grant checks without touching any listed local_path, and logs
mode="metadata_only" with source_bytes_read=0.
Each authorised access is appended to outputs/locked_split_access.log as one JSON line.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LOCK_FILES = ("corpus/splits/split_lock.json", "corpus/splits/holdout_set_a_lock.json", "corpus/splits_v2/split_lock_v2.json",
                      "corpus/splits/holdout_set_b_lock.json")
ROLES_FILE = "corpus/splits/dataset_roles.yaml"
V1_DEVELOPMENT = {"train_pre2026"}
V2_PROTECTED = {"test_2026_h1.yaml", "val_2026_h2.yaml", "regulatory_labels_dev.yaml"}


def load_roles(root: str | Path) -> dict[str, str]:
    """set name -> access level ('free' | 'logged' | 'grant_required') from corpus/splits/dataset_roles.yaml."""
    p = Path(root) / ROLES_FILE
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = {}
    for role in (raw.get("roles") or {}).values():
        for name in role.get("sets") or []:
            out[str(name).lower()] = str(role.get("access", "grant_required"))
    return out


class ProtectedSplitError(SystemExit):
    """Raised (as SystemExit, so CLIs exit non-zero) when a protected split would be used without a valid grant."""


@dataclass
class ProtectedSet:
    name: str
    role: str
    manifest_path: Path | None
    manifest_sha256: str | None
    doc_ids: set[str] = field(default_factory=set)
    local_paths: set[str] = field(default_factory=set)
    source_sha256: dict[str, str] = field(default_factory=dict)  # doc_id -> locked source hash
    lock_file: str = ""


@dataclass(frozen=True)
class AccessGrant:
    set_names: tuple[str, ...]
    reason: str
    actor: str = "cli"


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _norm(p: str | Path) -> str:
    return str(Path(p).as_posix()).lower()


def _manifest_docs(path: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(raw.get("documents") or [])


def _fill_from_manifest(ps: ProtectedSet, root: Path) -> None:
    if ps.manifest_path is None or not (root / ps.manifest_path).exists():
        return
    for d in _manifest_docs(root / ps.manifest_path):
        did = str(d.get("doc_id", ""))
        if not did:
            continue
        ps.doc_ids.add(did)
        if d.get("local_path"):
            ps.local_paths.add(_norm(d["local_path"]))
        h = d.get("source_doc_sha256") or d.get("seed_sha256")
        if h and did not in ps.source_sha256:
            ps.source_sha256[did] = str(h)


def load_registry(root: str | Path, lock_files: tuple[str, ...] | list[str] | None = None) -> list[ProtectedSet]:
    """Protected sets declared by the lock registries under `root` (missing lock files are skipped)."""
    root = Path(root)
    sets: list[ProtectedSet] = []
    roles = load_roles(root)
    for lf in (lock_files or DEFAULT_LOCK_FILES):
        p = root / lf
        if not p.exists():
            continue
        lock = json.loads(p.read_text(encoding="utf-8"))
        if "splits" in lock:  # v1 split lock
            for name, ent in lock["splits"].items():
                if name in V1_DEVELOPMENT:
                    continue
                ps = ProtectedSet(name=name, role="locked_evaluation_v1", manifest_path=Path(ent["path"]),
                                  manifest_sha256=ent.get("sha256"), lock_file=lf)
                _fill_from_manifest(ps, root)
                sets.append(ps)
        if "locks" in lock:  # hold-out locks
            for ent in lock["locks"]:
                ps = ProtectedSet(name=str(ent["set_name"]), role="holdout", manifest_path=Path(ent["split_manifest"]),
                                  manifest_sha256=ent.get("split_manifest_sha256"), lock_file=lf)
                for d in ent.get("documents") or []:
                    ps.doc_ids.add(str(d["doc_id"]))
                    if d.get("source_doc_sha256"):
                        ps.source_sha256[str(d["doc_id"])] = str(d["source_doc_sha256"])
                _fill_from_manifest(ps, root)
                sets.append(ps)
        if "files" in lock and "splits" not in lock:  # v2 lock
            base = p.parent.relative_to(root) if p.parent.is_relative_to(root) else p.parent
            for fname, sha in lock["files"].items():
                if fname not in V2_PROTECTED:
                    continue
                ps = ProtectedSet(name="v2:" + fname.removesuffix(".yaml"), role="locked_evaluation_v2",
                                  manifest_path=Path(base) / fname, manifest_sha256=sha, lock_file=lf)
                _fill_from_manifest(ps, root)
                sets.append(ps)
    for ps in sets:  # access level from the role registry; unknown sets are fail-closed
        ps.role = roles.get(ps.name.lower(), "grant_required")
    return [ps for ps in sets if ps.role != "free"]


@dataclass
class GuardDecision:
    protected: bool          # touches any registered non-development set
    matched_sets: list[str]
    reasons: list[str]
    manifest_sha256: str
    lock_mismatch: list[str]
    grant_required_sets: list[str] = field(default_factory=list)
    logged_sets: list[str] = field(default_factory=list)


def classify_manifest(manifest: str | Path, root: str | Path, registry: list[ProtectedSet] | None = None) -> GuardDecision:
    """Decide from manifest metadata alone whether `manifest` touches protected data."""
    root = Path(root)
    mpath = Path(manifest)
    if not mpath.is_absolute():
        mpath = root / mpath
    registry = registry if registry is not None else load_registry(root)
    sha = _sha_file(mpath)
    docs = _manifest_docs(mpath)
    ids = {str(d.get("doc_id", "")) for d in docs}
    paths = {_norm(d["local_path"]) for d in docs if d.get("local_path")}
    hashes = {str(d.get("source_doc_sha256") or d.get("seed_sha256")) for d in docs if d.get("source_doc_sha256") or d.get("seed_sha256")}
    matched, reasons, mismatch = [], [], []
    for ps in registry:
        why = []
        reg_path = (root / ps.manifest_path).resolve() if ps.manifest_path else None
        if reg_path is not None and mpath.resolve() == reg_path:
            why.append("registered protected manifest path")
            if ps.manifest_sha256 and sha != ps.manifest_sha256:
                mismatch.append(ps.name)
        if ps.manifest_sha256 and sha == ps.manifest_sha256:
            why.append("manifest hash equals the locked manifest (renamed or copied file)")
        if ids & ps.doc_ids:
            why.append(f"{len(ids & ps.doc_ids)} protected doc_id(s)")
        if paths & ps.local_paths:
            why.append(f"{len(paths & ps.local_paths)} protected source path(s)")
        if hashes & set(ps.source_sha256.values()):
            why.append(f"{len(hashes & set(ps.source_sha256.values()))} protected source hash(es)")
        if why:
            matched.append(ps.name)
            reasons.append(f"{ps.name} ({ps.role}, {ps.lock_file}): " + "; ".join(why))
    by = {ps.name: ps for ps in registry}
    return GuardDecision(bool(matched), matched, reasons, sha, mismatch,
                         [m for m in matched if by[m].role == "grant_required"], [m for m in matched if by[m].role == "logged"])


def _log(root: Path, log_path: str | Path | None, record: dict[str, Any]) -> None:
    log = Path(log_path) if log_path else root / "outputs" / "locked_split_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict({"time_utc": datetime.now(timezone.utc).isoformat()}, **record), ensure_ascii=False) + "\n")


def _guard_manifest_impl(
    manifest: str | Path,
    root: str | Path,
    grant: AccessGrant | None = None,
    registry: list[ProtectedSet] | None = None,
    log_path: str | Path | None = None,
    entry: str = "evaluation",
    *,
    verify_source_files: bool = True,
    mode: str | None = None,
) -> GuardDecision:
    root = Path(root)
    registry = registry if registry is not None else load_registry(root)
    dec = classify_manifest(manifest, root, registry)
    if not dec.protected:
        return dec
    if dec.lock_mismatch:
        raise ProtectedSplitError(
            f"LOCK_MISMATCH: {manifest} is registered as {dec.lock_mismatch} but its SHA-256 {dec.manifest_sha256[:12]}… differs from "
            "the lock. The locked content cannot be guaranteed; restore the locked file or re-lock it through the documented process.")
    if dec.grant_required_sets:
        if grant is None:
            raise ProtectedSplitError(
                f"{manifest} contains formal hold-out data: " + " | ".join(r for r in dec.reasons if r.split(" ")[0] in dec.grant_required_sets)
                + ". Refused before reading any source text. Re-run with --allow-protected "
                + " --allow-protected ".join(sorted(set(dec.grant_required_sets))) + ' --access-reason "<pre-registered purpose>".')
        granted = {g.lower() for g in grant.set_names}
        missing = [s for s in dec.grant_required_sets if s.lower() not in granted]
        if missing:
            raise ProtectedSplitError(f"Grant does not cover protected set(s) {missing}; granted {sorted(grant.set_names)}.")
        if not (grant.reason or "").strip():
            raise ProtectedSplitError("An access reason is required for a protected split.")
    mpath = Path(manifest) if Path(manifest).is_absolute() else root / manifest
    docs = _manifest_docs(mpath)
    if dec.grant_required_sets and verify_source_files:
        by_name = {ps.name: ps for ps in registry}
        bad = []
        for d in docs:
            did = str(d.get("doc_id", ""))
            for name in dec.grant_required_sets:
                locked = by_name[name].source_sha256.get(did)
                if locked:
                    lp_raw = d.get("local_path")
                    if not lp_raw:
                        bad.append(did)
                        continue
                    lp = Path(lp_raw) if Path(lp_raw).is_absolute() else root / lp_raw
                    if not lp.exists() or _sha_file(lp) != locked:
                        bad.append(did)
        if bad:
            raise ProtectedSplitError(f"Locked source hash mismatch for {sorted(set(bad))[:10]}; refusing the authorised run.")
    record: dict[str, Any] = {
        "entry": entry,
        "manifest": str(manifest),
        "manifest_sha256": dec.manifest_sha256,
        "sets": dec.matched_sets,
        "grant_required_sets": dec.grant_required_sets,
        "logged_sets": dec.logged_sets,
        "reason": grant.reason if grant else "diagnostic access (logged)",
        "actor": grant.actor if grant else "unauthenticated-cli",
        "documents_listed": len(docs),
    }
    if mode is not None:
        record["mode"] = mode
    if not verify_source_files:
        record["source_bytes_read"] = 0
    _log(root, log_path, record)
    return dec


def guard_manifest(manifest: str | Path, root: str | Path, grant: AccessGrant | None = None,
                   registry: list[ProtectedSet] | None = None, log_path: str | Path | None = None,
                   entry: str = "evaluation") -> GuardDecision:
    """Apply the role rules before any source text is read or any model is called:
    grant_required sets -> refuse without a grant naming them (then verify lock + source SHA-256 + log);
    logged (diagnostic) sets -> allow and log; LOCK_MISMATCH -> always refuse."""
    return _guard_manifest_impl(
        manifest,
        root,
        grant=grant,
        registry=registry,
        log_path=log_path,
        entry=entry,
        verify_source_files=True,
        mode=None,
    )


def guard_manifest_metadata_only(
    manifest: str | Path,
    root: str | Path,
    grant: AccessGrant | None = None,
    registry: list[ProtectedSet] | None = None,
    log_path: str | Path | None = None,
    entry: str = "metadata_only",
) -> GuardDecision:
    """Metadata-only protected-split guard for identifier/hash workflows that must never open source files.

    Enforces the exact same role classification, LOCK_MISMATCH check (manifest SHA-256 against lock),
    grant presence/coverage, and non-empty reason checks as `guard_manifest`, but NEVER opens, reads,
    or stats any `local_path` listed in the manifest. Logs one JSON line with `"mode": "metadata_only"`
    and `"source_bytes_read": 0`.
    """
    return _guard_manifest_impl(
        manifest,
        root,
        grant=grant,
        registry=registry,
        log_path=log_path,
        entry=entry,
        verify_source_files=False,
        mode="metadata_only",
    )


def guard_source_files(paths: list[str | Path], root: str | Path, grant: AccessGrant | None = None,
                       registry: list[ProtectedSet] | None = None, log_path: str | Path | None = None,
                       entry: str = "single-document") -> list[str]:
    """Same rules for entry points that take source FILES rather than a manifest (single-document CLI,
    study-guide generate/render). A file is matched by registered path or by its SHA-256 against the
    locked source hashes (catches copies). Returns the matched set names."""
    root = Path(root)
    registry = registry if registry is not None else load_registry(root)
    matched: dict[str, ProtectedSet] = {}
    for p in paths:
        pp = Path(p) if Path(p).is_absolute() else root / p
        rel = _norm(pp.resolve().relative_to(root.resolve())) if pp.resolve().is_relative_to(root.resolve()) else _norm(pp)
        hits = [ps for ps in registry if rel in ps.local_paths]
        if not hits and pp.exists():  # hash only when the path is not registered (catches copies elsewhere)
            h = _sha_file(pp)
            hits = [ps for ps in registry if h in ps.source_sha256.values()]
        for ps in hits:
            matched[ps.name] = ps
    if not matched:
        return []
    need = [n for n, ps in matched.items() if ps.role == "grant_required"]
    if need:
        if grant is None or not grant.reason.strip() or any(n.lower() not in {g.lower() for g in grant.set_names} for n in need):
            raise ProtectedSplitError(f"{[str(p) for p in paths]} belong to formal hold-out set(s) {need}; refused before reading. "
                                      "Re-run with --allow-protected <set> --access-reason \"<pre-registered purpose>\".")
    _log(root, log_path, {"entry": entry, "files": [str(p) for p in paths], "sets": sorted(matched),
                          "grant_required_sets": need, "reason": grant.reason if grant else "diagnostic access (logged)",
                          "actor": grant.actor if grant else "unauthenticated-cli"})
    return sorted(matched)

"""Synthetic tests for split_guard metadata-only entry (M1–M4, EXP01-S2 / R-31).

Purely synthetic fixtures under pytest tmp_path; NEVER reads real protected hold-out
manifests, lock registries, or source files. Covers:
1. Metadata-only entry reads zero source bytes (and does not stat/exists source local_path)
   and logs mode="metadata_only" + source_bytes_read=0 with distinguishable entry name.
2. Evaluation entry (guard_manifest) behavior is unchanged: still reads and verifies locked
   source file SHA-256 and refuses modified or missing source files.
3. Deleted or modified source files still pass guard_manifest_metadata_only (confirming no
   source content verification) while guard_manifest refuses them.
4. Metadata-only entry still enforces missing grant, insufficient grant coverage, empty/blank
   reason, and manifest LOCK_MISMATCH refusals.
5. scripts/run_r31_intake_pipeline.py Step 4 (B2) invokes guard_manifest_metadata_only with
   entry="r31_b2_protected_dedup_metadata" and never reads hold-out source files.
"""

from __future__ import annotations

import builtins
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from biotrans_audit import split_guard
from biotrans_audit.split_guard import (
    AccessGrant,
    ProtectedSplitError,
    guard_manifest,
    guard_manifest_metadata_only,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _install_source_path_spy(
    monkeypatch: pytest.MonkeyPatch,
    forbidden_paths: list[Path],
) -> dict[str, list[str]]:
    """Track any read, open, exists, or _sha_file call targeting the synthetic source files."""
    forbidden_norm = {os.path.normcase(os.path.abspath(str(p))) for p in forbidden_paths}
    hits: dict[str, list[str]] = {"read": [], "exists": [], "sha_file": []}

    def _is_forbidden(path_obj: Any) -> bool:
        try:
            raw = os.fspath(path_obj)
        except TypeError:
            return False
        if isinstance(raw, bytes):
            raw = os.fsdecode(raw)
        if not isinstance(raw, str):
            return False
        return os.path.normcase(os.path.abspath(raw)) in forbidden_norm

    orig_read_bytes = Path.read_bytes
    orig_read_text = Path.read_text
    orig_path_open = Path.open
    orig_exists = Path.exists
    orig_builtin_open = builtins.open
    orig_sha_file = split_guard._sha_file

    def spy_read_bytes(self: Path) -> bytes:
        if _is_forbidden(self):
            hits["read"].append(f"Path.read_bytes:{self}")
        return orig_read_bytes(self)

    def spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if _is_forbidden(self):
            hits["read"].append(f"Path.read_text:{self}")
        return orig_read_text(self, *args, **kwargs)

    def spy_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if _is_forbidden(self):
            hits["read"].append(f"Path.open:{self}")
        return orig_path_open(self, *args, **kwargs)

    def spy_exists(self: Path) -> bool:
        if _is_forbidden(self):
            hits["exists"].append(f"Path.exists:{self}")
        return orig_exists(self)

    def spy_builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_forbidden(file):
            hits["read"].append(f"builtins.open:{file}")
        return orig_builtin_open(file, *args, **kwargs)

    def spy_sha_file(p: Path) -> str:
        if _is_forbidden(p):
            hits["sha_file"].append(f"_sha_file:{p}")
        return orig_sha_file(p)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    monkeypatch.setattr(Path, "read_text", spy_read_text)
    monkeypatch.setattr(Path, "open", spy_path_open)
    monkeypatch.setattr(Path, "exists", spy_exists)
    monkeypatch.setattr(builtins, "open", spy_builtin_open)
    monkeypatch.setattr(split_guard, "_sha_file", spy_sha_file)
    return hits


def _build_synthetic_guard_repo(base: Path) -> dict[str, Any]:
    """Create a purely synthetic repo with locked holdout, diagnostic, and development manifests."""
    splits_dir = base / "corpus" / "splits"
    seeds_a = base / "corpus" / "seeds" / "SYN_HOLDOUT_A"
    seeds_b = base / "corpus" / "seeds" / "SYN_HOLDOUT_B"
    seeds_diag = base / "corpus" / "seeds" / "SYN_DIAG"
    for d in (splits_dir, seeds_a, seeds_b, seeds_diag):
        d.mkdir(parents=True, exist_ok=True)

    src_a1 = seeds_a / "SYN-A1.txt"
    src_a2 = seeds_a / "SYN-A2.txt"
    src_b1 = seeds_b / "SYN-B1.txt"
    src_d1 = seeds_diag / "SYN-D1.txt"

    b_a1 = b"Synthetic protected trial A1 source content.\n"
    b_a2 = b"Synthetic protected trial A2 source content.\n"
    b_b1 = b"Synthetic protected trial B1 source content.\n"
    b_d1 = b"Synthetic diagnostic trial D1 source content.\n"
    src_a1.write_bytes(b_a1)
    src_a2.write_bytes(b_a2)
    src_b1.write_bytes(b_b1)
    src_d1.write_bytes(b_d1)

    man_a_rel = "corpus/splits/syn_holdout_a.yaml"
    man_a_bytes = yaml.safe_dump(
        {
            "documents": [
                {
                    "doc_id": "SYN-A1",
                    "pmid": "98000001",
                    "local_path": "corpus/seeds/SYN_HOLDOUT_A/SYN-A1.txt",
                    "source_doc_sha256": _sha(b_a1),
                },
                {
                    "doc_id": "SYN-A2",
                    "pmid": "98000002",
                    "local_path": "corpus/seeds/SYN_HOLDOUT_A/SYN-A2.txt",
                    "source_doc_sha256": _sha(b_a2),
                },
            ]
        },
        sort_keys=False,
    ).encode("utf-8")
    (base / man_a_rel).write_bytes(man_a_bytes)

    man_b_rel = "corpus/splits/syn_holdout_b.yaml"
    man_b_bytes = yaml.safe_dump(
        {
            "documents": [
                {
                    "doc_id": "SYN-B1",
                    "pmid": "98000003",
                    "local_path": "corpus/seeds/SYN_HOLDOUT_B/SYN-B1.txt",
                    "source_doc_sha256": _sha(b_b1),
                },
            ]
        },
        sort_keys=False,
    ).encode("utf-8")
    (base / man_b_rel).write_bytes(man_b_bytes)

    man_combined_rel = "corpus/splits/syn_combined_subset.yaml"
    (base / man_combined_rel).write_text(
        yaml.safe_dump(
            {
                "documents": [
                    {
                        "doc_id": "SYN-A1",
                        "pmid": "98000001",
                        "local_path": "corpus/seeds/SYN_HOLDOUT_A/SYN-A1.txt",
                        "source_doc_sha256": _sha(b_a1),
                    },
                    {
                        "doc_id": "SYN-B1",
                        "pmid": "98000003",
                        "local_path": "corpus/seeds/SYN_HOLDOUT_B/SYN-B1.txt",
                        "source_doc_sha256": _sha(b_b1),
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    man_diag_rel = "corpus/splits/syn_diag.yaml"
    man_diag_bytes = yaml.safe_dump(
        {
            "documents": [
                {
                    "doc_id": "SYN-D1",
                    "pmid": "98000010",
                    "local_path": "corpus/seeds/SYN_DIAG/SYN-D1.txt",
                    "source_doc_sha256": _sha(b_d1),
                },
            ]
        },
        sort_keys=False,
    ).encode("utf-8")
    (base / man_diag_rel).write_bytes(man_diag_bytes)

    man_dev_rel = "corpus/splits/train_pre2026.yaml"
    (base / man_dev_rel).write_text(
        yaml.safe_dump({"documents": [{"doc_id": "SYN-DEV-01", "pmid": "98000099"}]}, sort_keys=False),
        encoding="utf-8",
    )

    (splits_dir / "dataset_roles.yaml").write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "formal_holdout": {
                        "access": "grant_required",
                        "sets": ["SYN_HOLDOUT_A", "SYN_HOLDOUT_B"],
                    },
                    "diagnostic": {
                        "access": "logged",
                        "sets": ["syn_diag"],
                    },
                    "development": {
                        "access": "free",
                        "sets": ["train_pre2026"],
                    },
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    (splits_dir / "holdout_set_a_lock.json").write_text(
        json.dumps(
            {
                "locks": [
                    {
                        "set_name": "SYN_HOLDOUT_A",
                        "split_manifest": man_a_rel,
                        "split_manifest_sha256": _sha(man_a_bytes),
                        "documents": [
                            {"doc_id": "SYN-A1", "source_doc_sha256": _sha(b_a1)},
                            {"doc_id": "SYN-A2", "source_doc_sha256": _sha(b_a2)},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (splits_dir / "holdout_set_b_lock.json").write_text(
        json.dumps(
            {
                "locks": [
                    {
                        "set_name": "SYN_HOLDOUT_B",
                        "split_manifest": man_b_rel,
                        "split_manifest_sha256": _sha(man_b_bytes),
                        "documents": [
                            {"doc_id": "SYN-B1", "source_doc_sha256": _sha(b_b1)},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (splits_dir / "split_lock.json").write_text(
        json.dumps(
            {
                "splits": {
                    "syn_diag": {"path": man_diag_rel, "sha256": _sha(man_diag_bytes)},
                }
            }
        ),
        encoding="utf-8",
    )

    return {
        "root": base,
        "man_a_rel": man_a_rel,
        "man_b_rel": man_b_rel,
        "man_combined_rel": man_combined_rel,
        "man_diag_rel": man_diag_rel,
        "man_dev_rel": man_dev_rel,
        "src_a1": src_a1,
        "src_a2": src_a2,
        "src_b1": src_b1,
        "src_d1": src_d1,
        "man_a_sha": _sha(man_a_bytes),
    }


def test_metadata_only_entry_reads_zero_source_bytes_and_logs_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 + M2 + M4(1): guard_manifest_metadata_only never opens/reads/stats any source local_path
    and logs mode='metadata_only' with source_bytes_read=0; guard_manifest still verifies source files.
    """
    fx = _build_synthetic_guard_repo(tmp_path / "repo")
    root: Path = fx["root"]
    src_paths = [fx["src_a1"], fx["src_a2"]]
    hits = _install_source_path_spy(monkeypatch, src_paths)

    grant = AccessGrant(
        set_names=("SYN_HOLDOUT_A",),
        reason="synthetic metadata-only identifier deduplication",
        actor="synth-tester",
    )
    log_meta = tmp_path / "meta_access.log"
    dec_meta = guard_manifest_metadata_only(
        fx["man_a_rel"],
        root,
        grant=grant,
        log_path=log_meta,
        entry="r31_b2_protected_dedup_metadata",
    )
    assert dec_meta.protected is True
    assert dec_meta.grant_required_sets == ["SYN_HOLDOUT_A"]
    assert hits["read"] == []
    assert hits["exists"] == []
    assert hits["sha_file"] == []

    meta_lines = [json.loads(line) for line in log_meta.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(meta_lines) == 1
    rec = meta_lines[0]
    assert rec["entry"] == "r31_b2_protected_dedup_metadata"
    assert rec["mode"] == "metadata_only"
    assert rec["source_bytes_read"] == 0
    assert rec["manifest_sha256"] == fx["man_a_sha"]
    assert rec["sets"] == ["SYN_HOLDOUT_A"]
    assert rec["grant_required_sets"] == ["SYN_HOLDOUT_A"]
    assert rec["documents_listed"] == 2
    assert rec["reason"] == grant.reason
    assert rec["actor"] == "synth-tester"

    # Default entry name is distinct from evaluation's default ("evaluation")
    log_default = tmp_path / "meta_default.log"
    guard_manifest_metadata_only(fx["man_a_rel"], root, grant=grant, log_path=log_default)
    rec_default = json.loads(log_default.read_text(encoding="utf-8").splitlines()[-1])
    assert rec_default["entry"] == "metadata_only"
    assert rec_default["mode"] == "metadata_only"
    assert rec_default["source_bytes_read"] == 0
    assert hits["read"] == [] and hits["exists"] == [] and hits["sha_file"] == []

    # Existing evaluation entry (M2) MUST still read and verify every locked source file
    log_eval = tmp_path / "eval_access.log"
    dec_eval = guard_manifest(fx["man_a_rel"], root, grant=grant, log_path=log_eval)
    assert dec_eval.protected is True
    assert len(hits["sha_file"]) == 2
    assert len(hits["read"]) >= 2
    assert len(hits["exists"]) == 2
    rec_eval = json.loads(log_eval.read_text(encoding="utf-8").splitlines()[-1])
    assert rec_eval["entry"] == "evaluation"
    assert rec_eval.get("mode") != "metadata_only"


def test_metadata_only_allows_modified_or_deleted_source_while_eval_refuses(tmp_path: Path) -> None:
    """M2 + M4(2): When a locked source file is modified or deleted, guard_manifest_metadata_only
    still passes (proving source bytes are not checked), while guard_manifest refuses both cases.
    """
    fx = _build_synthetic_guard_repo(tmp_path / "repo")
    root: Path = fx["root"]
    grant = AccessGrant(
        set_names=("SYN_HOLDOUT_A",),
        reason="synthetic source tamper/delete contrast",
        actor="synth-tester",
    )

    # Case 1: 1-byte modification in locked source file
    orig_a1 = fx["src_a1"].read_bytes()
    fx["src_a1"].write_bytes(orig_a1 + b"!")
    log_mod = tmp_path / "mod.log"
    dec_meta_mod = guard_manifest_metadata_only(fx["man_a_rel"], root, grant=grant, log_path=log_mod)
    assert dec_meta_mod.protected is True
    assert len(log_mod.read_text(encoding="utf-8").splitlines()) == 1

    log_eval_mod = tmp_path / "eval_mod.log"
    with pytest.raises(ProtectedSplitError, match="Locked source hash mismatch.*SYN-A1"):
        guard_manifest(fx["man_a_rel"], root, grant=grant, log_path=log_eval_mod)
    assert not log_eval_mod.exists()

    # Restore SYN-A1 so Case 2 isolates missing-file detection on SYN-A2
    fx["src_a1"].write_bytes(orig_a1)

    # Case 2: locked source file deleted completely
    fx["src_a2"].unlink()
    log_del = tmp_path / "del.log"
    dec_meta_del = guard_manifest_metadata_only(fx["man_a_rel"], root, grant=grant, log_path=log_del)
    assert dec_meta_del.protected is True
    rec_del = json.loads(log_del.read_text(encoding="utf-8").splitlines()[-1])
    assert rec_del["mode"] == "metadata_only"
    assert rec_del["source_bytes_read"] == 0

    log_eval_del = tmp_path / "eval_del.log"
    with pytest.raises(ProtectedSplitError, match="Locked source hash mismatch.*SYN-A2"):
        guard_manifest(fx["man_a_rel"], root, grant=grant, log_path=log_eval_del)
    assert not log_eval_del.exists()


def test_metadata_only_enforces_grant_coverage_reason_and_lock_mismatch(tmp_path: Path) -> None:
    """M1 + M4(3): guard_manifest_metadata_only enforces identical refusals for missing grant,
    incomplete grant coverage, blank reason, and manifest LOCK_MISMATCH.
    """
    fx = _build_synthetic_guard_repo(tmp_path / "repo")
    root: Path = fx["root"]
    log_refused = tmp_path / "refused.log"

    # 1. Missing grant -> refused
    with pytest.raises(ProtectedSplitError, match="formal hold-out data"):
        guard_manifest_metadata_only(fx["man_a_rel"], root, grant=None, log_path=log_refused)

    # 2. Wrong set grant -> refused
    wrong_grant = AccessGrant(set_names=("SYN_HOLDOUT_B",), reason="wrong set", actor="synth-tester")
    with pytest.raises(ProtectedSplitError, match="Grant does not cover"):
        guard_manifest_metadata_only(fx["man_a_rel"], root, grant=wrong_grant, log_path=log_refused)

    # 3. Partial grant on manifest spanning two protected sets -> refused
    partial_grant = AccessGrant(set_names=("SYN_HOLDOUT_A",), reason="only A granted", actor="synth-tester")
    with pytest.raises(ProtectedSplitError, match="Grant does not cover"):
        guard_manifest_metadata_only(fx["man_combined_rel"], root, grant=partial_grant, log_path=log_refused)

    # 4. Empty or whitespace-only reason -> refused
    for bad_reason in ("", "   \t\n "):
        blank_grant = AccessGrant(set_names=("SYN_HOLDOUT_A",), reason=bad_reason, actor="synth-tester")
        with pytest.raises(ProtectedSplitError, match="access reason is required"):
            guard_manifest_metadata_only(fx["man_a_rel"], root, grant=blank_grant, log_path=log_refused)

    # 5. Tampered manifest file (LOCK_MISMATCH) -> refused even with a valid grant
    valid_grant = AccessGrant(set_names=("SYN_HOLDOUT_A",), reason="valid grant", actor="synth-tester")
    man_a_path = root / fx["man_a_rel"]
    man_a_path.write_bytes(man_a_path.read_bytes() + b"\n# tampered\n")
    with pytest.raises(ProtectedSplitError, match="LOCK_MISMATCH"):
        guard_manifest_metadata_only(fx["man_a_rel"], root, grant=valid_grant, log_path=log_refused)

    # None of the refused attempts may write an authorized access log line
    assert not log_refused.exists()

    # 6. Unprotected development manifest -> passes without writing access log
    dec_dev = guard_manifest_metadata_only(fx["man_dev_rel"], root, grant=None, log_path=log_refused)
    assert dec_dev.protected is False
    assert not log_refused.exists()

    # 7. Diagnostic (logged) manifest -> allowed without grant, logged with metadata_only + source_bytes_read=0
    log_diag = tmp_path / "diag.log"
    dec_diag = guard_manifest_metadata_only(
        fx["man_diag_rel"],
        root,
        grant=None,
        log_path=log_diag,
        entry="diag_metadata_check",
    )
    assert dec_diag.protected is True
    assert dec_diag.logged_sets == ["syn_diag"]
    rec_diag = json.loads(log_diag.read_text(encoding="utf-8").splitlines()[-1])
    assert rec_diag["entry"] == "diag_metadata_check"
    assert rec_diag["mode"] == "metadata_only"
    assert rec_diag["source_bytes_read"] == 0


def test_r31_b2_pipeline_uses_metadata_only_entry_and_never_reads_holdout_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3 + M4(4): scripts/run_r31_intake_pipeline.py Step 4 (B2) invokes guard_manifest_metadata_only
    with entry='r31_b2_protected_dedup_metadata', never invokes guard_manifest on formal hold-out
    manifests, and performs zero reads on synthetic hold-out source files.
    """
    real_repo = Path(__file__).resolve().parents[1]
    script_path = real_repo / "scripts" / "run_r31_intake_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_r31_intake_pipeline_meta_test", script_path)
    assert spec is not None and spec.loader is not None
    pipeline_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline_mod)

    fake_repo = tmp_path / "fake_repo"
    splits_dir = fake_repo / "corpus" / "splits"
    zt_seeds = fake_repo / "corpus" / "seeds" / "HOLDOUT_SET_A"
    rh_seeds = fake_repo / "corpus" / "holdout_set_b_texts"
    r31_dir = fake_repo / "outputs" / "dev_runs" / "astra_intake" / "EXP01" / "gemini_r3_1"
    r4_dir = fake_repo / "outputs" / "dev_runs" / "astra_intake" / "EXP01" / "gemini_r4"
    for d in (splits_dir, zt_seeds, rh_seeds, r31_dir):
        d.mkdir(parents=True, exist_ok=True)

    zt_src = zt_seeds / "SYN-ZT-01.txt"
    rh_src = rh_seeds / "SYN-RH-01.txt"
    zt_bytes = b"Synthetic set-A hold-out document text.\n"
    rh_bytes = b"Synthetic regulatory hold-out document text.\n"
    zt_src.write_bytes(zt_bytes)
    rh_src.write_bytes(rh_bytes)

    zt_man_rel = "corpus/splits/holdout_set_a.yaml"
    zt_man_bytes = yaml.safe_dump(
        {
            "documents": [
                {
                    "doc_id": "SYN-ZT-01",
                    "pmid": "99200003",
                    "local_path": "corpus/seeds/HOLDOUT_SET_A/SYN-ZT-01.txt",
                    "source_doc_sha256": _sha(zt_bytes),
                }
            ]
        },
        sort_keys=False,
    ).encode("utf-8")
    (fake_repo / zt_man_rel).write_bytes(zt_man_bytes)

    rh_man_rel = "corpus/splits/holdout_set_b.yaml"
    rh_man_bytes = yaml.safe_dump(
        {
            "documents": [
                {
                    "doc_id": "SYN-RH-01",
                    "pmid": "99200004",
                    "local_path": "corpus/holdout_set_b_texts/SYN-RH-01.txt",
                    "source_doc_sha256": _sha(rh_bytes),
                }
            ]
        },
        sort_keys=False,
    ).encode("utf-8")
    (fake_repo / rh_man_rel).write_bytes(rh_man_bytes)

    diag_man_rel = "corpus/splits/test_2026_h1.yaml"
    diag_man_bytes = yaml.safe_dump(
        {"documents": [{"doc_id": "SYN-DG-01", "pmid": "99200002"}]},
        sort_keys=False,
    ).encode("utf-8")
    (fake_repo / diag_man_rel).write_bytes(diag_man_bytes)

    (splits_dir / "train_pre2026.yaml").write_text(
        yaml.safe_dump({"documents": [{"doc_id": "SYN-TR-01", "pmid": "99200001"}]}, sort_keys=False),
        encoding="utf-8",
    )
    (fake_repo / "corpus" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "documents": [
                    {"doc_id": "SYN-TR-01", "pmid": "99200001"},
                    {"doc_id": "SYN-DG-01", "pmid": "99200002"},
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (splits_dir / "dataset_roles.yaml").write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "formal_holdout": {
                        "access": "grant_required",
                        "sets": ["HOLDOUT_SET_A", "HOLDOUT_SET_B"],
                    },
                    "diagnostic": {"access": "logged", "sets": ["test_2026_h1"]},
                    "development": {"access": "free", "sets": ["train_pre2026"]},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (splits_dir / "holdout_set_a_lock.json").write_text(
        json.dumps(
            {
                "locks": [
                    {
                        "set_name": "HOLDOUT_SET_A",
                        "split_manifest": zt_man_rel,
                        "split_manifest_sha256": _sha(zt_man_bytes),
                        "documents": [{"doc_id": "SYN-ZT-01", "source_doc_sha256": _sha(zt_bytes)}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (splits_dir / "holdout_set_b_lock.json").write_text(
        json.dumps(
            {
                "locks": [
                    {
                        "set_name": "HOLDOUT_SET_B",
                        "split_manifest": rh_man_rel,
                        "split_manifest_sha256": _sha(rh_man_bytes),
                        "documents": [{"doc_id": "SYN-RH-01", "source_doc_sha256": _sha(rh_bytes)}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (splits_dir / "split_lock.json").write_text(
        json.dumps({"splits": {"test_2026_h1": {"path": diag_man_rel, "sha256": _sha(diag_man_bytes)}}}),
        encoding="utf-8",
    )

    fieldnames = [
        "source_id",
        "trial_family_id",
        "family_type",
        "doc_type",
        "reported_phase",
        "indication",
        "primary_registry_id",
        "other_registry_ids",
        "pmid",
        "doi",
        "publication_date",
        "exposure",
    ]
    rows = [
        {
            "source_id": "SYN-ROW-DIAG",
            "trial_family_id": "FAM-DIAG",
            "family_type": "single_trial",
            "doc_type": "pubmed_clinical_publication",
            "reported_phase": "Phase 3",
            "indication": "NSCLC",
            "primary_registry_id": "NCT99200002",
            "other_registry_ids": "",
            "pmid": "99200002",
            "doi": "",
            "publication_date": "2024-01-01",
            "exposure": "exposed_unclassified_dev_or_diagnostic",
        },
        {
            "source_id": "SYN-ROW-ZT",
            "trial_family_id": "FAM-ZT",
            "family_type": "single_trial",
            "doc_type": "pubmed_clinical_publication",
            "reported_phase": "Phase 3",
            "indication": "NSCLC",
            "primary_registry_id": "NCT99200003",
            "other_registry_ids": "",
            "pmid": "99200003",
            "doi": "",
            "publication_date": "2024-02-01",
            "exposure": "exposure_unchecked_protected_sets",
        },
        {
            "source_id": "SYN-ROW-RH",
            "trial_family_id": "FAM-RH",
            "family_type": "single_trial",
            "doc_type": "fda_uspi_label",
            "reported_phase": "Phase 3",
            "indication": "NSCLC",
            "primary_registry_id": "NCT99200004",
            "other_registry_ids": "",
            "pmid": "99200004",
            "doi": "",
            "publication_date": "2024-03-01",
            "exposure": "exposure_unchecked_protected_sets",
        },
        {
            "source_id": "SYN-ROW-CLEAN",
            "trial_family_id": "FAM-CLEAN",
            "family_type": "single_trial",
            "doc_type": "pubmed_clinical_publication",
            "reported_phase": "Phase 2",
            "indication": "Heart Failure",
            "primary_registry_id": "NCT99200099",
            "other_registry_ids": "",
            "pmid": "99200099",
            "doi": "",
            "publication_date": "2024-04-01",
            "exposure": "exposure_unchecked_protected_sets",
        },
    ]
    with (r31_dir / "sources.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with (r31_dir / "pending_classification.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source_id"])
        w.writeheader()
        w.writerow({"source_id": "SYN-ROW-DIAG"})

    monkeypatch.delenv("BIOTRANS_ISOLATED_ROOT", raising=False)
    spy_hits = _install_source_path_spy(monkeypatch, [zt_src, rh_src])

    orig_meta_guard = pipeline_mod.guard_manifest_metadata_only
    meta_calls: list[tuple[str, str, AccessGrant | None]] = []

    def stub_meta_guard(manifest: Any, root: Any, grant: AccessGrant | None = None, **kwargs: Any) -> Any:
        meta_calls.append((str(manifest), str(kwargs.get("entry", "")), grant))
        return orig_meta_guard(manifest, root, grant=grant, **kwargs)

    def forbid_eval_guard(manifest: Any, root: Any, grant: AccessGrant | None = None, **kwargs: Any) -> Any:
        raise AssertionError(f"B1/B2 must use guard_manifest_metadata_only, not guard_manifest for {manifest}")

    assert not hasattr(pipeline_mod, "guard_manifest")
    monkeypatch.setattr(pipeline_mod, "guard_manifest_metadata_only", stub_meta_guard)
    monkeypatch.setattr(split_guard, "guard_manifest", forbid_eval_guard)

    summary = pipeline_mod.run_pipeline(
        b2_only=True,
        root=fake_repo,
        r31_dir=r31_dir,
        r4_dir=r4_dir,
        emit_stdout=False,
    )

    assert [c[0] for c in meta_calls] == [
        diag_man_rel,
        "corpus/manifest.yaml",
        zt_man_rel,
        rh_man_rel,
    ]
    assert [c[1] for c in meta_calls] == [
        "r31_b1_diagnostic_classification_metadata",
        "r31_b1_find_missed_exposed_dev_metadata",
        "r31_b2_protected_dedup_metadata",
        "r31_b2_protected_dedup_metadata",
    ]
    assert all(c[2] is not None and "no text read" in c[2].reason for c in meta_calls)
    assert spy_hits["read"] == []
    assert spy_hits["exists"] == []
    assert spy_hits["sha_file"] == []
    assert summary["b2"]["direct_formal_holdout_match_count"] == 2
    assert summary["b2"]["marked_clean_protected_checked_count"] == 1
    assert summary["stage2"]["status"] == "SKIPPED_B2_ONLY"

    log_file = fake_repo / "outputs" / "locked_split_access.log"
    log_entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    b1_entries = [e for e in log_entries if e["entry"].startswith("r31_b1_")]
    assert len(b1_entries) == 2
    assert all(e["mode"] == "metadata_only" and e["source_bytes_read"] == 0 for e in b1_entries)
    b2_entries = [e for e in log_entries if e["entry"] == "r31_b2_protected_dedup_metadata"]
    assert len(b2_entries) == 2
    assert [e["sets"] for e in b2_entries] == [["HOLDOUT_SET_A"], ["HOLDOUT_SET_B"]]
    assert all(e["mode"] == "metadata_only" and e["source_bytes_read"] == 0 for e in b2_entries)

    # Even if synthetic hold-out source files are removed from disk, B2 still succeeds cleanly
    zt_src.unlink()
    rh_src.unlink()
    summary2 = pipeline_mod.run_pipeline(
        b2_only=True,
        root=fake_repo,
        r31_dir=r31_dir,
        r4_dir=r4_dir,
        emit_stdout=False,
    )
    assert summary2["b2"]["direct_formal_holdout_match_count"] == 2
    assert summary2["b2"]["marked_clean_protected_checked_count"] == 1

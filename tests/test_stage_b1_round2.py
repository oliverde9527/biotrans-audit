"""Round-2 regressions for the four P0 items returned by audits/2026-12-14-remediation-recheck.md.

R03      original Drug A / Drug B dose-unit-frequency swap; 'respectively' correct vs swapped; insertions;
         unresolvable links go to human review; correct reference translations stay at zero alarms.
R03/R09  invented clinical numbers are held for review and never enter the Arm-3 released set.
R02/R08  protected data are recognised from lock registries and hashes (not names); unauthorised,
         renamed, hash-mismatched and authorised access on SYNTHETIC locks; the real HOLDOUT_SET_A set
         is checked by manifest metadata and hash only (no source text is opened here).
R08      PROCESSING_FAIL gives a non-zero CLI exit code with the failed documents and reasons.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from biotrans_audit.aligner import AlignedPair, verify_alignment
from biotrans_audit.gate import SEVERITY_HARD_FAIL, _audit_arm_binding, _audit_numbers, run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import segment_file
from biotrans_audit.split_guard import AccessGrant, ProtectedSplitError, classify_manifest, guard_manifest, load_registry
from biotrans_audit.translator import LocalModelConfig

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "glossary" / "core_v0.3.yaml"
TERMS = load_glossary(GLOSSARY)


def _verdict(src: str, tgt: str) -> str:
    fs = _audit_arm_binding(AlignedPair("P1", src, tgt), TERMS)[1]
    if any(f.severity == SEVERITY_HARD_FAIL for f in fs):
        return "block"
    return "review" if any(f.requires_review for f in fs) else "pass"


DRUG_AB = "Drug A was administered at 10 mg/kg every 3 weeks and Drug B at 75 mg/m2 every 2 weeks."


# ------------------------------------------------------------------ R03
@pytest.mark.parametrize("src,tgt,expected", [
    # original independent-audit case: whole dose / unit / frequency groups swapped between Drug A and Drug B
    (DRUG_AB, "药物A以75 mg/m2、每2周一次给药，药物B以10 mg/kg、每3周一次给药。", "block"),
    (DRUG_AB, "药物A以10 mg/kg、每3周一次给药，药物B以75 mg/m2、每2周一次给药。", "pass"),
    # insertions between drug and dose, and position change in the translation
    ("Drug A, given intravenously, was dosed at 10 mg/kg every 3 weeks; Drug B, given orally, at 75 mg/m2 every 2 weeks.",
     "药物A经静脉给药，剂量为75 mg/m2，每2周一次；药物B口服，剂量为10 mg/kg，每3周一次。", "block"),
    ("Drug A, given intravenously, was dosed at 10 mg/kg every 3 weeks; Drug B, given orally, at 75 mg/m2 every 2 weeks.",
     "药物A经静脉给药，剂量为10 mg/kg，每3周一次；药物B口服，剂量为75 mg/m2，每2周一次。", "pass"),
    # respectively / 分别
    ("The response rates in group A and group B were 60% and 20%, respectively.", "A组和B组的应答率分别为60%和20%。", "pass"),
    ("The response rates in group A and group B were 60% and 20%, respectively.", "A组和B组的应答率分别为20%和60%。", "block"),
    ("ORR was 60% and 20% in the treatment and control groups, respectively.", "治疗组和对照组的客观缓解率分别为60%和20%。", "pass"),
    ("ORR was 60% and 20% in the treatment and control groups, respectively.", "治疗组和对照组的客观缓解率分别为20%和60%。", "block"),
    ("The response rates in group A and group B were 60% and 20%, respectively.", "两组的应答率为60%和20%。", "review"),
    # value list with confidence intervals in between cannot be read -> review, never silent pass
    ("ORR was 60% (95% CI, 50-70) and 20% (95% CI, 10-30) in group A and group B, respectively.",
     "A组和B组的ORR分别为20%（95% CI，10-30）和60%（95% CI，50-70）。", "review"),
    # explicit arms, known drugs
    ("ORR was 60% in the treatment group and 20% in the control group.", "治疗组的客观缓解率为20%，对照组为60%。", "block"),
    ("ORR was 60% in the treatment group and 20% in the control group.", "治疗组的客观缓解率为60%，对照组为20%。", "pass"),
    ("Patients received camrelizumab 200 mg every 2 weeks or sorafenib 400 mg twice daily.",
     "患者接受卡瑞利珠单抗400 mg每日两次或索拉非尼200 mg每2周一次。", "block"),
    # unknown drug names translated into unknown Chinese: the link cannot be checked -> human review
    ("Patients received zelfotinib 100 mg once daily or comparatumab 5 mg/kg every 3 weeks.",
     "患者接受泽福替尼5 mg/kg每3周一次或比较单抗100 mg每日一次。", "review"),
])
def test_r03_arm_links(src: str, tgt: str, expected: str) -> None:
    assert _verdict(src, tgt) == expected


def test_r03_reference_translations_stay_at_zero_alarms() -> None:
    tr = yaml.safe_load((ROOT / "prompts/study_guide_demo_translations.yaml").read_text(encoding="utf-8"))["documents"]
    for did, rel in {"CN500-CAMR-CARES310": "corpus/seeds/CN500-CAMR-CARES310.txt",
                     "CN20-HR-SHRA1811-P1-01": "corpus/seeds/CN_TOP20/CN20-HR-SHRA1811-P1-01.txt"}.items():
        segs = segment_file(ROOT / rel)
        prov = ProvenanceBundle.build(source_doc_path=ROOT / rel, glossary_path=GLOSSARY, model_runtime_config={"model": "ref"})
        rep = run_audit_gate(verify_alignment(segs, tr[did]["segments"]), TERMS, prov)
        assert rep.status == "PASS" and rep.warn_count == 0, [(s.seg_id, f.rule) for s in rep.segments for f in s.findings]


# ------------------------------------------------------------------ R03 / R09
def test_r09_added_clinical_number_requires_review_minor_does_not() -> None:
    high = _audit_numbers(AlignedPair("P1", "The ORR was 60% in the treatment group and 20% in the control group.",
                                      "治疗组的客观缓解率为60%，对照组为20%。共有300例患者。"))[1]
    assert [(f.rule, f.severity, f.requires_review) for f in high] == [("NUMERIC_ADDED", "WARN", True)]
    minor = _audit_numbers(AlignedPair("P1", "See the supplementary appendix.", "见补充附录第2部分。"))[1]
    assert [(f.rule, f.requires_review) for f in minor] == [("NUMERIC_ADDED_MINOR", False)]


@pytest.mark.parametrize("src_text,tgt_text", [
    ("The ORR was 60% in the treatment group and 20% in the control group.",
     "治疗组的客观缓解率为60%，对照组为20%。共有300例患者。"),
    ("Cisplatin on Day 1 or oxaliplatin on Day 1.",
     "第1天静脉输注顺铂或奥沙利铂。共有300例患者。"),
])
def test_r09_three_arm_ledger_holds_added_number_out_of_released(tmp_path: Path, src_text: str, tgt_text: str) -> None:
    from biotrans_audit.mqm_eval import run_three_arm_ablation
    src = tmp_path / "src.txt"
    src.write_text(src_text + "\n\nThe primary endpoint was objective response rate.\n",
                   encoding="utf-8")
    man = tmp_path / "m.yaml"
    man.write_text(yaml.safe_dump({"documents": [{"doc_id": "R09-ADDED-300", "tier": "SYNTHETIC", "local_path": str(src)}]}), encoding="utf-8")
    tr = {"P001": tgt_text, "P002": "主要终点为客观缓解率。"}
    cfg = LocalModelConfig(model="mock-r09", base_url="offline://mock", quant="MOCK", profile_name="mock-r09")
    s = run_three_arm_ablation(man, GLOSSARY, cfg, tmp_path / "out", repo_root=ROOT, n_boot=50, mock_fn=lambda seg, t: tr[seg.seg_id])
    ledger = json.loads((Path(s["run_dir"]) / "arm3_release_ledger.json").read_text(encoding="utf-8"))
    doc = ledger["ledger"][0]
    assert doc["pending_review"] == ["P001"] and "P001" not in doc["released"] and doc["released"] == ["P002"]
    assert doc["hold_reasons"]["P001"] == ["NUMERIC_ADDED"]
    t = ledger["totals"]
    assert t == {"segments": 2, "released": 1, "pending_review": 1, "quarantined": 0, "failed": 0, "documents": 1, "failed_documents": 0}


# ------------------------------------------------------------------ R02 / R08 synthetic locks
def _synthetic_registry(tmp: Path) -> tuple[Path, Path]:
    (tmp / "docs").mkdir()
    texts = {"HX-1": "Holdout paragraph one.", "HX-2": "Holdout paragraph two."}
    docs = []
    for did, t in texts.items():
        p = tmp / "docs" / f"{did}.txt"
        p.write_text(t, encoding="utf-8")
        docs.append({"doc_id": did, "local_path": f"docs/{did}.txt", "source_doc_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    man = tmp / "holdout.yaml"
    man.write_text(yaml.safe_dump({"split_name": "synthetic_holdout", "documents": docs}), encoding="utf-8")
    lock = {"locks": [{"set_name": "SYNTH_HOLDOUT", "split_manifest": "holdout.yaml",
                       "split_manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
                       "documents": [{"doc_id": d["doc_id"], "source_doc_sha256": d["source_doc_sha256"]} for d in docs]}]}
    lf = tmp / "lock.json"
    lf.write_text(json.dumps(lock), encoding="utf-8")
    return man, lf


def test_r02_unauthorised_renamed_mismatch_and_authorised(tmp_path: Path) -> None:
    man, lf = _synthetic_registry(tmp_path)
    reg = load_registry(tmp_path, ("lock.json",))
    # 1. unauthorised -> refused
    with pytest.raises(ProtectedSplitError):
        guard_manifest(man, tmp_path, None, registry=reg)
    # 2. renamed copy (same bytes, different name) -> still recognised and refused
    renamed = tmp_path / "innocent_name.yaml"
    shutil.copy(man, renamed)
    dec = classify_manifest(renamed, tmp_path, reg)
    assert dec.protected and any("renamed or copied" in r for r in dec.reasons)
    with pytest.raises(ProtectedSplitError):
        guard_manifest(renamed, tmp_path, None, registry=reg)
    # 2b. edited subset under a new name (different hash) -> recognised by doc_id / source path
    subset = tmp_path / "subset.yaml"
    subset.write_text(yaml.safe_dump({"documents": [yaml.safe_load(man.read_text(encoding="utf-8"))["documents"][0]]}), encoding="utf-8")
    assert classify_manifest(subset, tmp_path, reg).protected
    # 3. authorised but the wrong set name / no reason -> refused
    with pytest.raises(ProtectedSplitError):
        guard_manifest(man, tmp_path, AccessGrant(("OTHER_SET",), "final eval"), registry=reg)
    with pytest.raises(ProtectedSplitError):
        guard_manifest(man, tmp_path, AccessGrant(("SYNTH_HOLDOUT",), "  "), registry=reg)
    # 4. authorised -> lock verified, access logged
    log = tmp_path / "access.log"
    dec = guard_manifest(man, tmp_path, AccessGrant(("SYNTH_HOLDOUT",), "pre-registered final evaluation"), registry=reg, log_path=log)
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert dec.matched_sets == ["SYNTH_HOLDOUT"] and entry["sets"] == ["SYNTH_HOLDOUT"] and entry["reason"]
    # 5. a source file changed after locking -> authorised run refused (source hash mismatch)
    (tmp_path / "docs" / "HX-1.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ProtectedSplitError, match="source hash mismatch"):
        guard_manifest(man, tmp_path, AccessGrant(("SYNTH_HOLDOUT",), "final"), registry=reg, log_path=log)
    # 6. the registered manifest itself edited -> LOCK_MISMATCH even with a grant
    man.write_text(man.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(ProtectedSplitError, match="LOCK_MISMATCH"):
        guard_manifest(man, tmp_path, AccessGrant(("SYNTH_HOLDOUT",), "final"), registry=reg, log_path=log)


def test_r02_batch_refuses_before_reading_any_source(tmp_path: Path) -> None:
    from biotrans_audit.batch import run_batch
    man, _lf = _synthetic_registry(tmp_path)
    for p in (tmp_path / "docs").glob("*.txt"):  # if the guard read the texts, a missing file would surface as PROCESSING_FAIL
        p.unlink()
    called = []
    with pytest.raises(ProtectedSplitError):
        run_batch(man, GLOSSARY, LocalModelConfig(model="mock"), tmp_path / "out", repo_root=tmp_path,
                  mock_fn=lambda s, t: called.append(1) or "", lock_files=("lock.json",))
    assert not called and not (tmp_path / "out").exists()


def test_r02_real_holdout_set_a_set_is_protected_metadata_only(tmp_path: Path) -> None:
    """Uses only the real lock file and the manifest bytes / metadata; no HOLDOUT_SET_A source text is opened."""
    man = ROOT / "corpus/splits/holdout_set_a.yaml"
    lock = json.loads((ROOT / "corpus/splits/holdout_set_a_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(man.read_bytes()).hexdigest() == lock["locks"][0]["split_manifest_sha256"]
    dec = classify_manifest(man, ROOT)
    assert dec.protected and "HOLDOUT_SET_A" in dec.matched_sets and not dec.lock_mismatch
    with pytest.raises(ProtectedSplitError):
        guard_manifest(man, ROOT)
    renamed = tmp_path / "my_dev_set.yaml"
    shutil.copy(man, renamed)
    with pytest.raises(ProtectedSplitError):
        guard_manifest(renamed, ROOT)
    # legacy v1 locks are still enforced
    assert "test_2026_h1" in classify_manifest(ROOT / "corpus/splits/test_2026_h1.yaml", ROOT).matched_sets


# ------------------------------------------------------------------ R08 exit codes
def _batch_cli(tmp_path: Path, docs: list[dict]) -> tuple[int, dict]:
    from biotrans_audit import batch
    man = tmp_path / "m.yaml"
    man.write_text(yaml.safe_dump({"documents": docs}), encoding="utf-8")
    out = tmp_path / "out"
    code = batch.main(["--manifest", str(man), "--profile", "index-translate-9b", "--profiles-file", str(ROOT / "models/profiles.yaml"),
                       "--glossary", str(GLOSSARY), "--output-dir", str(out)])
    summ = json.loads(next(out.glob("*_batch_summary.json")).read_text(encoding="utf-8"))
    return code, summ


def test_r08_all_failed_exits_2_with_reasons(tmp_path: Path) -> None:
    code, summ = _batch_cli(tmp_path, [{"doc_id": "MISSING-1", "tier": "SYNTH", "local_path": str(tmp_path / "nope.txt")}])
    assert code == 2 and summ["exit_code"] == 2
    assert summ["failures"][0]["doc_id"] == "MISSING-1" and "FileNotFoundError" in summ["failures"][0]["reason"]


def test_r08_partial_failure_exits_2_and_success_exits_0(tmp_path: Path, monkeypatch) -> None:
    from biotrans_audit import batch
    ok_src = tmp_path / "ok.txt"
    ok_src.write_text("Patients were enrolled.", encoding="utf-8")
    monkeypatch.setattr(batch, "translate_single_segment", lambda seg, terms, cfg, mock_fn=None: ("患者入组。", ""))
    code, summ = _batch_cli(tmp_path, [{"doc_id": "OK-1", "tier": "SYNTH", "local_path": str(ok_src)},
                                       {"doc_id": "MISSING-2", "tier": "SYNTH", "local_path": str(tmp_path / "nope.txt")}])
    assert code == 2 and summ["by_status"].get("PROCESSING_FAIL") == 1 and [f["doc_id"] for f in summ["failures"]] == ["MISSING-2"]
    clean = tmp_path / "clean"
    clean.mkdir()
    code_ok, summ_ok = _batch_cli(clean, [{"doc_id": "OK-1", "tier": "SYNTH", "local_path": str(ok_src)}])
    assert code_ok == 0 and summ_ok["failures"] == []

"""Stage A3 tests: Gate v0.3 disambiguation (TRAP-004/013, substring self-collision) & regulatory caveats (TRAP-005/007/008/009)."""

from __future__ import annotations

from pathlib import Path

from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import SEVERITY_HARD_FAIL, run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_V03 = ROOT / "glossary" / "core_v0.3.yaml"
SMOKE_DOC = ROOT / "corpus" / "seeds" / "smoke_phase3_sample.txt"


def _prov() -> ProvenanceBundle:
    return ProvenanceBundle.build(SMOKE_DOC, GLOSSARY_V03, {"model": "gate-v3-test", "quant": "MOCK"})


def test_trap004_breast_cancer_hr_pr_no_false_positive_in_gate() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [
        Segment(
            "P001",
            "Randomization was stratified by hormone receptor (HR) status (ER and/or PgR positive vs ER and PR negative).",
        )
    ]
    aligned = verify_alignment(
        segs,
        {"P001": "按激素受体（HR）状态进行分层随机（ER和/或孕激素受体PgR阳性 vs ER和PR阴性）。"},
    )
    report = run_audit_gate(aligned, terms, _prov())
    assert report.status == "PASS"
    assert report.hard_fail_count == 0
    assert report.warn_count == 0


def test_trap013_compound_treatment_related_teae_no_false_positive() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "96% of patients had treatment-related treatment-emergent adverse events.")]
    aligned = verify_alignment(
        segs,
        {"P001": "96%的患者发生了治疗相关的治疗期间出现的不良事件（即治疗相关不良事件中属于TEAE的部分）。"},
    )
    report = run_audit_gate(aligned, terms, _prov())
    assert report.hard_fail_count == 0


def test_subhazard_ratio_substring_self_collision_prevented() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "The subdistribution hazard ratio was 0.72.")]
    good = verify_alignment(segs, {"P001": "亚分布风险比为0.72。"})
    assert run_audit_gate(good, terms, _prov()).hard_fail_count == 0

    bad = verify_alignment(segs, {"P001": "风险比为0.72。"})
    bad_rep = run_audit_gate(bad, terms, _prov())
    assert bad_rep.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "GLOSSARY_FORBIDDEN_MAPPING" for f in bad_rep.segments[0].findings)


def test_trap005_superiority_not_demonstrated_caught() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "Non-inferiority was shown, but superiority to warfarin was not demonstrated.")]
    bad = verify_alignment(segs, {"P001": "已证明非劣效，且对华法林的优效已证实。"})
    rep = run_audit_gate(bad, terms, _prov())
    assert rep.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_SUPERIORITY_NOT_SHOWN" for f in rep.segments[0].findings)


def test_trap007_not_formally_tested_conflation_caught() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "Overall survival (OS) was not formally tested for statistical significance.")]
    bad = verify_alignment(segs, {"P001": "总生存期（OS）无统计学显著性。"})
    rep = run_audit_gate(bad, terms, _prov())
    assert rep.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_NOT_FORMALLY_TESTED" for f in rep.segments[0].findings)

    good = verify_alignment(segs, {"P001": "总生存期（OS）未进行正式的统计学显著性检验。"})
    assert run_audit_gate(good, terms, _prov()).hard_fail_count == 0


def test_trap008_not_adjusted_for_multiplicity_caught() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "Not adjusted for multiplicity in PRIME.")]
    bad = verify_alignment(segs, {"P001": "在PRIME研究中具有显著疗效。"})
    rep = run_audit_gate(bad, terms, _prov())
    assert rep.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_MULTIPLICITY_UNADJUSTED" for f in rep.segments[0].findings)

    good = verify_alignment(segs, {"P001": "在PRIME研究中未经多重性校正。"})
    assert run_audit_gate(good, terms, _prov()).hard_fail_count == 0


def test_trap009_immature_os_mistranslated_as_negative_caught() -> None:
    terms = load_glossary(GLOSSARY_V03)
    segs = [Segment("P001", "At the time of analysis, overall survival data were immature.")]
    bad = verify_alignment(segs, {"P001": "分析时，总生存期数据为阴性。"})
    rep = run_audit_gate(bad, terms, _prov())
    assert rep.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_IMMATURE_DATA" for f in rep.segments[0].findings)

    good = verify_alignment(segs, {"P001": "分析时，总生存期数据尚不成熟。"})
    assert run_audit_gate(good, terms, _prov()).hard_fail_count == 0


def test_residual_pd_ligand_and_pk_sd_do_not_trigger_recist_terms() -> None:
    terms = load_glossary(GLOSSARY_V03)
    pd_ids = {t.id for t in terms if t.matches_source("Expression of PD-ligand 1 (PD-L1) was assessed.")}
    assert "END-011" not in pd_ids

    sd_ids = {t.id for t in terms if t.matches_source("The estimated variability was 0.07 SD and its SD was 0.22.")}
    assert "END-010" not in sd_ids


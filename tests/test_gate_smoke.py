"""Smoke and negative tests for alignment, deterministic gates, provenance, and HTML output."""

from __future__ import annotations

from pathlib import Path

import pytest

from biotrans_audit.aligner import AlignmentError, verify_alignment
from biotrans_audit.gate import SEVERITY_HARD_FAIL, run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.html_report import render_html_report
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment, segment_file

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_PATH = ROOT / "glossary" / "core_v0.1.yaml"
SMOKE_DOC_PATH = ROOT / "corpus" / "seeds" / "smoke_phase3_sample.txt"


def _dummy_provenance() -> ProvenanceBundle:
    return ProvenanceBundle.build(
        source_doc_path=SMOKE_DOC_PATH,
        glossary_path=GLOSSARY_PATH,
        model_runtime_config={"model": "test-model", "quant": "Q4_K_M", "seed": 42},
    )


def test_alignment_refuses_missing_segment() -> None:
    segs = [Segment("P001", "First."), Segment("P002", "Second.")]
    with pytest.raises(AlignmentError, match="missing target segments"):
        verify_alignment(segs, {"P001": "第一段。"})


def test_alignment_refuses_extra_or_empty_segment() -> None:
    segs = [Segment("P001", "First.")]
    with pytest.raises(AlignmentError, match="unexpected extra target segments"):
        verify_alignment(segs, {"P001": "第一段。", "P002": "多出来的。"})
    with pytest.raises(AlignmentError, match="empty target translations"):
        verify_alignment(segs, {"P001": "   "})


def test_numeric_mutation_triggers_hard_fail() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "BICR-assessed mPFS was 9.8 months (HR 0.68; 95% CI, 0.54-0.85; two-sided P=0.002).")]
    # Inject realistic silent error: 0.68 -> 0.86
    aligned = verify_alignment(
        segs,
        {"P001": "盲态独立中心审评评估的中位无进展生存期为9.8个月（风险比 0.86；95%置信区间 0.54-0.85；双侧 P=0.002）。"},
    )
    report = run_audit_gate(aligned, terms, _dummy_provenance())
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "NUMERIC_CONSERVATION" and "0.68" in f.message for f in report.segments[0].findings)


def test_dosing_unit_swap_triggers_hard_fail() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "Patients received 5.4 mg/kg Q3W.")]
    # Inject dangerous swap: mg/kg -> mg/m2
    aligned = verify_alignment(segs, {"P001": "患者每3周接受 5.4 mg/m2 给药。"})
    report = run_audit_gate(aligned, terms, _dummy_provenance())
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "DOSING_UNIT_CONSERVATION" and "mg/kg" in f.message for f in report.segments[0].findings)


def test_mapping_level_forbidden_catches_teae_mistranslation() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    # Source ONLY mentions TEAE (not TRAE)
    segs = [Segment("P001", "Grade 3 TEAE occurred in 46.2% of patients.")]
    aligned = verify_alignment(segs, {"P001": "46.2%的患者发生3级治疗相关不良事件。"})
    report = run_audit_gate(aligned, terms, _dummy_provenance())
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "GLOSSARY_FORBIDDEN_MAPPING" for f in report.segments[0].findings)


def test_mapping_level_anti_false_positive_when_teae_and_trae_cooccur() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    # Source legitimately discusses BOTH TEAE and TRAE
    segs = [Segment("P001", "TEAE occurred in 46.2% of patients, while TRAE occurred in 11.5%.")]
    aligned = verify_alignment(
        segs,
        {"P001": "46.2%的患者发生治疗期间出现的不良事件（TEAE），11.5%的患者发生治疗相关不良事件（TRAE）。"},
    )
    report = run_audit_gate(aligned, terms, _dummy_provenance())
    assert report.status == "PASS"
    assert report.hard_fail_count == 0


def test_regulatory_modal_shall_weakening_triggers_hard_fail() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "All protocol deviation records shall be archived in the eTMF within 14 days.")]
    aligned = verify_alignment(segs, {"P001": "所有方案偏离记录可以在14天内归档至电子临床试验主文件（eTMF）。"})
    report = run_audit_gate(aligned, terms, _dummy_provenance())
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "REGULATORY_MODAL_SHALL" for f in report.segments[0].findings)


def test_provenance_hashes_and_html_report() -> None:
    p1 = _dummy_provenance()
    p2 = _dummy_provenance()
    assert p1.source_doc_sha256 == p2.source_doc_sha256
    assert p1.glossary_sha256 == p2.glossary_sha256
    assert p1.model_runtime_sha256 == p2.model_runtime_sha256

    segs = segment_file(SMOKE_DOC_PATH)
    assert len(segs) == 4
    terms = load_glossary(GLOSSARY_PATH)
    aligned = verify_alignment(
        segs,
        {
            "P001": "在这项随机、双盲、3期临床研究（n=614）中，意向治疗（ITT）人群患者接受每3周（Q3W）5.4 mg/kg Demo-ADC-01或每3周（Q3W）75 mg/m2多西他赛。",
            "P002": "在期中分析中，盲态独立中心审评（BICR）评估的中位无进展生存期（mPFS）为9.8个月对比5.6个月（风险比HR 0.68；95%置信区间CI 0.54-0.85；双侧P=0.002）。客观缓解率（ORR）为52.4%对比21.3%。",
            "P003": "在安全性分析集（SAS）中，46.2%的患者发生3级及以上治疗期间出现的不良事件（TEAE），11.5%的患者发生导致停药的治疗相关不良事件（TRAE）。未观察到新的严重不良事件（SAE）。",
            "P004": "所有方案偏离（protocol deviation）记录应当在核查后14天内归档至电子临床试验主文件（eTMF）。",
        },
    )
    report = run_audit_gate(aligned, terms, p1)
    assert report.status == "PASS"
    html_out = render_html_report(report)
    assert p1.source_doc_sha256 in html_out
    assert p1.glossary_sha256 in html_out
    assert p1.model_runtime_sha256 in html_out

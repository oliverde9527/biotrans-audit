"""Gate v0.5.4: a forbidden rendering that only begins inside the correct one is no mistake (新辅助 + 治疗 is not 辅助治疗).  Made-up sentences."""
from pathlib import Path

import pytest

from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import _outside_correct, run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment

ROOT = Path(__file__).resolve().parents[1]
G = str(ROOT / "glossary/core_v0.5.yaml")
TERMS = load_glossary(G)


def rules(en: str, zh: str) -> set:
    r = run_audit_gate(verify_alignment([Segment("P001", en)], {"P001": zh}), TERMS, ProvenanceBundle.build(G, G, {"model": "none"}))
    return {(f.severity, f.rule) for s in r.segments for f in s.findings if f.rule.startswith("GLOSSARY")}


@pytest.mark.parametrize("en, zh", [
    ("Neoadjuvant therapy was given for 12 weeks.", "给予新辅助治疗12周。"),
    ("In this neoadjuvant trial, 60 patients were enrolled.", "在这项新辅助治疗试验中，入组了60例患者。"),
    ("Neoadjuvant chemotherapy was followed by surgery.", "新辅助化疗后行手术。"),
    ("Neoadjuvant and adjuvant treatment were both allowed.", "新辅助治疗和辅助治疗均允许。"),
])
def test_correct_rendering_is_quiet(en, zh):
    assert not rules(en, zh)


@pytest.mark.parametrize("zh", ["给予辅助治疗12周。", "给予术后辅助治疗12周。", "给予新辅助治疗，即辅助治疗12周。", "辅助治疗（新辅助）给予12周。"])
def test_real_mistake_is_still_severe(zh):
    assert ("HARD_FAIL", "GLOSSARY_FORBIDDEN_MAPPING") in rules("Neoadjuvant therapy was given for 12 weeks.", zh)


@pytest.mark.parametrize("bad, tgt, correct, wrong", [
    ("辅助治疗", "新辅助治疗", ("新辅助",), False), ("辅助治疗", "新辅助治疗与辅助治疗", ("新辅助",), True), ("辅助治疗", "辅助治疗新辅助", ("新辅助",), True),
    ("比值比", "风险比值比", ("风险比",), True),      # one shared character is no phrase
    ("辅助治疗", "辅助治疗", ("",), True), ("辅助治疗", "", ("新辅助",), False)])
def test_the_rule_itself(bad, tgt, correct, wrong):
    assert _outside_correct(bad, tgt, correct) is wrong


def test_only_these_terms_can_be_affected():
    """An overlap of two or more characters between the end of a correct rendering and the start of a forbidden one."""
    hit = {t.id for t in TERMS if t.is_gate_enforced for f in t.zh_forbidden for p in (t.zh_preferred, *t.zh_accepted)
           for k in range(2, min(len(p), len(f))) if p[-k:] == f[:k] and f not in p}
    assert hit == {"STAT-025", "SAFE-009"}

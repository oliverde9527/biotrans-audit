"""Card s6-gate-v052: gate v0.5.2 candidate (v0.5.1 = card s6-gate-v051, v0.5 = Git ff11c66, v0.4 = Git bea6b91).

1. COMPARATOR_LOST negation scope, by sentence class. For each class: positive (an equivalent rendering passes),
   negative (a lost / reversed direction is still HARD_FAIL) and false-positive (look-alike that must stay silent).
     A  negator + upper-bound word comparator: no more than / not exceeding / did not exceed / none of ... exceeded
     B  negator + lower-bound word comparator: no fewer than / not less than / not below
     C  negator scope over a symbol comparator ends at a conjunction / relative word, never covers a P-value
     D  Chinese fused negated comparators (未超过 / 不得低于) read as one bound
2. Companion words match regular English plurals (-s, -es, -ies); END-038 accepts a bare investigator(s).
3. Numbers inside spelled-out biomarker names (HER2, PD-L1 family) are normalised for numeric conservation.

All sentences are synthetic, written for this test in varied wording (no corpus text, not the S6 sample sentences).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import run_audit_gate
from biotrans_audit.glossary import GlossaryTerm, load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment

ROOT = Path(__file__).resolve().parents[1]
V04 = ROOT / "glossary" / "core_v0.4.yaml"
PROV = ProvenanceBundle.build(source_doc_path=V04, glossary_path=V04, model_runtime_config={"model": "test-v052"})
CMP = "COMPARATOR_LOST"


def _seg(src: str, tgt: str, terms=()):
    return run_audit_gate(verify_alignment([Segment("P001", src)], {"P001": tgt}), list(terms), PROV).segments[0]


def _hits(src: str, tgt: str, rule: str, terms=()):
    return [f for f in _seg(src, tgt, terms).findings if f.rule == rule]


def _hard(src, tgt, rule=CMP):
    hits = _hits(src, tgt, rule)
    return bool(hits) and all(h.severity == "HARD_FAIL" for h in hits)


# ------------------------------------------------------------------ A: negator + upper-bound word comparator
A_SRC = [
    "Enrolled patients had received no more than 2 prior regimens.",
    "The daily dose, not exceeding 10 mg, was titrated weekly.",
    "None of the participants exceeded 3 missed doses during the study.",
    "Total exposure did not exceed 12 cycles in any cohort.",
]
A_GOOD = [
    "入组患者既往接受的治疗方案不超过2种。",
    "每日剂量最多10 mg，每周调整。",
    "研究期间所有受试者漏服均未超过3次。",
    "各队列的总暴露均在12个周期以内。",
]
A_BAD = [
    "入组患者既往接受过超过2种治疗方案。",
    "每日剂量>10 mg，每周调整。",
    "研究期间所有受试者漏服均超过3次。",
    "各队列的总暴露为12个周期以上。",
]


@pytest.mark.parametrize("src,tgt", list(zip(A_SRC, A_GOOD)))
def test_a_negated_upper_word_equivalent_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


@pytest.mark.parametrize("src,tgt", list(zip(A_SRC, A_BAD)))
def test_a_negated_upper_word_reversed_hard_fails(src, tgt):
    assert _hard(src, tgt)


@pytest.mark.parametrize("src,tgt", [
    # plain (un-negated) word comparators are outside this rule
    ("Patients had more than 2 prior regimens.", "患者既往接受过2种方案。"),
    ("Exposure exceeded 12 cycles in one cohort.", "一个队列暴露达12个周期。"),
    # 'over' after a negator in a time phrase is not a bound ('no change over 12 weeks')
    ("There was no change over 12 weeks.", "12周内无变化。"),
])
def test_a_false_positive_guard(src, tgt):
    assert _hits(src, tgt, CMP) == []


# ------------------------------------------------------------------ B: negator + lower-bound word comparator
B_SRC = [
    "Participants completed no fewer than 4 cycles of induction.",
    "Creatinine clearance was not below 60 mL/min at screening.",
    "A washout of not less than 14 days was required.",
]
B_GOOD = [
    "受试者完成了至少4个周期的诱导治疗。",
    "筛选时肌酐清除率不低于60 mL/min。",
    "要求洗脱期14天及以上。",
]
B_BAD = [
    "受试者完成了少于4个周期的诱导治疗。",
    "筛选时肌酐清除率低于60 mL/min。",
    "要求洗脱期在14天以内。",
]


@pytest.mark.parametrize("src,tgt", list(zip(B_SRC, B_GOOD)))
def test_b_negated_lower_word_equivalent_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


@pytest.mark.parametrize("src,tgt", list(zip(B_SRC, B_BAD)))
def test_b_negated_lower_word_reversed_hard_fails(src, tgt):
    assert _hard(src, tgt)


@pytest.mark.parametrize("src,tgt", [
    ("Fewer than 5 patients withdrew.", "5例患者退出。"),                       # un-negated: not bound here
    ("The rate was not lower in the elderly; 30 patients were 65 or older.", "老年人中该比率并不更低；30例患者年满65岁。"),
])
def test_b_false_positive_guard(src, tgt):
    assert _hits(src, tgt, CMP) == []


# ------------------------------------------------------------------ C: scope of a negator over a symbol comparator
@pytest.mark.parametrize("src,tgt", [
    # conjunction ends the negator's scope: the ECOG bound is a plain '>1'
    ("Patients with no prior therapy and ECOG >1 were excluded.", "既往未接受治疗且ECOG>1的患者被排除。"),
    ("Subjects without anemia who had a score >3 were enrolled.", "无贫血且评分大于3的受试者入组。"),
    # a P-value threshold is a statistic, never negated by 'not significant'
    ("The difference was not significant at P >0.05.", "差异在P>0.05时无统计学意义。"),
    ("Mortality did not differ, P >0.2 by log-rank.", "死亡率无差异，对数秩检验P>0.2。"),
])
def test_c_scope_boundary_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


@pytest.mark.parametrize("src,tgt", [
    ("Patients with no prior therapy and ECOG >1 were excluded.", "既往未接受治疗且ECOG≤1的患者被排除。"),
    ("The difference was not significant at P >0.05.", "差异在P<0.05时无统计学意义。"),
    # inside scope the negator still flips (v0.5.1 behaviour kept): 'no nodule >2 cm' rendered as '>2 cm'
    ("Imaging showed no nodule >2 cm in either lung.", "影像显示双肺有结节>2 cm。"),
])
def test_c_real_loss_still_hard_fails(src, tgt):
    assert _hard(src, tgt)


@pytest.mark.parametrize("src,tgt", [
    ("Imaging showed no nodule >2 cm in either lung.", "影像显示双肺结节均不超过2 cm。"),
    ("Neither arm had a median delay >7 days.", "两组的中位延迟均未超过7天。"),
])
def test_c_in_scope_negation_equivalent_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


# ------------------------------------------------------------------ D: Chinese fused negated comparators
@pytest.mark.parametrize("src,tgt", [
    ("Infusion time was ≤30 minutes.", "输注时间不得超过30分钟。"),
    ("Hemoglobin had to be ≥9 g/dL.", "血红蛋白不得低于9 g/dL。"),
    ("Body weight stayed ≤5% above baseline.", "体重较基线增加均未超过5%。"),
])
def test_d_fused_negated_comparator_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


@pytest.mark.parametrize("src,tgt", [
    ("Age was ≥60 years.", "年龄未超过60岁。"),
    ("Infusion time was >30 minutes.", "输注时间未超过30分钟。"),
])
def test_d_fused_negated_comparator_reversal_hard_fails(src, tgt):
    assert _hard(src, tgt)


@pytest.mark.parametrize("src,tgt", [
    ("Infusion time was >30 minutes.", "输注时间超过30分钟。"),       # bare comparator still read as upward
    ("Age was <18 years.", "年龄未满18岁。"),                         # existing '未满' reading unchanged
])
def test_d_false_positive_guard(src, tgt):
    assert _hits(src, tgt, CMP) == []


# ------------------------------------------------------------------ 2. plural companions, END-038 investigator
def _term(comp):
    return GlossaryTerm(id="T-1", en="objective response", en_aliases=(), zh_preferred="客观缓解", zh_forbidden=("缓解",),
                        companion_en=tuple(comp), domain=("x",), source="test")


@pytest.mark.parametrize("comp,src", [
    ("assessment", "Two independent assessments of objective response were made."),
    ("biopsy", "Objective response was confirmed by repeat biopsies."),
    ("BICR", "Objective response per two BICRs was recorded."),
    ("patch", "Objective response under nicotine patches was rare."),
])
def test_companion_matches_regular_plural(comp, src):
    assert _term([comp]).has_companion_in_source(src)


@pytest.mark.parametrize("comp,src", [
    ("assessment", "Objective response was reassessmentally noted."),   # no plural ending, word continues
    ("biopsy", "Objective response after biopsying was noted."),
])
def test_companion_plural_does_not_overmatch(comp, src):
    assert not _term([comp]).has_companion_in_source(src)


@pytest.fixture(scope="module")
def v04_terms():
    return load_glossary(V04)


@pytest.mark.parametrize("src", [
    "Response was assessed by BIRC and by the investigators.",
    "Progression per BIRC was compared with progression per investigator.",
])
def test_end038_bare_investigator_is_companion(v04_terms, src):
    tgt = "盲态独立审查委员会评估与研究者评估结果相比较。"
    assert not [f for f in _seg(src, tgt, v04_terms).findings
                if f.rule == "GLOSSARY_FORBIDDEN_MAPPING" and "END-038" in f.evidence]


@pytest.mark.parametrize("src", [
    "Progression-free survival was assessed by BIRC.",
    "Response per BIRC was 41%; investigational treatment was well tolerated.",   # 'investigational' is not it
])
def test_end038_forbidden_still_caught_without_investigator(v04_terms, src):
    tgt = "无进展生存期由研究者评估。" if "41" not in src else "研究者评估的缓解率为41%；试验性治疗耐受良好。"
    assert [f for f in _seg(src, tgt, v04_terms).findings
            if f.rule == "GLOSSARY_FORBIDDEN_MAPPING" and "END-038" in f.evidence]


# ------------------------------------------------------------------ 3. biomarker-name numbers
NUM_RULES = ("NUMERIC_CONSERVATION", "NUMERIC_ADDED", "NUMERIC_ADDED_MINOR")


def _num_findings(src, tgt):
    return [f for f in _seg(src, tgt).findings if f.rule in NUM_RULES]


@pytest.mark.parametrize("src,tgt", [
    ("Tumors were human epidermal growth factor receptor 2-positive in 45% of cases.", "45%的肿瘤为HER2阳性。"),
    ("HER2-low disease was present in 30% of patients.", "30%的患者为人表皮生长因子受体2低表达。"),
    ("Programmed death-ligand 1 expression was ≥1% in 60% of samples.", "60%的样本PD-L1表达≥1%。"),
    ("PD-1 inhibitors were given to 12 patients.", "12例患者接受了程序性死亡受体-1抑制剂。"),
    ("Cytotoxic T-lymphocyte-associated antigen 4 blockade was added in 8 patients.", "8例患者加用了CTLA-4阻断。"),
])
def test_biomarker_name_numbers_normalised(src, tgt):
    assert _num_findings(src, tgt) == []


@pytest.mark.parametrize("src,tgt", [
    # a real value next to the biomarker is still conserved
    ("HER2-positive disease was seen in 45% of patients.", "HER2阳性疾病见于54%的患者。"),
    ("Programmed death-ligand 1 was positive in 2 of 9 samples.", "PD-L1在9份样本中阳性。"),
])
def test_biomarker_adjacent_values_still_checked(src, tgt):
    assert [f for f in _num_findings(src, tgt) if f.severity == "HARD_FAIL"]


# ------------------------------------------------------------------ 4. rescore script: four versions, same-sample caveat
def _rescore_mod():
    spec = importlib.util.spec_from_file_location("s6_gate_rescore_v052", ROOT / "scripts" / "s6_gate_rescore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rescore_four_versions_and_snapshot_fingerprint():
    import hashlib
    mod = _rescore_mod()
    assert [v for v, _ in mod.VERSIONS_V052] == ["v0.4", "v0.5", "v0.5.1", "v0.5.2"]
    assert dict(mod.VERSIONS_V052)["v0.4"] == "bea6b91" and dict(mod.VERSIONS_V052)["v0.5"] == "ff11c66"
    assert dict(mod.VERSIONS_V052)["v0.5.2"] is None
    assert hashlib.sha256(mod.V051_SNAPSHOT.read_bytes()).hexdigest() == mod.V051_GATE_SHA256
    pairs = mod.VERSION_SETS["v052"][2]
    assert ("v0.5.1", "v0.5.2") in pairs and ("v0.4", "v0.5.2") in pairs
    assert "不能当作修复有效的独立证据" in mod.SAME_SAMPLE_NOTE


def test_rescore_legacy_set_refuses_on_v052_tree():
    mod = _rescore_mod()
    with pytest.raises(SystemExit):
        mod.main(["--version-set", "v051", "--out", "outputs/dev_runs/s6_gate_v052/_never.json"])
    assert not (ROOT / "outputs/dev_runs/s6_gate_v052/_never.json").exists()

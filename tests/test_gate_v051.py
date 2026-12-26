"""Card s6-gate-v051: gate v0.5.1 candidate (v0.5 = Git ff11c66, v0.4 = Git bea6b91).

Three rules Carbon recommended that v0.5 left out, each with positive (correct translation passes), negative
(wrong translation is caught) and false-positive (rule must stay silent) examples:
  CI_LEVEL_LOST (R-B1-02, HARD_FAIL), TEST_SIDEDNESS_LOST (R-B1-03 as read by Carbon; flipped HARD_FAIL,
  dropped WARN), CROSSOVER_ARM_AS_PLACEBO (B3R1-R-02, WARN).
All examples are synthetic sentences written for this test, modelled on the S4 candidates' described patterns
(no corpus text).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import V05_HARD_RULES, V051_RULES, run_audit_gate
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment

ROOT = Path(__file__).resolve().parents[1]
V04 = ROOT / "glossary" / "core_v0.4.yaml"
PROV = ProvenanceBundle.build(source_doc_path=V04, glossary_path=V04, model_runtime_config={"model": "test-v051"})


def _seg(src: str, tgt: str):
    return run_audit_gate(verify_alignment([Segment("P001", src)], {"P001": tgt}), [], PROV).segments[0]


def _hits(src: str, tgt: str, rule: str):
    return [f for f in _seg(src, tgt).findings if f.rule == rule]


# ------------------------------------------------------------------ CI_LEVEL_LOST (R-B1-02)
CI = "CI_LEVEL_LOST"


@pytest.mark.parametrize("src,tgt", [
    ("The hazard ratio was 0.81 (97.5% CI, 0.66 to 0.99).", "风险比为0.81（97.5% CI：0.66至0.99）。"),
    ("Overall survival HR 0.77 (95.34% CI 0.62-0.95).", "总生存期HR为0.77（95.34%置信区间：0.62-0.95）。"),
    ("Difference 4.1 points (99% confidence interval, 1.2 to 7.0).", "差异为4.1分（99%的置信区间为1.2至7.0）。"),
])
def test_ci_level_kept_passes(src, tgt):
    assert _hits(src, tgt, CI) == []


@pytest.mark.parametrize("src,tgt,mode", [
    ("The hazard ratio was 0.81 (97.5% CI, 0.66 to 0.99).", "风险比为0.81（95% CI：0.66至0.99）。", "rewritten_to_95"),
    ("Overall survival HR 0.77 (95.34% CI 0.62-0.95).", "总生存期HR为0.77（95%置信区间：0.62-0.95）。", "rewritten_to_95"),
    ("Difference 4.1 points (99% confidence interval, 1.2 to 7.0).", "差异为4.1分（置信区间为1.2至7.0）。", "level_lost"),
])
def test_ci_level_lost_hard_fails(src, tgt, mode):
    h = _hits(src, tgt, CI)
    assert h and h[0].severity == "HARD_FAIL" and f"mode={mode}" in h[0].evidence


def test_ci_level_relabelled_although_number_survives_elsewhere():
    # 99 also appears as a patient count, so the generic number check has nothing to report; the level on the
    # interval is still relabelled 95%.
    src = "Among 99 patients, the HR was 0.70 (99% CI 0.50 to 0.98)."
    tgt = "99例患者中，HR为0.70（95% CI：0.50至0.98）。"
    h = _hits(src, tgt, CI)
    assert h and h[0].severity == "HARD_FAIL"


@pytest.mark.parametrize("src,tgt", [
    ("Median PFS was 7.2 months (95% CI 5.6 to 8.4).", "中位PFS为7.2个月（95% CI：5.6至8.4）。"),  # 95% only
    ("Response occurred in 99% of patients.", "99%的患者出现缓解。"),                               # not an interval
    ("ORR was 97.5% in cohort A.", "队列A的ORR为97.5%。"),
])
def test_ci_level_false_positive_silent(src, tgt):
    assert _hits(src, tgt, CI) == []


# ------------------------------------------------------------------ TEST_SIDEDNESS_LOST (R-B1-03, Carbon)
SD = "TEST_SIDEDNESS_LOST"


@pytest.mark.parametrize("src,tgt", [
    ("The one-sided P value was 0.012.", "单侧P值为0.012。"),
    ("Superiority was tested at a two-sided alpha of 0.05.", "按双侧α 0.05检验优效性。"),
    ("One-sided p=0.0021 for the comparison.", "该比较的单侧检验P=0.0021。"),
])
def test_sidedness_kept_passes(src, tgt):
    assert _hits(src, tgt, SD) == []


def test_sidedness_flipped_hard_fails():
    h = _hits("The one-sided P value was 0.012.", "双侧P值为0.012。", SD)
    assert h and h[0].severity == "HARD_FAIL" and "mode=flipped" in h[0].evidence
    h = _hits("Superiority was tested at a two-sided alpha of 0.05.", "按单侧α 0.05检验优效性。", SD)
    assert h and h[0].severity == "HARD_FAIL"


def test_sidedness_dropped_warns_for_review():
    h = _hits("One-sided p=0.0021 for the comparison.", "该比较的P=0.0021。", SD)
    assert h and h[0].severity == "WARN" and h[0].requires_review and "mode=dropped" in h[0].evidence


@pytest.mark.parametrize("src,tgt", [
    ("Bilateral breast cancer was excluded; P=0.03.", "排除双侧乳腺癌；P=0.03。"),        # no sidedness in source
    ("The difference was significant (P=0.004).", "差异显著（P=0.004）。"),
])
def test_sidedness_false_positive_silent(src, tgt):
    assert _hits(src, tgt, SD) == []


def test_sidedness_anatomical_bilateral_is_not_a_flip():
    # source one-sided, translation drops it but mentions 双侧 anatomically: WARN (dropped), never HARD_FAIL
    h = _hits("In patients with bilateral disease, the one-sided P value was 0.02.", "双侧病变患者中，P值为0.02。", SD)
    assert h and all(f.severity == "WARN" for f in h)


# ------------------------------------------------------------------ CROSSOVER_ARM_AS_PLACEBO (B3R1-R-02)
XO = "CROSSOVER_ARM_AS_PLACEBO"


@pytest.mark.parametrize("src,tgt", [
    ("Placebo to Belimumab 10 mg/kg (OL Phase): response 18.8%.", "安慰剂转贝利尤单抗10 mg/kg组（开放期）：应答率18.8%。"),
    ("Open-Label - Placebo SC to Belimumab 200 mg SC", "开放期-安慰剂皮下注射换用贝利尤单抗200 mg皮下注射"),
    ("Patients in the placebo arm could cross over at progression.", "安慰剂组患者在进展时可交叉接受试验药。"),
])
def test_crossover_kept_passes(src, tgt):
    assert _hits(src, tgt, XO) == []


@pytest.mark.parametrize("src,tgt", [
    ("Placebo to Belimumab 10 mg/kg (OL Phase): response 18.8%.", "安慰剂组10 mg/kg（开放期）：应答率18.8%。"),
    ("Open-Label - Placebo SC to Belimumab 200 mg SC", "开放期-安慰剂皮下注射组200 mg"),
    ("Patients in the placebo arm could cross over at progression.", "安慰剂组患者在进展时可接受试验药。"),
])
def test_crossover_lost_warns_for_review(src, tgt):
    h = _hits(src, tgt, XO)
    assert h and h[0].severity == "WARN" and h[0].requires_review


@pytest.mark.parametrize("src,tgt", [
    ("Placebo (DB Phase): response 41.6%.", "安慰剂组（双盲期）：应答率41.6%。"),
    ("Placebo + chemotherapy was the control arm.", "安慰剂联合化疗为对照组。"),
    ("The addition of placebo to standard therapy was well tolerated.", "在标准治疗基础上加用安慰剂耐受良好。"),
    ("Patients were randomized 2:1 to drug or placebo.", "患者按2:1随机接受试验药或安慰剂。"),
])
def test_crossover_false_positive_silent(src, tgt):
    assert _hits(src, tgt, XO) == []


# ------------------------------------------------------------------ registry, no relaxation, rescore script
def test_v051_registry_and_v05_rules_unchanged():
    assert set(V051_RULES) == {CI, SD, XO}
    assert V05_HARD_RULES == ("COMPARATOR_LOST", "EVENT_COUNT_AS_PERSONS", "VALUE_NOT_REACHED_LOST",
                              "RATE_DENOMINATOR_LOST")


def test_v051_rules_only_add_findings():
    # a pair already caught by v0.5 stays caught with the same rules (v0.5.1 only adds checks)
    seg = _seg("Patients weighing < 30 kg received 10 mg/kg (97.5% CI 0.6 to 0.9).",
               "体重30 kg的患者接受10 mg/kg（95% CI：0.6至0.9）。")
    rules = {f.rule for f in seg.findings}
    assert {"COMPARATOR_LOST", CI} <= rules and seg.status == "HARD_FAIL"


def _rescore_mod():
    spec = importlib.util.spec_from_file_location("s6_gate_rescore", ROOT / "scripts" / "s6_gate_rescore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rescore_script_versions_sources_and_overlap():
    mod = _rescore_mod()
    assert [v for v, _ in mod.VERSIONS] == ["v0.4", "v0.5", "v0.5.1"]
    assert dict(mod.VERSIONS) == {"v0.4": "bea6b91", "v0.5": "ff11c66", "v0.5.1": None}
    assert list(mod.RULE_SOURCES) == mod.NEW_RULES == sorted(V051_RULES, key=mod.NEW_RULES.index)
    for info in mod.RULE_SOURCES.values():
        for rel in info["families"].values():
            assert (ROOT / rel).is_file()
    ov = mod.sample_overlap()
    # the sidedness rule was motivated by an S6 sample document: alerts there cannot prove the rule works
    assert ov["per_rule"][SD]["overlap"] and "CN500-TISL-RATIONALE306" in ov["per_rule"][SD]["overlapping_sample_docs"]
    for rule in (CI, XO):
        fams = ov["per_rule"][rule]["families"].values()
        assert all(not f["overlap_by_registration"] for f in fams)


def test_rescore_refuses_protected_or_shell_out():
    mod = _rescore_mod()
    for bad in (".shell/x.json", "corpus/seeds/HOLDOUT_SET_A/x.json"):
        with pytest.raises(SystemExit):
            mod._rel_arg(bad)


# ------------------------------------------------------------------ COMPARATOR_LOST negation binding (review P0)
# Synthetic sentences in the same class as the S6 night-run escape: a negator scoping a comparison
# ('no subscore >1' = every subscore <=1) must be kept; a translation dropping it reverses the criterion.
CMP = "COMPARATOR_LOST"

NEG_SRC = [
    "Response was defined as a total score of ≤3 and no item score >1 on the scale.",
    "Eligible patients had no lesion >2 cm on baseline imaging.",
    "Remission required that none of the subscores was >1 at week 12.",
    "Patients without a platelet count <50 at screening were enrolled.",
]
NEG_GOOD = [
    "缓解定义为总分≤3且量表上无任何单项评分>1。",
    "入组患者基线影像上所有病灶均不超过2 cm。",
    "缓解要求第12周时各子评分均不超过1。",
    "筛选时血小板计数不低于50的患者入组。",
]
NEG_BAD = [
    "缓解定义为总分≤3且量表上各单项评分均>1。",
    "入组患者基线影像上有病灶大于2 cm。",
    "缓解要求第12周时各子评分均大于1。",
    "筛选时血小板计数<50的患者入组。",
]


@pytest.mark.parametrize("src,tgt", list(zip(NEG_SRC, NEG_GOOD)))
def test_comparator_negation_kept_passes(src, tgt):
    assert _hits(src, tgt, CMP) == []


@pytest.mark.parametrize("src,tgt", list(zip(NEG_SRC, NEG_BAD)))
def test_comparator_negation_dropped_hard_fails(src, tgt):
    hits = _hits(src, tgt, CMP)
    assert hits and hits[0].severity == "HARD_FAIL"


@pytest.mark.parametrize("src,tgt", [
    # negator in another clause does not scope the comparison
    ("No deaths occurred, and the score was >2 in 10 patients.", "未发生死亡，10例患者评分>2。"),
    # Chinese '无进展' is a term, not a negator
    ("Progression-free survival was ≥6 months in 20 patients.", "20例患者无进展生存期≥6个月。"),
    # plain positive comparator unchanged
    ("Patients with a score >1 were excluded.", "评分大于1的患者被排除。"),
])
def test_comparator_negation_false_positive_guard(src, tgt):
    assert _hits(src, tgt, CMP) == []


def test_comparator_negation_escape_is_quarantined_by_arm3(tmp_path):
    import json
    from biotrans_audit.batch import BatchDocResult
    from biotrans_audit.mqm_eval import _arm3_policy

    results = []
    for i, tgt in enumerate((NEG_BAD[0], NEG_GOOD[0])):
        rep = run_audit_gate(verify_alignment([Segment("P001", NEG_SRC[0])], {"P001": tgt}), [], PROV)
        jp = tmp_path / f"{i}.json"
        jp.write_text(json.dumps(rep.to_dict(), ensure_ascii=False), encoding="utf-8")
        results.append(BatchDocResult(doc_id=f"D{i}", tier="dev", status=rep.status, total_segments=rep.total_segments,
                                      total_claims=rep.total_claims_checked, hard_fails=rep.hard_fail_count,
                                      warns=rep.warn_count, cache_hits=0, cache_misses=0, json_path=str(jp),
                                      html_path=""))
    led = {l["doc_id"]: l for l in _arm3_policy(results)["ledger"]}
    assert led["D0"]["quarantined"] == ["P001"] and led["D0"]["released"] == []
    assert "COMPARATOR_LOST" in led["D0"]["hold_reasons"]["P001"]
    assert "P001" not in led["D1"]["quarantined"]

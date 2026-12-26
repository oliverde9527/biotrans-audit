"""R-36 (EXP01-AUTO-guidebind): a number that matches its quote is not 'verified' when the claim gives it a
different endpoint / arm / time point / population / unit than the quote. Synthetic sentences only."""
from __future__ import annotations

import pytest

from biotrans_audit.segmenter import Segment
from biotrans_audit.study_guide import (
    PENDING_INTERPRETATION,
    SCHEMA_VERSION,
    UNVERIFIED,
    VERIFIED,
    validate_study_guide_against_segments,
)

PATH = "$.tldr_plain_zh[0]"


def _guide(text_zh: str, quote: str) -> dict:
    ev = [{"seg_id": "P001", "verbatim_quote": quote}]
    return {
        "schema_version": SCHEMA_VERSION, "doc_id": "T", "title_zh": "t",
        "tldr_plain_zh": [{"text_zh": text_zh, "evidence": ev}] * 3,
        "trial_anatomy": {k: None for k in ("phase", "design", "population", "biomarker", "dosing", "analysis_sets", "assessment")},
        "headline_outcomes": [{"kind": "primary", "endpoint_zh": "e", "result_zh": "r", "plain_zh": "p", "evidence": ev}],
        "equity_research_takeaways": [], "regulatory_ra_takeaways": [], "term_explainer": [],
    }


def _status(claim: str, quote: str):
    res = validate_study_guide_against_segments(_guide(claim, quote), [Segment("P001", quote + ".")])
    return res.item_status[PATH], res


MISMATCH = [
    # endpoint
    ("endpoint", "中位总生存期为12.5个月。", "Median progression-free survival was 12.5 months"),
    ("endpoint", "客观缓解率为40%。", "The disease control rate was 40%"),
    # arm
    ("arm", "安慰剂组中位无进展生存期为7.3个月。", "In the experimental group, median progression-free survival was 7.3 months"),
    ("arm", "试验组客观缓解率为35%。", "The objective response rate in the control group was 35%"),
    # time point
    ("timepoint", "基线时，45%的患者有可测量病灶。", "At week 24, 45% of patients had measurable disease"),
    ("timepoint", "中期分析时风险比为0.62。", "At the final analysis, the hazard ratio was 0.62"),
    # population
    ("population", "意向治疗人群中位总生存期为18.2个月。", "In the per-protocol population, median overall survival was 18.2 months"),
    ("population", "儿童患者客观缓解率为52%。", "Among adults, the objective response rate was 52%"),
    # unit
    ("unit", "中位缓解持续时间为9.1个月。", "Median duration of response was 9.1 weeks"),
    ("unit", "共有30%的患者出现不良事件。", "Adverse events occurred in 30 patients"),
]


@pytest.mark.parametrize("cat,claim,quote", MISMATCH)
def test_wrong_semantics_with_matching_number_is_not_verified(cat: str, claim: str, quote: str) -> None:
    status, res = _status(claim, quote)
    assert status in (PENDING_INTERPRETATION, UNVERIFIED), res.issues
    hits = [i for i in res.issues if i.path == PATH and i.code == "SEMANTIC_MISMATCH"]
    assert hits and cat in hits[0].message


POSITIVE = [
    ("中位总生存期为12.5个月。", "Median overall survival was 12.5 months"),
    ("安慰剂组中位无进展生存期为7.3个月。", "In the placebo group, median progression-free survival was 7.3 months"),
    ("意向治疗人群客观缓解率为52%。", "In the intention-to-treat population, the objective response rate was 52%"),
    ("共30例患者出现不良事件。", "Adverse events occurred in 30 patients"),
    ("中期分析时风险比为0.62。", "At the interim analysis, the hazard ratio was 0.62"),
]


@pytest.mark.parametrize("claim,quote", POSITIVE)
def test_matching_number_and_semantics_stays_verified(claim: str, quote: str) -> None:
    status, res = _status(claim, quote)
    assert status == VERIFIED, res.issues
    assert not any(i.code == "SEMANTIC_MISMATCH" for i in res.issues)


def test_claim_silent_on_category_is_not_flagged() -> None:
    # absence is not contradiction: the claim does not name an arm, the quote does
    status, res = _status("中位无进展生存期为7.3个月。", "In the experimental group, median progression-free survival was 7.3 months")
    assert status == VERIFIED, res.issues

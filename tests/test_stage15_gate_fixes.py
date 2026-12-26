"""Stage 1.5 regressions (dev-set findings): drug-name check, numeric false positives, companion-word
false positives, study-guide validator false positives, qwen profile/request settings.
All texts are synthetic or taken from train_pre2026 dev-set outputs; no protected data is read."""

from __future__ import annotations

import copy
import http.server
import json
import threading
from pathlib import Path

from biotrans_audit.aligner import AlignedPair
from biotrans_audit.gate import (
    SEVERITY_HARD_FAIL,
    SEVERITY_WARN,
    _audit_drug_inn,
    _audit_glossary,
    _audit_numbers,
    extract_numbers,
)
from biotrans_audit.glossary import load_glossary
from biotrans_audit.study_guide import (
    PENDING_INTERPRETATION,
    UNVERIFIED,
    VERIFIED,
    load_fewshot_pack,
    validate_study_guide_against_segments,
)
from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import LocalModelConfig, load_model_profile, translate_single_segment

ROOT = Path(__file__).resolve().parents[1]
TERMS = load_glossary(ROOT / "glossary" / "core_v0.3.yaml")


def _pair(src: str, tgt: str) -> AlignedPair:
    return AlignedPair("P1", src, tgt)


# ------------------------------------------------------------ 1. drug-name (INN) check
def test_inn_wrong_name_is_warn_with_review_not_hard_fail() -> None:
    src = "Patients received serplulimab plus chemotherapy."
    _, fs = _audit_drug_inn(_pair(src, "患者接受司普奇拜单抗联合化疗。"), TERMS)
    assert [f.rule for f in fs] == ["DRUG_INN_MISMATCH"]
    assert fs[0].severity == SEVERITY_WARN and fs[0].requires_review
    assert "斯鲁利单抗" in fs[0].message


def test_inn_glossary_name_or_english_name_passes() -> None:
    src = "Patients received serplulimab plus chemotherapy."
    assert _audit_drug_inn(_pair(src, "患者接受斯鲁利单抗联合化疗。"), TERMS)[1] == []
    assert _audit_drug_inn(_pair(src, "患者接受serplulimab联合化疗。"), TERMS)[1] == []
    assert _audit_drug_inn(_pair("HLX10 was given.", "给予HLX10。"), TERMS)[1] == []


def test_inn_not_in_source_or_not_in_glossary_is_silent() -> None:
    assert _audit_drug_inn(_pair("Patients received chemotherapy.", "患者接受化疗。"), TERMS)[1] == []
    assert _audit_drug_inn(_pair("Patients received zzzzmab.", "患者接受某抗体。"), TERMS)[1] == []


def test_inn_inside_longer_drug_name_is_not_checked_alone() -> None:
    src = "Trastuzumab deruxtecan was given."
    fs = _audit_drug_inn(_pair(src, "给予曲妥珠单抗德鲁替康。"), TERMS)[1]
    assert not any(f.severity == SEVERITY_HARD_FAIL for f in fs)


def test_inn_only_uses_existing_glossary_entries() -> None:
    inn = [t for t in TERMS if "drug_inn" in t.domain]
    assert inn and all(t.zh_preferred for t in inn)


# ------------------------------------------------------------ 2. numeric false positives
DAY_SRC = "Cisplatin on Day 1 or oxaliplatin on Day 1 every 3 weeks, 9 patients."


def test_merged_repeated_day_label_is_not_hard_fail() -> None:
    _, fs = _audit_numbers(_pair("Cisplatin on Day 1 or oxaliplatin on Day 1.", "第1天静脉输注顺铂或奥沙利铂。"))
    assert not any(f.severity == SEVERITY_HARD_FAIL for f in fs)
    assert [f.rule for f in fs] == ["NUMERIC_REPEAT_MERGED"]
    assert not fs[0].requires_review


def test_repeated_day_label_cannot_hide_dosing_negation_or_be_replaced_by_a_count() -> None:
    src = "Cisplatin on Day 1 or oxaliplatin on Day 1."
    _, negated = _audit_numbers(_pair(src, "第1天接受顺铂，奥沙利铂则不在第1天给药。"))
    assert [f.rule for f in negated] == ["DOSING_SCHEDULE_POLARITY"]
    assert negated[0].severity == SEVERITY_HARD_FAIL
    _, count = _audit_numbers(_pair(src, "接受顺铂或奥沙利铂的1例患者。"))
    assert [f.rule for f in count] == ["NUMERIC_CONSERVATION"]


def test_repeated_non_schedule_number_still_hard_fail() -> None:
    # the same percentage in two arms dropped to one occurrence is a real loss
    _, fs = _audit_numbers(_pair("ORR was 50% in arm A and 50% in arm B.", "A组客观缓解率为50%。"))
    assert any(f.severity == SEVERITY_HARD_FAIL for f in fs)


def test_missing_day_number_entirely_is_still_hard_fail() -> None:
    _, fs = _audit_numbers(_pair("Cisplatin on Day 1 or on Day 1.", "顺铂静脉输注。"))
    assert any(f.severity == SEVERITY_HARD_FAIL for f in fs)


def test_day_number_that_is_also_a_count_is_not_exempt() -> None:
    _, fs = _audit_numbers(_pair("On Day 1, 1 patient and 1 patient died.", "第1天，1例患者死亡。"))
    assert any(f.severity == SEVERITY_HARD_FAIL for f in fs)


def test_roman_phase_slash_equivalent_to_arabic() -> None:
    for tgt in ("这是一项I/II期研究。", "这是一项Ⅰ/Ⅱ期研究。", "这是一项1/2期研究。"):
        assert extract_numbers(tgt, is_zh=True) == ["1", "2"]
        _, fs = _audit_numbers(_pair("This is a Phase 1/2 study.", tgt))
        assert fs == [], (tgt, fs)
    _, fs = _audit_numbers(_pair("This is a Phase I/II study.", "这是一项1/2期研究。"))
    assert fs == []
    _, fs = _audit_numbers(_pair("This is a Phase 2/3 study.", "这是一项II/III期研究。"))
    assert fs == []


def test_phase_slash_wrong_number_still_caught() -> None:
    _, fs = _audit_numbers(_pair("This is a Phase 1/2 study.", "这是一项II/III期研究。"))
    assert any(f.severity == SEVERITY_HARD_FAIL for f in fs)


# ------------------------------------------------------------ 3. glossary companion false positives
def _forbidden(src: str, tgt: str) -> list[str]:
    _, fs, _ = _audit_glossary(_pair(src, tgt), TERMS)
    return [f.evidence for f in fs if f.rule == "GLOSSARY_FORBIDDEN_MAPPING"]


def test_orr_with_complete_response_rates_is_not_forbidden() -> None:
    src = ("ORR was significantly greater with A versus B (70% v 40%), with complete response rates of 51% and 24%, "
           "respectively.")
    assert _forbidden(src, "客观缓解率显著更高（70% v 40%），完全缓解率分别为51%和24%。") == []


def test_orr_mistranslated_as_complete_response_rate_still_flagged() -> None:
    assert _forbidden("ORR was 70%.", "完全缓解率为70%。")


def test_cbr_with_response_rate_in_source_is_not_forbidden() -> None:
    src = "The response rate was 33.3%. The clinical benefit rate was 45.4%."
    assert _forbidden(src, "客观缓解率为33.3%。临床获益率（CBR）为45.4%。") == []


def test_cbr_mistranslated_as_orr_still_flagged() -> None:
    assert _forbidden("The clinical benefit rate was 45.4%.", "客观缓解率为45.4%。")


# ------------------------------------------------------------ 4. study-guide validator
def _cares():
    pack = load_fewshot_pack(ROOT / "prompts" / "study_guide_fewshot.yaml")
    ex = next(e for e in pack["examples"] if e["doc_id"] == "CN500-CAMR-CARES310")
    from biotrans_audit.segmenter import segment_file
    return copy.deepcopy(ex["gold"]), segment_file(ROOT / ex["local_path"])


def _guide_with_term(term: str, zh: str):
    guide, segs = _cares()
    guide["term_explainer"] = [{"term": term, "zh": zh, "plain_zh": "说明"}]
    return guide, segs


def test_acronym_matches_spelled_out_source() -> None:
    guide, segs = _cares()
    segs = segs + [Segment("PX", "The objective response rate was high. Overall survival improved.")]
    for term, zh in (("ORR", "客观缓解率"), ("OS", "总生存期")):
        guide["term_explainer"] = [{"term": term, "zh": zh, "plain_zh": "说明"}]
        res = validate_study_guide_against_segments(guide, segs, TERMS)
        assert res.item_status["$.term_explainer[0]"] == VERIFIED, term


def test_unrelated_acronym_still_unverified() -> None:
    guide, segs = _cares()
    segs = segs + [Segment("PX", "The objective response rate was high.")]
    guide["term_explainer"] = [{"term": "ZXQ", "zh": "某", "plain_zh": "说明"}]
    res = validate_study_guide_against_segments(guide, segs, TERMS)
    assert res.item_status["$.term_explainer[0]"] == UNVERIFIED


def test_glossary_full_name_vs_acronym_source() -> None:
    guide, segs = _cares()
    segs = segs + [Segment("PX", "Median PFS was 9.8 months.")]
    guide["term_explainer"] = [{"term": "progression-free survival", "zh": "无进展生存期", "plain_zh": "说明"}]
    res = validate_study_guide_against_segments(guide, segs, TERMS)
    assert res.item_status["$.term_explainer[0]"] == VERIFIED


def _numeric_guide(claim_zh: str, quote: str, para: str):
    guide = {
        "schema_version": None, "tldr_plain_zh": [], "trial_anatomy": {}, "headline_outcomes": [],
        "equity_research_takeaways": [{"point_zh": claim_zh, "evidence": [{"seg_id": "P1", "verbatim_quote": quote}]}],
        "regulatory_ra_takeaways": [], "term_explainer": [],
    }
    return guide, [Segment("P1", para)]


def _run(guide, segs):
    from biotrans_audit import study_guide as sg
    guide["schema_version"] = sg.SCHEMA_VERSION
    return validate_study_guide_against_segments(guide, segs, TERMS)


def test_derived_values_from_own_quote_are_not_unverified() -> None:
    """R-04 ruling (PROJECT_PLAN.md §6.4, 2026-12-15): ALLOW_RATIO_DIFF_DERIVATION stays False.
    1-HR complement ('死亡风险降低37%') is PENDING_INTERPRETATION/DERIVED_NUMBER;
    ratio derivation ('7倍') must be UNVERIFIED."""
    from biotrans_audit import study_guide as sg

    assert sg.ALLOW_RATIO_DIFF_DERIVATION is False
    para = "The hazard ratio was 0.63. Median OS was 9.6 months versus 1.4 months."
    quote = "hazard ratio was 0.63. Median OS was 9.6 months versus 1.4 months"
    key = "$.equity_research_takeaways[0]"

    # 1-HR complement (37% from HR 0.63) -> PENDING_INTERPRETATION + DERIVED_NUMBER
    guide_comp, segs = _numeric_guide("死亡风险降低37%。", quote, para)
    res_comp = _run(guide_comp, segs)
    assert res_comp.item_status[key] == PENDING_INTERPRETATION, res_comp.issues
    assert any(i.code == "DERIVED_NUMBER" for i in res_comp.issues)

    # Ratio derivation ('7倍' from 9.6 / 1.4) -> UNVERIFIED under PROJECT_PLAN.md §6.4 ruling
    guide_ratio, segs_r = _numeric_guide("中位OS约为对照的7倍。", quote, para)
    res_ratio = _run(guide_ratio, segs_r)
    assert res_ratio.item_status[key] == UNVERIFIED, res_ratio.issues


def test_fabricated_number_is_still_unverified() -> None:
    para = "The hazard ratio was 0.63. Median OS was 9.6 months versus 1.4 months."
    guide, segs = _numeric_guide("死亡风险降低58%。", "The hazard ratio was 0.63", para)
    assert _run(guide, segs).item_status["$.equity_research_takeaways[0]"] == UNVERIFIED


def test_number_missing_from_own_quote_is_reported_as_note() -> None:
    para = "Patients were enrolled in 2019. The hazard ratio was 0.63."
    guide, segs = _numeric_guide("风险比为0.63。", "Patients were enrolled", para)
    res = _run(guide, segs)
    assert any(i.code == "NUMBER_NOT_IN_QUOTE" and i.severity == "note" for i in res.issues)


# ------------------------------------------------------------ 5. profiles / request body
def test_qwen_profiles_use_port_1235_and_reasoning_none() -> None:
    for name in ("qwen3.6-35b-a3b", "qwen4-35b-a3b"):
        cfg = load_model_profile(ROOT / "models" / "profiles.yaml", name)
        assert cfg.base_url.endswith(":1235/v1")
        assert cfg.reasoning_effort == "none"
        assert cfg.disable_thinking_kwarg is False
        assert cfg.timeout_sec == 300


def test_reasoning_effort_none_is_sent_in_request_body() -> None:
    received: list[dict] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            body = json.dumps({"choices": [{"message": {"content": "中位无进展生存期为9.8个月。"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = LocalModelConfig(model="m", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                               reasoning_effort="none", disable_thinking_kwarg=False)
        translate_single_segment(Segment("P1", "Median PFS was 9.8 months."), TERMS, cfg)
    finally:
        srv.shutdown()
    assert received[0]["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in received[0]

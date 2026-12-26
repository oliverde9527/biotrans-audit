"""Study-guide engine: evidence validator, renderer, few-shot split discipline, generation interface,
and the blind A/B evaluation tool."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import yaml

from biotrans_audit.segmenter import Segment, segment_file
from biotrans_audit.study_guide import (
    PENDING_INTERPRETATION,
    SCHEMA_VERSION,
    UNVERIFIED,
    VERIFIED,
    VERIFIED_NORMALIZED,
    audit_translation,
    build_study_guide_messages,
    generate_study_guide,
    load_fewshot_pack,
    parse_model_json,
    render_study_guide_html,
    validate_study_guide_against_segments,
)
from biotrans_audit.translator import LocalModelConfig

ROOT = Path(__file__).resolve().parents[1]
FEWSHOT = ROOT / "prompts" / "study_guide_fewshot.yaml"
TRANSLATIONS = ROOT / "prompts" / "study_guide_demo_translations.yaml"
SPLITS = ROOT / "corpus" / "splits"


def _split_ids(name: str) -> set[str]:
    return {d["doc_id"] for d in yaml.safe_load((SPLITS / f"{name}.yaml").read_text(encoding="utf-8"))["documents"]}


def _cares():
    pack = load_fewshot_pack(FEWSHOT)
    ex = next(e for e in pack["examples"] if e["doc_id"] == "CN500-CAMR-CARES310")
    return copy.deepcopy(ex["gold"]), segment_file(ROOT / ex["local_path"])


# ---------------------------------------------------------------- split discipline
def test_fewshot_and_demo_use_only_train_split_documents() -> None:
    train = _split_ids("train_pre2026")
    locked = _split_ids("test_2026_h1") | _split_ids("val_2026_h2") | _split_ids("regulatory_labels_eval")
    pack = yaml.safe_load(FEWSHOT.read_text(encoding="utf-8"))
    ids = {e["doc_id"] for e in pack["examples"]} | set(yaml.safe_load(TRANSLATIONS.read_text(encoding="utf-8"))["documents"])
    assert len(pack["examples"]) >= 2
    assert ids <= train, f"few-shot/demo documents outside train_pre2026: {ids - train}"
    assert not (ids & locked)


def test_gold_exemplars_have_zero_unverified_claims() -> None:
    pack = load_fewshot_pack(FEWSHOT)
    phases = set()
    for ex in pack["examples"]:
        res = validate_study_guide_against_segments(ex["gold"], segment_file(ROOT / ex["local_path"]))
        assert res.ok, [(i.path, i.message) for i in res.issues if i.severity == "error"]
        assert res.counts()[UNVERIFIED] == 0
        assert ex["gold"]["schema_version"] == SCHEMA_VERSION
        phases.add(ex["gold"]["trial_anatomy"]["phase"]["value_zh"][:1])
    assert len(phases) >= 2, "exemplars should cover different phases"


# ---------------------------------------------------------------- validator: hallucination paths
def test_unknown_seg_id_is_unverified() -> None:
    guide, segs = _cares()
    guide["headline_outcomes"][0]["evidence"][0]["seg_id"] = "P099"
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.headline_outcomes[0]"] == UNVERIFIED
    assert any(i.code == "UNKNOWN_SEG" for i in res.issues)


def test_fabricated_quote_is_unverified() -> None:
    guide, segs = _cares()
    guide["tldr_plain_zh"][0]["evidence"][0]["verbatim_quote"] = "a double-blind, placebo-controlled phase 3 trial"
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.tldr_plain_zh[0]"] == UNVERIFIED
    assert any(i.code == "QUOTE_NOT_FOUND" for i in res.issues)


def test_fabricated_number_is_unverified_even_with_real_quote() -> None:
    guide, segs = _cares()
    oc = guide["headline_outcomes"][0]
    oc["effect"]["value"] = "0.25"  # real source says 0·52; the quote itself is still genuine
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.headline_outcomes[0]"] == UNVERIFIED
    assert any(i.code == "NUMBER_NOT_IN_EVIDENCE" and "0.25" in i.message for i in res.issues)


def test_wrong_chinese_date_is_unverified_correct_date_passes() -> None:
    guide, segs = _cares()
    assert validate_study_guide_against_segments(guide, segs).item_status["$.headline_outcomes[1]"] == VERIFIED
    guide["headline_outcomes"][1]["plain_zh"] = guide["headline_outcomes"][1]["plain_zh"].replace("2022年2月8日", "2022年3月8日")
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.headline_outcomes[1]"] == UNVERIFIED


def test_normalised_quote_is_accepted_but_marked() -> None:
    guide, segs = _cares()
    guide["regulatory_ra_takeaways"][3]["evidence"][0]["verbatim_quote"] = "hazard ratio [HR] 0.52"  # source writes 0·52
    res = validate_study_guide_against_segments(guide, segs)
    path = "$.regulatory_ra_takeaways[3]"
    assert res.item_status[path] == PENDING_INTERPRETATION
    assert any(quote["path"] == path and quote["status"] == VERIFIED_NORMALIZED for quote in res.quotes)
    assert res.ok  # a note, not an error


def test_term_not_in_source_and_schema_errors() -> None:
    guide, segs = _cares()
    guide["term_explainer"].append({"term": "MRD", "zh": "微小残留病灶", "plain_zh": "..."})
    guide["tldr_plain_zh"] = guide["tldr_plain_zh"][:2]
    del guide["trial_anatomy"]["biomarker"]
    res = validate_study_guide_against_segments(guide, segs)
    codes = {i.code for i in res.issues}
    assert "TERM_NOT_IN_SOURCE" in codes and "SCHEMA" in codes and not res.ok


def test_spelled_out_and_roman_numbers_in_source_are_verifiable() -> None:
    segs = [Segment("P001", "One hundred and seven patients were enrolled in two phase II studies.")]
    guide = _minimal_guide("共107例患者，来自两项2期研究。", "P001", "One hundred and seven patients were enrolled in two phase II studies")
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.tldr_plain_zh[0]"] == VERIFIED, res.issues


def _minimal_guide(text_zh: str, seg: str, quote: str) -> dict:
    ev = [{"seg_id": seg, "verbatim_quote": quote}]
    return {
        "schema_version": SCHEMA_VERSION, "doc_id": "T", "title_zh": "t",
        "tldr_plain_zh": [{"text_zh": text_zh, "evidence": ev}] * 3,
        "trial_anatomy": {k: None for k in ("phase", "design", "population", "biomarker", "dosing", "analysis_sets", "assessment")},
        "headline_outcomes": [{"kind": "primary", "endpoint_zh": "e", "result_zh": "r", "plain_zh": "p", "evidence": ev}],
        "equity_research_takeaways": [], "regulatory_ra_takeaways": [], "term_explainer": [],
    }


# ---------------------------------------------------------------- renderer
def test_render_marks_unverified_and_keeps_provenance_hashes() -> None:
    guide, segs = _cares()
    guide["headline_outcomes"][0]["effect"]["value"] = "0.25"
    trans = yaml.safe_load(TRANSLATIONS.read_text(encoding="utf-8"))["documents"]["CN500-CAMR-CARES310"]["segments"]
    segs, report = audit_translation(ROOT / "corpus/seeds/CN500-CAMR-CARES310.txt", trans, ROOT / "glossary/core_v0.2.yaml", {"model": "test"})
    res = validate_study_guide_against_segments(guide, segs)
    page = render_study_guide_html(guide=guide, segments=segs, validation=res, report=report)
    assert "[UNVERIFIED CLAIM]" in page and "NUMBER_NOT_IN_EVIDENCE" in page
    for h in (report.provenance.source_doc_sha256, report.provenance.glossary_sha256, report.provenance.model_runtime_sha256):
        assert h in page
    assert all(f'id="{s.seg_id}"' in page for s in segs)
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=", page), "page must be self-contained"


def test_clean_gold_render_has_no_unverified_badge() -> None:
    guide, segs = _cares()
    page = render_study_guide_html(guide=guide, segments=segs, validation=validate_study_guide_against_segments(guide, segs))
    body = page.split("<main>", 1)[1]
    assert body.count("[UNVERIFIED CLAIM]") == 1  # only the legend sentence


def test_qualitative_takeaway_requires_review_even_with_valid_quote_and_numbers() -> None:
    guide, segs = _cares()
    guide["equity_research_takeaways"][0]["point_zh"] = "数据相对成熟。"
    guide["headline_outcomes"][0]["plain_zh"] = "数据相对成熟。"
    validation = validate_study_guide_against_segments(guide, segs)
    assert validation.item_status["$.equity_research_takeaways[0]"] == PENDING_INTERPRETATION
    assert validation.item_status["$.headline_outcomes[0]"] == PENDING_INTERPRETATION
    page = render_study_guide_html(guide, segs, validation)
    assert "定性解读（待人工确认）" in page
    guide["equity_research_takeaways"][0]["point_zh"] = "数据相对成熟，覆盖987654例。"
    assert validate_study_guide_against_segments(guide, segs).item_status["$.equity_research_takeaways[0]"] == UNVERIFIED


# ---------------------------------------------------------------- generation interface (fake model)
def test_generate_with_fake_model_parses_fenced_json_and_flags_hallucination() -> None:
    gold, segs = _cares()
    bad = copy.deepcopy(gold)
    bad["equity_research_takeaways"][0]["point_zh"] = "中位随访 30.2 个月，数据已经成熟。"
    seen = {}

    def fake(messages, config):
        seen["messages"] = messages
        return "好的，以下是结果：\n```json\n" + json.dumps(bad, ensure_ascii=False) + "\n```"

    guide, res, raw = generate_study_guide(segs, "CN500-CAMR-CARES310", LocalModelConfig(model="fake"), FEWSHOT, max_examples=1, call_fn=fake)
    assert guide["doc_id"] == "CN500-CAMR-CARES310"
    assert res.item_status["$.equity_research_takeaways[0]"] == UNVERIFIED
    roles = [m["role"] for m in seen["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "[P005]" in seen["messages"][-1]["content"]


def test_parse_model_json_handles_braces_inside_strings() -> None:
    assert parse_model_json('prefix {"a": "x}y{", "b": {"c": 1}} suffix') == {"a": "x}y{", "b": {"c": 1}}


def test_messages_embed_gold_as_assistant_turns() -> None:
    pack = load_fewshot_pack(FEWSHOT)
    msgs = build_study_guide_messages([Segment("P001", "x")], "NEW", pack)
    assistants = [json.loads(m["content"]) for m in msgs if m["role"] == "assistant"]
    assert len(assistants) == len(pack["examples"]) and all(a["schema_version"] == SCHEMA_VERSION for a in assistants)


# ---------------------------------------------------------------- blind A/B evaluation tool
def _load_eval_module():
    spec = importlib.util.spec_from_file_location("build_human_eval_html", ROOT / "scripts" / "build_human_eval_html.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_blind_eval_page_hides_models_and_scoring_deblinds(tmp_path: Path) -> None:
    ev = _load_eval_module()
    src = tmp_path / "src.txt"
    src.write_text("\n\n".join(f"Paragraph {i} text." for i in range(1, 9)), encoding="utf-8")
    segs = {f"P{i:03d}": f"段落{i}" for i in range(1, 9)}
    (tmp_path / "a.json").write_text(json.dumps({"model": "SECRET-MODEL-ALPHA", "segments": {k: v + "（甲）" for k, v in segs.items()}}, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"model": "SECRET-MODEL-BETA", "segments": {k: v + "（乙）" for k, v in segs.items()}}, ensure_ascii=False), encoding="utf-8")
    info = ev.build(str(src), str(tmp_path / "a.json"), str(tmp_path / "b.json"), str(tmp_path / "e.html"), str(tmp_path / "k.json"), seed=7, title=None)
    page = (tmp_path / "e.html").read_text(encoding="utf-8")
    assert "SECRET-MODEL" not in page and "a.json" not in page and info["commitment"] in page
    key = json.loads((tmp_path / "k.json").read_text(encoding="utf-8"))
    sides = {v["A"] for v in key["assignment"].values()}
    assert sides == {"X", "Y"}, "seeded shuffle should put each model on side A at least once here"

    # A rater who always prefers the 甲 (X) text, wherever it appears.
    data = json.loads(re.search(r'<script type="application/json" id="eval-data">(.*?)</script>', page, re.S).group(1))
    ratings = []
    for it in data["items"]:
        x_on_a = it["a"].endswith("（甲）")
        ratings.append({"seg_id": it["seg_id"], "term_a": 5 if x_on_a else 2, "term_b": 2 if x_on_a else 5,
                        "flu_a": 4, "flu_b": 4, "winner": "A" if x_on_a else "B", "comment": ""})
    rfile = tmp_path / "r.json"
    rfile.write_text(json.dumps({"eval_id": info["eval_id"], "key_commitment": info["commitment"], "rater": "R1", "ratings": ratings}), encoding="utf-8")
    out = ev.score(str(tmp_path / "k.json"), [str(rfile)])
    assert out["wins"]["SECRET-MODEL-ALPHA"] == 8 and out["wins"]["SECRET-MODEL-BETA"] == 0
    assert out["mean_terminology"]["SECRET-MODEL-ALPHA"] == 5 and out["mean_terminology"]["SECRET-MODEL-BETA"] == 2
    assert out["win_rate_excluding_ties"]["sign_test_two_sided_p"] == round(2 / 2**8, 4)

    # A tampered key no longer matches the commitment recorded in the ratings.
    key["seed"] = 8
    (tmp_path / "k.json").write_text(json.dumps(key), encoding="utf-8")
    try:
        ev.score(str(tmp_path / "k.json"), [str(rfile)])
        raise AssertionError("tampered key must be rejected")
    except SystemExit:
        pass


# ---------------------------------------------------------------- stage B: dual-model roles, transport, glossary linkage
import http.server
import sys
import threading

from biotrans_audit.glossary import load_glossary
from biotrans_audit.study_guide import (
    FALLBACK_STUDY_GUIDE_PROFILE,
    _post_chat,
    default_glossary_path,
    glossary_block_for,
    resolve_study_guide_config,
)


def _profiles(tmp_path: Path, with_default: bool) -> Path:
    raw = {
        "default_profile": "translator-x",
        "profiles": {
            "translator-x": {"model": "trans-model", "prompt_style": "inst_trans"},
            FALLBACK_STUDY_GUIDE_PROFILE: {"model": "general-fallback", "disable_thinking_kwarg": True},
            "guide-y": {"model": "general-y"},
        },
    }
    if with_default:
        raw["default_study_guide_profile"] = "guide-y"
    p = tmp_path / "profiles.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_study_guide_profile_is_decoupled_from_translation_default(tmp_path: Path) -> None:
    assert resolve_study_guide_config(_profiles(tmp_path, True)).model == "general-y"
    assert resolve_study_guide_config(_profiles(tmp_path, False)).model == "general-fallback"
    assert resolve_study_guide_config(_profiles(tmp_path, False), "translator-x").model == "trans-model"


class _FakeServer:
    """OpenAI-compatible /chat/completions stub; rejects response_format with HTTP 400 if asked to."""

    def __init__(self, reject_schema: bool, reply: str):
        self.payloads: list[dict] = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                outer.payloads.append(body)
                if reject_schema and "response_format" in body:
                    data, code = b'{"error":"response_format not supported"}', 400
                else:
                    data, code = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8"), 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


def test_post_chat_sends_thinking_switch_and_falls_back_when_schema_rejected() -> None:
    srv = _FakeServer(reject_schema=True, reply='<think>plan</think>{"ok": 1}')
    try:
        cfg = LocalModelConfig(model="m", base_url=srv.url, disable_thinking_kwarg=True, reasoning_effort=None)
        meta: dict = {}
        out = _post_chat([{"role": "user", "content": "x"}], cfg, json_schema=True, meta=meta)
    finally:
        srv.close()
    assert out == '{"ok": 1}'  # thinking trace stripped
    assert len(srv.payloads) == 2, "exactly one retry"
    assert "response_format" in srv.payloads[0] and "response_format" not in srv.payloads[1]
    assert all(p["chat_template_kwargs"] == {"enable_thinking": False} for p in srv.payloads)
    assert meta["json_schema_used"] is False and "HTTP 400" in meta["fallback"]


def test_post_chat_uses_schema_when_supported_and_does_not_retry_other_errors() -> None:
    srv = _FakeServer(reject_schema=False, reply="{}")
    try:
        meta: dict = {}
        _post_chat([{"role": "user", "content": "x"}], LocalModelConfig(model="m", base_url=srv.url), json_schema=True, meta=meta)
    finally:
        srv.close()
    assert len(srv.payloads) == 1 and meta["json_schema_used"] is True and meta["fallback"] is None
    assert "chat_template_kwargs" not in srv.payloads[0]


def test_post_chat_bonsai_cli_backend_flattens_chat(tmp_path: Path) -> None:
    script = tmp_path / "fake_bonsai.py"
    script.write_text("import sys\nprint('<think>t</think>' + str(len(sys.argv[1])) + '|' + ('【用户】' in sys.argv[1] and 'U' or '-'))\n", encoding="utf-8")
    cfg = LocalModelConfig(model="b", backend="bonsai_cli", cli_command=(sys.executable, str(script), "{prompt}"))
    out = _post_chat([{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}], cfg, json_schema=True)
    n, flag = out.split("|")
    assert int(n) > 10 and flag == "U"


def test_glossary_block_and_term_divergence_note() -> None:
    gterms = load_glossary(default_glossary_path())
    guide, segs = _cares()
    block = glossary_block_for(segs, gterms)
    assert "hazard ratio" not in block or "风险比" in block
    assert "→" in block and "HR → 风险比" in block
    msgs = build_study_guide_messages(segs, "X", load_fewshot_pack(FEWSHOT), max_examples=0, glossary_terms=gterms)
    assert block in msgs[-1]["content"] and block not in msgs[0]["content"]
    guide["term_explainer"].append({"term": "hazard ratio", "zh": "危险比", "plain_zh": "..."})
    res = validate_study_guide_against_segments(guide, segs, gterms)
    notes = [i for i in res.issues if i.code == "TERM_ZH_DIVERGES" and "危险比" in i.message]
    assert notes and all(i.severity == "note" for i in notes) and res.ok


# ---------------------------------------------------------------- R-04 / R-08 (PROJECT_PLAN.md)
from biotrans_audit.study_guide import PENDING_INTERPRETATION


def test_r04_fabricated_number_cannot_pass_as_derived() -> None:
    guide, segs = _cares()
    for fake, expected in (("风险降低 99%", UNVERIFIED), ("中位随访 6.9 个月", UNVERIFIED), ("风险降低 48%", PENDING_INTERPRETATION)):
        g = copy.deepcopy(guide)
        g["headline_outcomes"][0]["plain_zh"] += " " + fake
        assert validate_study_guide_against_segments(g, segs).item_status["$.headline_outcomes[0]"] == expected, fake


def test_r04_ratio_and_difference_are_off_until_the_lead_rules(monkeypatch) -> None:
    """PROJECT_PLAN R-04 allows only a stated complement. Ratio / difference derivation is a wider rule
    awaiting a ruling: by default such numbers fail; the switch exists only for a recorded decision."""
    import biotrans_audit.study_guide as sg
    segs = [Segment("P001", "Median OS was 9.6 months versus 1.4 months.")]
    q = "Median OS was 9.6 months versus 1.4 months"
    st = lambda txt: validate_study_guide_against_segments(_minimal_guide(txt, "P001", q), segs).item_status["$.tldr_plain_zh[0]"]
    assert sg.ALLOW_RATIO_DIFF_DERIVATION is False
    assert st("中位OS约为对照的7倍。") == UNVERIFIED
    assert st("中位OS延长8.2个月。") == UNVERIFIED
    assert st("中位OS为7个月。") == UNVERIFIED
    monkeypatch.setattr(sg, "ALLOW_RATIO_DIFF_DERIVATION", True)
    assert st("中位OS约为对照的7倍。") == PENDING_INTERPRETATION
    assert st("中位OS延长8.2个月。") == PENDING_INTERPRETATION
    assert st("中位OS为7个月。") == UNVERIFIED


def test_r08_same_kind_value_in_quote_needs_attribution_review() -> None:
    """The digits occur in the quote, but the quote has two arms: which arm the claim's number is
    cannot be checked mechanically, so it is never 'verified'."""
    segs = [Segment("P001", "Median PFS was 21.4 months with drug A versus 8.2 months with placebo.")]
    q = "Median PFS was 21.4 months with drug A versus 8.2 months with placebo"
    st = lambda txt: validate_study_guide_against_segments(_minimal_guide(txt, "P001", q), segs)
    wrong_arm = st("安慰剂组中位PFS为21.4个月。")   # wrong arm: digits match, attribution does not
    assert wrong_arm.item_status["$.tldr_plain_zh[0]"] == PENDING_INTERPRETATION
    assert any(i.code == "ATTRIBUTION_REVIEW" for i in wrong_arm.issues)
    both = st("中位PFS 21.4 vs 8.2个月。")        # both values used: nothing left to misattribute
    assert both.item_status["$.tldr_plain_zh[0]"] == VERIFIED


def test_r08_ci_level_is_not_a_competing_value_but_fake_quote_and_anchor_fail() -> None:
    segs = [Segment("P001", "ORR was 38% (95% CI, 28-49)."), Segment("P002", "Other text.")]
    ok = validate_study_guide_against_segments(_minimal_guide("ORR为38%。", "P001", "ORR was 38% (95% CI, 28-49)"), segs)
    assert ok.item_status["$.tldr_plain_zh[0]"] == VERIFIED
    fake_q = validate_study_guide_against_segments(_minimal_guide("ORR为38%。", "P001", "ORR was 38% in all patients"), segs)
    assert fake_q.item_status["$.tldr_plain_zh[0]"] == UNVERIFIED
    wrong_anchor = validate_study_guide_against_segments(_minimal_guide("ORR为38%。", "P002", "ORR was 38% (95% CI, 28-49)"), segs)
    assert wrong_anchor.item_status["$.tldr_plain_zh[0]"] == UNVERIFIED
    missing_seg = validate_study_guide_against_segments(_minimal_guide("ORR为38%。", "P009", "ORR was 38%"), segs)
    assert missing_seg.item_status["$.tldr_plain_zh[0]"] == UNVERIFIED


def test_r08_number_borrowed_from_elsewhere_in_paragraph_is_not_verified() -> None:
    guide, segs = _cares()
    guide["headline_outcomes"][0]["plain_zh"] += " 中位总生存期 10.6 个月"  # 10.6 is a follow-up IQR bound in P005
    res = validate_study_guide_against_segments(guide, segs)
    assert res.item_status["$.headline_outcomes[0]"] == PENDING_INTERPRETATION
    assert any(i.code == "NUMBER_NOT_IN_QUOTE" for i in res.issues)


# ---------------------------------------------------------------- R-10 JSON repair / retry
from biotrans_audit.study_guide import StudyGuideJSONError, repair_json_text


def _broken_json(gold: dict) -> str:
    txt = json.dumps(gold, ensure_ascii=False, indent=1)
    # the two errors that produce "Expecting ',' delimiter" in small-model output
    txt = txt.replace('"title_zh": "', '"title_zh": "称为"盲态"评估的', 1)
    lines = txt.split("\n")
    k = next(i for i, ln in enumerate(lines) if ln.strip().startswith('"doc_id"'))
    lines[k] = lines[k].rstrip().rstrip(",")
    return "下面是结果：\n```json\n" + "\n".join(lines) + "\n```"


def test_r10_local_repair_fixes_inner_quotes_and_missing_comma() -> None:
    gold, segs = _cares()
    raw = _broken_json(gold)
    try:
        json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        raise AssertionError("fixture should be broken")
    except json.JSONDecodeError:
        pass
    assert json.loads(repair_json_text(raw))["doc_id"] == gold["doc_id"]
    meta: dict = {}
    guide, res, _ = generate_study_guide(segs, "X", LocalModelConfig(model="f"), FEWSHOT, max_examples=0,
                                         call_fn=lambda m, c: raw, meta_out=meta)
    assert meta["json_parse"] == "local_repair" and guide["title_zh"].startswith("称为\"盲态\"")


def test_r10_model_retry_then_clear_failure_with_raw_kept() -> None:
    gold, segs = _cares()
    calls: list[list[dict]] = []

    def flaky(msgs, cfg):
        calls.append(msgs)
        return "{不是 JSON" if len(calls) == 1 else json.dumps(gold, ensure_ascii=False)

    meta: dict = {}
    guide, _, _ = generate_study_guide(segs, "X", LocalModelConfig(model="f"), FEWSHOT, max_examples=0, call_fn=flaky, meta_out=meta)
    assert len(calls) == 2 and "解析错误" in calls[1][-1]["content"] and meta["json_parse"].startswith("model_retry")
    meta2: dict = {}
    try:
        generate_study_guide(segs, "X", LocalModelConfig(model="f"), FEWSHOT, max_examples=0,
                             call_fn=lambda m, c: "还是不行", meta_out=meta2)
        raise AssertionError("must raise")
    except StudyGuideJSONError as exc:
        assert exc.raw == "还是不行" and meta2["json_parse"] == "failed" and meta2["first_attempt_raw"] == "还是不行"

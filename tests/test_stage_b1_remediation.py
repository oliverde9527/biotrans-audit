"""Stage B1 regression tests: one block per remediation item (audits/2026-12-14-remediation-report.md).

Constructed probes are labelled as such; corpus-based checks read only train_pre2026 (plus the
generated v2 split files and the two hand-written reference translations of train documents)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

from biotrans_audit.aligner import AlignedPair, verify_alignment
from biotrans_audit.gate import (
    SEVERITY_HARD_FAIL,
    SEVERITY_WARN,
    _audit_arm_binding,
    _audit_clinical_logic,
    _audit_glossary,
    _audit_modals,
    _audit_numbers,
    extract_numbers,
    run_audit_gate,
)
from biotrans_audit.glossary import load_glossary, select_prompt_terms
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment, segment_file
from biotrans_audit.translator import LocalModelConfig, load_model_profile

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "glossary" / "core_v0.3.yaml"
TERMS = load_glossary(GLOSSARY)
BY_EN = {t.en: t for t in TERMS}


def _prov():
    return ProvenanceBundle.build(source_doc_path=ROOT / "corpus/seeds/smoke_phase3_sample.txt", glossary_path=GLOSSARY,
                                  model_runtime_config={"model": "test"})


def _logic_flags(src: str, tgt: str) -> list[str]:
    p = AlignedPair("P1", src, tgt)
    return [f.rule for f in _audit_clinical_logic(p)[1] + _audit_modals(p)[1] if f.severity == SEVERITY_HARD_FAIL]


# ------------------------------------------------------------------ R04 negation / qualifiers (constructed probes)
R04_PROBES = [
    ("Overall survival data were immature.", "总生存期数据尚不成熟。", True),
    ("Overall survival data were immature.", "总生存期数据尚未达到成熟。", True),
    ("Overall survival data were immature.", "总生存期数据成熟度不足。", True),
    ("Overall survival data were immature in the HER2-negative cohort.", "HER2阴性队列的总生存期数据尚不成熟。", True),
    ("Overall survival data were immature.", "总生存期数据为阴性。", False),
    ("Overall survival was not statistically significant.", "无进展生存期显示统计学显著改善，总生存期也显著改善。", False),
    ("Superiority to warfarin was not demonstrated.", "证明优于华法林，不良事件发生率相似。", False),
    ("Superiority to warfarin was not demonstrated.", "未证明优于华法林。", True),
    ("This endpoint was not adjusted for multiplicity.", "该终点经多重性校正，无不良事件。", False),
    ("This endpoint was not adjusted for multiplicity.", "该终点未经多重性校正。", True),
    ("This endpoint was not adjusted for multiplicity.", "该终点未对多重比较进行校正。", True),
    ("This endpoint was not adjusted for multiplicity.", "该终点未作多重检验调整。", True),
    ("OS was not formally tested for statistical significance.", "OS未经正式的统计学显著性检验。", True),
    ("OS was not formally tested for statistical significance.", "OS未作正式检验。", True),
    ("OS was not formally tested for statistical significance.", "OS没有进行正式检验。", True),
    ("OS was not formally tested; PFS showed no significant difference.", "OS未进行正式检验；PFS无显著差异。", True),
    ("All records shall be archived within 14 days.", "所有记录在14天内归档，以便反应及时。", False),
]


@pytest.mark.parametrize("src,tgt,should_pass", R04_PROBES)
def test_r04_qualifier_probes(src: str, tgt: str, should_pass: bool) -> None:
    assert (not _logic_flags(src, tgt)) == should_pass, (_logic_flags(src, tgt), tgt)


@pytest.mark.parametrize("phrase", [
    "There was no significant difference in OS.", "PFS was not significantly different between arms.",
    "Response rates did not differ significantly.", "The difference was not significant.",
    "OS was not mature at the time of analysis.", "Overall survival (OS) was highly immature.",
])
def test_r04_source_variants_from_train_are_recognised(phrase: str) -> None:
    # Phrasings observed in train_pre2026 that v0.3 did not recognise; an empty translation must now be flagged.
    assert _logic_flags(phrase, "结果如下。")


def test_r04_nominal_p_is_a_warning_that_accepts_mingyi() -> None:
    p = AlignedPair("P1", "nominal p = .134", "p = 0.134")
    assert [f.rule for f in _audit_clinical_logic(p)[1]] == ["CLINICAL_LOGIC_NOMINAL_P"]
    assert not _audit_clinical_logic(AlignedPair("P1", "nominal p = .134", "名义p = 0.134"))[1]


# ------------------------------------------------------------------ R05 term collisions and companions
def test_r05_pd1_and_standard_deviation_do_not_trigger_pd_sd() -> None:
    assert not BY_EN["PD"].matches_source("Patients with PD-L1 TPS >= 50% received an anti-PD-1 antibody.")
    assert BY_EN["PD"].matches_source("PD-L1 status was assessed; 12 patients had PD.")  # genuine PD outside masked spans
    assert not BY_EN["SD"].matches_source("Mean (SD) HbA1c fell by 1.2 (0.9).")


def test_r05_hr_context_masking_keeps_real_hazard_ratio() -> None:
    hr = BY_EN["HR"]
    assert not hr.matches_source("Randomization was stratified by hormone receptor (HR) status.")
    assert hr.matches_source("In HR+ disease, PFS improved (HR 0.51; 95% CI 0.38-0.69).")


@pytest.mark.slow
def test_r05_ideal_translation_probe_has_no_forbidden_mapping_on_train() -> None:
    train = yaml.safe_load((ROOT / "corpus/splits/train_pre2026.yaml").read_text(encoding="utf-8"))["documents"]
    bad = []
    for d in train:
        for s in segment_file(ROOT / d["local_path"]):
            matched = [t for t in TERMS if t.matches_source(s.text)]
            ideal = "；".join(dict.fromkeys(t.zh_preferred for t in matched))
            fs = [f for f in _audit_glossary(AlignedPair(s.seg_id, s.text, ideal), TERMS)[1] if f.rule == "GLOSSARY_FORBIDDEN_MAPPING"]
            if fs:
                bad.append((d["doc_id"], s.seg_id, fs[0].evidence))
    assert not bad, bad[:5]


def test_r05_irc_is_separate_from_blinded_bicr() -> None:
    assert "independent review committee" not in BY_EN["BICR"].en_aliases
    assert BY_EN["IRC"].zh_preferred == "独立审评委员会"


def test_birc_and_bicr_have_distinct_canonical_translations() -> None:
    birc, bicr = BY_EN["BIRC"], BY_EN["BICR"]
    assert birc.matches_source("blinded independent review committee (BIRC)")
    assert not bicr.matches_source("blinded independent review committee (BIRC)")
    assert not birc.matches_source("blinded independent central review (BICR)")
    source = "PFS was assessed by the blinded independent review committee (BIRC)."
    correct = AlignedPair("P1", source, "无进展生存期由盲态独立审查委员会评估。")
    mixup = AlignedPair("P1", source, "无进展生存期由盲态独立中心审查评估。")
    assert _audit_glossary(correct, TERMS)[1] == []
    # Lead ruling (PROJECT_PLAN.md §6.4 R-12): BICR/BIRC remain split, but mix-up is WARN-only (never HARD_FAIL).
    mixup_findings = _audit_glossary(mixup, TERMS)[1]
    assert any(f.rule == "GLOSSARY_PREFERRED_MISSING" and f.severity == SEVERITY_WARN for f in mixup_findings)
    assert not any(f.severity == SEVERITY_HARD_FAIL for f in mixup_findings)


# ------------------------------------------------------------------ R03 numbers bound to arms / invented numbers
@pytest.mark.parametrize("src,tgt,flag", [
    ("ORR was 60% in the treatment group and 20% in the control group.", "治疗组的客观缓解率为20%，对照组为60%。", True),
    ("ORR was 60% in the treatment group and 20% in the control group.", "治疗组的客观缓解率为60%，对照组为20%。", False),
    ("ORR was 60% and 20% in the treatment and control groups, respectively.", "治疗组和对照组的客观缓解率分别为60%和20%。", False),
    ("Patients received camrelizumab 200 mg every 2 weeks or sorafenib 400 mg twice daily.", "患者接受卡瑞利珠单抗400 mg每日两次或索拉非尼200 mg每2周一次。", True),
    ("Patients received camrelizumab 200 mg every 2 weeks or sorafenib 400 mg twice daily.", "患者接受卡瑞利珠单抗200 mg每2周一次或索拉非尼400 mg每日两次。", False),
    ("Median OS was 22.1 months with camrelizumab versus 15.2 months with sorafenib.", "卡瑞利珠单抗组中位OS为15.2个月，索拉非尼组为22.1个月。", True),
])
def test_r03_arm_value_swap(src: str, tgt: str, flag: bool) -> None:
    assert bool(_audit_arm_binding(AlignedPair("P1", src, tgt), TERMS)[1]) == flag


def test_r03_invented_number_is_flagged_and_dates_schedules_are_not() -> None:
    added = _audit_numbers(AlignedPair("P1", "The median PFS was 9.8 months.", "共纳入300例患者，中位PFS为9.8个月。"))[1]
    assert [f.rule for f in added] == ["NUMERIC_ADDED"]
    ok = AlignedPair("P1", "Between June 28, 2019, and eight patients received drug twice daily on day 1.",
                     "2019年6月28日起，8例患者在第1天开始每日2次给药。")
    assert not _audit_numbers(ok)[1]


def test_r03_two_sided_is_a_word_not_a_number() -> None:
    assert extract_numbers("2-sided P = .008") == ["0.008"]


# ------------------------------------------------------------------ R06 prompt injection
def test_r06_longest_span_and_alias_fixes() -> None:
    gate, ref = select_prompt_terms("Trastuzumab deruxtecan was given to stage IV NSCLC patients with VEGFR and ECOG performance status 0-1.", TERMS)
    ens = {t.en for t in gate + ref}
    assert "trastuzumab deruxtecan" in ens and "trastuzumab" not in ens
    assert "intravenous" not in ens  # 'IV' is no longer an alias
    assert "vascular endothelial growth factor receptor" in ens and "vascular endothelial growth factor" not in ens
    assert "ECOG performance status" in ens and "ECOG" not in ens
    assert BY_EN["tezepelumab"].zh_preferred == "特泽利尤单抗"
    assert BY_EN["trastuzumab rezetecan"].zh_preferred == "瑞康曲妥珠单抗"


def test_r06_prompt_only_terms_are_capped_and_separate() -> None:
    from biotrans_audit.translator import build_segment_prompt
    seg = Segment("P1", "BICR-assessed PFS with tislelizumab in NSCLC.")
    gate, ref = select_prompt_terms(seg.text, TERMS)
    _s, u = build_segment_prompt(seg, gate, prompt_style="inst_trans", prompt_only_terms=ref)
    assert "【约束要求】" in u and "1. 【硬性要求】术语对照：" in u and "【注意】参考译名：tislelizumab→替雷利珠单抗" in u
    assert "严禁" not in u  # forbidden-rendering notes are off by default (R16 experiment)


# ------------------------------------------------------------------ R08 / R10 / R11 / R12 evaluation
def test_r08_repo_root_and_locked_split_guard(tmp_path: Path) -> None:
    from biotrans_audit.batch import find_repo_root
    from biotrans_audit.split_guard import AccessGrant, ProtectedSplitError, guard_manifest
    assert find_repo_root(ROOT / "corpus/splits/train_pre2026.yaml") == ROOT
    # stage 3: H1 is an exposed diagnostic set (logged, not refused); the formal hold-out is refused
    dec = guard_manifest(ROOT / "corpus/splits/test_2026_h1.yaml", ROOT, log_path=tmp_path / "log.jsonl")
    assert "test_2026_h1" in dec.logged_sets and not dec.grant_required_sets
    with pytest.raises(ProtectedSplitError):  # metadata-only refusal, no text read
        guard_manifest(ROOT / "corpus/splits/holdout_set_a.yaml", ROOT, log_path=tmp_path / "log.jsonl")
    assert not guard_manifest(ROOT / "corpus/splits/train_pre2026.yaml", ROOT).protected


def test_r10_fdr_vs_fpr() -> None:
    from biotrans_audit.mqm_eval import compute_gate_confusion_metrics
    m = compute_gate_confusion_metrics(tp=0, fp=10, fn=0, tn=990)
    assert m.false_discovery_rate == 1.0 and m.false_positive_rate == 0.01


def test_r11_stratified_estimator_weights_by_inclusion_probability() -> None:
    from biotrans_audit.stats import SampledUnit, stratified_gate_accuracy
    units = [SampledUnit("a", "alarmed", 1.0, errors=1, errors_caught=1, alarms=1, alarms_true=1),
             SampledUnit("b", "alarmed", 1.0, errors=0, errors_caught=0, alarms=1, alarms_true=0),
             SampledUnit("c", "clean", 0.1, errors=1, errors_caught=0, alarms=0, alarms_true=0),
             SampledUnit("d", "clean", 0.1, errors=0, errors_caught=0, alarms=0, alarms_true=0)]
    r = stratified_gate_accuracy(units, n_boot=200)
    assert r["precision"] == 0.5
    assert abs(r["recall"] - 1 / 11) < 1e-9  # one caught vs ten weighted misses in the clean stratum


def test_r12_paired_bootstrap_uses_trial_families() -> None:
    from biotrans_audit.stats import DocumentClaimSummary as D, paired_cluster_bootstrap_diff
    a = [D("d1", 10, 5, 0), D("d2", 10, 5, 0), D("d3", 10, 5, 0)]
    b = [D("d1", 10, 1, 0), D("d2", 10, 1, 0), D("d3", 10, 1, 0)]
    r = paired_cluster_bootstrap_diff(a, b, cluster_of={"d1": "F1", "d2": "F1", "d3": "F2"}, n_boot=200)
    assert r.n_clusters == 2 and round(r.diff_b_minus_a, 4) == -0.4 and r.ci_low == r.ci_high == r.diff_b_minus_a


# ------------------------------------------------------------------ R13 blind evaluation integrity
def _ev():
    spec = importlib.util.spec_from_file_location("bhe", ROOT / "scripts" / "build_human_eval_html.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_r13_missing_duplicates_and_out_of_scale(tmp_path: Path) -> None:
    ev = _ev()
    src = tmp_path / "s.txt"
    src.write_text("Para one.\n\nPara two.", encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps({"model": "MA", "segments": {"P001": "一", "P002": "二"}}, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"model": "MB", "segments": {"P001": "一"}}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit):  # a missing translation is not silently dropped
        ev.build(str(src), str(tmp_path / "a.json"), str(tmp_path / "b.json"), str(tmp_path / "e.html"), str(tmp_path / "k.json"), 1, None)
    info = ev.build(str(src), str(tmp_path / "a.json"), str(tmp_path / "b.json"), str(tmp_path / "e.html"), str(tmp_path / "k.json"), 1, None,
                    allow_missing=True)
    assert info["missing_segments"] == [{"seg_id": "P002", "missing_in": ["Y"]}]
    base = {"eval_id": info["eval_id"], "key_commitment": info["commitment"], "exported_at": "2026-12-14T10:00:00Z"}
    good = dict(base, rater="R1", ratings=[{"seg_id": "P001", "term_a": 4, "term_b": 3, "flu_a": 4, "flu_b": 4, "winner": "A"}])
    bad = dict(base, rater="R2", ratings=[{"seg_id": "P001", "term_a": 99, "term_b": 3, "flu_a": 4, "flu_b": 4, "winner": "A"}])
    anon = dict(base, rater="", ratings=good["ratings"])
    files = []
    for i, r in enumerate([good, good, bad, anon]):
        f = tmp_path / f"r{i}.json"
        f.write_text(json.dumps(r), encoding="utf-8")
        files.append(str(f))
    out = ev.score(str(tmp_path / "k.json"), files)
    assert out["valid_raters"] == 2 and out["duplicate_identical_files"] == 1
    assert out["rated_paragraph_judgements"] == 1 and len(out["rejected_rows"]) == 1 and len(out["rejected_files"]) == 1
    assert out["untranslated_paragraphs"]["MB"] == ["P002"]
    assert out["mean_terminology"]["MA"] in (3, 4)  # the 99 never enters a mean


# ------------------------------------------------------------------ R15 / R16 protocol and provenance
def test_r15_cli_keeps_profile_options() -> None:
    import argparse
    from biotrans_audit.cli import resolve_model_config
    args = argparse.Namespace(mock_demo=False, profile="index-translate-9b", profiles_file=str(ROOT / "models/profiles.yaml"),
                              model=None, base_url=None, quant=None, seed=42)
    cfg = resolve_model_config(args)
    assert cfg.prompt_style == "inst_trans" and cfg.disable_thinking_kwarg is True


def test_r16_runtime_hash_covers_prompt_template() -> None:
    meta = LocalModelConfig().runtime_metadata()
    assert len(meta["prompt_template_sha256"]) == 64 and "api_key" not in meta


# ------------------------------------------------------------------ R17 / R19 / R01 data and distribution
def test_r17_errata_and_manifest_correction() -> None:
    man = {d["doc_id"]: d for d in yaml.safe_load((ROOT / "corpus/manifest.yaml").read_text(encoding="utf-8"))["documents"]}
    assert "ovarian" in man["CN500-APAT-P3-01"]["indication"]
    errata = yaml.safe_load((ROOT / "corpus/splits/errata.yaml").read_text(encoding="utf-8"))["errata"]
    assert errata[0]["doc_id"] == "CN500-APAT-P3-01"


def test_r01_v2_splits_exclude_cross_family_documents() -> None:
    v2 = ROOT / "corpus" / "splits_v2"
    if not v2.exists():
        pytest.skip("run scripts/build_splits_v2.py first")
    lock = json.loads((v2 / "split_lock_v2.json").read_text(encoding="utf-8"))
    assert lock["doc_id_overlap_between_v2_splits"] == 0
    mapping = json.loads((v2 / "old_to_new_mapping.json").read_text(encoding="utf-8"))
    assert mapping["CN20-BGNE-TISL-P3-01"]["v2"] == "excluded_cross_family"
    test_ids = {d["doc_id"] for d in yaml.safe_load((v2 / "test_2026_h1.yaml").read_text(encoding="utf-8"))["documents"]}
    assert "CN20-BGNE-TISL-P3-01" not in test_ids


def test_reference_translations_pass_with_zero_alarms() -> None:
    tr = yaml.safe_load((ROOT / "prompts/study_guide_demo_translations.yaml").read_text(encoding="utf-8"))["documents"]
    paths = {"CN500-CAMR-CARES310": "corpus/seeds/CN500-CAMR-CARES310.txt",
             "CN20-HR-SHRA1811-P1-01": "corpus/seeds/CN_TOP20/CN20-HR-SHRA1811-P1-01.txt"}
    for did, rel in paths.items():
        segs = segment_file(ROOT / rel)
        rep = run_audit_gate(verify_alignment(segs, tr[did]["segments"]), TERMS, _prov())
        assert rep.status == "PASS", [(s.seg_id, f.rule, f.message) for s in rep.segments for f in s.findings]

"""Stage A4 tests: Clinical MQM scorer, Gate Precision/Recall/F1 confusion matrix, and 3-arm ablation runner."""

from __future__ import annotations

from pathlib import Path

from biotrans_audit.glossary import GlossaryTerm
from biotrans_audit.mqm_eval import (
    compute_clinical_mqm,
    compute_gate_confusion_metrics,
    run_three_arm_ablation,
)
from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import LocalModelConfig

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_V03 = ROOT / "glossary" / "core_v0.3.yaml"


def test_clinical_mqm_scoring_math() -> None:
    # 1000 chars, 1 critical (-25), 2 major (-10), 3 minor (-3) => penalty 38 => score 62.0
    score = compute_clinical_mqm(total_zh_chars=1000, critical_errors=1, major_errors=2, minor_errors=3)
    assert score.total_penalty_points == 38.0
    assert score.penalty_per_1k_chars == 38.0
    assert score.mqm_score_100 == 62.0


def test_gate_confusion_metrics_precision_recall_f1() -> None:
    m = compute_gate_confusion_metrics(tp=18, fp=2, fn=1, tn=200)
    assert m.precision == 0.9
    assert m.false_discovery_rate == 0.1  # FP/(TP+FP)
    assert m.false_positive_rate == round(2 / 202, 4)  # FP/(FP+TN)
    assert m.recall == round(18 / 19, 4)
    assert m.f1 is not None and m.f1 > 0.91


def test_three_arm_ablation_end_to_end(tmp_path: Path) -> None:
    manifest = tmp_path / "mini_split.yaml"
    manifest.write_text(
        "schema_version: '0.2.0'\ndocuments:\n"
        "  - doc_id: 'SMOKE-001'\n"
        "    tier: 'MNC_TOP50'\n"
        "    local_path: 'corpus/seeds/smoke_phase3_sample.txt'\n",
        encoding="utf-8",
    )

    def ablation_mock(seg: Segment, matched_terms: list[GlossaryTerm]) -> str:
        # Simulate real effect of glossary injection:
        # Without glossary (matched_terms is empty), bare model mistranslates 'protocol deviation' as forbidden '方案违背' in P004!
        has_glossary = len(matched_terms) > 0
        if seg.seg_id == "P004" and not has_glossary:
            return "所有方案违背记录应当在研究中心核查后14天内归档至电子临床试验主文件（eTMF）。"
        clean_map = {
            "P001": "在这项随机、双盲、III期临床研究（n=614）中，意向治疗（ITT）人群患者接受每3周（Q3W）5.4 mg/kg Demo-ADC-01或每3周（Q3W）75 mg/m2多西他赛。",
            "P002": "在预设的期中分析中，盲态独立中心审评（BICR）评估的中位无进展生存期（mPFS）为9.8个月对比5.6个月（风险比HR 0.68；95%置信区间CI 0.54-0.85；双侧P=0.002）。客观缓解率（ORR）为52.4%对比21.3%。",
            "P003": "在安全性分析集（SAS）中，46.2%的患者发生3级及以上治疗期间出现的不良事件（TEAE），11.5%的患者发生导致停药的治疗相关不良事件（TRAE）。未观察到新的严重不良事件（SAE）。",
            "P004": "所有方案偏离（protocol deviation）记录应当在核查后14天内归档至电子临床试验主文件（eTMF）。",
        }
        return clean_map[seg.seg_id]

    cfg = LocalModelConfig(
        model="mock-index-9b",
        base_url="offline://mock",
        quant="MOCK",
        prompt_style="inst_trans",
        profile_name="mock-index-9b",
    )
    summary = run_three_arm_ablation(
        split_manifest_path=manifest,
        glossary_path=GLOSSARY_V03,
        base_config=cfg,
        output_dir=tmp_path / "ablation_out",
        repo_root=ROOT,
        n_boot=200,
        mock_fn=ablation_mock,
    )

    assert summary["arm1_bare_baseline"]["bootstrap"]["flagged_count"] > 0
    assert summary["arm2_glossary_only"]["bootstrap"]["flagged_count"] == 0
    # Arm 3 is a ledger of Arm 2 output, reconciled segment by segment (no pre-written zero)
    tot = summary["arm3_release_policy"]
    assert tot["segments"] == tot["released"] + tot["pending_review"] + tot["quarantined"] + tot["failed"] == 4
    assert summary["paired_arm2_minus_arm1"]["diff_b_minus_a"] < 0
    assert "provisional_mqm" not in summary["arm1_bare_baseline"]  # alarms are not MQM
    assert (Path(summary["run_dir"]) / "ablation_summary.md").exists()
    assert (Path(summary["run_dir"]) / "arm3_release_ledger.json").exists()


def test_three_arm_combines_manifests_in_one_ledger(tmp_path: Path) -> None:
    import json

    manifests = []
    for doc in ("CLINICAL-MOCK", "REGULATORY-MOCK"):
        src = tmp_path / f"{doc}.txt"
        src.write_text("See the supplemental appendix.\n", encoding="utf-8")
        manifest = tmp_path / f"{doc}.yaml"
        manifest.write_text(json.dumps({"documents": [{"doc_id": doc, "tier": "SYNTHETIC", "local_path": str(src)}]}),
                            encoding="utf-8")
        manifests.append(manifest)

    config = LocalModelConfig(model="mock", base_url="offline://mock", quant="MOCK", profile_name="mock")
    summary = run_three_arm_ablation(manifests, GLOSSARY_V03, config, tmp_path / "out", repo_root=ROOT,
                                     n_boot=20, mock_fn=lambda *_: "见补充附录。")
    ledger = json.loads((Path(summary["run_dir"]) / "arm3_release_ledger.json").read_text(encoding="utf-8"))
    assert {row["doc_id"] for row in ledger["ledger"]} == {"CLINICAL-MOCK", "REGULATORY-MOCK"}
    assert ledger["totals"]["documents"] == ledger["totals"]["released"] == 2

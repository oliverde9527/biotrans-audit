"""Stage 3, item 1: model-call failures (timeout / request failure / empty response) and the human review loop."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import LocalModelConfig, TranslationError, translate_single_segment

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "glossary" / "core_v0.3.yaml"


def _server(behaviour: str):
    calls = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            calls["n"] += 1
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if behaviour == "slow":
                time.sleep(1.5)
            if behaviour == "http500":
                self.send_response(500)
                self.end_headers()
                return
            content = {"empty": "", "think_only": "<think>long reasoning</think>", "ok": "患者入组。", "slow": "迟到的译文"}.get(behaviour, "")
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


def _cfg(port: int, **kw) -> LocalModelConfig:
    return LocalModelConfig(model="m", base_url=f"http://127.0.0.1:{port}/v1", timeout_sec=kw.pop("timeout_sec", 5),
                            retry_backoff_sec=0, use_glossary=False, **kw)


@pytest.mark.parametrize("behaviour,kind,transient", [
    ("slow", "timeout", True), ("http500", "http_error", True), ("empty", "empty_response", False), ("think_only", "empty_response", False),
])
def test_model_failures_are_typed_located_and_retried(behaviour: str, kind: str, transient: bool) -> None:
    srv, calls = _server(behaviour)
    try:
        with pytest.raises(TranslationError) as ei:
            translate_single_segment(Segment("P007", "Patients were enrolled."), [], _cfg(srv.server_port, timeout_sec=1, max_retries=1))
    finally:
        srv.shutdown()
    e = ei.value
    assert e.kind == kind and e.seg_id == "P007" and e.attempts == (2 if transient else 1)
    assert calls["n"] == (2 if transient else 1)
    assert "segment P007" in e.summary()


def test_connection_refused_is_request_failed() -> None:
    srv, _ = _server("ok")
    port = srv.server_port
    srv.shutdown()
    srv.server_close()
    with pytest.raises(TranslationError) as ei:
        translate_single_segment(Segment("P001", "x"), [], _cfg(port, max_retries=0))
    assert ei.value.kind in ("request_failed", "timeout")


def test_batch_records_translation_failure_with_document_segment_and_reason(tmp_path: Path) -> None:
    from biotrans_audit import batch
    srv, _ = _server("empty")
    src = tmp_path / "a.txt"
    src.write_text("Patients were enrolled.", encoding="utf-8")
    man = tmp_path / "m.yaml"
    man.write_text(yaml.safe_dump({"documents": [{"doc_id": "DOC-EMPTY", "tier": "SYNTH", "local_path": str(src)}]}), encoding="utf-8")
    try:
        res = batch.run_batch(man, GLOSSARY, _cfg(srv.server_port, max_retries=0), tmp_path / "out", repo_root=tmp_path)
    finally:
        srv.shutdown()
    assert res[0].status == "TRANSLATION_FAIL" and batch.batch_exit_code(res) == 2
    summ = json.loads(next((tmp_path / "out").glob("*_batch_summary.json")).read_text(encoding="utf-8"))
    assert summ["failures"][0]["doc_id"] == "DOC-EMPTY" and "segment P001: empty_response" in summ["failures"][0]["reason"]


# ------------------------------------------------------------------ review loop
@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    import subprocess, sys  # noqa: E401
    out = tmp_path_factory.mktemp("rehearsal")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "rehearse_review_flow.py"), str(out)], check=True,
                   capture_output=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})
    return json.loads((out / "rehearsal_report.json").read_text(encoding="utf-8"))


def test_rehearsal_alarm_review_final_disposition(rehearsal) -> None:
    assert rehearsal["worksheet_items"] == ["DOC-ADDED#P001", "DOC-UNIT#P001"]
    r1, r2 = rehearsal["after_round1"], rehearsal["after_round2"]
    assert r1["undecided"] == 1 and r1["rejected"] == 1                      # held and undecided -> not released
    assert r2 == {**r2, "released_auto": 2, "released_corrected": 1, "rejected": 1, "undecided": 0, "failed_documents": 2}
    assert rehearsal["review_log_valid"] is True
    fails = {f["doc_id"]: f["reason"] for s in rehearsal["batch_summaries"].values() for f in s["failures"]}
    assert "segment P002: timeout" in fails["DOC-TIMEOUT"] and "FileNotFoundError" in fails["DOC-MISSING"]


def test_invalid_or_stale_decisions_are_refused_and_log_tamper_detected(rehearsal) -> None:
    from biotrans_audit.review import ReviewError, apply_review_decisions, verify_review_log
    run_dir = Path(rehearsal["run_dir"])
    ws = json.loads((run_dir / "review_worksheet.json").read_text(encoding="utf-8"))
    item = next(i for i in ws["items"] if i["item_id"] == "DOC-UNIT#P001")
    bad = tmp = run_dir / "bad.json"
    cases = [
        dict(item, decision="approve_as_is", error_severity="none", reviewer="R2"),                       # override HARD_FAIL w/o rationale
        dict(item, decision="reject", error_severity="major", reviewer="R2", rationale="x", tgt_sha256="0" * 64),  # stale
        dict(item, decision="approve_with_correction", error_severity="major", reviewer="R2",
             corrected_translation="患者接受研究药物5 mg/m2，每3周一次。"),                               # correction still fails gate
        dict(item, decision="reject", error_severity="major", reviewer="", rationale="x"),                # no reviewer
    ]
    for c in cases:
        tmp.write_text(json.dumps([c], ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ReviewError):
            apply_review_decisions(run_dir, bad, GLOSSARY)
    assert verify_review_log(run_dir)
    log = run_dir / "review_log.jsonl"
    original = log.read_text(encoding="utf-8")
    log.write_text(original.replace('"critical"', '"minor"'), encoding="utf-8")
    try:
        assert not verify_review_log(run_dir)
    finally:
        log.write_text(original, encoding="utf-8")


# ------------------------------------------------------------------ item 2: dataset roles and all reading entry points
def test_roles_formal_holdouts_refused_diagnostic_logged(tmp_path: Path) -> None:
    from biotrans_audit.split_guard import ProtectedSplitError, classify_manifest, guard_manifest, load_registry
    reg = {p.name: p.role for p in load_registry(ROOT)}
    assert reg["HOLDOUT_SET_A"] == reg["HOLDOUT_SET_B"] == "grant_required"
    assert reg["regulatory_labels_eval"] == reg["test_2026_h1"] == reg["val_2026_h2"] == "logged"
    log = tmp_path / "access.log"
    for formal in ("corpus/splits/holdout_set_a.yaml", "corpus/splits/holdout_set_b.yaml"):
        with pytest.raises(ProtectedSplitError):
            guard_manifest(ROOT / formal, ROOT, log_path=log)
    dec = guard_manifest(ROOT / "corpus/manifest_claude.yaml", ROOT, log_path=log, entry="test")
    assert dec.logged_sets == ["regulatory_labels_eval", "v2:regulatory_labels_dev"]
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["entry"] == "test" and entry["reason"] == "diagnostic access (logged)"


@pytest.mark.parametrize("argv_builder", [
    lambda f: ["biotrans_audit.cli", ["--input", f, "--mock-demo"]],
    lambda f: ["biotrans_audit.study_guide", ["render", "--source", f, "--guide", "x.json", "--out", "x.html"]],
    lambda f: ["biotrans_audit.study_guide", ["generate", "--source", f, "--out", "x.json"]],
])
def test_single_document_entry_points_refuse_formal_holdout_files(argv_builder) -> None:
    import importlib
    from biotrans_audit.split_guard import ProtectedSplitError
    mod, argv = argv_builder(str(ROOT / "corpus/holdout_set_b_texts/XX00-01.txt"))
    with pytest.raises(ProtectedSplitError):
        importlib.import_module(mod).main(argv)


def test_validator_cli_refuses_formal_holdout_manifest() -> None:
    from biotrans_audit import corpus_validator
    from biotrans_audit.split_guard import ProtectedSplitError
    with pytest.raises(ProtectedSplitError):
        corpus_validator.main(["--manifest", str(ROOT / "corpus/splits/holdout_set_b.yaml")])


def test_independence_registry_matches_report() -> None:
    ind = yaml.safe_load((ROOT / "corpus/splits/holdout_set_a_independence.yaml").read_text(encoding="utf-8"))
    rep = json.loads((ROOT / "audits/evidence/2026-12-14-stage3/holdout_independence.json").read_text(encoding="utf-8"))
    verdict = {d["doc_id"]: d["verdict"] for d in rep["documents"]}
    assert sorted(ind["primary_analysis"]) == sorted(k for k, v in verdict.items() if v == "independent_registry_checked")
    assert sorted(ind["sensitivity_only"]) == sorted(k for k, v in verdict.items() if v == "no_registry_id_unverified")
    lock = json.loads((ROOT / "corpus/splits/holdout_set_a_lock.json").read_text(encoding="utf-8"))
    assert ind["lock_manifest_sha256"] == lock["locks"][0]["split_manifest_sha256"]


# ------------------------------------------------------------------ item 3: evaluation protocol
def test_protocol_sampling_adjudication_and_scoring_recover_truth() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("reh", ROOT / "scripts" / "rehearse_evaluation.py")
    reh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reh)  # type: ignore[union-attr]
    from biotrans_audit.eval_protocol import adjudicate, draw_sample, load_protocol, score
    protocol = load_protocol(ROOT / "protocols" / "evaluation_protocol_v1.yaml")
    units, truth = reh.synthetic_population()
    sample = draw_sample(units, protocol)
    assert sample == draw_sample(units, protocol)  # seeded, reproducible
    assert all(u["inclusion_prob"] == 1.0 for u in sample if u["stratum"] == "hard_fail")
    ids = [u["unit_id"] for u in sample]
    final = adjudicate({i: truth[i] for i in ids}, {i: truth[i] for i in ids}, {})
    res = score(sample, final, protocol, {"segments_total": len(units)})
    tv = reh.true_values(units, truth, protocol["alarm_error_matching"]["rule_category_map"])
    for k in ("recall_critical", "precision_hard_fail", "residual_critical_released"):
        lo, hi = res["primary"][k]["ci95"]
        assert lo <= tv[k] <= hi, (k, tv[k], res["primary"][k])
    assert res["denominators"]["units_with_incomplete_annotation"] == []


def test_adjudication_requires_arbiter_for_single_reviewer_errors() -> None:
    from biotrans_audit.eval_protocol import adjudicate, cohen_kappa
    a = {"U1": [{"error_id": "a1", "category": "number", "severity": "critical", "src_span": [0, 10]}]}
    b = {"U1": [{"error_id": "b1", "category": "number", "severity": "major", "src_span": [5, 12]},
                {"error_id": "b2", "category": "fluency", "severity": "minor", "src_span": [20, 25]}]}
    with pytest.raises(ValueError, match="arbiter decisions missing"):
        adjudicate(a, b, {})
    final = adjudicate(a, b, {"U1|B|b2": {"keep": False}})
    assert final["U1"] == [{"category": "number", "severity": "critical", "src_span": [0, 10], "source": "both"}]
    assert cohen_kappa(["U1"], a, b) is None or isinstance(cohen_kappa(["U1"], a, b), float)


def test_denominators_come_from_ledger(rehearsal) -> None:
    from biotrans_audit.eval_protocol import units_from_run
    units, den = units_from_run(rehearsal["run_dir"])
    assert den["documents_failed"] == 2 and den["segments_pending_review"] == 1 and den["segments_quarantined"] == 1
    assert {u["stratum"] for u in units} == {"hard_fail", "review", "released_clean"}


# ------------------------------------------------------------------ item 4: frozen run configuration
def test_freeze_verify_detects_drift(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("frc", ROOT / "scripts" / "freeze_run_config.py")
    frc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frc)  # type: ignore[union-attr]
    lock = json.loads((ROOT / "runs/first_run.lock.json").read_text(encoding="utf-8"))
    assert lock["weights"]["published_sha256"] == "9cc6758b0007f4cbf42ea3400768cbff91ae74ef8d640e467158348426d33713"
    assert set(lock["readiness_gates"].keys()) == set(frc.READINESS_KEYS)
    assert lock["ready_for_formal_run"] is False
    assert lock["ready_for_formal_run"] == all(lock["readiness_gates"].values())
    snap = frc.snapshot()
    snap["files"]["glossary"]["glossary/core_v0.3.yaml"] = "0" * 64  # simulate a changed glossary
    fake = tmp_path / "lock.json"
    fake.write_text(json.dumps(dict(lock, files=snap["files"], prompt_template_sha256=snap["prompt_template_sha256"],
                                    translation_profile=snap["translation_profile"])), encoding="utf-8")
    monkeypatch.setattr(frc, "LOCK", fake)
    drift = frc.verify()
    assert drift == ["glossary/core_v0.3.yaml: 990000000002 -> " + frc.sha_file(ROOT / "glossary/core_v0.3.yaml")[:12]]


# ------------------------------------------------------------------ round 3: negation binding and analysis groups
@pytest.mark.parametrize("src,tgt,should_flag", [
    ("Overall survival was not statistically significant.", "总生存期获得非常显著的统计学改善。", True),
    ("Overall survival was not statistically significant.", "患者无需调整剂量即可显著延长总生存期。", True),
    ("Overall survival was not statistically significant.", "不少患者的总生存期获得统计学显著延长。", True),
    ("All records shall be archived within 14 days.", "所有记录在14天内归档，以备应急调阅。", True),
    ("Overall survival was not statistically significant.", "总生存期改善在统计学上并不显著。", False),
    ("Overall survival was not statistically significant.", "两组差异不具有统计学意义。", False),
    ("Overall survival was not statistically significant.", "两组间未观察到显著差异。", False),
    ("Overall survival was not statistically significant.", "OS差异未达统计学显著。", False),
    ("Superiority to warfarin was not demonstrated.", "并不比华法林更优。", True),
    ("Superiority to warfarin was not demonstrated.", "相较华法林不具优效性。", True),
    ("The drug was not superior to warfarin.", "该药不优于华法林。", False),
    ("Superiority to warfarin was not demonstrated.", "非劣效成立，并证明优于华法林。", True),
    ("All records shall be archived within 14 days.", "所有记录应于14天内予以归档。", False),
    ("All records shall be archived within 14 days.", "全部记录务必在14天内归档。", False),
])
def test_round3_negation_and_shall_binding(src, tgt, should_flag) -> None:
    from biotrans_audit import gate as G
    from biotrans_audit.aligner import AlignedPair
    p = AlignedPair("X", src, tgt)
    hard = [f for f in G._audit_clinical_logic(p)[1] + G._audit_modals(p)[1] if f.severity == G.SEVERITY_HARD_FAIL]
    assert bool(hard) is should_flag, (tgt, [f.rule for f in hard])


@pytest.mark.parametrize("src,wrong,faithful,rule", [
    ("Overall survival was not statistically significant. There was no significant difference in progression-free survival.",
     "总生存期显著改善。无进展生存期未见显著差异。",
     "无进展生存期未见显著差异。总生存期也无统计学显著差异。", "CLINICAL_LOGIC_NEGATION"),
    ("OS and PFS were not statistically significant.",
     "OS和PFS均显著改善，但客观缓解率无显著差异。",
     "OS和PFS均未见显著差异。", "CLINICAL_LOGIC_NEGATION"),
    ("There was no significant difference in OS and PFS.",
     "OS有显著差异，PFS无显著差异。",
     "PFS未见显著差异，OS差异也不具有统计学意义。", "CLINICAL_LOGIC_NEGATION"),
    ("All records shall be archived within 14 days. The quality department shall be notified after archival.",
     "所有记录可在14天内归档，归档后应通知质量部门。",
     "应在归档后通知质量部门，所有记录须在14天内归档。", "REGULATORY_MODAL_SHALL"),
    ("The investigator shall archive the records and notify the quality department.",
     "研究者应归档记录并可通知质量部门。",
     "研究者应归档记录并通知质量部门。", "REGULATORY_MODAL_SHALL"),
    ("All records shall be archived within 14 days.", "所有记录在14天内归档，以备应诉。",
     "所有记录的归档必须在14天内完成。", "REGULATORY_MODAL_SHALL"),
    ("The records shall not be archived before review.", "审查前应归档记录。",
     "审查前不得将记录归档。", "REGULATORY_MODAL_SHALL"),
    ("Superiority to warfarin was not demonstrated.", "结果证明该药疗效不优于华法林。",
     "结果未显示出比华法林更好的疗效。", "CLINICAL_LOGIC_SUPERIORITY_NOT_SHOWN"),
    ("Superiority to warfarin was not demonstrated.", "尚未证实该药不优于华法林。",
     "试验未能证实该药优于华法林。", "CLINICAL_LOGIC_SUPERIORITY_NOT_SHOWN"),
])
def test_p0_preserves_claim_scope_and_evidential_strength(src, wrong, faithful, rule) -> None:
    from biotrans_audit import gate as G
    from biotrans_audit.aligner import AlignedPair
    bad, good = AlignedPair("P001", src, wrong), AlignedPair("P001", src, faithful)
    assert rule in {f.rule for f in G._audit_clinical_logic(bad)[1] + G._audit_modals(bad)[1]}
    assert G._audit_clinical_logic(good)[1] + G._audit_modals(good)[1] == []


def _syn_units(doc_ids, per_doc=4):
    return [{"unit_id": f"{d}#P{i:03d}", "doc_id": d, "seg_id": f"P{i:03d}", "stratum": "released_clean" if i % 2 else "hard_fail",
             "alarms": {} if i % 2 else {"NUMERIC_CONSERVATION": "HARD_FAIL"}, "missing_translation": False}
            for d in doc_ids for i in range(1, per_doc + 1)]


def _syn_ledger(units, failed_docs=()):
    rows = {}
    for u in units:
        r = rows.setdefault(u["doc_id"], {"doc_id": u["doc_id"], "status": "PASS", "segments": 0, "released": [], "pending_review": [],
                                          "quarantined": [], "failed": 0})
        r["segments"] += 1
        (r["released"] if u["stratum"] == "released_clean" else r["quarantined"]).append(u["seg_id"])
    for d in failed_docs:
        rows[d] = {"doc_id": d, "status": "PROCESSING_FAIL", "segments": 0, "released": [], "pending_review": [], "quarantined": [], "failed": 0}
    return {"ledger": list(rows.values())}


def test_groups_scored_on_separate_frames_and_reconciled() -> None:
    from biotrans_audit.eval_protocol import load_protocol, score_by_group
    protocol = load_protocol(ROOT / "protocols" / "evaluation_protocol_v1.yaml")
    groups = {"clinical_primary": {"A1", "A2"}, "clinical_sensitivity": {"S1"}, "regulatory": {"R1", "R2"}}
    units = _syn_units(["A1", "A2", "S1", "R1"])  # R2 never reached the ledger
    final = {u["unit_id"]: ([{"category": "number", "severity": "critical", "src_span": [0, 5]}] if u["stratum"] == "hard_fail" else [])
             for u in units}
    res = score_by_group(units, _syn_ledger(units), final, protocol, groups)
    assert res["pooled"] is False
    g = res["groups"]
    assert g["clinical_primary"]["denominators"]["segments_total"] == 8
    assert g["clinical_sensitivity"]["denominators"]["segments_total"] == 4
    assert g["regulatory"]["denominators"]["documents_missing_from_run"] == ["R2"]
    assert all(r["denominators"]["reconciles"] for r in g.values())
    sampled = {name: sum(r["denominators"]["units_sampled"].values()) for name, r in g.items()}
    assert sampled == {"clinical_primary": 8, "clinical_sensitivity": 4, "regulatory": 4}


def test_units_outside_groups_are_refused_and_overlap_detected(tmp_path: Path) -> None:
    from biotrans_audit.eval_protocol import GroupingError, analysis_groups, load_protocol, score_by_group
    protocol = load_protocol(ROOT / "protocols" / "evaluation_protocol_v1.yaml")
    units = _syn_units(["A1", "X9"])
    with pytest.raises(GroupingError, match="outside every analysis group"):
        score_by_group(units, _syn_ledger(units), {}, protocol, {"clinical_primary": {"A1"}, "clinical_sensitivity": set(), "regulatory": set()})
    real = analysis_groups(protocol, ROOT)
    assert {k: len(v) for k, v in real.items()} == {"clinical_primary": 13, "clinical_sensitivity": 7, "regulatory": 10}


def test_failed_document_counted_in_its_group() -> None:
    from biotrans_audit.eval_protocol import group_denominators
    units = _syn_units(["A1"])
    den = group_denominators(_syn_ledger(units, failed_docs=["A2"]), {"A1", "A2"}, units, {"A1", "A2"})
    assert den["documents_failed"] == ["A2"] and den["documents_expected"] == 2 and den["reconciles"]


def test_p0_formal_cli_refuses_partial_and_inconsistent_inputs(tmp_path: Path, capsys) -> None:
    from biotrans_audit.eval_protocol import analysis_groups, load_protocol, main

    groups = analysis_groups(load_protocol(ROOT / "protocols/evaluation_protocol_v1.yaml"), ROOT)
    docs = sorted(set().union(*groups.values()))
    failed_doc = sorted(groups["regulatory"])[-1]
    drug_doc = sorted(groups["clinical_primary"])[0]
    info_doc = sorted(groups["clinical_primary"])[1]
    arm = tmp_path / "synthetic_arm2_glossary"
    arm.mkdir()
    arbiter = tmp_path / "arbiter.json"
    reviewer_a, reviewer_b = tmp_path / "reviewer-a.json", tmp_path / "reviewer-b.json"
    output = tmp_path / "scores.json"
    ledger = tmp_path / "arm3_release_ledger.json"
    args = ["--root", str(ROOT), "--run-dir", str(tmp_path), "--arbiter", str(arbiter),
            "--reviewer-a", str(reviewer_a), "--reviewer-b", str(reviewer_b), "--out", str(output)]

    rows, final = [], {}
    for doc in docs:
        row = {"doc_id": doc, "status": "PASS", "segments": 1, "failed": 0, "released": ["P001"],
               "pending_review": [], "quarantined": [], "released_with_minor_warn": []}
        rows.append(row)
        if doc == failed_doc:
            row.update(status="TRANSLATION_FAIL", released=[], failed=1, failure_reason="synthetic timeout")
            continue
        findings = []
        if doc == drug_doc:
            findings = [{"rule": "DRUG_INN_MISMATCH", "severity": "WARN", "requires_review": True},
                        {"rule": "NUMERIC_ADDED_MINOR", "severity": "WARN", "requires_review": False}]
            row.update(status="WARN", released=[], pending_review=["P001"])
        if doc == info_doc:
            findings = [{"rule": "NUMERIC_REPEAT_MERGED", "severity": "WARN", "requires_review": False}]
            row.update(status="WARN", released_with_minor_warn=["P001"])
        audit = {"segments": [{"seg_id": "P001", "status": row["status"], "src_text": "source", "tgt_text": "译文", "findings": findings}]}
        (arm / (doc + ".audit.json")).write_text(json.dumps(audit), encoding="utf-8")
        final[doc + "#P001"] = [{"error_id": "e1", "category": "terminology", "severity": "critical",
                                       "src_span": [0, 2]}] if doc == drug_doc else []

    meta = {"_meta": {"protocol_id": "biotrans-eval-v1", "version": "1.0"}}

    def dump(data):
        return json.dumps(dict(meta, **data))

    def write_ledger(entries):
        totals = {"documents": len(entries), "failed_documents": sum(bool(r["failed"]) for r in entries),
                  "segments": sum(r["segments"] for r in entries), "failed": sum(r["failed"] for r in entries)}
        totals.update({k: sum(len(r[k]) for r in entries) for k in ("released", "pending_review", "quarantined")})
        ledger.write_text(json.dumps({"totals": totals, "ledger": entries}), encoding="utf-8")

    def set_reviewers(data_a, data_b=None, rulings=None):
        reviewer_a.write_text(dump(data_a), encoding="utf-8")
        reviewer_b.write_text(dump(data_a if data_b is None else data_b), encoding="utf-8")
        arbiter.write_text(dump(rulings or {}), encoding="utf-8")

    set_reviewers(final)
    write_ledger([next(r for r in rows if r["doc_id"] == min(group)) for group in groups.values()])
    assert main(args) == 2 and "ledger document coverage invalid" in capsys.readouterr().err and not output.exists()

    write_ledger(rows)
    missing_ruling = {k: v for k, v in final.items() if k != drug_doc + "#P001"}
    set_reviewers(missing_ruling)
    assert main(args) == 2 and "adjudication missing" in capsys.readouterr().err and not output.exists()

    set_reviewers(final)
    wrong_disposition = [dict(r, pending_review=["P002"]) if r["doc_id"] == drug_doc else r for r in rows]
    write_ledger(wrong_disposition)
    assert main(args) == 2 and "disagree on pending_review" in capsys.readouterr().err and not output.exists()

    write_ledger(rows)
    info_path = arm / (info_doc + ".audit.json")
    known = info_path.read_text(encoding="utf-8")
    info_path.write_text(known.replace("NUMERIC_REPEAT_MERGED", "UNREGISTERED_RULE"), encoding="utf-8")
    assert main(args) == 2 and "unmapped=['UNREGISTERED_RULE']" in capsys.readouterr().err and not output.exists()

    info_path.write_text(known, encoding="utf-8")
    set_reviewers(final, missing_ruling, {drug_doc + "#P001|A|e1": {"keep": True}})
    assert main(args) == 2 and "reviewer B is missing" in capsys.readouterr().err and not output.exists()

    set_reviewers(final)
    assert main(args) == 0
    scored = json.loads(output.read_text(encoding="utf-8"))
    primary = scored["groups"]["clinical_primary"]
    assert primary["primary"]["recall_critical"]["estimate"] == 1.0
    assert primary["secondary"]["precision_all_alarms"]["estimate"] == 0.5
    assert primary["secondary"]["precision_review_alarms"]["estimate"] == 1.0
    assert primary["secondary"]["kappa_critical_presence"] == 1.0
    assert scored["groups"]["regulatory"]["secondary"]["kappa_critical_presence"] is None
    cluster = primary["document_cluster_sensitivity"]
    assert cluster["documents_sampled"] == 13
    assert cluster["metrics"]["precision_review_alarms"]["ci95"] == [1.0, 1.0]
    assert cluster["metrics"]["precision_hard_fail"]["ci95"] is None
    assert primary["denominators"]["segments_released_warn"] == 1
    assert scored["groups"]["regulatory"]["denominators"]["documents_failed"] == [failed_doc]

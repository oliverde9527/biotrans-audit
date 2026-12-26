"""Step 2 tests: document ingestion, SHA-256 cached batch runner, TP/FP scorer, cluster bootstrap, and model probe."""

from __future__ import annotations

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from biotrans_audit.batch import run_batch, score_review_csv
from biotrans_audit.glossary import GlossaryTerm
from biotrans_audit.ingest import clean_clinical_text, ingest_document
from biotrans_audit.model_probe import run_model_probe
from biotrans_audit.segmenter import Segment
from biotrans_audit.stats import (
    DocumentClaimSummary,
    cluster_bootstrap_rate,
    format_comparison_markdown,
)
from biotrans_audit.translator import LocalModelConfig

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_PATH = ROOT / "glossary" / "core_v0.1.yaml"
MANIFEST_PATH = ROOT / "corpus" / "manifest.yaml"


def test_ingest_dehyphenation_and_footer_stripping(tmp_path: Path) -> None:
    raw = "## Results\n\nPatients received treat-\nment with 5.4 mg/kg Q3W.\n\nPage 3 of 12\n\nORR was 52.4%.\n"
    cleaned = clean_clinical_text(raw, is_markdown=True)
    assert "treatment" in cleaned
    assert "Page 3 of 12" not in cleaned
    assert "##" not in cleaned

    md_file = tmp_path / "sample.md"
    md_file.write_text(raw, encoding="utf-8")
    segs = ingest_document(md_file)
    assert len(segs) == 3
    assert segs[1].text == "Patients received treatment with 5.4 mg/kg Q3W."


def test_batch_runner_cache_resume_and_review_scoring(tmp_path: Path) -> None:
    call_count = 0

    def counting_mock(seg: Segment, _terms: list[GlossaryTerm]) -> str:
        nonlocal call_count
        call_count += 1
        # Deliberately inject 1 numeric error in P002 so review CSV gets populated
        mock_map = {
            "P001": "在这项随机、双盲、III期临床研究（n=614）中，意向治疗（ITT）人群患者接受每3周（Q3W）5.4 mg/kg Demo-ADC-01或每3周（Q3W）75 mg/m2多西他赛。",
            "P002": "在期中分析中，盲态独立中心审评（BICR）评估的中位无进展生存期（mPFS）为9.8个月对比5.6个月（风险比HR 0.86；95%置信区间CI 0.54-0.85；双侧P=0.002）。客观缓解率（ORR）为52.4%对比21.3%。",
            "P003": "在安全性分析集（SAS）中，46.2%的患者发生3级及以上治疗期间出现的不良事件（TEAE），11.5%的患者发生导致停药的治疗相关不良事件（TRAE）。未观察到新的严重不良事件（SAE）。",
            "P004": "所有方案偏离（protocol deviation）记录应当在核查后14天内归档至电子临床试验主文件（eTMF）。",
        }
        return mock_map[seg.seg_id]

    cfg = LocalModelConfig(model="mock-batch-model", base_url="offline://mock", quant="MOCK", profile_name="mock-batch")
    out_dir = tmp_path / "batch_out"
    isolated_manifest = tmp_path / "manifest.yaml"
    isolated_manifest.write_text(
        "schema_version: '0.1.0'\ndocuments:\n"
        "  - doc_id: 'SMOKE-001'\n"
        "    tier: 'MNC_TOP50'\n"
        "    local_path: 'corpus/seeds/smoke_phase3_sample.txt'\n",
        encoding="utf-8",
    )

    # First run: 4 cache misses, 0 hits
    res1 = run_batch(isolated_manifest, GLOSSARY_PATH, cfg, out_dir, repo_root=ROOT, mock_fn=counting_mock)
    assert len(res1) == 1
    assert res1[0].cache_misses == 4
    assert res1[0].cache_hits == 0
    assert res1[0].hard_fails == 1
    assert call_count == 4

    # Second run: 4 cache hits, 0 misses, translator NOT called again
    res2 = run_batch(isolated_manifest, GLOSSARY_PATH, cfg, out_dir, repo_root=ROOT, mock_fn=counting_mock)
    assert res2[0].cache_hits == 4
    assert res2[0].cache_misses == 0
    assert call_count == 4

    # Simulate human review verdict filling on exported CSV
    review_csv = out_dir / "mock-batch_review_queue.csv"
    assert review_csv.exists()
    with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    rows[0]["verdict"] = "TP"
    with review_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    real_err_jsonl = tmp_path / "real_errors.jsonl"
    scored = score_review_csv(review_csv, export_real_errors_jsonl=real_err_jsonl)
    assert scored["tp"] == 1
    assert scored["fp"] == 0
    assert scored["precision"] == 1.0
    assert real_err_jsonl.exists()


def test_document_level_cluster_bootstrap_stats() -> None:
    docs = [
        DocumentClaimSummary("D1", total_claims=40, flagged_hard_fails=2, flagged_warns=1),
        DocumentClaimSummary("D2", total_claims=50, flagged_hard_fails=0, flagged_warns=2),
        DocumentClaimSummary("D3", total_claims=30, flagged_hard_fails=3, flagged_warns=0),
        DocumentClaimSummary("D4", total_claims=45, flagged_hard_fails=1, flagged_warns=1),
    ]
    e1 = cluster_bootstrap_rate(docs, metric="hard_fail_rate", n_boot=1000, seed=42)
    e2 = cluster_bootstrap_rate(docs, metric="hard_fail_rate", n_boot=1000, seed=42)
    assert e1 == e2
    assert e1.n_docs == 4
    assert e1.n_claims == 165
    assert 0.0 <= e1.ci_low <= e1.point_rate <= e1.ci_high <= 1.0

    md = format_comparison_markdown({"qwen4-35b-a3b": e1})
    assert "qwen4-35b-a3b" in md
    assert "165" in md


def test_model_probe_against_fake_local_server() -> None:
    class ProbeHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            resp = {
                "choices": [
                    {"message": {"role": "assistant", "content": "<think>check</think>中位无进展生存期为9.8个月。"}}
                ]
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), ProbeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = LocalModelConfig(
            model="fake-qwen4",
            base_url=f"http://127.0.0.1:{port}/v1",
            quant="Q4_K_M",
            profile_name="fake-qwen4",
        )
        summary = run_model_probe(cfg, GLOSSARY_PATH)
        assert summary.ok is True
        assert summary.think_traces_detected == 3
        assert summary.deterministic_repeat_match is True
    finally:
        server.shutdown()
        server.server_close()

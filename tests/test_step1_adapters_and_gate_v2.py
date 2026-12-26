"""Step 1 tests: dual-model profiles (Qwen4 / Qwen3.6 / Bonsai), <think> stripping, and Gate v0.2."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from biotrans_audit.aligner import verify_alignment
from biotrans_audit.gate import SEVERITY_HARD_FAIL, run_audit_gate
from biotrans_audit.glossary import load_glossary
from biotrans_audit.provenance import ProvenanceBundle
from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import (
    LocalModelConfig,
    load_model_profile,
    strip_thinking_trace,
    translate_single_segment,
    verify_local_runtime,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILES_PATH = ROOT / "models" / "profiles.yaml"
GLOSSARY_PATH = ROOT / "glossary" / "core_v0.1.yaml"
SMOKE_DOC_PATH = ROOT / "corpus" / "seeds" / "smoke_phase3_sample.txt"


def _dummy_prov(cfg: LocalModelConfig) -> ProvenanceBundle:
    return ProvenanceBundle.build(SMOKE_DOC_PATH, GLOSSARY_PATH, cfg.runtime_metadata())


def test_load_profiles_and_distinct_provenance_hashes() -> None:
    qwen4 = load_model_profile(PROFILES_PATH, "qwen4-35b-a3b")
    qwen36 = load_model_profile(PROFILES_PATH, "qwen3.6-35b-a3b")
    bonsai = load_model_profile(PROFILES_PATH, "bonsai-q1")

    assert qwen4.reasoning_effort == "none"
    assert qwen4.quant == "UD-Q3_K_XL" and len(qwen4.weight_artifacts) == 2
    assert qwen36.model == "qwen/qwen3.6-35b-a3b"
    assert bonsai.quant == "Q1_0"

    h4 = _dummy_prov(qwen4).model_runtime_sha256
    hb = _dummy_prov(bonsai).model_runtime_sha256
    assert h4 != hb


def test_local_runtime_refuses_mislabelled_or_replaced_gguf(tmp_path: Path, monkeypatch) -> None:
    from biotrans_audit import translator

    weight = tmp_path / "bonsai-8b-Q1_0.gguf"
    weight.write_bytes(b"synthetic gguf bytes")
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    props = {"model_path": str(weight), "default_generation_settings": {"n_ctx": 4096}}
    cfg = LocalModelConfig(model="bonsai-8b", quant="Q1_0", runtime_engine="llama.cpp",
                           weight_artifacts=((weight.name, digest),))

    def respond(req, timeout):
        payload = props if req.full_url.endswith("/props") else {"data": [{"id": "bonsai-8b"}]}
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(translator.urllib.request, "urlopen", respond)
    bound = verify_local_runtime(cfg, tmp_path)
    assert bound.weights_sha256 == digest and bound.runtime_attestation["reported_path"] == str(weight)
    props["model_path"] = str(tmp_path / "index-9b-Q4_K_M.gguf")
    with pytest.raises(ValueError, match="loaded path disagrees"):
        verify_local_runtime(cfg, tmp_path)
    props["model_path"] = str(weight)
    weight.write_bytes(b"another file with a different hash")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_local_runtime(cfg, tmp_path)


def test_lm_studio_registry_variant_binds_text_weights_and_projector(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from biotrans_audit import translator

    lms = tmp_path / "lmstudio" / "bin" / "lms.exe"
    registry = lms.parent.parent / "hub" / "models" / "publisher" / "virtual-model"
    registry.mkdir(parents=True)
    (registry / "model.yaml").write_bytes(b"local registry configuration")
    (registry / "manifest.json").write_text(json.dumps({
        "owner": "publisher", "name": "virtual-model",
        "dependencies": [{"purpose": "baseModel", "sources": [{"type": "huggingface", "user": "base", "repo": "GGUF"}]}],
    }), encoding="utf-8")
    root = tmp_path / "models"
    (lms.parent.parent / "settings.json").write_text(json.dumps({"downloadsFolder": str(root)}), encoding="utf-8")
    repo = root / "base" / "GGUF"
    repo.mkdir(parents=True)
    artifacts = []
    for name in ("model-Q4_K_M.gguf", "mmproj-BF16.gguf"):
        path = repo / name
        path.write_bytes(name.encode())
        artifacts.append((path.relative_to(root).as_posix(), hashlib.sha256(name.encode()).hexdigest()))
    bytes_total = sum(p.stat().st_size for directory in (repo, registry) for p in directory.iterdir())
    model_key, variant = "publisher/virtual-model", "publisher/virtual-model@q4_k_m"
    cfg = LocalModelConfig(model=model_key, quant="Q4_K_M", runtime_engine="lm_studio",
                           lm_studio_variant=variant, weight_artifacts=tuple(artifacts))
    mock_ps = [{"identifier": model_key, "modelKey": model_key, "path": model_key,
                "quantization": {"name": "Q4_K_M"}, "engine": "llama.cpp", "sizeBytes": bytes_total}]
    monkeypatch.setattr(translator.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(mock_ps)))
    model_entry = {"key": model_key, "selected_variant": variant,
                   "loaded_instances": [{"id": model_key, "engine": "llama.cpp", "config": {}}]}
    monkeypatch.setattr(translator.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(json.dumps(
        {"models": [model_entry]} if "/api/" in req.full_url else {"data": [{"id": model_key}]}).encode()))
    bound = verify_local_runtime(cfg, root, lms_cli=lms)
    assert bound.runtime_attestation["variant"] == variant
    assert bound.runtime_attestation["fingerprint_kind"] == "ordered_gguf_manifest_sha256"
    assert len(bound.runtime_attestation["model_yaml_sha256"]) == 64
    model_entry["selected_variant"] = "publisher/virtual-model@q8_0"
    with pytest.raises(ValueError, match="loaded variant disagrees"):
        verify_local_runtime(cfg, root, lms_cli=lms)


def test_strip_thinking_trace_removes_closed_and_unclosed_blocks() -> None:
    raw = "<think>Check HR 0.68 and keep TEAE distinct from TRAE.</think>\n中位无进展生存期为9.8个月。"
    clean, trace = strip_thinking_trace(raw)
    assert clean == "中位无进展生存期为9.8个月。"
    assert "HR 0.68" in trace


def test_local_fake_openai_server_with_qwen4_think_tags() -> None:
    received_payloads: list[dict[str, Any]] = []

    class FakeHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(body)
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Verify 0.68 and PFS.</think>中位无进展生存期为9.8个月（HR 0.68）。",
                        }
                    }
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

    server = HTTPServer(("127.0.0.1", 0), FakeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_cfg = load_model_profile(PROFILES_PATH, "qwen4-35b-a3b")
        cfg = LocalModelConfig(
            model=base_cfg.model,
            base_url=f"http://127.0.0.1:{port}/v1",
            quant=base_cfg.quant,
            reasoning_effort=base_cfg.reasoning_effort,
            strip_think_tags=True,
            profile_name=base_cfg.profile_name,
        )
        seg = Segment("P001", "mPFS was 9.8 months (HR 0.68).")
        terms = load_glossary(GLOSSARY_PATH)
        clean_zh, trace = translate_single_segment(seg, terms, cfg)
        assert clean_zh == "中位无进展生存期为9.8个月（HR 0.68）。"
        assert "Verify 0.68" in trace
        assert received_payloads[0]["reasoning_effort"] == "none"
        assert received_payloads[0]["model"] == "qwen/qwen4-35b-a3b"
    finally:
        server.shutdown()
        server.server_close()


def test_bonsai_cli_subprocess_adapter() -> None:
    cfg = LocalModelConfig(
        model="bonsai-test",
        base_url="subprocess://python",
        quant="Q1_0",
        backend="bonsai_cli",
        cli_command=(sys.executable, "-c", "print('<think>hi</think>客观缓解率为52.4%。')"),
        strip_think_tags=True,
    )
    seg = Segment("P001", "ORR was 52.4%.")
    terms = load_glossary(GLOSSARY_PATH)
    clean_zh, trace = translate_single_segment(seg, terms, cfg)
    assert clean_zh == "客观缓解率为52.4%。"
    assert "hi" in trace


def test_gate_v2_phase_roman_numeral_no_false_positive() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "In this Phase 3 trial, Grade 3 TEAE occurred in 46.2% of patients.")]
    # Legitimate Chinese clinical notation: III期 + 三级 -> must NOT false-fail!
    aligned = verify_alignment(segs, {"P001": "在这项III期试验中，46.2%的患者发生三级治疗期间出现的不良事件（TEAE）。"})
    report = run_audit_gate(aligned, terms, _dummy_prov(LocalModelConfig()))
    assert report.status == "PASS"
    assert report.hard_fail_count == 0


def test_gate_v2_catches_not_statistically_significant_inversion() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "OS difference was not statistically significant (P=0.14).")]
    aligned = verify_alignment(segs, {"P001": "总生存期差异具有统计学显著性（P=0.14）。"})
    report = run_audit_gate(aligned, terms, _dummy_prov(LocalModelConfig()))
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_NEGATION" for f in report.segments[0].findings)


def test_gate_v2_catches_numerical_trend_overclaim() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [Segment("P001", "A numerical trend toward longer OS was observed.")]
    aligned = verify_alignment(segs, {"P001": "观察到总生存期显著改善。"})
    report = run_audit_gate(aligned, terms, _dummy_prov(LocalModelConfig()))
    assert report.status == SEVERITY_HARD_FAIL
    assert any(f.rule == "CLINICAL_LOGIC_TREND_OVERCLAIM" for f in report.segments[0].findings)


def test_gate_v2_catches_cross_segment_terminology_drift() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    segs = [
        Segment("P001", "PFS was 9.8 months."),
        Segment("P002", "PFS benefit was consistent across subgroups."),
    ]
    # P001 uses preferred 无进展生存期, P002 drifts to 无恶化存活期 (keeping PFS acronym so preferred-missing is bypassed)
    aligned = verify_alignment(
        segs,
        {
            "P001": "无进展生存期（PFS）为9.8个月。",
            "P002": "各亚组的无恶化存活期（PFS）获益一致。",
        },
    )
    report = run_audit_gate(aligned, terms, _dummy_prov(LocalModelConfig()))
    assert report.status == "WARN"
    assert any(f.rule == "DOC_TERM_CONSISTENCY" for f in report.segments[1].findings)

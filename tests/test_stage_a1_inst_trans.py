"""Stage A1 tests: Bilibili Index-Translate native `instTrans` protocol, profiles, and bare-baseline toggle."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from biotrans_audit.glossary import load_glossary
from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import (
    LocalModelConfig,
    build_segment_prompt,
    load_model_profile,
    translate_single_segment,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILES_PATH = ROOT / "models" / "profiles.yaml"
GLOSSARY_PATH = ROOT / "glossary" / "core_v0.2.yaml"


def test_index_translate_profiles_load_with_inst_trans_style() -> None:
    idx9 = load_model_profile(PROFILES_PATH, "index-translate-9b")
    idx2 = load_model_profile(PROFILES_PATH, "index-translate-2b")
    idx35 = load_model_profile(PROFILES_PATH, "index-translate-35b-a3b")

    assert idx9.prompt_style == "inst_trans"
    assert idx9.disable_thinking_kwarg is True
    assert idx2.quant == "Q8_0"
    assert "35B-A3B" in idx35.model


def test_inst_trans_prompt_contains_canonical_sections_and_glossary_pairs() -> None:
    terms = load_glossary(GLOSSARY_PATH)
    seg = Segment("P001", "BICR-assessed mPFS was 9.8 months, and TEAE occurred in 46.2%.")
    matched = [t for t in terms if t.matches_source(seg.text)]
    _sys_p, usr_p = build_segment_prompt(seg, matched, prompt_style="inst_trans")

    assert "【源文】" in usr_p
    assert "【硬性要求】" in usr_p
    assert "【注意】" in usr_p
    assert "BICR→盲态独立中心审评" in usr_p  # official instTrans mapping syntax (A→B)
    assert "TEAE→治疗期间出现的不良事件" in usr_p


def test_inst_trans_http_payload_sends_disable_thinking_kwarg_and_respects_use_glossary() -> None:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            captured.append(json.loads(self.rfile.read(n).decode("utf-8")))
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "客观缓解率为52.4%。"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        terms = load_glossary(GLOSSARY_PATH)
        seg = Segment("P001", "ORR was 52.4%.")

        # 1. With glossary enabled
        cfg_with = LocalModelConfig(
            model="IndexTeam/Index-Translate-9B-GGUF",
            base_url=f"http://127.0.0.1:{port}/v1",
            prompt_style="inst_trans",
            disable_thinking_kwarg=True,
            use_glossary=True,
            reasoning_effort=None,
        )
        zh, _ = translate_single_segment(seg, terms, cfg_with)
        assert zh == "客观缓解率为52.4%。"
        assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "【硬性要求】" in captured[0]["messages"][-1]["content"]

        # 2. Bare baseline (use_glossary=False) omits 【硬性要求】
        cfg_bare = LocalModelConfig(
            model="IndexTeam/Index-Translate-9B-GGUF",
            base_url=f"http://127.0.0.1:{port}/v1",
            prompt_style="inst_trans",
            disable_thinking_kwarg=True,
            use_glossary=False,
            reasoning_effort=None,
        )
        translate_single_segment(seg, terms, cfg_bare)
        # Bare baseline keeps the generic number-preservation rule but carries no terminology mapping
        assert "术语对照" in captured[0]["messages"][-1]["content"]
        assert "术语对照" not in captured[1]["messages"][-1]["content"]
    finally:
        server.shutdown()
        server.server_close()

"""R-09/D4: robust decoding of CLI child-process output (synthetic sentences only).

Each child writes raw bytes to stdout/stderr, so the tests do not depend on the parent's or the
child's PYTHONUTF8 / PYTHONIOENCODING / console code page.
"""
from __future__ import annotations

import sys

import pytest

from biotrans_audit import translator
from biotrans_audit.segmenter import Segment
from biotrans_audit.translator import (LocalModelConfig, TranslationError, decode_child_output,
                                       translate_single_segment)

SENTENCE = "客观缓解率为52.4%。"


def _child(stdout: bytes = b"", stderr: bytes = b"", code: int = 0) -> tuple[str, ...]:
    # argv stays pure ASCII: the bytes are passed as Python literals
    src = (f"import sys; sys.stdout.buffer.write({stdout!r}); sys.stdout.flush(); "
           f"sys.stderr.buffer.write({stderr!r}); sys.stderr.flush(); sys.exit({code})")
    return (sys.executable, "-c", src)


def _cfg(cmd: tuple[str, ...]) -> LocalModelConfig:
    return LocalModelConfig(model="bonsai-test", base_url="subprocess://python", quant="Q1_0",
                            backend="bonsai_cli", cli_command=cmd, strip_think_tags=True, max_retries=0)


def _run(cmd: tuple[str, ...]) -> tuple[str, str]:
    return translate_single_segment(Segment("P001", "ORR was 52.4%."), [], _cfg(cmd))


@pytest.fixture
def gbk_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # deterministic fallback list, independent of the host's ANSI / OEM code page
    monkeypatch.setattr(translator, "_legacy_code_pages", lambda: ["gbk"])


def test_utf8_child_ok(gbk_fallback: None) -> None:
    clean, trace = _run(_child(("<think>t</think>" + SENTENCE).encode("utf-8")))
    assert clean == SENTENCE
    assert "decoded as" not in trace


def test_gbk_child_ok_same_text_and_traced(gbk_fallback: None) -> None:
    clean, trace = _run(_child(("<think>t</think>" + SENTENCE).encode("gbk")))
    assert clean == SENTENCE
    assert clean.encode("utf-8") == SENTENCE.encode("utf-8")
    assert "decoded as gbk" in trace


def test_utf8_bom_child_ok(gbk_fallback: None) -> None:
    clean, _ = _run(_child(b"\xef\xbb\xbf" + SENTENCE.encode("utf-8")))
    assert clean == SENTENCE
    assert "\ufeff" not in clean


def test_invalid_bytes_rejected_as_cli_failed(gbk_fallback: None) -> None:
    with pytest.raises(TranslationError) as info:
        _run(_child(SENTENCE.encode("utf-8") + b"\xff\xff\xfe"))
    assert info.value.kind == "cli_failed"


def test_replacement_character_never_accepted(gbk_fallback: None) -> None:
    with pytest.raises(TranslationError) as info:
        _run(_child(("客观缓解率为52.4%\ufffd").encode("utf-8")))
    assert info.value.kind == "cli_failed"
    with pytest.raises(TranslationError):
        decode_child_output("52.4%\ufffd", "x")


def test_gbk_stderr_on_failure_is_readable(gbk_fallback: None) -> None:
    with pytest.raises(TranslationError) as info:
        _run(_child(stderr="模型加载失败：显存不足".encode("gbk"), code=3))
    assert info.value.kind == "cli_failed"
    assert "模型加载失败：显存不足" in str(info.value)
    assert "code 3" in str(info.value)


def test_undecodable_stderr_does_not_crash(gbk_fallback: None) -> None:
    with pytest.raises(TranslationError) as info:
        _run(_child(stderr=b"\xff\xfe\xff", code=2))
    assert info.value.kind == "cli_failed"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gbk"])
def test_numbers_and_units_survive_byte_for_byte(gbk_fallback: None, encoding: str) -> None:
    text = "中位PFS为11.2个月（95% CI 9.8–13.1），HR=0.62，P<0.001，剂量2.5 mg/kg。"
    if encoding == "gbk":
        text = text.replace("–", "-")  # en dash is not in GBK; ASCII hyphen keeps the test honest
    data = text.encode(encoding)
    decoded, used = decode_child_output(data, "test")
    assert decoded == text and decoded.encode("utf-8") == text.encode("utf-8")
    assert used == encoding
    clean, _ = _run(_child(data))
    assert clean == text


def test_child_env_requests_utf8() -> None:
    env = translator.child_utf8_env({"PYTHONUTF8": "0", "PYTHONIOENCODING": "gbk", "X": "1"})
    assert env["PYTHONUTF8"] == "1" and env["PYTHONIOENCODING"] == "utf-8" and env["X"] == "1"


def test_legacy_child_print_is_utf8_under_requested_env() -> None:
    # a plain print() child (no explicit encoding) gets UTF-8 via the env we pass
    clean, trace = _run((sys.executable, "-c", f"print({ascii(SENTENCE)})"))
    assert clean == SENTENCE and "decoded as" not in trace


def test_host_fallback_list_excludes_utf8() -> None:
    pages = translator._legacy_code_pages()
    assert "utf-8" not in pages and "utf-8-sig" not in pages

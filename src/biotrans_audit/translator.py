"""Pluggable local-first translation client supporting Index-Translate (instTrans), LM Studio, llama.cpp, and Bonsai CLI.

Features:
- Profile-driven configuration (models/profiles.yaml) for Bilibili Index-Translate (2B/9B/35B-A3B), Qwen4, Qwen3.6, and Bonsai
- Native `instTrans` structured constraint format (【源文】 / 【硬性要求】 / 【注意】 + enable_thinking=false)
- Configurable glossary toggle (`use_glossary=False` for bare-model ablation baselines)
- Automatic <think>...</think> trace stripping (preventing reasoning leakage into gate checks)
- Zero external HTTP dependencies
"""

from __future__ import annotations

import codecs
import hashlib
import inspect
import json
import locale
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

import yaml

from . import glossary as _glossary
from .glossary import GlossaryTerm, select_prompt_terms
from .segmenter import Segment

PROMPT_VERSION = "biotrans-prompt-v0.4.0"  # v0.4.0: renderings of ambiguous abbreviations are conditional; other prompts unchanged
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class LocalModelConfig:
    model: str = "IndexTeam/Index-Translate-9B-GGUF"
    base_url: str = "http://localhost:1234/v1"
    quant: str = "Q4_K_M"
    backend: str = "openai_compatible"  # openai_compatible | bonsai_cli
    prompt_style: str = "standard"  # standard | inst_trans
    disable_thinking_kwarg: bool = False
    use_glossary: bool = True
    seed: int = 42
    temperature: float = 0.0
    reasoning_effort: str | None = "low"
    strip_think_tags: bool = True
    timeout_sec: int = 180
    api_key: str = "local-no-key"
    cli_command: tuple[str, ...] = ()
    profile_name: str = "custom"
    max_prompt_only_terms: int = 12
    prompt_forbidden_notes: bool = False
    weights_sha256: str = ""
    weight_artifacts: tuple[tuple[str, str], ...] = ()
    runtime_engine: str = ""
    lm_studio_variant: str = ""
    runtime_requirements: dict[str, Any] | None = None
    runtime_attestation: dict[str, Any] | None = None
    model_card_url: str = ""
    max_retries: int = 1  # extra attempts for transient failures (timeout, connection, HTTP 5xx)
    retry_backoff_sec: float = 2.0

    def runtime_metadata(self) -> dict[str, Any]:
        meta = asdict(self)
        meta.pop("api_key", None)
        meta["prompt_version"] = PROMPT_VERSION
        # Hash of the prompt-building code itself, so editing the template without bumping
        # PROMPT_VERSION still changes model_runtime_sha256 (remediation R16).
        meta["prompt_template_sha256"] = prompt_template_sha256()
        return meta


def prompt_template_sha256() -> str:
    src = "".join(inspect.getsource(f) for f in (
        build_inst_trans_prompt, build_segment_prompt, prompt_terms_for, select_prompt_terms, _glossary._prompt_sense, _glossary.term_readings,
        _glossary._read_occurrence, _glossary._definition_reading, _glossary._long_form, _glossary._spells,
        _glossary.abbreviation_definitions.__wrapped__))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def load_model_profile(profiles_path: str | Path, profile_name: str | None = None) -> LocalModelConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8"))
    profiles: dict[str, Any] = raw.get("profiles") or {}
    name = profile_name or str(raw.get("default_profile", ""))
    if name not in profiles:
        available = sorted(profiles.keys())
        raise KeyError(f"Unknown model profile '{name}'. Available profiles: {available}")
    cfg = profiles[name]
    cli_cmd = tuple(str(x) for x in (cfg.get("cli_command") or ()))
    return LocalModelConfig(
        model=str(cfg["model"]),
        base_url=str(cfg.get("base_url", "http://localhost:1234/v1")),
        quant=str(cfg.get("quant", "UNKNOWN")),
        backend=str(cfg.get("backend", "openai_compatible")),
        prompt_style=str(cfg.get("prompt_style", "standard")),
        disable_thinking_kwarg=bool(cfg.get("disable_thinking_kwarg", False)),
        use_glossary=bool(cfg.get("use_glossary", True)),
        seed=int(cfg.get("seed", 42)),
        temperature=float(cfg.get("temperature", 0.0)),
        reasoning_effort=cfg.get("reasoning_effort"),
        strip_think_tags=bool(cfg.get("strip_think_tags", True)),
        timeout_sec=int(cfg.get("timeout_sec", 180)),
        cli_command=cli_cmd,
        profile_name=name,
        max_prompt_only_terms=int(cfg.get("max_prompt_only_terms", 12)),
        prompt_forbidden_notes=bool(cfg.get("prompt_forbidden_notes", False)),
        weights_sha256=str(cfg.get("weights_sha256", "")),
        weight_artifacts=tuple((str(p), str(sha)) for p, sha in (cfg.get("weight_artifacts") or {}).items()),
        runtime_engine=str(cfg.get("runtime_engine", "")),
        lm_studio_variant=str(cfg.get("lm_studio_variant", "")),
        runtime_requirements=cfg.get("runtime_requirements"),
        model_card_url=str(cfg.get("model_card_url", "")),
        max_retries=int(cfg.get("max_retries", 1)),
        retry_backoff_sec=float(cfg.get("retry_backoff_sec", 2.0)),
    )


def verify_local_runtime(config: LocalModelConfig, models_root: str | Path, *, lms_cli: str | Path | None = None) -> LocalModelConfig:
    """Bind a local request ID to the backend's loaded model and verify every pinned GGUF file."""
    url = urllib.parse.urlsplit(config.base_url)
    if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"} or config.backend != "openai_compatible":
        raise ValueError("model verification requires a supported local OpenAI-compatible endpoint")
    if not config.weight_artifacts or config.runtime_engine not in {"lm_studio", "llama.cpp"}:
        raise ValueError(f"profile {config.profile_name} needs a runtime engine and pinned GGUF artifacts")
    root = Path(models_root).resolve()
    paths = [(root / name).resolve() for name, _ in config.weight_artifacts]
    if not all(path.is_relative_to(root) and path.suffix.lower() == ".gguf" for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("GGUF artifact paths must be distinct files under the model directory")

    def get_json(endpoint: str) -> Any:
        req = urllib.request.Request(endpoint, headers={"Authorization": f"Bearer {config.api_key}"})
        with urllib.request.urlopen(req, timeout=8) as response:
            return json.load(response)

    entries = get_json(config.base_url.rstrip("/") + "/models")["data"]
    if not any(model["id"] == config.model for model in entries):
        raise ValueError(f"endpoint does not expose the requested model ID {config.model!r}")
    if config.runtime_engine == "lm_studio":
        lms = lms_cli or Path.home() / ".lmstudio" / "bin" / ("lms.exe" if Path.home().drive else "lms")
        lms_home = Path(lms).parent.parent
        settings_path = lms_home / "settings.json"
        settings = json.loads(settings_path.read_bytes()) if settings_path.exists() else {}
        installed_root = Path(settings.get("downloadsFolder") or lms_home / "models").resolve()
        if installed_root != root:
            raise ValueError("model directory disagrees with LM Studio's configured downloads folder")
        active = subprocess.run([str(lms), "ps", "--json"], capture_output=True, check=True, timeout=15)
        try:
            models = json.loads(decode_child_output(active.stdout, "lms ps --json")[0])
        except TranslationError as exc:
            raise ValueError(str(exc)) from exc
        loaded = [model for model in models if model.get("identifier") == config.model]
        if len(loaded) != 1:
            raise ValueError(f"LM Studio does not report exactly one loaded instance with ID {config.model!r}")
        model = loaded[0]
        catalog = get_json(config.base_url.rstrip("/").removesuffix("/v1") + "/api/v1/models")["models"]
        served = [(entry, item) for entry in catalog if entry.get("key") == model.get("modelKey")
                  for item in entry.get("loaded_instances", []) if item.get("id") == config.model]
        if len(served) != 1 or served[0][1].get("engine") != model.get("engine"):
            raise ValueError("LM Studio CLI and endpoint disagree on the loaded model")
        catalog_entry, instance = served[0]
        reported_path = str(model.get("path", "")).replace("\\", "/")
        relative = paths[0].relative_to(root).as_posix()
        quant = str((model.get("quantization") or {}).get("name", ""))
        if not quant or quant not in {config.quant, config.quant.removeprefix("UD-")}:
            raise ValueError(f"loaded quantization {quant!r} disagrees with {config.quant!r}")
        instance_config = instance.get("config", {})
        drift = {key: instance_config.get(key) for key, value in (config.runtime_requirements or {}).items()
                 if instance_config.get(key) != value}
        if drift:
            raise ValueError(f"loaded LM Studio configuration disagrees with the profile: {drift}")
        details = {"engine": instance["engine"], "instance_config": instance_config,
                   "size_bytes": model.get("sizeBytes")}
        installed_bytes = sum(path.stat().st_size for path in paths)
        if config.lm_studio_variant:
            variant = catalog_entry.get("selected_variant")
            if (variant != config.lm_studio_variant or reported_path != model.get("modelKey")
                    or not re.fullmatch(r"[\w-]+/[\w.-]+", reported_path) or reported_path.split("/")[1] in (".", "..")):
                raise ValueError(f"LM Studio loaded variant disagrees with {config.lm_studio_variant!r}")
            manifest_path = lms_home / "hub" / "models" / reported_path / "manifest.json"
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            repositories = {(src.get("user"), src.get("repo")) for dep in manifest["dependencies"]
                            if dep.get("purpose") == "baseModel" for src in dep["sources"] if src.get("type") == "huggingface"}
            repo = tuple(paths[0].relative_to(root).parts[:2])
            if (repo not in repositories or any(tuple(p.relative_to(root).parts[:2]) != repo for p in paths)
                    or f"{manifest['owner']}/{manifest['name']}" != reported_path):
                raise ValueError("LM Studio variant registry does not point to the pinned model repository")
            candidates = {p.resolve() for p in root.joinpath(*repo).rglob("*.gguf")
                          if config.quant.casefold() in p.name.casefold() or p.name.casefold().startswith("mmproj-")}
            if candidates != set(paths):
                raise ValueError("LM Studio variant does not have an unambiguous pinned GGUF file set")
            installed_bytes += sum(p.stat().st_size for p in manifest_path.parent.iterdir() if p.is_file())
            details.update(variant=variant, registry_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                           model_yaml_sha256=hashlib.sha256((manifest_path.parent / "model.yaml").read_bytes()).hexdigest())
        elif not reported_path or not (relative.casefold() == reported_path.casefold()
                                       or relative.casefold().endswith("/" + reported_path.casefold())):
            raise ValueError(f"loaded GGUF does not match pinned first shard: {reported_path!r} vs {relative!r}")
        if model.get("sizeBytes") != installed_bytes:
            raise ValueError("LM Studio loaded model size disagrees with the pinned files")
    else:
        props = get_json(config.base_url.rstrip("/").removesuffix("/v1") + "/props")
        reported_path = str(props.get("model_path", ""))
        if not reported_path or Path(reported_path).resolve() != paths[0]:
            raise ValueError(f"llama.cpp loaded path disagrees with pinned GGUF: {reported_path!r}")
        if config.quant.casefold() not in paths[0].name.casefold():
            raise ValueError(f"llama.cpp loaded filename disagrees with profile quantization {config.quant!r}")
        details = {"contextLength": (props.get("default_generation_settings") or {}).get("n_ctx"),
                   "parallel": props.get("total_slots")}

    for path, (_, expected) in zip(paths, config.weight_artifacts):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 22), b""):
                digest.update(block)
        if digest.hexdigest() != expected.lower():
            raise ValueError(f"GGUF SHA-256 mismatch: {path.name}")
    if len(paths) == 1:
        weights_sha256 = config.weight_artifacts[0][1]
    else:
        weights_sha256 = hashlib.sha256(json.dumps(config.weight_artifacts, separators=(",", ":")).encode("utf-8")).hexdigest()
    return replace(config, weights_sha256=weights_sha256,
                   runtime_attestation={"model_id": config.model, "reported_path": reported_path, "quant": config.quant,
                                        "fingerprint_kind": "gguf_sha256" if len(paths) == 1 else "ordered_gguf_manifest_sha256",
                                        **details})


class TranslationError(RuntimeError):
    """A segment could not be translated. `kind` is one of: timeout, request_failed, http_error,
    empty_response, malformed_response, cli_failed. `transient` errors are retried."""

    def __init__(self, kind: str, message: str, seg_id: str = "", attempts: int = 1, transient: bool = False):
        super().__init__(message)
        self.kind = kind
        self.seg_id = seg_id
        self.attempts = attempts
        self.transient = transient

    def summary(self) -> str:
        where = f"segment {self.seg_id}: " if self.seg_id else ""
        return f"{where}{self.kind} after {self.attempts} attempt(s): {self.args[0]}"[:400]


# --- Child-process output decoding --------------------------------------------------------
# A child may write its output in UTF-8 or in the console/ANSI code page (cp936/GBK on Chinese
# Windows), depending on the child and on PYTHONUTF8 / PYTHONIOENCODING / the console code page.
# Output is therefore captured as bytes and decoded here: strict UTF-8 first, then the documented
# fallbacks. Text is never silently repaired: undecodable output, or output that already contains
# U+FFFD, is a failure, because silently corrupted clinical text is worse than no translation.

_UTF8_BOM = b"\xef\xbb\xbf"


def _legacy_code_pages() -> list[str]:
    """Fallback encodings after UTF-8: the active ANSI code page, then the OEM code page."""
    pages: list[str] = []
    try:
        import ctypes  # Windows: ask the OS directly (locale may report utf-8 under PYTHONUTF8=1)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        pages += [f"cp{kernel32.GetACP()}", f"cp{kernel32.GetOEMCP()}"]
    except (AttributeError, OSError):
        pass
    pages.append(locale.getpreferredencoding(False))
    out: list[str] = []
    for page in pages:
        try:
            name = codecs.lookup(page).name
        except LookupError:
            continue
        if name not in out and name not in ("utf-8", "utf-8-sig"):
            out.append(name)
    return out


def child_utf8_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process that asks it to write UTF-8 where it honours the request."""
    env = dict(os.environ if base is None else base)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def decode_child_output(data: bytes | str | None, what: str) -> tuple[str, str]:
    """Decode a child's output strictly. Returns (text, encoding_used).

    Order: UTF-8 (UTF-8-sig when a BOM is present), then the ANSI and OEM code pages. Raises
    TranslationError("cli_failed") when nothing decodes cleanly or the text contains U+FFFD."""
    if data is None:
        return "", "utf-8"
    if isinstance(data, str):  # already text (e.g. a test double)
        text, used = data, "str"
    else:
        candidates = (["utf-8-sig"] if data.startswith(_UTF8_BOM) else ["utf-8"]) + _legacy_code_pages()
        text, used = "", ""
        for encoding in candidates:
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                continue
            used = encoding
            break
        if not used:
            raise TranslationError("cli_failed", f"{what} output is not valid UTF-8 and does not decode as any of "
                                   f"{', '.join(candidates[1:]) or 'no fallback code page'}; refusing to guess")
    if "\ufffd" in text:
        raise TranslationError("cli_failed", f"{what} output contains U+FFFD replacement characters "
                               f"(decoded as {used}); text is corrupted, refusing it")
    return text, used


def decode_child_message(data: bytes | str | None) -> str:
    """Best-effort decoding for diagnostics only (stderr in an error message): never raises."""
    if isinstance(data, str) or data is None:
        return data or ""
    for encoding in (["utf-8-sig"] if data.startswith(_UTF8_BOM) else ["utf-8"]) + _legacy_code_pages():
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "backslashreplace")


def strip_thinking_trace(raw_text: str) -> tuple[str, str]:
    """Strip <think>...</think> traces from model output, returning (clean_text, trace)."""
    traces = [m.group(0) for m in _THINK_BLOCK_RE.finditer(raw_text)]
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        traces.append(unclosed.group(0))
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip(), "\n".join(traces).strip()


def prompt_terms_for(seg: Segment, glossary_terms: list[GlossaryTerm], config: "LocalModelConfig") -> tuple[list[GlossaryTerm], list[GlossaryTerm]]:
    """(gate_terms, prompt_only_terms) actually injected for this segment: longest-span de-duplicated,
    generic trial-design words skipped, prompt-only terms capped (remediation R06)."""
    if not config.use_glossary:
        return [], []
    return select_prompt_terms(seg.text, glossary_terms, max_prompt_only=config.max_prompt_only_terms, doc_text=seg.doc_text or None)


def build_inst_trans_prompt(
    seg: Segment,
    matched_terms: list[GlossaryTerm],
    prompt_only_terms: list[GlossaryTerm] | None = None,
    forbidden_notes: bool = False,
) -> tuple[str, str]:
    """Index-Translate canonical constrained-translation (instTrans) prompt.

    Follows the published template (github.com/bilibili/Index-Translate docs/prompts.md): one user
    message, 【源文】 then a single numbered 【约束要求】 block whose items are tagged 【硬性要求】 (hard,
    deterministically checkable) or 【注意】 (soft), then the output-only instruction. No system prompt is
    documented, so none is sent. Gate-enforced terms are a hard terminology mapping; prompt-only terms
    are a soft reference list. "严禁译为" notes are off by default (whether they prime the wrong
    rendering is an open experiment, remediation R16)."""
    conditional = [t for t in prompt_only_terms or [] if t.conditional]  # abbreviations whose meaning the document leaves open
    prompt_only_terms = [t for t in prompt_only_terms or [] if not t.conditional]
    items: list[str] = []
    if matched_terms:
        items.append("【硬性要求】术语对照：" + "、".join(f"{t.en}→{t.zh_preferred}" for t in matched_terms))
    items.append("【硬性要求】保留所有阿拉伯数字、小数、百分比、置信区间、p值、样本量及剂量单位与给药频次（如 mg/kg、mg/m²、µg、QD、BID、Q3W）原样不变，不得增删数字。")
    if prompt_only_terms:
        items.append("【注意】参考译名：" + "、".join(f"{t.en}→{t.zh_preferred}" for t in prompt_only_terms))
    if conditional:
        items.append("【注意】参考译名（仅当原文是这个意思时使用）：" + "、".join(f"{t.en}→{t.zh_preferred}" for t in conditional))
    items.append("【注意】保留统计学与法规限定语义（not statistically significant、not formally tested、not adjusted for multiplicity、data were immature、numerical trend、nominal p），不得夸大为“显著改善”；shall 译为“应当/必须”。")
    if forbidden_notes:
        items.extend(f"【注意】“{t.en}”不要译为“{'/'.join(t.zh_forbidden)}”" for t in matched_terms if t.zh_forbidden)
    numbered = "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    user = (
        "请将以下英文临床试验/注册文本翻译成简体中文，并且严格遵循所有约束要求。\n\n"
        f"【源文】\n{seg.text}\n\n"
        f"【约束要求】\n{numbered}\n\n"
        "只输出译文，不要有任何额外说明。"
    )
    return "", user


def build_segment_prompt(
    seg: Segment,
    matched_terms: list[GlossaryTerm],
    prompt_style: str = "standard",
    prompt_only_terms: list[GlossaryTerm] | None = None,
    forbidden_notes: bool = False,
) -> tuple[str, str]:
    """Build deterministic system + user prompts in either standard or Bilibili instTrans format.
    `matched_terms` are gate-enforced (locked) terms; `prompt_only_terms` are reference renderings."""
    if prompt_style == "inst_trans":
        return build_inst_trans_prompt(seg, matched_terms, prompt_only_terms, forbidden_notes)

    system_prompt = (
        "You are a biomedical regulatory and clinical trial translator (EN -> ZH). "
        "Preserve ALL numbers, decimals, percentages, p-values, confidence intervals, sample sizes, "
        "and dosing units (e.g., mg/kg, mg/m2, ug, Q3W) verbatim using Arabic numerals. "
        "Preserve negation and statistical caveats accurately (never turn 'not statistically significant' "
        "or 'numerical trend' into 'statistically significant'). "
        "Preserve regulatory modal force: 'shall' -> 应当/必须. "
        "Output ONLY the Chinese translation of the single provided paragraph, with no extra commentary."
    )

    glossary_lines: list[str] = []
    for t in matched_terms:
        forb = f" | FORBIDDEN: {', '.join(t.zh_forbidden)}" if (t.zh_forbidden and forbidden_notes) else ""
        glossary_lines.append(f"- {t.en} -> {t.zh_preferred}{forb}")
    ref_lines = [f"- {t.en} -> {t.zh_preferred}" for t in (prompt_only_terms or []) if not t.conditional]
    open_lines = [f"- {t.en} -> {t.zh_preferred}" for t in (prompt_only_terms or []) if t.conditional]

    glossary_block = ""
    if glossary_lines:
        glossary_block += "Locked terminology for this segment:\n" + "\n".join(glossary_lines) + "\n\n"
    if ref_lines:
        glossary_block += "Reference renderings (use if they fit the context):\n" + "\n".join(ref_lines) + "\n\n"
    if open_lines:
        glossary_block += "Reference renderings (use ONLY if the source means exactly this):\n" + "\n".join(open_lines) + "\n\n"

    user_prompt = (
        f"Segment ID: {seg.seg_id}\n"
        f"{glossary_block}"
        f"Source English:\n{seg.text}\n\n"
        "Chinese translation:"
    )
    return system_prompt, user_prompt


def _call_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    config: LocalModelConfig,
) -> tuple[str, str]:
    endpoint = config.base_url.rstrip("/") + "/chat/completions"
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
        "seed": config.seed,
        "messages": messages,
    }
    if config.reasoning_effort:
        payload["reasoning_effort"] = config.reasoning_effort
    if config.disable_thinking_kwarg:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise TranslationError("http_error", f"HTTP {exc.code} from {endpoint}", transient=exc.code >= 500) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise TranslationError("timeout", f"no response from {endpoint} within {config.timeout_sec}s", transient=True) from exc
        raise TranslationError("request_failed", f"cannot reach {endpoint}: {exc.reason}", transient=True) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise TranslationError("timeout", f"no response from {endpoint} within {config.timeout_sec}s", transient=True) from exc
    except (ConnectionError, OSError) as exc:
        raise TranslationError("request_failed", f"connection to {endpoint} failed: {exc}", transient=True) from exc
    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise TranslationError("malformed_response", f"non-JSON response from {endpoint}: {raw_body[:120]!r}") from exc

    if config.runtime_attestation and body.get("model") != config.model:
        raise TranslationError("model_mismatch", f"server returned model {body.get('model')!r}, expected {config.model!r}")
    choices = body.get("choices") or []
    if not choices:
        raise TranslationError("empty_response", f"no choices in server response: {str(body)[:160]}")
    msg = choices[0].get("message") or {}
    raw_content = str(msg.get("content") or "").strip()
    reasoning_content = str(msg.get("reasoning_content") or "").strip()

    if config.strip_think_tags:
        clean_text, inline_trace = strip_thinking_trace(raw_content)
        combined_trace = "\n".join(x for x in (reasoning_content, inline_trace) if x)
    else:
        clean_text, combined_trace = raw_content, reasoning_content
    if not clean_text.strip():
        # e.g. the model spent the whole budget thinking, or returned nothing: never pass "" on as a translation
        raise TranslationError("empty_response", "model returned no translation text"
                               + (" (only a reasoning trace)" if combined_trace else ""))
    return clean_text, combined_trace


def _call_bonsai_cli(
    system_prompt: str,
    user_prompt: str,
    config: LocalModelConfig,
) -> tuple[str, str]:
    if not config.cli_command:
        raise RuntimeError("backend='bonsai_cli' requires cli_command in LocalModelConfig.")
    combined_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
    cmd = [arg.replace("{prompt}", combined_prompt) for arg in config.cli_command]
    try:
        proc = subprocess.run(cmd, capture_output=True, env=child_utf8_env(), timeout=config.timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise TranslationError("timeout", f"bonsai_cli did not finish within {config.timeout_sec}s", transient=True) from exc
    except OSError as exc:
        raise TranslationError("cli_failed", f"cannot start bonsai_cli: {exc}") from exc
    if proc.returncode != 0:
        stderr = decode_child_message(proc.stderr).strip()
        raise TranslationError("cli_failed", f"bonsai_cli exited with code {proc.returncode}: {stderr[:200]}")
    stdout, used = decode_child_output(proc.stdout, "bonsai_cli")
    raw_out = stdout.strip()
    clean, trace = strip_thinking_trace(raw_out) if config.strip_think_tags else (raw_out, "")
    if not clean.strip():
        raise TranslationError("empty_response", "bonsai_cli returned no translation text")
    if used not in ("utf-8", "str"):
        trace = "\n".join(x for x in (trace, f"[bonsai_cli output decoded as {used}]") if x)
    return clean, trace


def translate_single_segment(
    seg: Segment,
    glossary_terms: list[GlossaryTerm],
    config: LocalModelConfig,
    mock_fn: Callable[[Segment, list[GlossaryTerm]], str] | None = None,
) -> tuple[str, str]:
    """Translate a single segment, returning (clean_zh, thinking_trace)."""
    gate_terms, ref_terms = prompt_terms_for(seg, glossary_terms, config)
    if mock_fn is not None:
        try:
            raw = mock_fn(seg, gate_terms + ref_terms)
        except TranslationError as exc:
            exc.seg_id = exc.seg_id or seg.seg_id
            raise
        out = strip_thinking_trace(raw) if config.strip_think_tags else (raw.strip(), "")
        if not out[0].strip():
            raise TranslationError("empty_response", "translator returned no text", seg_id=seg.seg_id)
        return out
    sys_p, usr_p = build_segment_prompt(seg, gate_terms, prompt_style=config.prompt_style,
                                        prompt_only_terms=ref_terms, forbidden_notes=config.prompt_forbidden_notes)
    call = _call_bonsai_cli if config.backend == "bonsai_cli" else _call_openai_compatible
    attempts = 0
    while True:
        attempts += 1
        try:
            return call(sys_p, usr_p, config)
        except TranslationError as exc:
            exc.seg_id, exc.attempts = seg.seg_id, attempts
            if exc.transient and attempts <= config.max_retries:
                time.sleep(config.retry_backoff_sec * attempts)
                continue
            raise


def translate_segments(
    segments: list[Segment],
    glossary_terms: list[GlossaryTerm],
    config: LocalModelConfig,
    mock_fn: Callable[[Segment, list[GlossaryTerm]], str] | None = None,
) -> dict[str, str]:
    """Translate segments one-by-one to preserve strict immutable seg_id anchoring."""
    results: dict[str, str] = {}
    for seg in segments:
        clean_zh, _trace = translate_single_segment(seg, glossary_terms, config, mock_fn=mock_fn)
        results[seg.seg_id] = clean_zh
    return results

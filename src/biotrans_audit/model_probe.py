"""10-second local model probe: checks endpoint health, latency, <think> stripping, and seed determinism."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .glossary import load_glossary
from .segmenter import Segment
from .translator import LocalModelConfig, load_model_profile, translate_single_segment

PROBE_SEGMENTS: tuple[Segment, ...] = (
    Segment("PROBE-1", "BICR-assessed mPFS was 9.8 months (HR 0.68; 95% CI, 0.54-0.85; two-sided P=0.002)."),
    Segment("PROBE-2", "Grade 3 TEAE occurred in 46.2% of patients receiving 5.4 mg/kg Q3W."),
    Segment("PROBE-3", "OS difference was not statistically significant; all protocol deviation records shall be archived."),
)


@dataclass(frozen=True)
class ProbeSummary:
    profile: str
    model: str
    quant: str
    base_url: str
    ok: bool
    avg_latency_sec: float
    think_traces_detected: int
    deterministic_repeat_match: bool
    samples: list[dict[str, str]]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_model_probe(config: LocalModelConfig, glossary_path: str | Path) -> ProbeSummary:
    terms = load_glossary(glossary_path)
    samples: list[dict[str, str]] = []
    latencies: list[float] = []
    think_count = 0

    try:
        for seg in PROBE_SEGMENTS:
            t0 = time.perf_counter()
            clean_zh, trace = translate_single_segment(seg, terms, config)
            dt = time.perf_counter() - t0
            latencies.append(dt)
            if trace:
                think_count += 1
            samples.append(
                {
                    "seg_id": seg.seg_id,
                    "src": seg.text,
                    "zh": clean_zh,
                    "had_think_trace": str(bool(trace)),
                    "latency_sec": f"{dt:.2f}",
                }
            )

        # Determinism check: repeat PROBE-1 with identical seed=42, temperature=0
        repeat_zh, _ = translate_single_segment(PROBE_SEGMENTS[0], terms, config)
        det_match = repeat_zh == samples[0]["zh"]

        return ProbeSummary(
            profile=config.profile_name,
            model=config.model,
            quant=config.quant,
            base_url=config.base_url,
            ok=True,
            avg_latency_sec=sum(latencies) / len(latencies),
            think_traces_detected=think_count,
            deterministic_repeat_match=det_match,
            samples=samples,
        )
    except Exception as exc:
        return ProbeSummary(
            profile=config.profile_name,
            model=config.model,
            quant=config.quant,
            base_url=config.base_url,
            ok=False,
            avg_latency_sec=0.0,
            think_traces_detected=0,
            deterministic_repeat_match=False,
            samples=samples,
            error=str(exc),
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="10-second health & determinism probe for local BioTrans-Audit models.")
    p.add_argument("--profiles-file", default="models/profiles.yaml")
    p.add_argument("--profile", default="qwen4-35b-a3b")
    p.add_argument("--glossary", default="glossary/core_v0.5.yaml")
    args = p.parse_args(argv)

    cfg = load_model_profile(args.profiles_file, args.profile)
    summary = run_model_probe(cfg, args.glossary)
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0 if summary.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

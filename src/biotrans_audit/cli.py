"""Command-line entry point for BioTrans-Audit."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .aligner import AlignmentError, verify_alignment
from .gate import SEVERITY_HARD_FAIL, run_audit_gate
from .glossary import GlossaryTerm, load_glossary
from .html_report import write_html_report
from .provenance import ProvenanceBundle
from .segmenter import Segment, segment_file
from .translator import LocalModelConfig, load_model_profile, translate_segments


def _demo_mock_translator(seg: Segment, _terms: list[GlossaryTerm]) -> str:
    demo_map = {
        "P001": "在这项随机、双盲、III期临床研究（n=614）中，意向治疗（ITT）人群中的转移性非小细胞肺癌患者接受每3周（Q3W）一次5.4 mg/kg的Demo-ADC-01或每3周（Q3W）一次75 mg/m2的多西他赛治疗。",
        "P002": "在预设的期中分析中，盲态独立中心审评（BICR）评估的中位无进展生存期（mPFS）为9.8个月对比5.6个月（风险比HR 0.68；95%置信区间CI，0.54-0.85；双侧P=0.002）。客观缓解率（ORR）为52.4%对比21.3%。",
        "P003": "在安全性分析集（SAS）中，46.2%的患者发生3级及以上治疗期间出现的不良事件（TEAE），11.5%的患者发生导致停药的治疗相关不良事件（TRAE）。未观察到新的严重不良事件（SAE）信号。",
        "P004": "所有方案偏离（protocol deviation）记录应当在研究中心核查后14天内归档至电子临床试验主文件（eTMF）。",
    }
    return demo_map.get(seg.seg_id, f"[MOCK-ZH] {seg.text}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BioTrans-Audit: fail-closed clinical translation & audit gate.")
    p.add_argument("--input", required=True, help="Path to source English text file.")
    p.add_argument("--glossary", default="glossary/core_v0.5.yaml", help="Path to controlled glossary YAML.")
    p.add_argument("--profiles-file", default="models/profiles.yaml", help="Path to model profiles YAML.")
    p.add_argument("--profile", default=None, help="Named model profile (e.g., qwen4-35b-a3b, qwen3.6-35b-a3b, bonsai-q1).")
    p.add_argument("--output-html", default="outputs/audit_report.html", help="Output interactive HTML report path.")
    p.add_argument("--output-json", default="outputs/audit_report.json", help="Output structured JSON report path.")
    p.add_argument("--base-url", default=None, help="Override local OpenAI-compatible server URL.")
    p.add_argument("--model", default=None, help="Override local model identifier.")
    p.add_argument("--quant", default=None, help="Override quantization tag recorded in provenance hash.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strict", action="store_true", help="Exit with non-zero status on HARD_FAIL or AlignmentError.")
    p.add_argument("--mock-demo", action="store_true", help="Run offline demo without a local LLM server.")
    p.add_argument("--allow-protected", action="append", default=[], metavar="SET_NAME",
                   help="authorise a formal hold-out set (see corpus/splits/dataset_roles.yaml)")
    p.add_argument("--access-reason", default="", help="pre-registered purpose; required with --allow-protected")
    return p


def resolve_model_config(args: argparse.Namespace) -> LocalModelConfig:
    if args.mock_demo:
        return LocalModelConfig(
            model="offline-mock-demo",
            base_url="offline://mock",
            quant="MOCK",
            backend="mock",
            seed=args.seed,
            temperature=0.0,
            reasoning_effort=None,
            profile_name="mock-demo",
        )
    if args.profile:
        cfg = load_model_profile(args.profiles_file, args.profile)
        # Keep every profile field (prompt_style, disable_thinking_kwarg, use_glossary, ...) and override
        # only what the user passed (remediation R15: the old rebuild dropped inst_trans / thinking-off).
        return dataclasses.replace(
            cfg,
            model=args.model or cfg.model,
            base_url=args.base_url or cfg.base_url,
            quant=args.quant or cfg.quant,
            seed=args.seed,
        )
    return LocalModelConfig(
        model=args.model or "qwen/qwen4-35b-a3b",
        base_url=args.base_url or "http://localhost:1234/v1",
        quant=args.quant or "Q4_K_M",
        seed=args.seed,
        temperature=0.0,
        profile_name="cli-override",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .batch import find_repo_root
    from .split_guard import AccessGrant, guard_source_files
    grant = AccessGrant(tuple(args.allow_protected), args.access_reason) if args.allow_protected else None
    guard_source_files([args.input], find_repo_root(Path(args.input).resolve()), grant, entry="cli")  # before reading (stage 3, item 2)
    src_segments = segment_file(args.input)
    glossary_terms = load_glossary(args.glossary)
    config = resolve_model_config(args)

    provenance = ProvenanceBundle.build(
        source_doc_path=args.input,
        glossary_path=args.glossary,
        model_runtime_config=config.runtime_metadata(),
    )

    tgt_map = translate_segments(
        segments=src_segments,
        glossary_terms=glossary_terms,
        config=config,
        mock_fn=_demo_mock_translator if args.mock_demo else None,
    )

    try:
        aligned = verify_alignment(src_segments, tgt_map)
    except AlignmentError as exc:
        print(f"[ALIGNMENT HARD-FAIL] {exc}", file=sys.stderr)
        return 2

    report = run_audit_gate(aligned, glossary_terms, provenance)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    write_html_report(report, args.output_html, title=f"BioTrans-Audit: {Path(args.input).name}")

    print(
        f"[{report.status}] profile={config.profile_name} segments={report.total_segments} "
        f"claims={report.total_claims_checked} hard_fails={report.hard_fail_count} warns={report.warn_count}"
    )
    print(f"HTML report: {args.output_html}")
    print(f"JSON report: {args.output_json}")

    if args.strict and report.status == SEVERITY_HARD_FAIL:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

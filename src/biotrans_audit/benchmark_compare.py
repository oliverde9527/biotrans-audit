"""Multi-model benchmark comparator using document-level Cluster Bootstrap 95% CI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .stats import (
    ClusterBootstrapEstimate,
    cluster_bootstrap_rate,
    format_comparison_markdown,
    load_doc_summaries_from_dir,
)


def compare_run_dirs(
    run_dirs: dict[str, str | Path],
    metric: str = "hard_fail_rate",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, ClusterBootstrapEstimate], str]:
    estimates: dict[str, ClusterBootstrapEstimate] = {}
    for profile_name, path in run_dirs.items():
        summaries = load_doc_summaries_from_dir(path)
        if not summaries:
            raise ValueError(f"No *.audit.json files found in {path} for profile '{profile_name}'.")
        estimates[profile_name] = cluster_bootstrap_rate(
            summaries,
            metric=metric,
            n_boot=n_boot,
            seed=seed,
        )
    return estimates, format_comparison_markdown(estimates)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare BioTrans-Audit batch runs with document-level Cluster Bootstrap CI.")
    p.add_argument(
        "--run",
        action="append",
        required=True,
        help="Profile and directory in the form profile_name=path/to/run_dir (repeatable).",
    )
    p.add_argument("--metric", default="hard_fail_rate", choices=["hard_fail_rate", "any_alert_rate"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-md", default=None, help="Optional Markdown summary output path.")
    p.add_argument("--output-json", default=None, help="Optional JSON summary output path.")
    args = p.parse_args(argv)

    run_dirs: dict[str, Path] = {}
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f"Invalid --run format '{item}'. Expected profile_name=dir_path.")
        name, dpath = item.split("=", 1)
        run_dirs[name.strip()] = Path(dpath.strip())

    estimates, md = compare_run_dirs(run_dirs, metric=args.metric, n_boot=args.n_boot, seed=args.seed)
    print(md)

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md + "\n", encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({k: v.to_dict() for k, v in estimates.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

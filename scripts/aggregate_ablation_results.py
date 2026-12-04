"""Aggregate three-seed ablation results and compare with manuscript values.

Run after scripts/run_ablation_three_seeds.ps1:
    python scripts/aggregate_ablation_results.py

Expected run directories:
    results/radioml_2016_ablation/seed_42/
    results/radioml_2016_ablation/seed_123/
    results/radioml_2016_ablation/seed_2026/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results" / "radioml_2016_ablation"
REPORTED_FILE = ROOT / "results" / "paper_tables" / "Ablation_Reported_Manuscript_Values.csv"
VARIANTS = [
    "full",
    "no_transformer",
    "no_quality_head",
    "no_fusion_gate",
    "single_scale",
]


def read_one_seed(seed: int) -> dict[str, float]:
    run_dir = RESULT_ROOT / f"seed_{seed}"
    metadata_path = run_dir / "ablation_metadata.json"
    summary_path = run_dir / "ablation_validation_summary.csv"
    missing = [str(p) for p in (metadata_path, summary_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing completed ablation output for seed {seed}: {', '.join(missing)}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("seed", -1)) != seed:
        raise ValueError(f"Seed metadata mismatch in {metadata_path}")
    if metadata.get("test_used") is not False:
        raise ValueError(
            f"Expected test_used=false in {metadata_path}; refusing to aggregate."
        )

    with summary_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_variant = {row["variant"]: row for row in rows}
    missing_variants = [v for v in VARIANTS if v not in by_variant]
    if missing_variants:
        raise ValueError(f"Seed {seed} is missing variants: {missing_variants}")

    values: dict[str, float] = {}
    for variant in VARIANTS:
        accuracy = float(by_variant[variant]["best_val_accuracy"])
        if not np.isfinite(accuracy) or not 0.0 <= accuracy <= 1.0:
            raise ValueError(
                f"Invalid validation accuracy for {variant}, seed {seed}: {accuracy}"
            )
        values[variant] = accuracy * 100.0
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--round-digits", type=int, default=2)
    args = parser.parse_args()

    if len(args.seeds) < 2:
        raise ValueError("At least two independent seeds are required to calculate SD.")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds were supplied.")

    per_seed = {seed: read_one_seed(seed) for seed in args.seeds}
    reported_rows = {}
    with REPORTED_FILE.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            reported_rows[row["Variant"]] = row

    output_rows = []
    lines = [
        "# Three-seed ablation aggregation",
        "",
        f"Seeds: {', '.join(str(s) for s in args.seeds)}",
        "",
        "| Variant | Reproduced mean ± sample SD (%) | Manuscript mean ± SD (%) | Mean Δ (pp) | Rounded match |",
        "|---|---:|---:|---:|---|",
    ]

    for variant in VARIANTS:
        values = np.asarray([per_seed[s][variant] for s in args.seeds], dtype=float)
        mean = float(values.mean())
        sd = float(values.std(ddof=1))
        reported = reported_rows.get(variant)
        if reported is None:
            raise ValueError(f"Manuscript comparison row missing for {variant}")
        paper_mean = float(reported["Mean_validation_accuracy_percent"])
        paper_sd = float(reported["Sample_SD_pp"])
        mean_match = round(mean, args.round_digits) == round(paper_mean, args.round_digits)
        sd_match = round(sd, args.round_digits) == round(paper_sd, args.round_digits)
        status = "YES" if mean_match and sd_match else "NO"
        delta = mean - paper_mean

        output_rows.append({
            "variant": variant,
            "seed_count": len(args.seeds),
            "seeds": ";".join(str(s) for s in args.seeds),
            "reproduced_mean_validation_accuracy_percent": mean,
            "reproduced_sample_sd_pp": sd,
            "manuscript_reported_mean_percent": paper_mean,
            "manuscript_reported_sd_pp": paper_sd,
            "mean_difference_pp": delta,
            "mean_and_sd_match_at_rounding_precision": status,
        })
        lines.append(
            f"| {variant} | {mean:.{args.round_digits}f} ± {sd:.{args.round_digits}f} "
            f"| {paper_mean:.{args.round_digits}f} ± {paper_sd:.{args.round_digits}f} "
            f"| {delta:+.{args.round_digits}f} | {status} |"
        )

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = RESULT_ROOT / "ablation_three_seed_comparison.csv"
    md_path = RESULT_ROOT / "ablation_three_seed_comparison.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    lines.extend([
        "",
        "Standard deviation uses the sample estimator (ddof=1).",
        "A rounded match is a numerical comparison only; it does not replace review of the training protocol and source code.",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("Three-seed aggregation completed.")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

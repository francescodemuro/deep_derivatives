from __future__ import annotations

"""Reproduce and validate the numerical results used in the paper.

This script orchestrates the three main experimental components:

1. Black--Scholes PINN sweep
2. Crank--Nicolson finite-difference reference
3. Heston stochastic-volatility stress test

By default, the script is conservative: if the expected output files already exist,
it does not re-run that component. Use --force to regenerate all selected outputs.
This is useful when long runs such as run_bs_sweep.py or evaluate_crank_nicolson.py
have already been completed.

Outputs:
    outputs/results/bs_sweep_results.csv
    outputs/results/bs_diagnostic_correlations.csv
    outputs/results/bs_sweep_aggregate.csv
    outputs/results/crank_nicolson_reference.csv
    outputs/results/crank_nicolson_pointwise.csv
    outputs/results/heston_stress_results.csv
    outputs/results/heston_stress_aggregate.csv
    outputs/results/heston_correlations.csv
    outputs/results/paper_reproducibility_report.md
"""

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Component:
    name: str
    script: str
    expected_files: tuple[str, ...]
    accepts_device: bool = False
    accepts_quick: bool = True


COMPONENTS: dict[str, Component] = {
    "bs_sweep": Component(
        name="Black--Scholes PINN sweep",
        script="scripts/run_bs_sweep.py",
        expected_files=(
            "bs_sweep_results.csv",
            "bs_diagnostic_correlations.csv",
            "bs_sweep_aggregate.csv",
        ),
        accepts_device=True,
    ),
    "crank_nicolson": Component(
        name="Crank--Nicolson reference",
        script="scripts/evaluate_crank_nicolson.py",
        expected_files=(
            "crank_nicolson_reference.csv",
            "crank_nicolson_pointwise.csv",
        ),
        accepts_device=False,
    ),
    "heston": Component(
        name="Heston stress test",
        script="scripts/run_heston_stress_test.py",
        expected_files=(
            "heston_stress_results.csv",
            "heston_stress_aggregate.csv",
            "heston_correlations.csv",
        ),
        accepts_device=True,
    ),
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def component_paths(component: Component, output_dir: Path) -> list[Path]:
    return [output_dir / filename for filename in component.expected_files]


def component_is_complete(component: Component, output_dir: Path) -> bool:
    return all(path.exists() and path.stat().st_size > 0 for path in component_paths(component, output_dir))


def run_component(
    component: Component,
    *,
    python_executable: str,
    output_dir: Path,
    device: str,
    quick: bool,
    force: bool,
    dry_run: bool,
) -> None:
    root = repo_root()
    script_path = root / component.script
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    if component_is_complete(component, output_dir) and not force:
        print(f"[skip] {component.name}: expected outputs already exist.")
        return

    cmd = [python_executable, str(script_path), "--output-dir", str(output_dir)]
    if component.accepts_device:
        cmd.extend(["--device", device])
    if quick and component.accepts_quick:
        cmd.append("--quick")

    print(f"[run] {component.name}")
    print("      " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=root, check=True)


def format_float(value: str, digits: int = 6) -> str:
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return value


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def summarize_files(output_dir: Path) -> list[str]:
    lines: list[str] = []
    lines.append("# Paper reproducibility report")
    lines.append("")
    lines.append("This report summarizes the CSV files generated for the paper experiments.")
    lines.append("")

    lines.append("## Output file checklist")
    checklist_rows = []
    for key, component in COMPONENTS.items():
        for filename in component.expected_files:
            path = output_dir / filename
            status = "OK" if path.exists() and path.stat().st_size > 0 else "MISSING"
            size = str(path.stat().st_size) if path.exists() else "0"
            checklist_rows.append([component.name, filename, status, size])
    lines.extend(markdown_table(["Component", "File", "Status", "Bytes"], checklist_rows))
    lines.append("")

    # Black--Scholes sweep summary
    bs_rows = read_csv_rows(output_dir / "bs_sweep_results.csv")
    if bs_rows:
        lines.append("## Black--Scholes sweep")
        lines.append(f"Number of PINN runs: **{len(bs_rows)}**")
        lines.append("")

    bs_agg_rows = read_csv_rows(output_dir / "bs_sweep_aggregate.csv")
    if bs_agg_rows:
        lines.append("### Aggregate Black--Scholes performance")
        rows = []
        for row in bs_agg_rows:
            rows.append(
                [
                    row.get("profile", row.get("group", "")),
                    row.get("n_runs", ""),
                    format_float(row.get("mae_mean", "")),
                    format_float(row.get("rmse_mean", "")),
                    format_float(row.get("score_mean", "")),
                ]
            )
        lines.extend(markdown_table(["Profile", "Runs", "MAE mean", "RMSE mean", "Score mean"], rows))
        lines.append("")

    bs_corr_rows = read_csv_rows(output_dir / "bs_diagnostic_correlations.csv")
    if bs_corr_rows:
        lines.append("### Black--Scholes diagnostic correlations")
        rows = []
        for row in bs_corr_rows:
            rows.append(
                [
                    row.get("diagnostic", ""),
                    format_float(row.get("pearson_mae", row.get("P_MAE", ""))),
                    format_float(row.get("spearman_mae", row.get("S_MAE", ""))),
                    format_float(row.get("pearson_rmse", row.get("P_RMSE", ""))),
                    format_float(row.get("spearman_rmse", row.get("S_RMSE", ""))),
                ]
            )
        lines.extend(markdown_table(["Diagnostic", "P_MAE", "S_MAE", "P_RMSE", "S_RMSE"], rows))
        lines.append("")

    # Crank--Nicolson summary
    cn_rows = read_csv_rows(output_dir / "crank_nicolson_reference.csv")
    if cn_rows:
        lines.append("## Crank--Nicolson reference")
        row = cn_rows[0]
        lines.extend(
            markdown_table(
                ["Method", "MAE", "RMSE", "Max error", "Grid"],
                [
                    [
                        row.get("method", ""),
                        format_float(row.get("mae", "")),
                        format_float(row.get("rmse", "")),
                        format_float(row.get("max_error", "")),
                        f"{row.get('n_s', '')} x {row.get('n_tau', '')}",
                    ]
                ],
            )
        )
        lines.append("")

    # Heston summary
    heston_rows = read_csv_rows(output_dir / "heston_stress_results.csv")
    if heston_rows:
        lines.append("## Heston stress test")
        lines.append(f"Number of Heston runs: **{len(heston_rows)}**")
        lines.append("")

    heston_agg_rows = read_csv_rows(output_dir / "heston_stress_aggregate.csv")
    if heston_agg_rows:
        lines.append("### Aggregate Heston performance")
        rows = []
        for row in heston_agg_rows:
            rows.append(
                [
                    row.get("profile", ""),
                    row.get("n_runs", ""),
                    format_float(row.get("mae_mean", "")),
                    format_float(row.get("rmse_mean", "")),
                    format_float(row.get("max_error_mean", "")),
                    format_float(row.get("score_mean", "")),
                ]
            )
        lines.extend(markdown_table(["Profile", "Runs", "MAE mean", "RMSE mean", "Max error mean", "Score mean"], rows))
        lines.append("")

    heston_corr_rows = read_csv_rows(output_dir / "heston_correlations.csv")
    if heston_corr_rows:
        lines.append("### Heston diagnostic correlations")
        rows = []
        for row in heston_corr_rows:
            rows.append(
                [
                    row.get("diagnostic", ""),
                    format_float(row.get("pearson_mae", row.get("P_MAE", ""))),
                    format_float(row.get("spearman_mae", row.get("S_MAE", ""))),
                    format_float(row.get("pearson_rmse", row.get("P_RMSE", ""))),
                    format_float(row.get("spearman_rmse", row.get("S_RMSE", ""))),
                ]
            )
        lines.extend(markdown_table(["Diagnostic", "P_MAE", "S_MAE", "P_RMSE", "S_RMSE"], rows))
        lines.append("")

    lines.append("## Notes")
    lines.append("- If a file is marked MISSING, run this script without the corresponding --skip flag.")
    lines.append("- Existing outputs are skipped by default; use --force to regenerate them.")
    lines.append("- Use the values in these CSV files to update the tables in the paper.")
    lines.append("")
    return lines


def write_report(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "paper_reproducibility_report.md"
    report_path.write_text("\n".join(summarize_files(output_dir)), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce or validate all paper results.")
    parser.add_argument("--device", default="cuda", help="Device passed to neural experiments, e.g. cuda or cpu.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--python", default=sys.executable, help="Python executable used to run component scripts.")
    parser.add_argument("--quick", action="store_true", help="Run smoke-test versions of selected experiments.")
    parser.add_argument("--force", action="store_true", help="Regenerate selected outputs even if CSV files already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--skip-bs-sweep", action="store_true")
    parser.add_argument("--skip-crank-nicolson", action="store_true")
    parser.add_argument("--skip-heston", action="store_true")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Do not run any experiments; only create the reproducibility report from existing CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = repo_root()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[str, Component]] = []
    if not args.skip_bs_sweep:
        selected.append(("bs_sweep", COMPONENTS["bs_sweep"]))
    if not args.skip_crank_nicolson:
        selected.append(("crank_nicolson", COMPONENTS["crank_nicolson"]))
    if not args.skip_heston:
        selected.append(("heston", COMPONENTS["heston"]))

    if not args.report_only:
        for _, component in selected:
            run_component(
                component,
                python_executable=args.python,
                output_dir=output_dir,
                device=args.device,
                quick=args.quick,
                force=args.force,
                dry_run=args.dry_run,
            )

    report_path = write_report(output_dir)
    print(f"[report] Saved reproducibility report to: {report_path}")

    missing = []
    for _, component in selected:
        for path in component_paths(component, output_dir):
            if not path.exists() or path.stat().st_size == 0:
                missing.append(path)
    if missing:
        print("[warning] Missing selected output files:")
        for path in missing:
            print(f"  - {path}")
        sys.exit(1)

    print("[ok] Selected paper-result files are present.")


if __name__ == "__main__":
    main()

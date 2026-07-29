"""
GA Portfolio Weight Optimizer — single entry point.

Single run (one K value):
    python main.py --max-holdings 15

Sweep over K=10, 15, 20 (writes Excel):
    python main.py --sweep
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.backtest import run_backtest
from src.metrics import compare_optimizers

RESULTS_DIR = Path("results")
K_SWEEP = [10, 15, 20]


def parse_args():
    p = argparse.ArgumentParser(description="GA Portfolio Weight Optimizer")
    p.add_argument("--windows", default="data/raw/dow_estimation_windows.csv",
                   help="Path to dow_estimation_windows.csv")
    p.add_argument("--max-holdings", type=int, default=None,
                   help="Cardinality K for a single run (ignored with --sweep)")
    p.add_argument("--objective", choices=["sharpe", "calmar"], default="sharpe")
    p.add_argument("--lam", type=float, default=0.97,
                   help="EWMA decay factor (default 0.97)")
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--pop-size", type=int, default=150)
    p.add_argument("--sweep", action="store_true",
                   help="Run across K=10, 15, 20 and write results/sweep_results.xlsx")
    return p.parse_args()


def main():
    args = parse_args()
    ga_kwargs = {"n_generations": args.generations, "pop_size": args.pop_size}

    if args.sweep:
        _run_sweep(args, ga_kwargs)
    else:
        _run_single(args, ga_kwargs)


# ── Single-K run ──────────────────────────────────────────────────────────────

def _run_single(args, ga_kwargs):
    k_label = args.max_holdings or "unconstrained"
    print(f"Running backtest | objective={args.objective} | K={k_label} | λ={args.lam}")

    results_df, _ = run_backtest(
        windows_filepath=args.windows,
        max_holdings=args.max_holdings,
        objective=args.objective,
        lam=args.lam,
        ga_kwargs=ga_kwargs,
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    results_df.to_csv(RESULTS_DIR / "backtest_results.csv", index=False)
    print("\nResults saved to results/backtest_results.csv")

    summary = compare_optimizers(results_df)
    print("\n=== Optimizer Comparison (mean ± std across all periods) ===")
    print(summary.to_string())

    _plot_single(results_df, objective=args.objective)


def _plot_single(df: pd.DataFrame, objective: str = "sharpe"):
    metric = "calmar" if objective == "calmar" else "sharpe"
    metric_label = "Calmar" if objective == "calmar" else "Sharpe"
    expost_col = "calmar_expost" if objective == "calmar" else "sharpe_expost"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.boxplot(data=df, x="optimizer", y="overfit_gap", ax=axes[0])
    axes[0].axhline(0, color="red", linestyle="--", linewidth=0.8)
    axes[0].set_title(f"Ex-Ante vs. Ex-Post {metric_label} Gap\n(lower = less overfitting)")
    axes[0].set_ylabel(f"{metric_label} Gap (ex-ante − ex-post)")

    sns.boxplot(data=df, x="optimizer", y=expost_col, ax=axes[1])
    axes[1].set_title(f"Ex-Post {metric_label} Ratio Distribution")
    axes[1].set_ylabel(f"Ex-Post {metric_label}")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "optimizer_comparison.png", dpi=150)
    print("Plot saved to results/optimizer_comparison.png")
    plt.show()


# ── Sweep (K=10, 15, 20) ──────────────────────────────────────────────────────

def _run_sweep(args, ga_kwargs):
    print(f"Running sweep | objective={args.objective} | K={K_SWEEP} | λ={args.lam}")

    raw_frames, conv_frames = [], []

    for k in K_SWEEP:
        print(f"\n{'='*55}\n  K={k}\n{'='*55}")
        results_df, conv_df = run_backtest(
            windows_filepath=args.windows,
            max_holdings=k,
            objective=args.objective,
            lam=args.lam,
            ga_kwargs=ga_kwargs,
        )
        results_df.insert(0, "K", k)
        conv_df.insert(0, "K", k)
        raw_frames.append(results_df)
        conv_frames.append(conv_df)

    raw = pd.concat(raw_frames, ignore_index=True)
    conv = pd.concat(conv_frames, ignore_index=True)
    _write_excel(raw, conv)


def _build_summary(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["exante_fitness", "sharpe_expost", "calmar_expost", "overfit_gap"]
    agg = (
        raw.groupby(["K", "optimizer"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()


def _build_convergence(conv: pd.DataFrame) -> pd.DataFrame:
    pivot = (
        conv.groupby(["K", "generation"])["best_fitness"]
        .mean()
        .unstack("K")
    )
    pivot.columns = [f"K={k}" for k in pivot.columns]
    pivot.index.name = "generation"
    return pivot.reset_index()


def _write_excel(raw: pd.DataFrame, conv: pd.DataFrame):
    out_path = RESULTS_DIR / "sweep_results.xlsx"
    RESULTS_DIR.mkdir(exist_ok=True)
    summary = _build_summary(raw)
    convergence = _build_convergence(conv)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="Raw Results", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        convergence.to_excel(writer, sheet_name="Convergence", index=False)

    _autofit_columns(out_path)
    print(f"\nDone. Results written to {out_path.resolve()}")
    print(f"  Sheets: Raw Results ({len(raw)} rows), "
          f"Summary ({len(summary)} rows), "
          f"Convergence ({len(convergence)} rows)")


def _autofit_columns(path: Path):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = max(
                (len(str(cell.value)) for cell in col if cell.value is not None),
                default=8,
            )
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 30)
    wb.save(path)


if __name__ == "__main__":
    main()

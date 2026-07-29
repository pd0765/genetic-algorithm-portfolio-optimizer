import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_loader import (
    load_estimation_windows,
    get_training_data,
    get_eval_returns,
    build_walk_forward_periods,
    load_risk_free_rates,
    get_risk_free_rate,
)
from src.optimizer_ga import GeneticOptimizer
from src.optimizer_scipy import optimize_sharpe_unconstrained, optimize_sharpe_with_cardinality
from src.optimizer_cvxpy import optimize_minvar_with_cardinality
from src.metrics import compute_expost_sharpe, compute_expost_calmar


def run_backtest(
    windows_filepath: str,
    max_holdings: int = None,
    objective: str = "sharpe",
    lam: float = 0.97,
    ga_kwargs: dict = None,
    rf_filepath: str = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk-forward backtest comparing GA and SciPy optimizers.

    Parameters
    ----------
    windows_filepath : path to dow_estimation_windows.csv
    max_holdings     : cardinality constraint K (None = unconstrained)
    objective        : 'sharpe' or 'calmar'
    lam              : EWMA decay factor (default 0.97, monthly half-life ~23 months)
    ga_kwargs        : extra kwargs forwarded to GeneticOptimizer

    Returns
    -------
    DataFrame with one row per (period, optimizer):
        period, optimizer, exante_fitness, sharpe_expost, calmar_expost,
        n_assets_held, overfit_gap
    overfit_gap = exante_fitness − sharpe_expost (sharpe obj) or − calmar_expost (calmar obj)
    """
    ga_kwargs = ga_kwargs or {}
    windows_df = load_estimation_windows(windows_filepath)
    periods = build_walk_forward_periods(windows_df)
    rf_series = load_risk_free_rates(rf_filepath)
    records = []
    convergence_records = []

    for period in tqdm(periods, desc="Walk-forward periods"):
        rb_date = period["rebalance_date"]
        eval_end = period["eval_end"]

        ret_array, cusips, mean_r, cov = get_training_data(windows_df, rb_date, lam)
        min_required = max_holdings if max_holdings else 2
        if ret_array is None or len(cusips) < min_required:
            continue

        eval_returns = get_eval_returns(windows_df, rb_date, eval_end, cusips)
        if eval_returns.shape[0] == 0:
            continue

        # Some stocks have no return data in the eval quarter (mid-quarter Dow
        # constituent changes). Drop those columns and note which ones survive.
        valid = ~np.isnan(eval_returns).any(axis=0)
        eval_returns_clean = eval_returns[:, valid]
        if eval_returns_clean.shape[1] == 0:
            continue

        n = len(cusips)
        k = min(max_holdings, n) if max_holdings else n
        rf_rate = get_risk_free_rate(rf_series, rb_date)
        period_str = rb_date.strftime("%Y-%m")

        for optimizer_name, result, conv_curve in _run_optimizers(
            mean_r, cov, ret_array, eval_returns_clean, n, k, objective, ga_kwargs, rf_rate
        ):
            w = result["weights"]
            # Realign weights to the eval-available stocks and renormalize.
            w_eval = w[valid]
            w_sum = w_eval.sum()
            if w_sum > 1e-10:
                w_eval = w_eval / w_sum
            else:
                w_eval = np.ones(valid.sum()) / valid.sum()
            sp_expost = compute_expost_sharpe(w_eval, eval_returns_clean, risk_free_rate=rf_rate)
            cal_expost = compute_expost_calmar(w_eval, eval_returns_clean)
            exante = result.get("fitness_exante") or result.get("sharpe_exante", np.nan)
            expost_match = cal_expost if objective == "calmar" else sp_expost
            records.append({
                "period": period_str,
                "optimizer": optimizer_name,
                "exante_fitness": exante,
                "sharpe_expost": sp_expost,
                "calmar_expost": cal_expost,
                "n_assets_held": result.get("n_assets_held", k),
                "overfit_gap": exante - expost_match,
            })
            if conv_curve is not None:
                for gen, fitness in enumerate(conv_curve):
                    convergence_records.append({
                        "period": period_str,
                        "generation": gen,
                        "best_fitness": float(fitness),
                    })

    conv_df = (
        pd.DataFrame(convergence_records)
        if convergence_records
        else pd.DataFrame(columns=["period", "generation", "best_fitness"])
    )
    return pd.DataFrame(records), conv_df


def _run_optimizers(mean_r, cov, estimation_returns, eval_returns,
                    n, k, objective, ga_kwargs, risk_free_rate=0.0):
    """Yields (optimizer_name, result_dict, convergence_curve_or_None) tuples."""
    results = []

    ga = GeneticOptimizer(
        n_assets=n,
        max_holdings=k,
        objective=objective,
        risk_free_rate=risk_free_rate,
        **ga_kwargs,
    )
    ga_result = ga.optimize(mean_r, cov, estimation_returns)
    results.append(("GA", ga_result, ga_result.get("convergence_curve")))

    if objective == "sharpe":
        if k < n:
            results.append(("SciPy (cardinality)",
                             optimize_sharpe_with_cardinality(
                                 mean_r, cov, max_holdings=k,
                                 risk_free_rate=risk_free_rate),
                             None))
            results.append(("CVXPY (min-var)",
                             optimize_minvar_with_cardinality(
                                 mean_r, cov, max_holdings=k,
                                 risk_free_rate=risk_free_rate),
                             None))
        else:
            results.append(("SciPy (unconstrained)",
                             optimize_sharpe_unconstrained(
                                 mean_r, cov, risk_free_rate=risk_free_rate),
                             None))

    return results

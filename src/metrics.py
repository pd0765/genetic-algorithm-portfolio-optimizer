import numpy as np
import pandas as pd
from src.objectives import sharpe_ratio, calmar_ratio


def compute_expost_sharpe(weights: np.ndarray, return_series: np.ndarray,
                           risk_free_rate: float = 0.0,
                           periods_per_year: int = 12) -> float:
    port_returns = return_series @ weights
    mean_r = np.mean(port_returns)
    vol = np.std(port_returns, ddof=1)
    if vol < 1e-10:
        return 0.0
    return (mean_r - risk_free_rate / periods_per_year) / vol * np.sqrt(periods_per_year)


def compute_expost_calmar(weights: np.ndarray, return_series: np.ndarray,
                           periods_per_year: int = 12) -> float:
    return calmar_ratio(weights, return_series, periods_per_year)


def summarize_backtest(records: list[dict]) -> pd.DataFrame:
    """
    Convert a list of per-period result dicts into a summary DataFrame.
    Each record is expected to have:
        period, optimizer, exante_fitness, sharpe_expost, calmar_expost, n_assets_held
    """
    return pd.DataFrame(records)


def compare_optimizers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group by optimizer and compute mean/std of key metrics across all periods.
    """
    return (
        df.groupby("optimizer")[["exante_fitness", "sharpe_expost", "overfit_gap"]]
        .agg(["mean", "std"])
        .round(4)
    )


def max_drawdown(return_series: np.ndarray) -> float:
    cumulative = np.cumprod(1 + return_series)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - rolling_max) / rolling_max
    return float(np.abs(drawdowns.min()))


def annualized_return(return_series: np.ndarray, periods_per_year: int = 12) -> float:
    cumulative = np.prod(1 + return_series)
    n = len(return_series)
    return float(cumulative ** (periods_per_year / n) - 1)

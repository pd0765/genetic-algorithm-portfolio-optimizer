import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def load_estimation_windows(filepath: str | Path = None) -> pd.DataFrame:
    """
    Load pre-built estimation windows produced by realized_returns.py.
    Expected columns: rebalance_date (YYYYMMDD str), LATEST CUSIP, CURRENT DATE, MONTHLY TOTAL RETURN.
    """
    if filepath is None:
        filepath = DATA_DIR / "raw" / "dow_estimation_windows.csv"
    df = pd.read_csv(filepath, dtype={"rebalance_date": str})
    df["CURRENT DATE"] = pd.to_datetime(df["CURRENT DATE"])
    return df


def ewma_covariance(returns: np.ndarray, lam: float = 0.97) -> np.ndarray:
    """
    EWMA covariance matrix (RiskMetrics convention, monthly lambda=0.97).
    Half-life ~23 months: recent observations carry more weight than distant ones.
    weights[0] = oldest observation, weights[T-1] = most recent.
    """
    T, N = returns.shape
    weights = np.array([(1 - lam) * (lam ** i) for i in range(T - 1, -1, -1)])
    weights /= weights.sum()
    mean_r = (weights[:, np.newaxis] * returns).sum(axis=0)
    demeaned = returns - mean_r
    cov = np.einsum("t,ti,tj->ij", weights, demeaned, demeaned)
    return cov


def get_training_data(
    windows_df: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    lam: float = 0.97,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """
    Extract training return matrix for a given rebalance date and compute
    EWMA mean and covariance.

    Stocks with any missing months in the window are dropped (ensures a
    complete, square covariance matrix — handles AT&T old CUSIP, DOW Inc.).

    Returns
    -------
    ret_array : (T, N) ndarray of monthly returns
    cusips    : list of N LATEST CUSIPs, aligned to ret_array columns
    mean_r    : (N,) array of simple mean monthly returns
    cov       : (N, N) EWMA covariance matrix
    """
    rb_str = rebalance_date.strftime("%Y%m%d")
    subset = windows_df[windows_df["rebalance_date"] == rb_str]
    if subset.empty:
        return None, [], None, None

    pivot = (
        subset
        .pivot(index="CURRENT DATE", columns="LATEST CUSIP", values="MONTHLY TOTAL RETURN")
        .dropna(axis=1)
        .sort_index()
    )

    ret_array = pivot.values
    cusips = pivot.columns.tolist()
    mean_r = ret_array.mean(axis=0)
    cov = ewma_covariance(ret_array, lam)
    cov += 1e-8 * np.eye(len(cusips))  # numerical stabilization for near-singular sub-covariances at large N
    return ret_array, cusips, mean_r, cov


def get_eval_returns(
    windows_df: pd.DataFrame,
    rb_date: pd.Timestamp,
    next_rb_date: pd.Timestamp,
    cusips: list[str],
) -> np.ndarray:
    """
    Extract out-of-sample eval returns for [rb_date, next_rb_date).

    The next period's estimation window overlaps this eval interval
    (its trailing 36 months include the current quarter), so we slice
    from it rather than requiring a separate file.

    Returns (T_eval, N) array aligned to cusips; empty array if unavailable.
    """
    next_rb_str = next_rb_date.strftime("%Y%m%d")
    next_window = windows_df[windows_df["rebalance_date"] == next_rb_str]

    mask = (
        (next_window["CURRENT DATE"] >= rb_date)
        & (next_window["CURRENT DATE"] < next_rb_date)
        & (next_window["LATEST CUSIP"].isin(cusips))
    )
    eval_rows = next_window[mask]
    if eval_rows.empty:
        return np.empty((0, len(cusips)))

    pivot = (
        eval_rows
        .pivot(index="CURRENT DATE", columns="LATEST CUSIP", values="MONTHLY TOTAL RETURN")
        .reindex(columns=cusips)
        .sort_index()
    )
    return pivot.values


def load_risk_free_rates(filepath: str | Path = None) -> pd.Series:
    """
    Load TB1MS (1-month T-bill, annualized %) from the FRED CSV saved by
    download_fred_data.py.  Returns a monthly Series of annualized decimal rates
    indexed by period-end dates (last calendar day of each month).
    """
    if filepath is None:
        filepath = DATA_DIR / "raw" / "tb1ms.csv"
    df = pd.read_csv(filepath, parse_dates=["DATE"])
    df = df[df["TB1MS"] != "."]  # FRED uses "." for missing observations
    df["TB1MS"] = df["TB1MS"].astype(float) / 100.0
    s = df.set_index("DATE")["TB1MS"]
    s.index = s.index.to_period("M").to_timestamp("M")
    return s.sort_index()


def get_risk_free_rate(rf_series: pd.Series, date: pd.Timestamp) -> float:
    """
    Return the nearest available annualized TB1MS rate at or before `date`.
    Falls back to 0.0 if the series predates the requested date.
    """
    rate = rf_series.asof(date)
    return float(rate) if pd.notna(rate) else 0.0


def build_walk_forward_periods(windows_df: pd.DataFrame) -> list[dict]:
    """
    Derive walk-forward periods from the estimation windows file.
    Each entry maps a rebalance_date to eval_end (4 quarters = 12 months
    ahead), giving enough monthly observations for a reliable Sharpe estimate.
    The last 4 dates are excluded — they have no eval_end estimation window.
    """
    rb_dates = sorted(
        pd.to_datetime(windows_df["rebalance_date"].unique(), format="%Y%m%d")
    )
    return [
        {"rebalance_date": rb_dates[i], "eval_end": rb_dates[i + 4]}
        for i in range(len(rb_dates) - 4)
    ]

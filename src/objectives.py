import numpy as np


def sharpe_ratio(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray,
                 risk_free_rate: float = 0.0, periods_per_year: int = 12) -> float:
    port_return = np.dot(weights, mean_returns) * periods_per_year
    port_vol = np.sqrt(np.dot(weights, cov_matrix @ weights)) * np.sqrt(periods_per_year)
    if port_vol < 1e-10:
        return 0.0
    return (port_return - risk_free_rate) / port_vol


def calmar_ratio(weights: np.ndarray, return_series: np.ndarray,
                 periods_per_year: int = 12) -> float:
    """
    Calmar ratio: annualized return / max drawdown.
    Non-differentiable — GA can optimize this directly; SciPy cannot without approximation.
    return_series: 2D array (T x N) of monthly returns per asset.
    """
    port_returns = return_series @ weights
    cumulative = np.cumprod(1 + port_returns)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - rolling_max) / rolling_max
    max_drawdown = np.abs(drawdowns.min())
    if max_drawdown < 1e-10:
        return 0.0
    ann_return = (cumulative[-1] ** (periods_per_year / len(port_returns))) - 1
    return ann_return / max_drawdown


def sortino_ratio(weights: np.ndarray, return_series: np.ndarray,
                  risk_free_rate: float = 0.0, periods_per_year: int = 12) -> float:
    port_returns = return_series @ weights
    ann_return = np.mean(port_returns) * periods_per_year
    downside_returns = port_returns[port_returns < risk_free_rate / periods_per_year]
    if len(downside_returns) == 0:
        return 0.0
    downside_vol = np.std(downside_returns) * np.sqrt(periods_per_year)
    if downside_vol < 1e-10:
        return 0.0
    return (ann_return - risk_free_rate) / downside_vol

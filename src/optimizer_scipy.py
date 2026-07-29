import numpy as np
from scipy.optimize import minimize
from src.objectives import sharpe_ratio


def optimize_sharpe_unconstrained(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                  risk_free_rate: float = 0.0,
                                  periods_per_year: int = 12) -> dict:
    """
    Maximize Sharpe ratio with SciPy — no cardinality constraint.
    This is the regime where SciPy excels: smooth, well-defined objective, simple constraints.
    """
    n = len(mean_returns)

    def neg_sharpe(w):
        return -sharpe_ratio(w, mean_returns, cov_matrix, risk_free_rate, periods_per_year)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n
    best = None

    for _ in range(10):
        w0 = np.random.dirichlet(np.ones(n))
        result = minimize(neg_sharpe, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 1000, "ftol": 1e-9})
        if result.success and (best is None or result.fun < best["fun"]):
            best = result

    if best is None:
        raise RuntimeError("SciPy optimizer failed to converge.")

    return {
        "weights": best.x,
        "sharpe_exante": -best.fun,
        "converged": best.success,
    }


def optimize_sharpe_with_cardinality(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                     max_holdings: int = 10,
                                     risk_free_rate: float = 0.0,
                                     periods_per_year: int = 12) -> dict:
    """
    Attempt to maximize Sharpe ratio subject to a cardinality constraint using SciPy.
    Strategy: enumerate random subsets of size max_holdings and optimize weights within each.
    This is a brute-force workaround — it does not scale and illustrates SciPy's limitation.
    """
    n = len(mean_returns)
    n_trials = min(200, _ncr(n, max_holdings))
    best_sharpe = -np.inf
    best_weights = None

    for _ in range(n_trials):
        subset = np.random.choice(n, size=max_holdings, replace=False)
        sub_mean = mean_returns[subset]
        sub_cov = cov_matrix[np.ix_(subset, subset)]

        def neg_sharpe(w):
            return -sharpe_ratio(w, sub_mean, sub_cov, risk_free_rate, periods_per_year)

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.0, 1.0)] * max_holdings
        w0 = np.random.dirichlet(np.ones(max_holdings))
        result = minimize(neg_sharpe, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 500})
        if result.success:
            s = -result.fun
            if s > best_sharpe:
                best_sharpe = s
                full_weights = np.zeros(n)
                full_weights[subset] = result.x
                best_weights = full_weights

    if best_weights is None:
        raise RuntimeError("SciPy cardinality optimizer failed on all trials.")

    return {
        "weights": best_weights,
        "sharpe_exante": best_sharpe,
        "n_assets_held": max_holdings,
    }


def _ncr(n: int, r: int) -> int:
    from math import comb
    return comb(n, r)

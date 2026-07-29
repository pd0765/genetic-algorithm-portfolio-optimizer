import numpy as np
import cvxpy as cp

from src.objectives import sharpe_ratio


def optimize_minvar_with_cardinality(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    max_holdings: int = 10,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> dict:
    """
    Minimize portfolio variance subject to a cardinality constraint (MIQP).

    Uses CVXPY + ECOS_BB (open-source branch-and-bound solver). Sharpe ratio
    cannot be maximized directly with open-source solvers because it is
    non-convex, so variance minimization is used as the objective. Ex-ante
    Sharpe is computed from the resulting weights for comparison purposes.

    Binary variable z_i indicates whether stock i is selected; w_i <= z_i
    ensures a stock can only receive weight if it is selected.
    """
    n = len(mean_returns)

    w = cp.Variable(n)
    z = cp.Variable(n, boolean=True)

    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov_matrix)))

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= z,
        cp.sum(z) <= max_holdings,
    ]

    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.ECOS_BB, verbose=False)
    except Exception:
        return _fallback(mean_returns, cov_matrix, max_holdings,
                         risk_free_rate, periods_per_year)

    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return _fallback(mean_returns, cov_matrix, max_holdings,
                         risk_free_rate, periods_per_year)

    weights = np.maximum(w.value, 0.0)
    total = weights.sum()
    if total < 1e-10:
        return _fallback(mean_returns, cov_matrix, max_holdings,
                         risk_free_rate, periods_per_year)
    weights /= total

    return {
        "weights": weights,
        "sharpe_exante": sharpe_ratio(weights, mean_returns, cov_matrix,
                                      risk_free_rate, periods_per_year),
        "n_assets_held": int((weights > 1e-4).sum()),
    }


def _fallback(mean_returns, cov_matrix, max_holdings, risk_free_rate, periods_per_year):
    """Equal-weight over a random subset when ECOS_BB fails to converge."""
    n = len(mean_returns)
    idx = np.random.choice(n, size=min(max_holdings, n), replace=False)
    weights = np.zeros(n)
    weights[idx] = 1.0 / len(idx)
    return {
        "weights": weights,
        "sharpe_exante": sharpe_ratio(weights, mean_returns, cov_matrix,
                                      risk_free_rate, periods_per_year),
        "n_assets_held": len(idx),
    }

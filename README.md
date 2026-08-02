# Genetic Algorithm Portfolio Optimizer

A walk-forward backtest comparing a **genetic algorithm (GA)** against two alternative optimizers, SciPy random-draw and CVXPY minimum-variance, across S&P 500 constituents from 2004 to 2022. The project demonstrates where evolutionary search earns its place in the quantitative toolkit: large-universe, cardinality-constrained portfolio construction without a commercial solver license.

---

## Use Case

"Hold at most K of N stocks" is a **cardinality constraint**, and it makes portfolio optimization combinatorially hard. When the investable universe is small (Dow 30, N = 30), the number of possible K-stock subsets is large but still navigable. When it is large (S&P 500, N ≈ 500), the number of possible subsets ranges from 10^18 to 10^36 depending on K, making exhaustive search impossible and random sampling effectively useless.

A genetic algorithm navigates this space through directed evolutionary search: tens of thousands of candidate portfolios evaluated per rebalance period, guided by fitness pressure rather than random draws. The result is a Sharpe-optimized, cardinality-constrained portfolio produced entirely in Python at zero licensing cost.

**GA is the right tool when:**
- The investable universe is large and the cardinality budget is tight
- A good solution matters more than a provably optimal one
- Cost, not capability, is the binding constraint

**This makes it particularly well-suited to:**
- Smaller quantitative teams at asset managers or hedge funds that operate without enterprise portfolio construction platforms
- Researchers prototyping cardinality-constrained strategies before committing to a platform license
- Any shop running a modest number of strategies that do not justify a five-figure annual license fee

### How This Compares to Commercial Alternatives

Platforms such as **Axioma** (Qontigo), **Barra** (MSCI), **Bloomberg PORT**, and **FactSet Portfolio Analysis** handle cardinality-constrained optimization using commercial mixed-integer programming solvers (CPLEX, Gurobi) paired with proprietary multi-factor risk models. They produce provably optimal solutions in milliseconds.

A single-user license for these platforms typically runs **$10,000-$20,000 per year**.

| | GA (this project) | SciPy (random draws) | CVXPY (ECOS_BB) | Commercial (Axioma / Barra) |
|---|---|---|---|---|
| Cardinality constraints | Native | Workaround | Exact MIQP | Exact MIQP |
| Objective | Sharpe (direct) | Sharpe (direct) | Min-variance | Sharpe / tracking error |
| Risk model | EWMA sample cov | EWMA sample cov | EWMA sample cov | Proprietary factor model |
| Solve time per period | ~9 s | < 1 s | ~5 ms | < 100 ms |
| License cost | Free | Free | Free | $10K-$20K / year |

The results below show GA outperforming both free alternatives on realized out-of-sample Sharpe across all cardinality budgets tested. The gap to commercial platforms is primarily in risk model quality (factor models vs. sample covariance) and solve speed, not in cardinality constraint handling.

---

## What Is a Genetic Algorithm?

A genetic algorithm is an optimization method inspired by biological evolution. Rather than solving a problem analytically, it maintains a **population of candidate solutions** and improves them over successive generations by mimicking natural selection.

In this project, each candidate solution is a **portfolio**. The allocation weight assigned to each stock is a "gene," and a full set of N weights - one per stock in the universe - is a "chromosome." The algorithm works as follows:

**Step 1 - Initialize.** Create a population of 150 random portfolios, each holding exactly K stocks with weights drawn at random and summing to one.

**Step 2 - Evaluate fitness.** Score each portfolio by the Sharpe ratio it would have produced over the trailing 36-month estimation window. Higher Sharpe = higher fitness.

**Step 3 - Select parents.** Portfolios with higher fitness are more likely to be chosen as parents for the next generation - survival of the fittest.

**Step 4 - Crossover.** Combine two parent portfolios by splicing their weight vectors at a random cut point. The offspring inherits allocations from each parent, blending their characteristics.

**Step 5 - Mutate.** Apply small random perturbations to some offspring weights. This prevents the population from converging prematurely on a local optimum.

**Step 6 - Enforce cardinality.** Any portfolio now violating the K-stock limit is corrected: the smallest weights are zeroed out and the remaining weights are renormalized to sum to one. The constraint is enforced in every generation without exception.

Repeat Steps 2 through 6 for 300 generations. The population converges toward a high-Sharpe region of the weight space. This process runs independently at each of the ~70 quarterly rebalance dates.

```mermaid
flowchart TD
    A([Initialize population:\n150 random K-stock portfolios]) --> B
    B[Evaluate fitness:\nSharpe ratio on trailing 36-month window] --> C
    C{Stopping criterion\n300 generations?}
    C -- No --> D
    C -- Yes --> H([Return best portfolio])
    D[Select parents:\ntournament selection - higher Sharpe wins] --> E
    E[Crossover:\nsplice two parent weight vectors at random cut point] --> F
    F[Mutate:\nsmall random perturbations to offspring weights] --> G
    G[Enforce cardinality:\nzero out smallest weights · renormalize to sum to 1] --> B
```

The figure below illustrates the crossover step on a 20-stock universe with K = 5. The offspring inherits allocations from the left half of Parent A and the right half of Parent B; cardinality enforcement then retains only the five largest resulting weights.

![Chromosome crossover](images/chromosome_crossover.png)

---

## What This Project Demonstrates

Three claims motivate the comparison between GA, SciPy, and CVXPY.

### Claim 1: GA Outperforms Random-Draw Optimization Under Cardinality Constraints

Selecting K stocks from N is a combinatorial problem. SciPy's gradient solver cannot handle it natively. The workaround draws 200 random K-stock subsets and optimizes within each. At N = 500, this is a lottery:

| Universe | K | Possible subsets | SciPy draws | Coverage |
|---|---|---|---|---|
| Dow 30 | 10 | ~30 million | 200 | ~0.0007% |
| S&P 500 | 10 | ~10^18 | 200 | ~10^-16% |
| S&P 500 | 20 | ~10^36 | 200 | ~10^-34% |

The GA runs ~45,000 directed fitness evaluations per rebalance period, which is far fewer than the full search space, but guided by selection pressure toward higher-Sharpe regions rather than drawn at random.

### Claim 2: GA Acts as an Implicit Regularizer

SciPy finds the exact mathematical optimum of the Sharpe ratio on noisy historical return estimates. Because the inputs are noisy, the exact optimum tends to overfit: the portfolio looks excellent in the training window and disappoints out of sample. The GA converges to a good neighborhood rather than a knife-edge optimum, which moderates this effect.

The **overfit gap** is defined as `ex-ante Sharpe - ex-post Sharpe`. A gap near zero means the optimizer predicted what it delivered. A large positive gap means it overfitted.

### Claim 3: GA Directly Optimizes Non-Differentiable Objectives

The Calmar ratio (annualized return ÷ maximum drawdown) has kinks at drawdown turning points that make it non-differentiable. Gradient-based solvers cannot optimize it without approximation. The GA evaluates fitness by direct simulation and requires no gradient, allowing it to handle the Calmar ratio natively.

---

### The Narrative: Validate on a Small Universe, Then Scale

> *We first validate the framework on Dow 30 (N = 30), where SciPy's random draws still provide reasonable coverage and the null holds - GA and SciPy perform comparably. We then scale to S&P 500 (N ≈ 500), where the directed-search advantage emerges exactly where combinatorics predicts it should.*

At N = 30, GA ≈ SciPy on realized Sharpe. At N ≈ 500, GA consistently beats SciPy across all cardinality budgets. The Dow results are the sanity check: if the framework is sound, both methods should converge when the search space is tractable. They do.

---

## Methodology

| Parameter | Value |
|---|---|
| Universes | Dow 30 (point-in-time), S&P 500 (point-in-time) |
| Return frequency | Monthly |
| Data range | February 2001 - April 2022 |
| Estimation window | 36 months (trailing) |
| Covariance estimator | EWMA (λ = 0.97) |
| Rebalancing cadence | Quarterly |
| Evaluation window | 12 months forward |
| Cardinality budgets tested | K = 10, 15, 20 |
| Primary objective | Sharpe ratio |
| Extended objective | Calmar ratio |
| Risk-free rate | 1-month T-bill (Fama-French factors file) |
| Walk-forward periods | ~70 quarters |

**Walk-forward structure.** At each rebalance date, all three optimizers train on the trailing 36 months of returns and construct a portfolio. That portfolio is held and evaluated over the following 12 months. The Sharpe ratio computed from the training window is the *ex-ante* estimate; the Sharpe computed from the forward 12 months is the *ex-post* realized value. The difference between them is the overfit gap.

**GA configuration.** Population of 150 chromosomes, 300 generations, tournament selection, single-point crossover, Gaussian mutation. Approximately 45,000 fitness evaluations per rebalance period.

**CVXPY configuration.** Exact minimum-variance MIQP solved via ECOS_BB with binary selection variables enforcing the cardinality constraint. Approximately 5 ms per period. Included to isolate the effect of *objective choice* (variance vs. Sharpe) from *search strategy*.

**SciPy configuration.** 200 random K-stock subsets per period; continuous Sharpe maximization (SLSQP) within each subset; best result returned. Represents a practical Python-only cardinality workaround.

---

## Results

All results are on the **S&P 500 universe (N ≈ 500)**, where combinatorial scale is the binding constraint.

### Summary Table

| K | Optimizer | Ex-Post Sharpe | Overfit Gap |
|---|---|---|---|
| **10** | **GA** | **0.921** | 2.134 |
| 10 | SciPy | 0.752 | 2.137 |
| 10 | CVXPY (min-var) | 0.800 | +0.005 |
| **15** | **GA** | **1.083** | 1.456 |
| 15 | SciPy | 0.925 | 2.149 |
| 15 | CVXPY (min-var) | 1.028 | -0.189 |
| **20** | **GA** | **1.010** | 1.404 |
| 20 | SciPy | 0.910 | 2.446 |
| 20 | CVXPY (min-var) | 0.910 | -0.118 |

**GA wins on realized Sharpe at every cardinality budget.** SciPy's overfit gap grows with K (2.137 → 2.446) as the search space expands and random draws become less effective. GA's overfit gap shrinks (2.134 → 1.404) - at K = 20, GA's gap is 43% smaller than SciPy's.

**CVXPY's negative overfit gap** at K = 15 and K = 20 reflects a well-calibrated optimizer: it solves the minimum-variance problem exactly, consistently delivering more out-of-sample Sharpe than it predicted in-sample. It posts real realized performance (0.800-1.028) but optimizes the wrong objective, which is why GA beats it.

### Distribution Plots

Each plot shows the distribution of results across ~70 walk-forward periods. *Left panel:* overfit gap (ex-ante minus ex-post Sharpe) - lower means less overfitting. *Right panel:* realized ex-post Sharpe - higher is better. The red dashed line marks zero.

**K = 10**

![K=10 results](results/optimizer_comparison_max_holdings_10_SciPy_CVXPY_GA.png)

**K = 15**

![K=15 results](results/optimizer_comparison_max_holdings_15_SciPy_CVXPY_GA.png)

**K = 20**

![K=20 results](results/optimizer_comparison_max_holdings_20_SciPy_CVXPY_GA.png)

---

## Survivorship Bias

Point-in-time constituent snapshots are used at each rebalance date rather than the current index composition. This prevents the backtest from implicitly selecting companies that survived and outperformed over the full period, which is one of the most common sources of inflation in historical strategy returns.

Stocks that entered or exited an index mid-period are included only during the quarters they were actual constituents. A company added to the S&P 500 in 2010 is invisible to the optimizer before that date, even if its full return history is available in the source data.

---

## Limitations and Honest Caveats

- **~70 quarters is a limited panel.** Adjacent 12-month evaluation windows overlap by 9 months, reducing the effective sample to approximately 17 independent annual observations. Results are directional and illustrative, not statistically definitive.
- **Transaction costs are not modeled.** Quarterly rebalancing of a concentrated 10-20 stock portfolio would incur real execution costs, particularly for smaller-cap names in the S&P 500 tail.
- **Expected returns are estimated from historical means**, a notoriously noisy signal. EWMA covariance (λ = 0.97) down-weights stale observations, but mean estimation error remains the dominant uncertainty. A structured factor model would reduce this.
- **The GA is stochastic.** Results vary slightly across runs due to random initialization and mutation. The numbers reported are from single runs.
- **SciPy's 200 random draws represent a practical Python-only baseline**, not the strongest possible cardinality-constrained alternative. A commercial MIQP solver would find better solutions. The comparison illustrates what a cost-conscious practitioner faces in the open-source ecosystem.

---

## Setup and Usage

```bash
pip install -r requirements.txt
```

> **Note:** The estimation window files (`data/raw/dow_estimation_windows.csv`, `data/raw/sp500_estimation_windows.csv`) are excluded from this repository due to file size. Regenerate them using the scripts below before running the backtest.

**1. Build estimation windows (run once per universe):**

```bash
python realized_returns_dow30.py
python realized_returns_sp500.py
```

**2. Download the risk-free rate (run once):**

```bash
python download_tbill_data.py
```

**3. Run a single cardinality value:**

```bash
# S&P 500, K = 20
python main.py --max-holdings 20 --windows data/raw/sp500_estimation_windows.csv

# Dow 30, K = 10
python main.py --max-holdings 10 --windows data/raw/dow_estimation_windows.csv
```

**4. Run the full K = 10, 15, 20 sweep (produces combined Excel output):**

```bash
python main.py --sweep --windows data/raw/sp500_estimation_windows.csv
```

**Optional flags:**

| Flag | Default | Description |
|---|---|---|
| `--objective` | `sharpe` | Fitness function: `sharpe` or `calmar` |
| `--generations` | `300` | GA generations per rebalance period |
| `--pop-size` | `150` | GA population size |
| `--lam` | `0.97` | EWMA lambda for covariance estimation |

---

## Project Structure

```
src/
  objectives.py              # Sharpe, Calmar, Sortino ratio functions
  data_loader.py             # EWMA covariance, walk-forward periods, RF rate loader
  optimizer_ga.py            # Genetic algorithm implementation
  optimizer_scipy.py         # SciPy benchmark (random-subset enumeration)
  optimizer_cvxpy.py         # CVXPY minimum-variance MIQP (ECOS_BB)
  backtest.py                # Walk-forward engine
  metrics.py                 # Ex-ante / ex-post diagnostics and summary statistics
main.py                      # CLI entry point
realized_returns_dow30.py    # Data prep: Dow 30 estimation windows
realized_returns_sp500.py    # Data prep: S&P 500 estimation windows
download_tbill_data.py       # Risk-free rate download (run once)
data/
  dow_constituents/          # Point-in-time Dow 30 membership records
  raw/
    tb1ms.csv                # 1-month T-bill rates (Fama-French)
results/                     # Backtest output CSVs and comparison plots
images/                      # Figures used in this README
```

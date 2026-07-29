import numpy as np
from src.objectives import sharpe_ratio, calmar_ratio


class GeneticOptimizer:
    """
    Genetic algorithm for portfolio weight optimization.

    Chromosome: a weight vector of length N (sum-to-one, long-only).
    Cardinality constraint (max_holdings < N) is enforced by zeroing out
    weights below a selection threshold after crossover/mutation, then renormalizing.
    This is a repair-operator approach — no penalty function needed.

    Supports two fitness objectives: 'sharpe' and 'calmar'.
    """

    def __init__(
        self,
        n_assets: int,
        pop_size: int = 150,
        n_generations: int = 300,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.05,
        tournament_size: int = 5,
        max_holdings: int = None,
        objective: str = "sharpe",
        risk_free_rate: float = 0.0,
        periods_per_year: int = 12,
        random_seed: int = None,
    ):
        self.n_assets = n_assets
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.tournament_size = tournament_size
        self.max_holdings = max_holdings or n_assets
        self.objective = objective
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self.rng = np.random.default_rng(random_seed)

    def _random_portfolio(self) -> np.ndarray:
        weights = self.rng.dirichlet(np.ones(self.n_assets))
        return self._apply_cardinality(weights)

    def _apply_cardinality(self, weights: np.ndarray) -> np.ndarray:
        if self.max_holdings >= self.n_assets:
            return weights / weights.sum()
        threshold_idx = np.argsort(weights)[: self.n_assets - self.max_holdings]
        weights[threshold_idx] = 0.0
        total = weights.sum()
        if total < 1e-10:
            top_k = np.argsort(weights)[-self.max_holdings:]
            weights = np.zeros(self.n_assets)
            weights[top_k] = 1.0 / self.max_holdings
            return weights
        return weights / total

    def _fitness(self, weights: np.ndarray, mean_returns: np.ndarray,
                 cov_matrix: np.ndarray, return_series: np.ndarray) -> float:
        if self.objective == "sharpe":
            return sharpe_ratio(weights, mean_returns, cov_matrix,
                                self.risk_free_rate, self.periods_per_year)
        elif self.objective == "calmar":
            return calmar_ratio(weights, return_series, self.periods_per_year)
        else:
            raise ValueError(f"Unknown objective: {self.objective}")

    def _tournament_select(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.choice(len(population), size=self.tournament_size, replace=False)
        winner = idx[np.argmax(fitness[idx])]
        return population[winner].copy()

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        alpha = self.rng.uniform(0.3, 0.7)
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = (1 - alpha) * parent1 + alpha * parent2
        return child1, child2

    def _mutate(self, weights: np.ndarray) -> np.ndarray:
        if self.rng.random() > self.mutation_rate:
            return weights
        noise = self.rng.normal(0, self.mutation_scale, size=self.n_assets)
        weights = np.clip(weights + noise, 0, None)
        if weights.sum() < 1e-10:
            return self._random_portfolio()
        return weights / weights.sum()

    def optimize(self, mean_returns: np.ndarray, cov_matrix: np.ndarray,
                 return_series: np.ndarray) -> dict:
        """
        Run the GA and return the best portfolio found.

        Parameters
        ----------
        mean_returns  : (N,) array of monthly mean returns
        cov_matrix    : (N, N) covariance matrix of monthly returns
        return_series : (T, N) array of monthly returns (needed for Calmar/Sortino)

        Returns
        -------
        dict with keys: weights, fitness_exante, convergence_curve
        """
        population = np.array([self._random_portfolio() for _ in range(self.pop_size)])
        fitness = np.array([
            self._fitness(ind, mean_returns, cov_matrix, return_series)
            for ind in population
        ])

        best_idx = np.argmax(fitness)
        best_weights = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        convergence_curve = [best_fitness]

        for _ in range(self.n_generations):
            new_population = [best_weights.copy()]  # elitism: carry forward best

            while len(new_population) < self.pop_size:
                p1 = self._tournament_select(population, fitness)
                p2 = self._tournament_select(population, fitness)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._apply_cardinality(self._mutate(c1))
                c2 = self._apply_cardinality(self._mutate(c2))
                new_population.extend([c1, c2])

            population = np.array(new_population[: self.pop_size])
            fitness = np.array([
                self._fitness(ind, mean_returns, cov_matrix, return_series)
                for ind in population
            ])

            gen_best_idx = np.argmax(fitness)
            if fitness[gen_best_idx] > best_fitness:
                best_fitness = fitness[gen_best_idx]
                best_weights = population[gen_best_idx].copy()
            convergence_curve.append(best_fitness)

        return {
            "weights": best_weights,
            "fitness_exante": best_fitness,
            "convergence_curve": np.array(convergence_curve),
            "n_assets_held": int((best_weights > 1e-4).sum()),
        }

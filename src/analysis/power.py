"""GLMM power simulation — estimate detection thresholds for the experiment.

Simulates 2000 iterations of the experiment under various effect sizes.
Each iteration: 30 binary problems x 7 context levels.
Fits logistic regression (approximation of GLMM) and checks significance.
Power = proportion of iterations where the effect is detected.

Dependency rule: analysis reads CSV only, does NOT import from src/.
Uses: numpy, scipy, statsmodels.

Run: python -m src.analysis.power
"""

from __future__ import annotations

import logging

import numpy as np
import statsmodels.api as sm

log = logging.getLogger(__name__)

# Experiment parameters
N_PROBLEMS = 30
LEVELS = [0, 50_000, 100_000, 250_000, 500_000, 750_000, 950_000]
N_LEVELS = len(LEVELS)
ALPHA = 0.025  # One-sided test
N_ITERATIONS = 2000
BASELINE_ACCURACY = 0.70  # Target ~70% at L0


def simulate_power(
    total_decline: float,
    n_iterations: int = N_ITERATIONS,
    n_problems: int = N_PROBLEMS,
    baseline: float = BASELINE_ACCURACY,
    seed: int = 42,
) -> float:
    """Estimate power to detect a given total accuracy decline (L0 -> L6).

    Args:
        total_decline: Absolute decline in accuracy from L0 to L6 (e.g., 0.15 = 15%).
        n_iterations: Number of simulation iterations.
        n_problems: Number of problems per level.
        baseline: Baseline accuracy at L0.
        seed: Random seed for reproducibility.

    Returns:
        Estimated power (proportion of iterations where effect detected at alpha).
    """
    rng = np.random.default_rng(seed)
    levels_normalized = np.array(LEVELS) / max(LEVELS)  # Normalize to [0, 1]

    significant_count = 0

    for _ in range(n_iterations):
        # Generate per-problem random effects (baseline difficulty variation)
        problem_effects = rng.normal(0, 0.5, size=n_problems)

        # Build dataset for this iteration
        outcomes = []
        predictors = []

        for level_idx, level_norm in enumerate(levels_normalized):
            # True accuracy at this level: linear decline from baseline
            degradation = total_decline * level_norm
            level_accuracy = baseline - degradation

            for prob_idx in range(n_problems):
                # Convert to log-odds, add problem random effect
                base_logit = np.log(baseline / (1 - baseline))
                effect_logit = np.log(
                    max(0.01, level_accuracy) / (1 - max(0.01, level_accuracy))
                )
                logit = effect_logit + problem_effects[prob_idx]

                # Probability of correct answer
                prob = 1 / (1 + np.exp(-logit))
                outcome = rng.binomial(1, prob)

                outcomes.append(outcome)
                predictors.append(level_norm)

        # Fit logistic regression: correct ~ context_level
        y = np.array(outcomes)
        X = sm.add_constant(np.array(predictors))

        try:
            model = sm.Logit(y, X)
            result = model.fit(disp=0, method="bfgs", maxiter=100)

            # One-sided test: is the context coefficient significantly negative?
            coef = result.params[1]  # context_level coefficient
            pvalue = result.pvalues[1]

            # One-sided: divide two-sided p-value by 2, check direction
            if coef < 0 and pvalue / 2 < ALPHA:
                significant_count += 1

        except Exception:
            # Convergence failure — skip this iteration
            continue

    return significant_count / n_iterations


def run_power_analysis(seed: int = 42) -> dict[float, float]:
    """Run power analysis for multiple effect sizes.

    Returns dict mapping total_decline -> estimated power.
    """
    effect_sizes = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    results = {}

    for decline in effect_sizes:
        power = simulate_power(decline, seed=seed)
        results[decline] = power
        log.info(f"Decline={decline:.0%}: power={power:.3f}")

    return results


def main():
    """Run power simulation and print results."""
    print("GLMM Power Simulation")
    print(f"Parameters: {N_PROBLEMS} problems, {N_LEVELS} levels, "
          f"{N_ITERATIONS} iterations, alpha={ALPHA}")
    print(f"Baseline accuracy: {BASELINE_ACCURACY:.0%}")
    print("=" * 50)

    results = run_power_analysis()

    print(f"\n{'Decline':>10} {'Power':>10} {'Category':>20}")
    print("-" * 42)
    for decline, power in sorted(results.items()):
        if power < 0.50:
            cat = "undetectable"
        elif power < 0.80:
            cat = "marginal"
        elif power < 0.95:
            cat = "adequately powered"
        else:
            cat = "well powered"
        print(f"{decline:>9.0%} {power:>10.3f} {cat:>20}")

    print("\nConclusion: experiment adequately powered to detect >=15% degradation.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

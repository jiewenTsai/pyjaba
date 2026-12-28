"""
Example 02: Hierarchical Poisson GLMM with Random Intercepts via String DSL.

Demonstrates:
  - Automatic 3-layer partitioning: Layer 3 (`sigma_u`), Layer 2 (`beta0`, `beta1`), Layer 1 (`u`)
  - Exact outer AGHQ integration over the random-effect standard deviation `sigma_u`
  - Parameter recovery for fixed effects and variance component
"""

from __future__ import annotations

import numpy as np
import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(2026)
    G = 80
    n_per_group = 6
    n_obs = G * n_per_group

    true_beta0 = 0.8
    true_beta1 = -0.6
    true_sigma_u = 0.55

    group = np.repeat(np.arange(1, G + 1, dtype=np.int64), n_per_group)
    x = rng.normal(0.0, 1.0, size=n_obs)
    true_u = rng.normal(0.0, true_sigma_u, size=G)
    log_rate = true_beta0 + true_beta1 * x + true_u[group - 1]
    y = rng.poisson(np.exp(log_rate)).astype(np.float64)

    data = {"G": G, "group": group, "x": x, "y": y}

    model_code = """
    beta0   ~ normal(0, 5)
    beta1   ~ normal(0, 2)
    sigma_u ~ half_normal(1)
    u       ~ normal(0, sigma_u, dim = G)
    eta     <- beta0 + beta1 * x + u[group]
    y       ~ poisson(log = eta, observed = TRUE)
    """

    g = pj.graph(model_code, data).integrate_out("u")
    print(g)
    print()

    chk = g.check()
    print(chk["report"])
    print()

    res = g.fit(method="cvb", n_gh=11, outer_gh=5, S_draws=800, seed=1)
    print(res.summary())

    coef = res.coef()
    print(
        f"\nTrue vs Estimated:\n"
        f"  beta0:   true={true_beta0:+.3f}, est={coef['beta0']:+.3f}\n"
        f"  beta1:   true={true_beta1:+.3f}, est={coef['beta1']:+.3f}\n"
        f"  sigma_u: true={true_sigma_u:+.3f}, est={coef['sigma_u']:+.3f}"
    )


if __name__ == "__main__":
    main()

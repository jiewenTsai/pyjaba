"""
Example 07: Item response model with four latent traits.

Demonstrates:
  - A vector of latent variables per person, `latent(..., shape=D)`
  - `theta="normal"` with importance samples, for more latent dimensions than a quadrature grid can hold
  - A given pattern of which item measures which trait. Without it the loadings could be rotated freely, the curvature
    would be flat in those directions, and the fit would report `converged=False`
"""

from __future__ import annotations

import numpy as np

import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(42)
    N, J, D = 300, 16, 4
    trait = np.repeat(np.arange(D), J // D)  # the trait of each item
    a_true = rng.uniform(0.8, 1.5, size=J)
    b_true = rng.normal(0.0, 0.8, size=J)
    theta = rng.normal(size=(N, D))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(a_true * theta[:, trait] - b_true)))).astype(float)

    m = pj.Model(n_units=N, name="mirt")
    m.param("a", pj.LogNormal(0.0, 0.5), shape=J)
    m.param("b", pj.Normal(0.0, 2.0), shape=J)
    m.latent("theta", pj.Normal(0.0, 1.0), shape=D)

    @m.predictor(family="bernoulli_logit", y=y)
    def eta(params, latent):
        return params["a"] * latent["theta"][..., trait] - params["b"]  # [N, nodes, J]

    res = m.fit(theta="normal", K=16, rule="mc", max_iter=400, draws=400, seed=1)
    a, b = res.estimate[:J], res.estimate[J:]
    print(
        f"{res.diagnostics['fit_sec']:.2f}s  converged={res.converged}  "
        f"RMSE(a)={np.sqrt(np.mean((a - a_true) ** 2)):.3f}  RMSE(b)={np.sqrt(np.mean((b - b_true) ** 2)):.3f}  largest sd={res.sd.max():.3f}"
    )


if __name__ == "__main__":
    main()

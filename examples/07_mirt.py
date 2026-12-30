"""
Example 07: Item response model with four latent traits.

Demonstrates:
  - A vector of latent variables per person, `latent(..., shape=D)`
  - `iwvi` with Monte Carlo nodes, for more latent dimensions than a quadrature grid can hold
  - Loadings are known up to a rotation: `scipy.linalg.orthogonal_procrustes()` turns them towards the true ones
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes

import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(42)
    N, J, D = 300, 16, 4
    a_true = np.zeros((J, D))
    for d in range(D):
        a_true[d * 4 : (d + 1) * 4, d] = rng.uniform(0.8, 1.5, size=4)
    b_true = rng.normal(0.0, 0.8, size=J)
    theta = rng.normal(size=(N, D))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(theta @ a_true.T - b_true)))).astype(float)

    m = pj.Model(n_units=N, name="mirt")
    m.param("a", pj.Normal(0.0, 1.5), shape=(J, D))
    m.param("b", pj.Normal(0.0, 2.0), shape=J)
    m.latent("theta", pj.Normal(0.0, 1.0), shape=D)

    @m.predictor(family="bernoulli_logit", y=y)
    def eta(params, latent):
        return latent["theta"] @ params["a"].T - params["b"]  # [N, nodes, J]

    res = m.fit(method="iwvi", K=64, rule="mc", max_iter=400, draws=400, seed=1)
    a_est = res.estimate[: J * D].reshape((J, D), order="F")
    rotation, _ = orthogonal_procrustes(a_est, a_true)
    corr = np.corrcoef((a_est @ rotation).ravel(), a_true.ravel())[0, 1]
    print(f"iwvi {res.diagnostics['fit_sec']:.2f}s  converged={res.converged}  corr(loadings)={corr:.3f}")


if __name__ == "__main__":
    main()

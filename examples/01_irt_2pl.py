"""
Example 01: Two-parameter logistic (2PL) item response model with missing responses.

Demonstrates:
  - Declaring a model with `pj.Model`: parameters, a latent trait per person, and a linear predictor
  - The table of the model (`print(m)`), the check of its gradients (`m.check()`), and the drawing (`m.plot()`)
  - The same model fitted with the latent traits integrated out, and with a normal distribution for each
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(2026)
    N, J = 400, 12
    a_true = np.exp(np.linspace(-0.35, 0.35, J))
    b_true = np.linspace(-1.2, 1.2, J)
    theta_true = rng.normal(size=N)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-a_true * (theta_true[:, None] - b_true)))).astype(float)
    y[rng.random(y.shape) < 0.05] = np.nan  # 5% missing responses

    m = pj.Model(n_units=N, name="2pl")
    m.param("a", pj.LogNormal(0.0, 0.5), shape=J)
    m.param("b", pj.Normal(0.0, 2.0), shape=J)
    m.latent("theta", pj.Normal(0.0, 1.0))

    @m.predictor(family="bernoulli_logit", y=y)
    def eta(params, latent):
        return params["a"] * (latent["theta"].unsqueeze(-1) - params["b"])  # [N, nodes, J]

    print(m)
    print(m.check()["report"])
    print("Drawing:", m.plot(os.path.join(tempfile.gettempdir(), "pyjaba_2pl.svg"), title="2PL model"))

    truth = np.concatenate([a_true, b_true])
    for theta, options in (("exact", {}), ("normal", {"K": 16})):
        res = m.fit(theta=theta, draws=500, seed=1, **options)
        print(
            f"theta {theta:6s} {res.diagnostics['fit_sec']:.2f}s  converged={res.converged}  "
            f"RMSE(a, b)={np.sqrt(np.mean((res.estimate - truth) ** 2)):.3f}  "
            f"corr(theta)={np.corrcoef(theta_true, res.unit_mean[:, 0])[0, 1]:.3f}"
        )


if __name__ == "__main__":
    main()

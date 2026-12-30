"""
Example 02: Poisson regression with a random intercept per group.

Demonstrates:
  - The three layers: `sigma_u` (Layer 3), `beta` (Layer 2) and the random intercepts `u` (Layer 1)
  - A likelihood of your own with `@log_likelihood`, here from `pj.poisson_log_loglik()`
  - Integration over the random-effect standard deviation `sigma_u`
"""

from __future__ import annotations

import numpy as np
import torch

import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(2026)
    G, n_per_group = 80, 6
    truth = {"beta[1]": 0.8, "beta[2]": -0.6, "sigma_u": 0.55}
    x = rng.normal(size=(G, n_per_group))
    u = rng.normal(0.0, truth["sigma_u"], size=G)
    y = rng.poisson(np.exp(truth["beta[1]"] + truth["beta[2]"] * x + u[:, None])).astype(float)

    m = pj.Model(n_units=G, name="poisson_glmm")
    m.hyper("sigma_u", pj.HalfNormal(1.0))
    m.param("beta", pj.Normal(0.0, 2.0), shape=2)
    m.latent("u", pj.Normal(0.0, "sigma_u"))
    x_t, y_t = torch.tensor(x).unsqueeze(1), torch.tensor(y).unsqueeze(1)  # [G, 1, n_per_group]

    @m.log_likelihood
    def log_lik(params, latent):
        log_rate = params["beta"][0] + params["beta"][1] * x_t + latent["u"].unsqueeze(-1)  # [G, nodes, n_per_group]
        return pj.poisson_log_loglik(y_t, log_rate).sum(dim=-1)

    print(m)
    res = m.fit(method="cvb", S_draws=800, seed=1)
    print(res.summary())
    for name, value in truth.items():
        print(f"  {name:8s} true={value:+.3f}  est={res.coef()[name]:+.3f}")


if __name__ == "__main__":
    main()

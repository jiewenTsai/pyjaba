"""
Example 04: Neural-Link Item Response Theory using `torch.nn.Sequential` inside `pj.Model`.

Demonstrates MADL PyTorch composability:
  - Registers a `torch.nn.Sequential` MLP via `model.add_module("net", net, prior_sd=1.0)`
  - Evaluates the neural link functionally via `torch.func.functional_call` inside float64 autograd
  - Integrates out per-person latent traits `theta` via AGHQ (`cvb`) and recovers latent trait scores
"""

from __future__ import annotations

import numpy as np
import torch

import pyjaba as pj


def main() -> None:
    torch.manual_seed(123)
    rng = np.random.default_rng(123)

    N = 200
    J = 8
    true_theta = rng.normal(0.0, 1.0, size=N)
    true_b = np.linspace(-1.0, 1.0, J)
    # Mildly nonlinear item response curve in theta
    eta_true = (1.3 * true_theta[:, None] + 0.25 * np.tanh(true_theta[:, None])) - true_b[None, :]
    prob = 1.0 / (1.0 + np.exp(-eta_true))
    y_mat = rng.binomial(1, prob).astype(np.float64)
    y_t = torch.as_tensor(y_mat, dtype=torch.float64)

    # Compact monotone-capable residual MLP mapping theta -> item logits
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 4),
        torch.nn.Tanh(),
        torch.nn.Linear(4, J),
    )

    model = pj.Model(n_units=N, name="neural_irt")
    model.param("a_lin", pj.LogNormal(0.0, 0.5), shape=(J,))
    model.param("b", pj.Normal(0.0, 1.5), shape=(J,))
    model.latent("theta", pj.Normal(0.0, 1.0))
    model.add_module("net", net, prior_sd=0.5)

    @model.log_likelihood
    def log_lik(params, latent, modules):
        # theta: [N, Q] -> [N, Q, 1]
        th = latent["theta"].unsqueeze(-1)
        mlp_shift = modules["net"](th)  # [N, Q, J] via torch.func.functional_call
        eta = params["a_lin"] * th + mlp_shift - params["b"]
        return pj.bernoulli_logit_loglik(y_t.unsqueeze(1), eta).sum(dim=-1)

    print(model)
    print()

    chk = model.check(n_points=7)
    print(chk["report"])
    print()

    res = model.fit(method="cvb", n_points=9, draws=400, seed=1)
    print(res.summary(max_rows=18))

    # Up to sign symmetry of latent traits, check |corr(theta_hat, true_theta)|
    corr_th = float(abs(np.corrcoef(true_theta, res.unit_mean[:, 0])[0, 1]))
    print(f"\nNeural-IRT latent recovery (N={N}, J={J}): |corr(theta_EAP, true_theta)| = {corr_th:.3f}")


if __name__ == "__main__":
    main()

"""
Example 3: Large-Scale Amortized Variational Inference (N = 10,000, J = 20).

Demonstrates:
  - Constant O(1)-in-N PyTorch MLP recognition network via `iwvi(amortized=True)` / `amvi()`
  - Deterministic 1D-GH ELBO with minibatching + optional L-BFGS polish + Schur-complement SE
"""

import numpy as np
import pyjaba as pj


def main():
    rng = np.random.default_rng(2026)
    N, J = 10_000, 20
    a_true = np.exp(np.linspace(-0.35, 0.35, J))
    b_true = np.linspace(-1.5, 1.5, J)
    theta_true = rng.normal(0.0, 1.0, size=N)
    logits = a_true[None, :] * (theta_true[:, None] - b_true[None, :])
    Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)

    data = pj.jaba_data(Y)
    code = """
        a     ~ lognormal(0, 0.5, dim = J)
        b     ~ normal(0, 2, dim = J)
        theta ~ normal(0, 1, dim = N) |> latent()
        eta   <- a[item] * (theta[person] - b[item])
        y     ~ bernoulli(logit = eta) |> manifest()
    """
    g = pj.graph(code, data)
    res = g.fit(
        method="iwvi",
        amortized=True,
        points=15,
        hidden=64,
        steps=350,
        batch=512,
        polish=20,
        S_draws=400,
        seed=1,
    )
    truth = np.concatenate([a_true, b_true])
    rmse = float(np.sqrt(np.mean((res.estimate - truth) ** 2)))
    cor = float(np.corrcoef(res.estimate, truth)[0, 1])
    print(f"=== Large-Scale AMVI (N={N:,}, J={J}, obs={N * J:,}) ===")
    print(
        f"converged={res.converged} | sec={res.diagnostics['fit_sec']:.2f}s | "
        f"RMSE={rmse:.4f} | corr={cor:.4f} | encoder_params={res.diagnostics['encoder_params']:,} "
        f"(vs {res.diagnostics['free_vi_params']:,} free VI params)"
    )


if __name__ == "__main__":
    main()

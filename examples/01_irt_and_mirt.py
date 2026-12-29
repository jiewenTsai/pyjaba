"""
Example 1: Classical 2PL IRT and 4D MIRT with pyjaba.

Demonstrates:
  - Converting a wide [N, J] response matrix (with missing values) via `pj.jaba_data()`
  - 3-layer exact quadrature-Laplace inference (`method="cvb"`)
  - High-dimensional 4D MIRT (`d_theta = 4`) via 1D-GH GVAQ and QMC-calibrated IWVI
  - Orthogonal Procrustes alignment via `pj.align_loadings()`
"""

import numpy as np
import pyjaba as pj


def run_2pl_demo():
    rng = np.random.default_rng(2026)
    N, J = 400, 12
    a_true = np.exp(np.linspace(-0.35, 0.35, J))
    b_true = np.linspace(-1.2, 1.2, J)
    theta_true = rng.normal(0.0, 1.0, size=N)
    logits = a_true[None, :] * (theta_true[:, None] - b_true[None, :])
    Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)
    Y[rng.random(Y.shape) < 0.05] = np.nan  # 5% missing responses

    data = pj.jaba_data(Y)
    code = """
        a     ~ lognormal(0, 0.5, dim = J)
        b     ~ normal(0, 2, dim = J)
        theta ~ normal(0, 1, dim = N) |> latent()
        eta   <- a[item] * (theta[person] - b[item])
        y     ~ bernoulli(logit = eta) |> manifest()
    """
    g = pj.graph(code, data)
    fit_cvb = g.fit(method="cvb", points=11, S_draws=500, seed=1)
    fit_iw = g.fit(method="iwvi", K=16, rule="mc", steps=400, S_draws=500, seed=1)

    truth = np.concatenate([a_true, b_true])
    print("=== 2PL IRT (N=400, J=12, 5% NA) ===")
    print(f"CVB : {fit_cvb.diagnostics['fit_sec']:.3f}s | RMSE={np.sqrt(np.mean((fit_cvb.estimate - truth)**2)):.4f}")
    print(f"IWVI: {fit_iw.diagnostics['fit_sec']:.3f}s | RMSE={np.sqrt(np.mean((fit_iw.estimate - truth)**2)):.4f} | SE={fit_iw.diagnostics['se_method']}")


def run_4d_mirt_demo():
    rng = np.random.default_rng(42)
    N, J, D = 300, 16, 4
    A_true = np.zeros((J, D))
    for d in range(D):
        A_true[d * 4 : (d + 1) * 4, d] = rng.uniform(0.8, 1.5, size=4)
    b_true = rng.normal(0.0, 0.8, size=J)
    Th = rng.normal(0.0, 1.0, size=(N, D))
    Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(Th @ A_true.T - b_true[None, :])))).astype(float)

    data = pj.jaba_data(Y)
    data["D"] = D
    code = """
        a     ~ normal(0, 1.5, dim = c(J, D))
        b     ~ normal(0, 2, dim = J)
        theta ~ normal(0, 1, dim = c(N, D)) |> latent()
        eta   <- inprod(a[item, ], theta[person, ]) - b[item]
        y     ~ bernoulli(logit = eta) |> manifest()
    """
    g = pj.graph(code, data)
    fit_gvaq = g.fit(method="iwvi", K=1, rule="gh", points=15, S_draws=400, seed=1)
    A_est = fit_gvaq.estimate[: J * D].reshape((J, D), order="F")
    A_aligned, _ = pj.align_loadings(A_est, reference=A_true, rotate=True)
    print("\n=== 4D MIRT (N=300, J=16, D=4) ===")
    print(f"GVAQ (1D-GH): {fit_gvaq.diagnostics['fit_sec']:.3f}s | aligned loading corr={np.corrcoef(A_aligned.ravel(), A_true.ravel())[0, 1]:.4f}")


if __name__ == "__main__":
    run_2pl_demo()
    run_4d_mirt_demo()

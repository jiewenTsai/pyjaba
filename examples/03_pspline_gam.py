"""
Example 03: Penalized B-Spline Generalized Additive Model (P-Spline GAM) via native `pj.Model`.

Demonstrates:
  - Layer 3 hyperparameters (`sigma_y` residual noise and `tau_smooth` random-walk smoothness scale)
  - Layer 2 B-spline basis weights `w` with second-order random-walk smoothness penalty
  - Automatic Hessian sparsity probing + outer AGHQ marginalization over `(sigma_y, tau_smooth)`
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import BSpline

import pyjaba as pj


def build_bspline_basis(x: np.ndarray, n_basis: int = 12, degree: int = 3) -> np.ndarray:
    n_internal = n_basis - degree - 1
    knots_in = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), knots_in, np.ones(degree + 1)])
    B = np.column_stack([
        BSpline.basis_element(knots[k : k + degree + 2], extrapolate=False)(x)
        for k in range(n_basis)
    ])
    return np.nan_to_num(B, nan=0.0)


def main() -> None:
    rng = np.random.default_rng(7)
    n = 200
    n_basis = 12
    x = np.linspace(0.0, 1.0, n)
    f_true = np.sin(2.0 * np.pi * x) + 0.4 * np.cos(4.0 * np.pi * x)
    true_sigma = 0.25
    y = f_true + rng.normal(0.0, true_sigma, size=n)

    B_np = build_bspline_basis(x, n_basis=n_basis)
    D2_np = np.diff(np.eye(n_basis), n=2, axis=0)  # second-order difference penalty matrix

    B_t = torch.as_tensor(B_np, dtype=torch.float64)
    D2_t = torch.as_tensor(D2_np, dtype=torch.float64)
    y_t = torch.as_tensor(y, dtype=torch.float64)

    model = pj.Model(n_units=0, name="pspline_gam")
    model.hyper("sigma_y", pj.HalfNormal(1.0))
    model.hyper("tau_smooth", pj.HalfNormal(1.0))
    model.param("w", pj.Normal(0.0, 5.0), shape=(n_basis,))

    @model.log_prior
    def rw2_penalty(params):
        diff2 = D2_t @ params["w"]
        tau = params["tau_smooth"]
        k_pen = diff2.shape[0]
        return -0.5 * ((diff2 / tau) ** 2).sum() - k_pen * torch.log(tau)

    @model.log_likelihood
    def log_lik(params):
        mu = B_t @ params["w"]
        return pj.normal_loglik(y_t, mu, params["sigma_y"]).sum()

    print(model)
    print()

    chk = model.check()
    print(chk["report"])
    print()

    res = model.fit(method="cvb", outer_n_points=5, draws=600, seed=1)
    print(res.summary())

    coef = res.coef()
    w_hat = np.array([coef[f"w[{k}]"] for k in range(1, n_basis + 1)])
    f_hat = B_np @ w_hat
    rmse = float(np.sqrt(np.mean((f_hat - f_true) ** 2)))
    corr = float(np.corrcoef(f_hat, f_true)[0, 1])

    print(
        f"\nP-spline GAM fit: RMSE(f_hat, f_true)={rmse:.4f}, corr={corr:.4f}, "
        f"sigma_y true={true_sigma:.3f} vs est={coef['sigma_y']:.3f}"
    )


if __name__ == "__main__":
    main()

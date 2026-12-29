"""
Example 01: Two-Parameter Logistic (2PL) IRT via the jaba.graph-compatible String DSL.

Demonstrates:
  - Clean model syntax with `.integrate_out("theta")` (no `quadrature()` wrapper needed)
  - ASCII model summary (`print(g)`), gradient dry-run (`g.check()`), and SVG DAG export
  - 3-layer CVB (AGHQ + Distance-2 colored sparse Hessian + RCM Cholesky) parameter recovery
"""

from __future__ import annotations

import numpy as np
import pyjaba as pj


def main() -> None:
    rng = np.random.default_rng(42)
    N = 300
    J = 10

    true_a = np.exp(rng.normal(0.15, 0.3, size=J))
    true_b = np.linspace(-1.4, 1.4, J)
    true_theta = rng.normal(0.0, 1.0, size=N)

    person = np.repeat(np.arange(1, N + 1, dtype=np.int64), J)
    item = np.tile(np.arange(1, J + 1, dtype=np.int64), N)
    eta_true = true_a[item - 1] * (true_theta[person - 1] - true_b[item - 1])
    prob = 1.0 / (1.0 + np.exp(-eta_true))
    y = rng.binomial(1, prob).astype(np.float64)

    data = {
        "N": N,
        "J": J,
        "person": person,
        "item": item,
        "y": y,
    }

    model_code = """
    # 2PL Item Response Theory model
    a     ~ lognormal(0, 0.5, dim = J)
    b     ~ normal(0, 1.5, dim = J)
    theta ~ normal(0, 1, dim = N)
    eta   <- a[item] * (theta[person] - b[item])
    y     ~ bernoulli(logit = eta, observed = TRUE)
    """

    g = pj.graph(model_code, data).integrate_out("theta")
    print(g)
    print()

    chk = g.check()
    print(chk["report"])
    print()

    svg_path = g.plot("/tmp/pyjaba_2pl_graph.svg", title="2PL IRT Graphical Model")
    print(f"Saved model DAG SVG to: {svg_path}")
    print()

    res = g.fit(method="cvb", n_gh=11, S_draws=800, seed=1)
    print(res.summary())

    coef = res.coef()
    est_a = np.array([coef[f"a[{j}]"] for j in range(1, J + 1)])
    est_b = np.array([coef[f"b[{j}]"] for j in range(1, J + 1)])
    corr_a = float(np.corrcoef(true_a, est_a)[0, 1])
    corr_b = float(np.corrcoef(true_b, est_b)[0, 1])
    corr_th = float(np.corrcoef(true_theta, res.unit_mean[:, 0])[0, 1])

    print(
        f"\nParameter recovery (N={N}, J={J}): "
        f"corr(a)={corr_a:.3f}, corr(b)={corr_b:.3f}, corr(theta_EAP)={corr_th:.3f}"
    )


if __name__ == "__main__":
    main()

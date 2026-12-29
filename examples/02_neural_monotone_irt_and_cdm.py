"""
Example 2: Monotone Neural IRT and Soft Neural Q-Matrix CDM with Louis-GGN Laplace.

Demonstrates:
  - Writing a strictly monotone 1-hidden-layer Neural IRT directly in the shared
    jaba DSL using `nn_monotone(theta[person], w1[item, ], b1[item, ], w2[item, ], b2[item])`
  - Automatic curvature='auto' -> 'louis_ggn' routing (PD matrix-free Louis-GGN Laplace)
  - Discrete 2^K Cognitive Diagnostic Model (CDM) with softplus neural Q-matrix weights
"""

import numpy as np
import pyjaba as pj


def run_monotone_neural_irt():
    rng = np.random.default_rng(7)
    N, J, H = 300, 8, 3
    theta = rng.normal(0.0, 1.0, size=N)
    # Nonlinear asymmetric monotone ICC (hard to capture with standard 2PL)
    b_true = np.linspace(-1.0, 1.0, J)
    logits = 1.4 * np.tanh(1.2 * (theta[:, None] - b_true[None, :])) + 0.5 * (theta[:, None] - b_true[None, :])
    Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)

    data = pj.jaba_data(Y)
    data["H"] = H
    code = """
        w1    ~ normal(0, 1, dim = c(J, H))
        b1    ~ normal(0, 1.5, dim = c(J, H))
        w2    ~ normal(0, 1, dim = c(J, H))
        b2    ~ normal(0, 1.5, dim = J)
        theta ~ normal(0, 1, dim = N) |> latent()
        eta   <- nn_monotone(theta[person], w1[item, ], b1[item, ], w2[item, ], b2[item])
        y     ~ bernoulli(logit = eta) |> manifest()
    """
    g = pj.graph(code, data)
    res = g.fit(method="cvb", points=11, S_draws=300, seed=1)
    r_th = float(np.corrcoef(res.unit_mean[:, 0], theta)[0, 1])
    print("=== Monotone Neural IRT (DSL + auto Louis-GGN) ===")
    print(
        f"converged={res.converged} | curvature={res.diagnostics['curvature_used']} | "
        f"sec={res.diagnostics['fit_sec']:.3f}s | EAP corr(theta)={r_th:.4f}"
    )


def run_soft_neural_cdm():
    rng = np.random.default_rng(11)
    N, J, K = 250, 10, 2
    alpha_true = rng.binomial(1, 0.5, size=(N, K)).astype(float)
    W_true = np.array([[1.8, 0.0], [1.6, 0.0], [1.5, 0.0], [0.0, 1.7], [0.0, 1.5],
                       [0.0, 1.6], [1.2, 1.2], [1.0, 1.3], [1.3, 1.0], [1.1, 1.1]])
    b0_true = np.full(J, -1.2)
    logits = b0_true[None, :] + alpha_true @ W_true.T
    Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)

    data = pj.jaba_data(Y)
    data["K"] = K
    code = """
        b0    ~ normal(-1, 2, dim = J)
        wq    ~ normal(0, 1.5, dim = c(J, K))
        pi_k  ~ beta(2, 2, dim = K)
        alpha ~ bernoulli(prob = pi_k, dim = c(N, K)) |> latent()
        eta   <- b0[item] + inprod(softplus(wq[item, ]), alpha[person, ])
        y     ~ bernoulli(logit = eta) |> manifest()
    """
    g = pj.graph(code, data)
    res = g.fit(method="cvb", curvature="louis_ggn", S_draws=300, seed=1)
    print("\n=== Soft Neural Q-Matrix CDM (exact 2^K enumeration + Louis-GGN) ===")
    print(
        f"converged={res.converged} | curvature={res.diagnostics['curvature_used']} | "
        f"sec={res.diagnostics['fit_sec']:.3f}s | log_evidence={res.log_evidence:.2f}"
    )


if __name__ == "__main__":
    run_monotone_neural_irt()
    run_soft_neural_cdm()

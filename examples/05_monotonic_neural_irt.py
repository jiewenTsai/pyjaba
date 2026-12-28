"""
Example 05: Monotonic Neural IRT — Observed Hessian Laplace vs GGN-Laplace vs Collapsed HMC.

Simulates N = 350 training (plus N_test = 150 held-out) responses across J = 8 items from
true asymmetric / skewed non-logistic monotonic Item Characteristic Curves (cloglog and
reversed-cloglog / guessing-floor curves where standard symmetric 2PL is misspecified).

Fits a strictly monotonic 2-layer PyTorch `nn.Module` (`F.softplus`-constrained positive
weights) with:
  - Layer 1: per-person ability theta ~ Normal(0, 1), marginalized via AGHQ (n_gh = 15)
  - Layer 2: neural network weights w ~ Normal(0, sigma_w)
  - Layer 3: prior scale hyperparameter sigma_w ~ HalfNormal(1.5)

Compares 3 inference engines on the exact same model & dataset:
  1. Observed Hessian Laplace (`curvature="hessian"`)
  2. GGN-Laplace (`curvature="ggn"`, Predictor-Space GGN + MacKay linearized predictive prob)
  3. Collapsed HMC Reference (float64 PyTorch HMC on the exact marginalized log-posterior,
     2 chains with diagonal mass-matrix adaptation, verifying split-R-hat & bulk ESS)
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special

import pyjaba as pj
from pyjaba.model import _jacobian


# ---------------------------------------------------------------------------
# Strictly Monotonic 2-Layer Neural ICC Module
# ---------------------------------------------------------------------------

class MonotonicICCNet(torch.nn.Module):
    """Strictly increasing neural ICC: theta [..., 1] -> item logits [..., J]."""

    def __init__(self, n_items: int, n_hidden: int = 4):
        super().__init__()
        self.n_items = n_items
        self.n_hidden = n_hidden
        self.raw_w1 = torch.nn.Parameter(torch.zeros(n_hidden, 1))
        self.b1 = torch.nn.Parameter(torch.zeros(n_hidden))
        self.raw_w2 = torch.nn.Parameter(torch.zeros(n_items, n_hidden))
        self.b2 = torch.nn.Parameter(torch.zeros(n_items))
        self.raw_skip = torch.nn.Parameter(torch.zeros(n_items))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        w1 = F.softplus(self.raw_w1)        # [H, 1] > 0
        w2 = F.softplus(self.raw_w2)        # [J, H] > 0
        a_skip = F.softplus(self.raw_skip)  # [J] > 0
        h = torch.tanh(F.linear(theta, w1, self.b1))
        return F.linear(h, w2, self.b2) + theta * a_skip


# ---------------------------------------------------------------------------
# True Asymmetric Non-Logistic Monotonic ICC Generator
# ---------------------------------------------------------------------------

def true_asymmetric_icc(theta: np.ndarray) -> np.ndarray:
    """
    Evaluate true asymmetric monotonic ICCs for J = 8 items at theta [M].
      - Items 0..3: Complementary log-log (1 - exp(-exp(a*(theta-b))), right-skewed)
      - Items 4..7: Reversed cloglog / log-log (exp(-exp(-a*(theta-b))), left-skewed)
    Both families are strictly increasing in (0, 1) and strongly asymmetric (misspecified for 2PL).
    Returns probabilities [M, 8].
    """
    th = np.asarray(theta, dtype=np.float64)[:, None]  # [M, 1]
    a_vals = np.array([1.65, 1.80, 1.55, 1.75, 1.65, 1.80, 1.55, 1.75], dtype=np.float64)
    b_vals = np.array([-0.80, -0.25, 0.30, 0.80, -0.80, -0.25, 0.30, 0.80], dtype=np.float64)
    probs = np.empty((th.shape[0], 8), dtype=np.float64)
    for j in range(4):
        lin = np.clip(a_vals[j] * (th[:, 0] - b_vals[j]), -20.0, 10.0)
        probs[:, j] = -np.expm1(-np.exp(lin))
    for j in range(4, 8):
        lin = np.clip(-a_vals[j] * (th[:, 0] - b_vals[j]), -20.0, 10.0)
        probs[:, j] = np.exp(-np.exp(lin))
    return np.clip(probs, 1e-9, 1.0 - 1e-9)


# ---------------------------------------------------------------------------
# Compact Float64 PyTorch Collapsed HMC Reference (~55 lines) + Diagnostics
# ---------------------------------------------------------------------------

def run_collapsed_hmc(
    log_post_fn: Callable[[torch.Tensor], torch.Tensor],
    q_init: np.ndarray,
    inv_mass_init: np.ndarray,
    n_chains: int = 2,
    n_warmup: int = 250,
    n_samples: int = 350,
    n_leapfrog: int = 10,
    step_size: float = 0.08,
    seed: int = 101,
) -> Tuple[np.ndarray, float, float]:
    """2-chain float64 PyTorch HMC with dual-averaging step-size & diagonal mass adaptation."""
    t0 = time.perf_counter()
    d = len(q_init)
    rng = np.random.default_rng(seed)
    chains = np.empty((n_chains, n_samples, d), dtype=np.float64)
    acc_total = 0

    def val_and_grad(x_np: np.ndarray) -> Tuple[float, np.ndarray]:
        xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        lp = log_post_fn(xt)
        g = torch.autograd.grad(lp, xt)[0]
        return float(lp.item()), g.detach().numpy()

    for ch in range(n_chains):
        q = q_init + rng.normal(0.0, 0.08, size=d) * np.sqrt(np.maximum(inv_mass_init, 1e-4))
        inv_m = np.clip(inv_mass_init.copy(), 1e-4, 25.0)
        sqrt_m = 1.0 / np.sqrt(inv_m)
        eps = float(step_size)
        log_eps_bar, h_bar, mu = math.log(eps), 0.0, math.log(10.0 * eps)
        warm_buf = []
        lp_q, grad_q = val_and_grad(q)

        for it in range(n_warmup + n_samples):
            p0 = rng.standard_normal(d) * sqrt_m
            q_new, p_new, grad_new = q.copy(), p0.copy(), grad_q.copy()
            valid = True
            p_new += 0.5 * eps * grad_new
            for lf in range(n_leapfrog):
                q_new += eps * inv_m * p_new
                lp_new, grad_new = val_and_grad(q_new)
                if not (math.isfinite(lp_new) and np.all(np.isfinite(grad_new))):
                    valid = False
                    break
                p_new += (eps if lf < n_leapfrog - 1 else 0.5 * eps) * grad_new
            if valid and float(np.max(np.abs(p_new))) < 1e6:
                kin0 = 0.5 * float(np.sum(inv_m * p0 * p0))
                kin1 = 0.5 * float(np.sum(inv_m * p_new * p_new))
                log_acc = (lp_new - kin1) - (lp_q - kin0)
                acc_prob = 1.0 if log_acc >= 0.0 else math.exp(max(log_acc, -50.0))
            else:
                valid = False
                acc_prob = 0.0
            if valid and rng.random() < acc_prob:
                q, lp_q, grad_q = q_new, lp_new, grad_new
                if it >= n_warmup:
                    acc_total += 1
            if it < n_warmup:
                m_it = it + 1
                w = 1.0 / (m_it + 10.0)
                h_bar = (1.0 - w) * h_bar + w * (0.75 - acc_prob)
                log_eps = mu - (math.sqrt(m_it) / 0.05) * h_bar
                eps = float(np.clip(math.exp(log_eps), 1e-4, 1.0))
                log_eps_bar = (m_it ** -0.75) * log_eps + (1.0 - m_it ** -0.75) * log_eps_bar
                if it >= n_warmup // 5:
                    warm_buf.append(q.copy())
                if it in (n_warmup // 2, (4 * n_warmup) // 5) and len(warm_buf) >= 30:
                    var_est = np.var(np.asarray(warm_buf), axis=0, ddof=1)
                    inv_m = np.clip(0.3 * inv_m + 0.7 * var_est, 1e-4, 25.0)
                    sqrt_m = 1.0 / np.sqrt(inv_m)
                    warm_buf = []
                if it == n_warmup - 1:
                    eps = float(np.clip(math.exp(log_eps_bar), 1e-4, 1.0))
            else:
                chains[ch, it - n_warmup] = q

    return chains, acc_total / float(n_chains * n_samples), time.perf_counter() - t0


def split_rhat_and_ess(chains: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute split-R-hat and bulk ESS for chains of shape [C, S, D]."""
    C, S, D = chains.shape
    half = S // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)  # [2C, half, D]
    M, N = split.shape[0], split.shape[1]
    c_means = split.mean(axis=1)
    c_vars = split.var(axis=1, ddof=1)
    W = c_vars.mean(axis=0)
    B = N * c_means.var(axis=0, ddof=1)
    var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
    rhat = np.sqrt(np.where(W > 1e-14, var_hat / np.maximum(W, 1e-14), 1.0))

    # Geyer initial positive sequence ESS across split chains
    ess = np.empty(D, dtype=np.float64)
    for d in range(D):
        if var_hat[d] <= 1e-14:
            ess[d] = float(M * N)
            continue
        rho_sum = 0.0
        max_lag = min(N - 2, 100)
        for lag in range(1, max_lag, 2):
            ac = []
            for lg in (lag, lag + 1):
                if lg >= N:
                    break
                cov_m = np.mean([
                    np.mean((split[m, :-lg, d] - c_means[m, d]) * (split[m, lg:, d] - c_means[m, d]))
                    for m in range(M)
                ])
                ac.append(1.0 - (W[d] - cov_m) / var_hat[d])
            pair = sum(ac)
            if pair <= 0.0:
                break
            rho_sum += pair
        ess[d] = float(M * N) / max(1.0, 1.0 + 2.0 * rho_sum)
    return rhat, ess


# ---------------------------------------------------------------------------
# Evaluation Metrics (ICC RMSE, Coverage, Held-out Marginal NLL, Brier, ECE)
# ---------------------------------------------------------------------------

def marginal_test_nll(y_test: np.ndarray, p_grid_func: Callable[[np.ndarray], np.ndarray], n_gh: int = 21) -> float:
    """Exact held-out marginal NLL per item response integrating theta ~ N(0, 1)."""
    z_gh, lw_gh = pj.gh_rule_standard_normal(n_gh)
    p_grid = np.clip(p_grid_func(z_gh), 1e-12, 1.0 - 1e-12)  # [Q, J]
    lp1 = np.log(p_grid)       # [Q, J]
    lp0 = np.log1p(-p_grid)    # [Q, J]
    # ll_iq = sum_j [ y_ij log p_qj + (1 - y_ij) log(1 - p_qj) ]
    ll_iq = y_test @ lp1.T + (1.0 - y_test) @ lp0.T  # [N_test, Q]
    log_marg = special.logsumexp(ll_iq + lw_gh[None, :], axis=1)  # [N_test]
    return float(-np.mean(log_marg) / y_test.shape[1])


def brier_and_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    y_f = y_true.ravel()
    p_f = np.clip(p_pred.ravel(), 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((y_f - p_f) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p_f >= lo) & (p_f <= hi if b == n_bins - 1 else p_f < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_f[mask])) - float(np.mean(p_f[mask])))
    return brier, ece


def eval_icc_draws(
    model: pj.Model,
    u_draws: np.ndarray,
    h_draws: np.ndarray,
    theta_grid: np.ndarray,
    dev: torch.device,
) -> np.ndarray:
    """Evaluate ICC probabilities [S, G, J] across posterior draws (u_draws, h_draws)."""
    th_t = torch.as_tensor(theta_grid, dtype=torch.float64, device=dev).reshape(-1, 1)
    S = u_draws.shape[0]
    G = len(theta_grid)
    J = 8
    out = np.empty((S, G, J), dtype=np.float64)
    with torch.no_grad():
        for s in range(S):
            ut = torch.as_tensor(u_draws[s], dtype=torch.float64, device=dev)
            ht = torch.as_tensor(h_draws[s], dtype=torch.float64, device=dev)
            _, mods, _, _ = model._unpack_env(ut, ht, dev)
            out[s] = torch.sigmoid(mods["icc_net"](th_t)).cpu().numpy()
    return out


def compute_eap_scores(
    y_mat: np.ndarray,
    p_grid_func: Callable[[np.ndarray], np.ndarray],
    n_gh: int = 21,
) -> np.ndarray:
    """Compute per-person EAP theta scores from predictive ICC curves."""
    z_gh, lw_gh = pj.gh_rule_standard_normal(n_gh)
    p_grid = np.clip(p_grid_func(z_gh), 1e-12, 1.0 - 1e-12)
    ll_iq = y_mat @ np.log(p_grid).T + (1.0 - y_mat) @ np.log1p(-p_grid).T
    lw = ll_iq + lw_gh[None, :]
    w = np.exp(lw - special.logsumexp(lw, axis=1, keepdims=True))
    return w @ z_gh


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    dev = torch.device("cpu")

    N_train, N_test, J = 350, 150, 8
    theta_train = rng.normal(0.0, 1.0, size=N_train)
    theta_test = rng.normal(0.0, 1.0, size=N_test)
    p_train_true = true_asymmetric_icc(theta_train)
    p_test_true = true_asymmetric_icc(theta_test)
    y_train = rng.binomial(1, p_train_true).astype(np.float64)
    y_test = rng.binomial(1, p_test_true).astype(np.float64)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float64)

    # Fine evaluation grid for ICC RMSE & 95% credible band coverage
    theta_grid = np.linspace(-2.5, 2.5, 51)
    p_true_grid = true_asymmetric_icc(theta_grid)  # [51, J]

    # Build Monotonic Neural IRT model (Layer 1 AGHQ, Layer 2 MonotonicICCNet, Layer 3 sigma_w)
    def build_model() -> pj.Model:
        torch.manual_seed(2026)
        net = MonotonicICCNet(n_items=J, n_hidden=4)
        m = pj.Model(n_units=N_train, name="monotonic_neural_irt")
        m.hyper("sigma_w", pj.HalfNormal(1.5))
        m.latent("theta", pj.Normal(0.0, 1.0))
        m.add_module("icc_net", net, prior_sd="sigma_w")

        @m.predictor(family="bernoulli_logit", y=y_train_t)
        def eta_fn(params, latent, modules):
            th = latent["theta"].unsqueeze(-1)  # [N, Q, 1]
            return modules["icc_net"](th)       # [N, Q, J]

        return m

    model = build_model()
    print(model)
    print(f"\nDataset: N_train={N_train}, N_test={N_test}, J={J} asymmetric cloglog/floor ICCs")
    print(f"Model dimensions: q_u={model.q_u} neural weights, dim_h={model.dim_h} (sigma_w)\n")

    # 1. Observed Hessian Laplace
    print("Running (1/3) Observed Hessian Laplace (curvature='hessian', n_gh=15)...")
    res_hess = model.fit(method="cvb", curvature="hessian", n_gh=15, outer_gh=5, S_draws=400, seed=1)

    # 2. GGN-Laplace (Exact Predictor-Space GGN + MacKay Linearized Predictive)
    print("Running (2/3) GGN-Laplace (curvature='ggn', n_gh=15)...")
    res_ggn = model.fit(method="cvb", curvature="ggn", n_gh=15, outer_gh=5, S_draws=400, seed=1)

    # 3. Collapsed HMC Reference on the exact same marginalized log-posterior (21-pt GH = exact 1D integral)
    print("Running (3/3) Collapsed HMC Reference (2 chains, 450 warmup + 700 samples each)...")
    Z_hmc_np, lw_hmc_np = pj.gh_rule_standard_normal(15)
    Z_hmc_t = torch.as_tensor(Z_hmc_np, dtype=torch.float64, device=dev).reshape(1, -1, 1)  # [1, Q, 1]
    lw_hmc_t = torch.as_tensor(lw_hmc_np, dtype=torch.float64, device=dev).reshape(1, -1)   # [1, Q]

    def collapsed_log_post(q_vec: torch.Tensor) -> torch.Tensor:
        u_t = q_vec[: model.q_u]
        h_t = q_vec[model.q_u :]
        _, mods, lp_u, lp_h = model._unpack_env(u_t, h_t, dev)
        # eta_q: [1, Q, J]
        eta_q = mods["icc_net"](Z_hmc_t).squeeze(0)  # [Q, J]
        # Exact Bernoulli-logit log-lik for all N_train persons x Q nodes:
        # sum_j [ y_ij * eta_qj - softplus(eta_qj) ] = y @ eta^T - sum_j softplus(eta_qj)
        ll_iq = y_train_t @ eta_q.T - F.softplus(eta_q).sum(dim=1).unsqueeze(0)  # [N, Q]
        log_lik = torch.logsumexp(ll_iq + lw_hmc_t, dim=1).sum()
        return log_lik + lp_u + lp_h

    # Initialize HMC from GGN MAP + diagonal variance preconditioning
    q_map = np.concatenate([res_ggn.diagnostics["u_hat"], res_ggn.diagnostics["h_hat"]])
    cov_u_ggn = res_ggn.diagnostics["cov_u"]
    inv_m0 = np.concatenate([np.diag(cov_u_ggn), np.array([0.04])])
    chains, acc_rate, hmc_sec = run_collapsed_hmc(
        collapsed_log_post, q_map, inv_m0,
        n_chains=2, n_warmup=450, n_samples=700, n_leapfrog=14, step_size=0.08, seed=77,
    )

    # Verify HMC diagnostics on identifiable quantities: sigma_w, log_post, and ICC(theta in {-1, 0, 1})
    diag_th = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    C_ch, S_ch, _ = chains.shape
    ident_chains = np.empty((C_ch, S_ch, 2 + 3 * J), dtype=np.float64)
    with torch.no_grad():
        for c_i in range(C_ch):
            for s_i in range(S_ch):
                qv = torch.as_tensor(chains[c_i, s_i], dtype=torch.float64)
                lp_v = float(collapsed_log_post(qv).item())
                sig_v = math.exp(float(chains[c_i, s_i, model.q_u]))
                _, mods, _, _ = model._unpack_env(qv[: model.q_u], qv[model.q_u :], dev)
                p_diag = torch.sigmoid(mods["icc_net"](diag_th)).numpy().ravel()
                ident_chains[c_i, s_i, 0] = lp_v
                ident_chains[c_i, s_i, 1] = sig_v
                ident_chains[c_i, s_i, 2:] = p_diag
    rhat_all, ess_all = split_rhat_and_ess(ident_chains)
    print(
        f"  HMC diagnostics: accept={acc_rate:.2f}, max split-Rhat={np.max(rhat_all):.3f} "
        f"(sigma_w Rhat={rhat_all[1]:.3f}), min ESS={np.min(ess_all):.0f}, median ESS={np.median(ess_all):.0f}\n"
    )

    # ---- Evaluate all 3 methods cleanly ----

    # (A) Observed Hessian Laplace: draws are [sigma_w, u...] in natural space; u is unconstrained = natural for nn.Module
    draws_u_hess = res_hess.draws[:, 1:]
    draws_h_hess = np.log(np.maximum(res_hess.draws[:, :1], 1e-12))
    icc_draws_hess = eval_icc_draws(model, draws_u_hess, draws_h_hess, theta_grid, dev)  # [S, G, J]
    p_mean_hess = icc_draws_hess.mean(axis=0)
    lo_hess, hi_hess = np.quantile(icc_draws_hess, [0.025, 0.975], axis=0)
    cov_hess = float(np.mean((p_true_grid >= lo_hess) & (p_true_grid <= hi_hess)))
    rmse_hess = float(np.sqrt(np.mean((p_mean_hess - p_true_grid) ** 2)))
    nll_hess = marginal_test_nll(
        y_test, lambda z: eval_icc_draws(model, draws_u_hess[:200], draws_h_hess[:200], z, dev).mean(axis=0)
    )
    p_test_hess = eval_icc_draws(model, draws_u_hess[:200], draws_h_hess[:200], theta_test, dev).mean(axis=0)
    brier_hess, ece_hess = brier_and_ece(y_test, p_test_hess)
    corr_hess = float(np.corrcoef(theta_train, res_hess.unit_mean[:, 0])[0, 1])

    # (B) GGN-Laplace: Exact MacKay linearized predictive probability + linearized 95% credible band
    u_hat_ggn = torch.as_tensor(res_ggn.diagnostics["u_hat"], dtype=torch.float64, device=dev)
    h_hat_ggn = torch.as_tensor(res_ggn.diagnostics["h_hat"], dtype=torch.float64, device=dev)

    def ggn_linearized_icc(th_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        th_t = torch.as_tensor(th_arr, dtype=torch.float64, device=dev).reshape(-1, 1)

        def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
            _, mods, _, _ = model._unpack_env(u_v, h_hat_ggn, dev)
            return mods["icc_net"](th_t)  # [M, J]

        with torch.no_grad():
            eta_hat = eta_of_u(u_hat_ggn).cpu().numpy()
        J_mat = _jacobian(eta_of_u, u_hat_ggn).cpu().numpy()  # [M, J, q_u]
        p_lin = pj.linearized_probit_prob(eta_hat, J_mat, cov_u_ggn)
        sd_eta = np.sqrt(np.maximum(np.einsum("...a,ab,...b->...", J_mat, cov_u_ggn, J_mat), 0.0))
        lo_lin = special.expit(eta_hat - 1.96 * sd_eta)
        hi_lin = special.expit(eta_hat + 1.96 * sd_eta)
        return p_lin, lo_lin, hi_lin

    p_mean_ggn, lo_ggn, hi_ggn = ggn_linearized_icc(theta_grid)
    cov_ggn = float(np.mean((p_true_grid >= lo_ggn) & (p_true_grid <= hi_ggn)))
    rmse_ggn = float(np.sqrt(np.mean((p_mean_ggn - p_true_grid) ** 2)))
    nll_ggn = marginal_test_nll(y_test, lambda z: ggn_linearized_icc(z)[0])
    p_test_ggn, _, _ = ggn_linearized_icc(theta_test)
    brier_ggn, ece_ggn = brier_and_ece(y_test, p_test_ggn)
    corr_ggn = float(np.corrcoef(theta_train, res_ggn.unit_mean[:, 0])[0, 1])

    # (C) Collapsed HMC Reference
    hmc_flat = chains.reshape(-1, chains.shape[-1])
    draws_u_hmc = hmc_flat[:, : model.q_u]
    draws_h_hmc = hmc_flat[:, model.q_u :]
    icc_draws_hmc = eval_icc_draws(model, draws_u_hmc, draws_h_hmc, theta_grid, dev)
    p_mean_hmc = icc_draws_hmc.mean(axis=0)
    lo_hmc, hi_hmc = np.quantile(icc_draws_hmc, [0.025, 0.975], axis=0)
    cov_hmc = float(np.mean((p_true_grid >= lo_hmc) & (p_true_grid <= hi_hmc)))
    rmse_hmc = float(np.sqrt(np.mean((p_mean_hmc - p_true_grid) ** 2)))
    nll_hmc = marginal_test_nll(
        y_test, lambda z: eval_icc_draws(model, draws_u_hmc[::2], draws_h_hmc[::2], z, dev).mean(axis=0)
    )
    p_test_hmc = eval_icc_draws(model, draws_u_hmc[::2], draws_h_hmc[::2], theta_test, dev).mean(axis=0)
    brier_hmc, ece_hmc = brier_and_ece(y_test, p_test_hmc)
    eap_hmc = compute_eap_scores(
        y_train, lambda z: eval_icc_draws(model, draws_u_hmc[::3], draws_h_hmc[::3], z, dev).mean(axis=0)
    )
    corr_hmc = float(np.corrcoef(theta_train, eap_hmc)[0, 1])

    # Baseline: Standard Parametric 2PL (misspecified symmetric logit)
    m_2pl = pj.Model(n_units=N_train, name="baseline_2pl")
    m_2pl.param("a", pj.LogNormal(0.0, 0.5), shape=(J,))
    m_2pl.param("b", pj.Normal(0.0, 1.5), shape=(J,))
    m_2pl.latent("theta", pj.Normal(0.0, 1.0))

    @m_2pl.predictor(family="bernoulli_logit", y=y_train_t)
    def eta_2pl(params, latent):
        return params["a"] * latent["theta"].unsqueeze(-1) - params["b"]

    res_2pl = m_2pl.fit(method="cvb", curvature="hessian", n_gh=15, S_draws=300, seed=1)
    a_2pl = np.array([res_2pl.coef()[f"a[{j+1}]"] for j in range(J)])
    b_2pl = np.array([res_2pl.coef()[f"b[{j+1}]"] for j in range(J)])
    p_2pl_grid = special.expit(theta_grid[:, None] * a_2pl[None, :] - b_2pl[None, :])
    rmse_2pl = float(np.sqrt(np.mean((p_2pl_grid - p_true_grid) ** 2)))
    nll_2pl = marginal_test_nll(y_test, lambda z: special.expit(z[:, None] * a_2pl[None, :] - b_2pl[None, :]))

    # Print crisp English comparison table
    print("=" * 108)
    print("Experiment 05: Monotonic Neural IRT (N=350, J=8, Asymmetric Non-Logistic ICCs)")
    print("=" * 108)
    hdr = (
        f"{'Method':<26s} {'Time(s)':>8s} {'min_eig_raw':>12s} {'Damping':>9s} "
        f"{'ICC RMSE':>9s} {'Test NLL':>9s} {'Brier':>7s} {'ECE':>7s} {'r(theta)':>9s} {'95% Cov':>8s}"
    )
    print(hdr)
    print("-" * 108)
    rows = [
        (
            "Observed Hessian Laplace",
            res_hess.diagnostics["fit_sec"],
            f"{res_hess.diagnostics['min_eig_raw']:+.4f}",
            f"{res_hess.diagnostics['damping_added']:.2e}",
            rmse_hess, nll_hess, brier_hess, ece_hess, corr_hess, cov_hess,
        ),
        (
            "GGN-Laplace (Linearized)",
            res_ggn.diagnostics["fit_sec"],
            f"{res_ggn.diagnostics['min_eig_raw']:+.4f}",
            f"{res_ggn.diagnostics['damping_added']:.2e}",
            rmse_ggn, nll_ggn, brier_ggn, ece_ggn, corr_ggn, cov_ggn,
        ),
        (
            "Collapsed HMC (Reference)",
            hmc_sec,
            "n/a",
            "n/a",
            rmse_hmc, nll_hmc, brier_hmc, ece_hmc, corr_hmc, cov_hmc,
        ),
    ]
    for name, sec, meig, damp, rmse, nll, brier, ece, r_th, cov in rows:
        print(
            f"{name:<26s} {sec:8.2f} {meig:>12s} {damp:>9s} "
            f"{rmse:9.4f} {nll:9.4f} {brier:7.4f} {ece:7.4f} {r_th:9.4f} {cov:8.3f}"
        )
    print("-" * 108)
    print(f"Reference misspecified symmetric 2PL baseline: ICC RMSE = {rmse_2pl:.4f}, Test NLL = {nll_2pl:.4f}")
    print(
        f"Posterior sigma_w mean: Hessian={res_hess.coef()['sigma_w']:.3f}, "
        f"GGN={res_ggn.coef()['sigma_w']:.3f}, HMC={float(np.exp(draws_h_hmc).mean()):.3f}"
    )
    print(
        f"HMC convergence: 2 chains x 700 draws, accept={acc_rate:.2f}, "
        f"max split-Rhat={np.max(rhat_all):.3f}, min ESS={np.min(ess_all):.0f}"
    )
    print("=" * 108)


if __name__ == "__main__":
    main()

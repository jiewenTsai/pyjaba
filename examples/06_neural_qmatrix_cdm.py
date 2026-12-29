"""
Example 06: Soft Neural Q-Matrix CDM — Observed Hessian Laplace vs GGN-Laplace vs Collapsed HMC.

Simulates N = 450 training (plus N_test = 150 held-out) examinees across J = 12 items and
K = 3 binary latent attributes (2^3 = 8 attribute profiles) from a nonlinear conjunctive /
G-DINA Cognitive Diagnosis Model with a sparse true 12 x 3 Q-matrix.

Defines a Soft Neural Q-Matrix CDM with:
  - Layer 1: `model.discrete_latent("alpha", states_2K)` — exact enumeration over all 8 profiles
  - Layer 2: Dirichlet class prevalence `pi` + differentiable soft Q-matrix `Q = sigmoid(W_Q)`
    feeding a strictly monotonic neural interaction module (`SoftQNeuralCDMNet`)

Compares 5 inference engines on the exact same model & dataset:
  1. Observed Hessian Laplace (`curvature="hessian"`)
  2. GGN-Laplace (`curvature="ggn"`, complete-data Predictor-Space GGN + `predict_curve`)
  3. Louis-GGN (`curvature="louis_ggn"`, missing-info corrected GGN + `predict_curve`)
  4. Fisher MC (`curvature="fisher_mc"`, Monte Carlo expected marginal Fisher + `predict_curve`)
  5. Collapsed HMC Reference (2-chain float64 PyTorch HMC on the exact discrete-marginalized
     log-posterior, verifying split-R-hat & bulk ESS)
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.sparse_hess import quad_form_from_rcm_cholesky


# ---------------------------------------------------------------------------
# Differentiable Soft Q-Matrix + Monotonic Neural Interaction CDM Module
# ---------------------------------------------------------------------------

class SoftQNeuralCDMNet(torch.nn.Module):
    """
    Soft Q-matrix Q = sigmoid(W_Q) in (0, 1)^{J x K} feeding a strictly monotonic
    2-layer neural interaction module mapping (conjunctive, additive) mastery -> item logits.
    """

    def __init__(self, n_items: int, n_attr: int, n_hidden: int = 4):
        super().__init__()
        self.n_items = n_items
        self.n_attr = n_attr
        self.W_Q = torch.nn.Parameter(torch.zeros(n_items, n_attr))
        self.b0 = torch.nn.Parameter(torch.zeros(n_items))
        self.raw_scale = torch.nn.Parameter(torch.zeros(n_items))
        # Monotonic interaction MLP: [s_conj, s_add] -> scalar synergy per item
        self.raw_w1 = torch.nn.Parameter(torch.zeros(n_hidden, 2))
        self.b1 = torch.nn.Parameter(torch.zeros(n_hidden))
        self.raw_w2 = torch.nn.Parameter(torch.zeros(1, n_hidden))
        self.raw_skip = torch.nn.Parameter(torch.zeros(1, 2))

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        # alpha: [B, C, K] in {0, 1}^K
        Q = torch.sigmoid(self.W_Q)  # [J, K] in (0, 1)
        # Smooth differentiable conjunctive mastery: prod_k (1 - Q_jk * (1 - alpha_ck))
        # Shape: alpha[..., None, :] is [B, C, 1, K], Q[None, None, :, :] is [1, 1, J, K]
        missing = Q.unsqueeze(0).unsqueeze(0) * (1.0 - alpha.unsqueeze(-2))  # [B, C, J, K]
        s_conj = torch.prod(1.0 - missing, dim=-1)                            # [B, C, J]
        # Normalized additive mastery
        s_add = (alpha @ Q.T) / float(self.n_attr)                            # [B, C, J]
        feats = torch.stack([s_conj, s_add], dim=-1)                          # [B, C, J, 2]

        w1 = F.softplus(self.raw_w1)      # [H, 2] > 0
        w2 = F.softplus(self.raw_w2)      # [1, H] > 0
        w_sk = F.softplus(self.raw_skip)  # [1, 2] > 0
        h = torch.tanh(F.linear(feats, w1, self.b1))
        synergy = (F.linear(h, w2) + F.linear(feats, w_sk)).squeeze(-1)       # [B, C, J]
        scale = F.softplus(self.raw_scale)                                     # [J] > 0
        return self.b0 + scale * synergy


# ---------------------------------------------------------------------------
# Compact Float64 PyTorch Collapsed HMC + Diagnostics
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
    seed: int = 202,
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
        q = q_init + rng.normal(0.0, 0.06, size=d) * np.sqrt(np.maximum(inv_mass_init, 1e-4))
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
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    M, N = split.shape[0], split.shape[1]
    c_means = split.mean(axis=1)
    c_vars = split.var(axis=1, ddof=1)
    W = c_vars.mean(axis=0)
    B = N * c_means.var(axis=0, ddof=1)
    var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
    rhat = np.sqrt(np.where(W > 1e-14, var_hat / np.maximum(W, 1e-14), 1.0))
    ess = np.empty(D, dtype=np.float64)
    for d in range(D):
        if var_hat[d] <= 1e-14:
            ess[d] = float(M * N)
            continue
        rho_sum = 0.0
        for lag in range(1, min(N - 2, 100), 2):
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
# Metrics: ROC-AUC, Column Alignment, Mastery Accuracy, Held-out Marginal NLL
# ---------------------------------------------------------------------------

def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie handling."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    pos = ys[yt > 0.5]
    neg = ys[yt <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def align_q_and_metrics(
    Q_est: np.ndarray,
    Q_true: np.ndarray,
    mastery_prob: np.ndarray,
    alpha_true: np.ndarray,
) -> Tuple[Tuple[int, ...], float, float, float, float]:
    """Find best attribute column permutation matching Q_est to Q_true; return (perm, auc, q_acc, attr_acc, prof_acc)."""
    K = Q_true.shape[1]
    best = None
    for perm in itertools.permutations(range(K)):
        Q_p = Q_est[:, list(perm)]
        auc = roc_auc_score_np(Q_true, Q_p)
        q_acc = float(np.mean((Q_p >= 0.5).astype(np.float64) == Q_true))
        key = (auc, q_acc)
        if best is None or key > best[0]:
            m_p = mastery_prob[:, list(perm)]
            a_hat = (m_p >= 0.5).astype(np.float64)
            attr_acc = float(np.mean(a_hat == alpha_true))
            prof_acc = float(np.mean(np.all(a_hat == alpha_true, axis=1)))
            best = (key, perm, auc, q_acc, attr_acc, prof_acc)
    assert best is not None
    _, perm, auc, q_acc, attr_acc, prof_acc = best
    return perm, auc, q_acc, attr_acc, prof_acc


def discrete_test_nll(y_test: np.ndarray, p_cj: np.ndarray, pi_c: np.ndarray) -> float:
    """Exact held-out marginal NLL per response under discrete CDM (p_cj: [C, J], pi_c: [C])."""
    p_s = np.clip(p_cj, 1e-12, 1.0 - 1e-12)
    log_pi = np.log(np.clip(pi_c, 1e-12, 1.0))
    ll_ic = y_test @ np.log(p_s).T + (1.0 - y_test) @ np.log1p(-p_s).T  # [N_test, C]
    log_marg = special.logsumexp(ll_ic + log_pi[None, :], axis=1)
    return float(-np.mean(log_marg) / y_test.shape[1])


def align_profile_matrix(M_cj: np.ndarray, states_np: np.ndarray, perm: Tuple[int, ...]) -> np.ndarray:
    """Reorder rows of `[C, J]` profile-by-item matrix to canonical true-attribute order under `perm`."""
    C, K = states_np.shape
    lookup = {tuple(int(round(v)) for v in states_np[c]): c for c in range(C)}
    idx = np.empty(C, dtype=np.int64)
    for c_true in range(C):
        a_true = states_np[c_true]
        a_est = [0] * K
        for k_true, k_est in enumerate(perm):
            a_est[k_est] = int(round(a_true[k_true]))
        idx[c_true] = lookup[tuple(a_est)]
    return M_cj[idx]


def linearized_prob_sd(eta_mean: np.ndarray, eta_sd: np.ndarray) -> np.ndarray:
    """Exact 1D Gauss-Hermite posterior SD of `sigmoid(eta)` for `eta ~ Normal(eta_mean, eta_sd^2)`."""
    z_gh, lw_gh = pj.gh_rule_standard_normal(15)
    w_gh = np.exp(lw_gh)
    p_nodes = special.expit(eta_mean[..., None] + eta_sd[..., None] * z_gh)
    mean_p = np.sum(p_nodes * w_gh, axis=-1)
    var_p = np.maximum(np.sum(((p_nodes - mean_p[..., None]) ** 2) * w_gh, axis=-1), 0.0)
    return np.sqrt(var_p)


def make_unpack(model: pj.Model) -> Callable[..., Tuple]:
    """`unpack(u, h)` -> (params, modules, log prior of u, log prior of h) at unconstrained values."""
    engine = GLLVAMPyTorchEngine(*model.to_spec())

    def unpack(u: torch.Tensor, h: torch.Tensor) -> Tuple:
        env, lp_u, lp_h = engine._unpack_env(u, h)
        return (*model._split_env(env), lp_u, lp_h)

    return unpack


def laplace_var_u(res: pj.FitResult) -> np.ndarray:
    """Diagonal of the Layer 2 Laplace covariance (used to precondition HMC)."""
    st = res._laplace_state
    return quad_form_from_rcm_cholesky(st["L_perm"], st["perm"], np.eye(len(st["u_hat"])))


def eval_cdm_posterior(
    unpack: Callable[..., Tuple],
    u_draws: np.ndarray,
    states_t: torch.Tensor,
    y_train: np.ndarray,
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute posterior-averaged Q_est [J, K], p_cj [C, J], p_sd [C, J], pi_c [C], and mastery probs [N, K]."""
    S = u_draws.shape[0]
    h0 = torch.zeros(0, dtype=torch.float64, device=dev)
    st_in = states_t.unsqueeze(0)  # [1, C, K]
    Q_list, p_list, pi_list = [], [], []
    with torch.no_grad():
        for s in range(S):
            ut = torch.as_tensor(u_draws[s], dtype=torch.float64, device=dev)
            params, mods, _, _ = unpack(ut, h0)
            # Extract W_Q from u_draws (first 36 entries of cdm_net after pi's 7 unc dims)
            off_wq = len(params["pi"]) - 1
            W_Q_s = ut[off_wq : off_wq + 12 * 3].reshape(12, 3)
            Q_list.append(torch.sigmoid(W_Q_s).cpu().numpy())
            p_list.append(torch.sigmoid(mods["cdm_net"](st_in).squeeze(0)).cpu().numpy())
            pi_list.append(params["pi"].cpu().numpy())
    p_arr = np.asarray(p_list, dtype=np.float64)
    Q_mean = np.mean(Q_list, axis=0)
    p_mean = np.mean(p_arr, axis=0)
    p_sd = np.std(p_arr, axis=0, ddof=1)
    pi_mean = np.mean(pi_list, axis=0)
    pi_mean /= np.sum(pi_mean)

    # Posterior mastery probabilities on training set
    p_s = np.clip(p_mean, 1e-12, 1.0 - 1e-12)
    ll_ic = y_train @ np.log(p_s).T + (1.0 - y_train) @ np.log1p(-p_s).T
    lw = ll_ic + np.log(np.clip(pi_mean, 1e-12, 1.0))[None, :]
    probs_ic = np.exp(lw - special.logsumexp(lw, axis=1, keepdims=True))
    mastery = probs_ic @ states_t.cpu().numpy()
    return Q_mean, p_mean, p_sd, pi_mean, mastery


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    dev = torch.device("cpu")

    N_train, N_test, J, K = 450, 150, 12, 3
    states_np = np.array(list(itertools.product([0.0, 1.0], repeat=K)), dtype=np.float64)  # [8, 3]
    C = states_np.shape[0]
    states_t = torch.as_tensor(states_np, dtype=torch.float64, device=dev)

    # Sparse identifiable true 12 x 3 Q-matrix (2 complete I_3 identity blocks + 6 two-attribute items)
    Q_true = np.array([
        [1, 0, 0], [1, 0, 0],
        [0, 1, 0], [0, 1, 0],
        [0, 0, 1], [0, 0, 1],
        [1, 1, 0], [1, 1, 0],
        [1, 0, 1], [1, 0, 1],
        [0, 1, 1], [0, 1, 1],
    ], dtype=np.float64)

    # Generate correlated attribute profiles via Gaussian copula (rho = 0.35)
    def sample_cdm_data(n: int) -> Tuple[np.ndarray, np.ndarray]:
        cov_c = np.full((K, K), 0.35) + np.eye(K) * 0.65
        L_c = np.linalg.cholesky(cov_c)
        z = rng.standard_normal((n, K)) @ L_c.T
        alpha = (z > np.array([-0.1, 0.0, 0.1])).astype(np.float64)
        req_cnt = Q_true.sum(axis=1)  # [J]
        # Nonlinear conjunctive / G-DINA logits
        s_conj = ((alpha @ Q_true.T) >= (req_cnt[None, :] - 1e-8)).astype(np.float64)
        s_part = (alpha @ Q_true.T) / req_cnt[None, :]
        b0 = np.linspace(-1.85, -1.45, J)
        eta = b0[None, :] + 0.55 * s_part + 2.75 * s_conj
        y = rng.binomial(1, special.expit(eta)).astype(np.float64)
        return alpha, y

    alpha_train, y_train = sample_cdm_data(N_train)
    _, y_test = sample_cdm_data(N_test)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float64, device=dev)

    # Build Soft Neural Q-Matrix CDM
    torch.manual_seed(2026)
    cdm_net = SoftQNeuralCDMNet(n_items=J, n_attr=K, n_hidden=4)
    model = pj.Model(n_units=N_train, name="soft_qmatrix_neural_cdm")
    model.param("pi", pj.Dirichlet(torch.full((C,), 2.0, dtype=torch.float64)), shape=(C,))
    model.add_module("cdm_net", cdm_net, prior_sd=2.2)
    model.discrete_latent(
        "alpha",
        states_np,
        log_prior_fn=lambda p: torch.log(torch.clamp(p["pi"], min=1e-12)),
    )

    @model.predictor(family="bernoulli_logit", y=y_train_t)
    def eta_fn(params, latent, modules):
        # Evaluate on [1, C, K] -> returns [1, C, J] (exact broadcast over all N examinees!)
        return modules["cdm_net"](latent["alpha"][:1])

    unpack = make_unpack(model)
    print(model)
    print(f"\nDataset: N_train={N_train}, N_test={N_test}, J={J}, K={K} (2^K={C} exact discrete profiles)")
    print(f"Model dimensions: q_u={model.q_u} (7 simplex pi + {cdm_net.W_Q.numel()} soft-Q + {model.q_u - 7 - 36} neural CDM params)\n")

    # 1. Observed Hessian Laplace
    print("Running (1/5) Observed Hessian Laplace (curvature='hessian')...")
    res_hess = model.fit(method="cvb", curvature="hessian", S_draws=400, seed=1)

    # 2. Complete-data GGN-Laplace
    print("Running (2/5) GGN-Laplace (curvature='ggn')...")
    res_ggn = model.fit(method="cvb", curvature="ggn", S_draws=400, seed=1)

    # 3. Louis-GGN (missing-information corrected GGN)
    print("Running (3/5) Louis-GGN (curvature='louis_ggn')...")
    res_louis = model.fit(method="cvb", curvature="louis_ggn", S_draws=400, seed=1)

    # 4. Fisher MC (Monte Carlo expected marginal Fisher)
    print("Running (4/5) Fisher MC (curvature='fisher_mc', M=32)...")
    res_fmc = model.fit(method="cvb", curvature="fisher_mc", fisher_mc_draws=32, S_draws=400, seed=1)

    # 5. Collapsed HMC Reference on the exact same discrete-marginalized float64 log-posterior
    print("Running (5/5) Collapsed HMC Reference (2 chains, 500 warmup + 800 samples each)...")
    h0_t = torch.zeros(0, dtype=torch.float64, device=dev)
    st_in = states_t.unsqueeze(0)  # [1, C, K]

    def collapsed_cdm_log_post(u_vec: torch.Tensor) -> torch.Tensor:
        params, mods, lp_u, _ = unpack(u_vec, h0_t)
        eta_cj = mods["cdm_net"](st_in).squeeze(0)  # [C, J]
        ll_ic = y_train_t @ eta_cj.T - F.softplus(eta_cj).sum(dim=1).unsqueeze(0)  # [N, C]
        log_pi = torch.log(torch.clamp(params["pi"], min=1e-12)).unsqueeze(0)
        return torch.logsumexp(ll_ic + log_pi, dim=1).sum() + lp_u

    u_map = res_ggn.diagnostics["u_hat"]
    chains, acc_rate, hmc_sec = run_collapsed_hmc(
        collapsed_cdm_log_post, u_map, laplace_var_u(res_ggn),
        n_chains=2, n_warmup=500, n_samples=800, n_leapfrog=14, step_size=0.07, seed=88,
    )

    # HMC convergence diagnostics on identifiable log_post, class prevalences pi, and item-profile probs
    C_ch, S_ch, _ = chains.shape
    ident_chains = np.empty((C_ch, S_ch, 1 + C + J), dtype=np.float64)
    with torch.no_grad():
        for c_i in range(C_ch):
            for s_i in range(S_ch):
                uv = torch.as_tensor(chains[c_i, s_i], dtype=torch.float64)
                params, mods, _, _ = unpack(uv, h0_t)
                lp_v = float(collapsed_cdm_log_post(uv).item())
                p_cj = torch.sigmoid(mods["cdm_net"](st_in).squeeze(0)).numpy()
                ident_chains[c_i, s_i, 0] = lp_v
                ident_chains[c_i, s_i, 1 : 1 + C] = params["pi"].numpy()
                # Average item pass probability across profiles (invariant to column permutation)
                ident_chains[c_i, s_i, 1 + C :] = params["pi"].numpy() @ p_cj
    rhat_all, ess_all = split_rhat_and_ess(ident_chains)
    print(
        f"  HMC diagnostics: accept={acc_rate:.2f}, max split-Rhat={np.max(rhat_all):.3f} "
        f"(log_post Rhat={rhat_all[0]:.3f}), min ESS={np.min(ess_all):.0f}, median ESS={np.median(ess_all):.0f}\n"
    )

    # ---- Evaluate all 5 methods cleanly ----

    def _u_draws_from_res(res: pj.FitResult) -> np.ndarray:
        pi_d = np.clip(res.draws[:, :C], 1e-12, 1.0)
        u_pi = np.log(pi_d[:, : C - 1] / pi_d[:, C - 1 : C])
        return np.hstack([u_pi, res.draws[:, C:]])

    def eta_cj_pred(params, modules) -> torch.Tensor:
        return modules["cdm_net"](st_in).squeeze(0)  # [C, J]

    # (E) Collapsed HMC Reference (first, so we have reference function-space SD on [C, J] probs)
    u_draws_hmc = chains.reshape(-1, chains.shape[-1])
    Q_hmc, p_cj_hmc, p_sd_hmc, pi_hmc, mast_hmc = eval_cdm_posterior(unpack, u_draws_hmc, states_t, y_train, dev)
    perm_hmc, auc_hmc, qacc_hmc, attr_hmc, prof_hmc = align_q_and_metrics(Q_hmc, Q_true, mast_hmc, alpha_train)
    nll_hmc = discrete_test_nll(y_test, p_cj_hmc, pi_hmc)
    p_sd_hmc_al = align_profile_matrix(p_sd_hmc, states_np, perm_hmc)

    def _sd_ratio_vs_hmc(p_sd_m: np.ndarray, perm_m: Tuple[int, ...]) -> float:
        p_sd_al = align_profile_matrix(p_sd_m, states_np, perm_m)
        return float(np.median(p_sd_al / np.maximum(p_sd_hmc_al, 1e-12)))

    # (A) Observed Hessian Laplace
    Q_hess, p_cj_hess, p_sd_hess, pi_hess, mast_hess = eval_cdm_posterior(
        unpack, _u_draws_from_res(res_hess), states_t, y_train, dev
    )
    perm_hess, auc_hess, qacc_hess, attr_hess, prof_hess = align_q_and_metrics(Q_hess, Q_true, mast_hess, alpha_train)
    nll_hess = discrete_test_nll(y_test, p_cj_hess, pi_hess)
    sdr_hess = _sd_ratio_vs_hmc(p_sd_hess, perm_hess)

    # Helper for linearized Laplace methods (GGN, Louis-GGN, Fisher MC) via Model.predict_curve()
    def _eval_linearized(res: pj.FitResult) -> Tuple[Tuple[int, ...], np.ndarray, float, float, float, float, float, float]:
        pred = model.predict_curve(res, eta_cj_pred, family="bernoulli_logit")
        p_cj_lin = pred["prob_mean"]
        p_sd_lin = linearized_prob_sd(pred["eta_mean"], pred["eta_sd"])
        u_hat_t = torch.as_tensor(res.diagnostics["u_hat"], dtype=torch.float64, device=dev)
        with torch.no_grad():
            params_hat, _, _, _ = unpack(u_hat_t, h0_t)
            pi_hat = params_hat["pi"].cpu().numpy()
        Q_m, _, _, _, _ = eval_cdm_posterior(unpack, _u_draws_from_res(res), states_t, y_train, dev)
        perm_m, auc_m, qacc_m, attr_m, prof_m = align_q_and_metrics(Q_m, Q_true, res.unit_mean, alpha_train)
        nll_m = discrete_test_nll(y_test, p_cj_lin, pi_hat)
        sdr_m = _sd_ratio_vs_hmc(p_sd_lin, perm_m)
        return perm_m, Q_m, auc_m, qacc_m, attr_m, prof_m, nll_m, sdr_m

    perm_ggn, Q_ggn, auc_ggn, qacc_ggn, attr_ggn, prof_ggn, nll_ggn, sdr_ggn = _eval_linearized(res_ggn)
    perm_louis, Q_louis, auc_louis, qacc_louis, attr_louis, prof_louis, nll_louis, sdr_louis = _eval_linearized(res_louis)
    perm_fmc, Q_fmc, auc_fmc, qacc_fmc, attr_fmc, prof_fmc, nll_fmc, sdr_fmc = _eval_linearized(res_fmc)

    # Print crisp English comparison table
    width = 122
    print("=" * width)
    print("Experiment 06: Soft Neural Q-Matrix CDM (N=450, J=12, K=3, 2^3=8 Exact Discrete Profiles)")
    print("=" * width)
    hdr = (
        f"{'Method':<26s} {'Time(s)':>8s} {'Converged':>12s} {'Damping':>9s} {'SD/HMC':>8s} "
        f"{'Q-AUC':>8s} {'Q-Acc':>8s} {'Attr Acc':>9s} {'Prof Acc':>9s} {'Test NLL':>9s}"
    )
    print(hdr)
    print("-" * width)
    louis_tag = (
        "Louis-GGN (Linearized*)"
        if res_louis.diagnostics.get("fallback_to_fisher_mc")
        else "Louis-GGN (Linearized)"
    )
    rows = [
        (
            "Observed Hessian Laplace",
            res_hess.diagnostics["fit_sec"],
            str(res_hess.converged),
            f"{res_hess.diagnostics['damping_added']:.2e}",
            f"{sdr_hess:8.3f}",
            auc_hess, qacc_hess, attr_hess, prof_hess, nll_hess,
        ),
        (
            "GGN-Laplace (Linearized)",
            res_ggn.diagnostics["fit_sec"],
            str(res_ggn.converged),
            f"{res_ggn.diagnostics['damping_added']:.2e}",
            f"{sdr_ggn:8.3f}",
            auc_ggn, qacc_ggn, attr_ggn, prof_ggn, nll_ggn,
        ),
        (
            louis_tag,
            res_louis.diagnostics["fit_sec"],
            str(res_louis.converged),
            f"{res_louis.diagnostics['damping_added']:.2e}",
            f"{sdr_louis:8.3f}",
            auc_louis, qacc_louis, attr_louis, prof_louis, nll_louis,
        ),
        (
            "Fisher MC (Linearized)",
            res_fmc.diagnostics["fit_sec"],
            str(res_fmc.converged),
            f"{res_fmc.diagnostics['damping_added']:.2e}",
            f"{sdr_fmc:8.3f}",
            auc_fmc, qacc_fmc, attr_fmc, prof_fmc, nll_fmc,
        ),
        (
            "Collapsed HMC (Reference)",
            hmc_sec,
            "n/a",
            "n/a",
            f"{1.000:8.3f}",
            auc_hmc, qacc_hmc, attr_hmc, prof_hmc, nll_hmc,
        ),
    ]
    for name, sec, meig, damp, sdr, auc, qacc, aacc, pacc, nll in rows:
        print(
            f"{name:<26s} {sec:8.2f} {meig:>12s} {damp:>9s} {sdr:>8s} "
            f"{auc:8.4f} {qacc:8.4f} {aacc:9.4f} {pacc:9.4f} {nll:9.4f}"
        )
    print("-" * width)
    print(
        f"Louis-GGN diagnostics: curvature_used={res_louis.diagnostics['curvature_used']}, "
        f"louis_gamma={res_louis.diagnostics['louis_gamma']:.4f}, "
        f"fallback_to_fisher_mc={res_louis.diagnostics['fallback_to_fisher_mc']}"
    )
    print("Recovered Louis-GGN Soft Q-Matrix (column-aligned) vs True Q-Matrix:")
    Q_al = Q_louis[:, list(perm_louis)]
    for j in range(J):
        q_est_s = "  ".join(f"{Q_al[j, k]:.2f}" for k in range(K))
        q_tru_s = " ".join(f"{int(Q_true[j, k])}" for k in range(K))
        print(f"  Item {j+1:2d}: est=[{q_est_s}]   true=[{q_tru_s}]")
    print(
        f"\nHMC convergence: 2 chains x 800 draws, accept={acc_rate:.2f}, "
        f"max split-Rhat={np.max(rhat_all):.3f}, min ESS={np.min(ess_all):.0f}"
    )
    print("=" * width)


if __name__ == "__main__":
    main()

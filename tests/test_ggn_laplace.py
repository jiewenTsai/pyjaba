"""Unit tests for GGN-Laplace (Predictor-Space & Marginal Score), Linearized Probit, and Discrete Layer 1."""

from __future__ import annotations

import itertools
import math
import unittest
from unittest import mock

import numpy as np
import torch

import pyjaba as pj


class TestGGNLaplaceAndDiscreteLayer1(unittest.TestCase):
    def test_1_linear_logistic_and_rasch_ggn_equals_observed_hessian(self) -> None:
        """Exact Predictor-Space GGN matches exact Observed Hessian on linear logistic regression & fixed-theta Rasch."""
        rng = np.random.default_rng(42)
        N, P = 120, 4
        X = rng.normal(0.0, 1.0, size=(N, P))
        X[:, 0] = 1.0
        beta_true = np.array([-0.3, 0.9, -0.7, 0.5])
        p_true = 1.0 / (1.0 + np.exp(-(X @ beta_true)))
        y = rng.binomial(1, p_true).astype(np.float64)

        X_t = torch.as_tensor(X, dtype=torch.float64)
        y_t = torch.as_tensor(y, dtype=torch.float64)

        m = pj.Model(n_units=N, name="logreg_ggn_exact")
        m.param("beta", pj.Normal(0.0, 2.0), shape=(P,))

        @m.predictor(family="bernoulli_logit", y=y_t)
        def pred(params):
            return X_t @ params["beta"]

        res_h = m.fit(method="cvb", curvature="hessian", S_draws=200, seed=1)
        res_g = m.fit(method="cvb", curvature="ggn", S_draws=200, seed=1)

        self.assertTrue(res_h.converged)
        self.assertTrue(res_g.converged)
        self.assertEqual(res_g.diagnostics["curvature_detail"], "predictor_ggn")
        self.assertAlmostEqual(res_h.log_evidence, res_g.log_evidence, places=6)

        # Direct matrix comparison H_ggn vs exact autograd H_obs at MAP u_hat
        u_hat = res_g.diagnostics["u_hat"]
        h0 = np.zeros(0, dtype=np.float64)
        dev = torch.device("cpu")
        H_ggn, _ = m._eval_ggn_u(u_hat, h0, None, None, None, dev)

        def neg_lp(u_v: torch.Tensor) -> torch.Tensor:
            params, mods, lp_u, _ = m._unpack_env(u_v, torch.zeros(0, dtype=torch.float64), dev)
            return -(m._call_ll(params, {}, mods).sum() + lp_u)

        H_obs = torch.func.jacrev(torch.func.jacrev(neg_lp))(torch.as_tensor(u_hat, dtype=torch.float64)).numpy()
        H_obs = 0.5 * (H_obs + H_obs.T)
        max_diff = float(np.max(np.abs(H_ggn - H_obs)))
        self.assertLess(max_diff, 1e-6, f"Linear logistic GGN vs Observed Hessian max_diff={max_diff}")

        # Also check standalone helper pj.ggn_bernoulli_logit on fixed-theta Rasch model
        N_r, J_r = 80, 6
        th_fixed = torch.as_tensor(rng.normal(0.0, 1.0, size=(N_r, 1)), dtype=torch.float64)
        b_true = np.linspace(-1.0, 1.0, J_r)
        y_r = torch.as_tensor(
            rng.binomial(1, 1.0 / (1.0 + np.exp(-(th_fixed.numpy() - b_true[None, :])))).astype(np.float64),
            dtype=torch.float64,
        )
        prior_H = np.eye(J_r, dtype=np.float64) / (2.0 ** 2)
        b_eval = torch.as_tensor(b_true * 0.8, dtype=torch.float64)

        def rasch_eta(b_vec: torch.Tensor) -> torch.Tensor:
            return th_fixed - b_vec.unsqueeze(0)

        H_ggn_r = pj.ggn_bernoulli_logit(rasch_eta, b_eval, prior_hess=prior_H)

        def rasch_neg_lp(b_vec: torch.Tensor) -> torch.Tensor:
            eta = rasch_eta(b_vec)
            return -pj.bernoulli_logit_loglik(y_r, eta).sum() + 0.5 * (b_vec ** 2).sum() / (2.0 ** 2)

        H_obs_r = torch.func.jacrev(torch.func.jacrev(rasch_neg_lp))(b_eval).numpy()
        max_diff_r = float(np.max(np.abs(H_ggn_r - H_obs_r)))
        self.assertLess(max_diff_r, 1e-6, f"Rasch GGN vs Observed Hessian max_diff={max_diff_r}")

    def test_2_nonconvex_mlp_ggn_strictly_pd_when_hessian_indefinite(self) -> None:
        """On a non-convex 2-layer MLP, GGN is strictly PD even where Observed Hessian has negative eigenvalues."""
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        N = 100
        X = torch.as_tensor(rng.normal(0.0, 1.5, size=(N, 2)), dtype=torch.float64)
        y_np = (np.sin(X[:, 0].numpy()) * np.cos(X[:, 1].numpy()) + 0.2 * rng.normal(size=N) > 0).astype(np.float64)
        y_t = torch.as_tensor(y_np, dtype=torch.float64)

        mlp = torch.nn.Sequential(
            torch.nn.Linear(2, 6),
            torch.nn.Tanh(),
            torch.nn.Linear(6, 1),
        )
        m = pj.Model(n_units=N, name="nonconvex_mlp")
        prior_sd = 3.0
        m.add_module("mlp", mlp, prior_sd=prior_sd)

        @m.predictor(family="bernoulli_logit", y=y_t)
        def pred(params, latent, modules):
            return modules["mlp"](X).squeeze(-1)

        # Evaluate at a non-stationary / saddle-like weight vector where Observed Hessian is indefinite
        u_test = rng.normal(0.0, 0.8, size=m.q_u)
        dev = torch.device("cpu")
        h0 = np.zeros(0, dtype=np.float64)

        H_ggn, detail = m._eval_ggn_u(u_test, h0, None, None, None, dev)
        self.assertEqual(detail, "predictor_ggn")
        min_eig_ggn = float(np.linalg.eigvalsh(H_ggn)[0])
        self.assertGreater(min_eig_ggn, 0.0, f"GGN must be strictly PD, got min_eig={min_eig_ggn}")
        # Lower bounded by prior precision 1 / prior_sd^2
        self.assertGreaterEqual(min_eig_ggn, 1.0 / (prior_sd ** 2) - 1e-10)

        def neg_lp(u_v: torch.Tensor) -> torch.Tensor:
            params, mods, lp_u, _ = m._unpack_env(u_v, torch.zeros(0, dtype=torch.float64), dev)
            return -(m._call_ll(params, {}, mods).sum() + lp_u)

        H_obs = torch.func.jacrev(torch.func.jacrev(neg_lp))(torch.as_tensor(u_test, dtype=torch.float64)).numpy()
        H_obs = 0.5 * (H_obs + H_obs.T)
        min_eig_obs = float(np.linalg.eigvalsh(H_obs)[0])
        self.assertLess(min_eig_obs, 0.0, f"Expected indefinite Observed Hessian at non-convex point, got {min_eig_obs}")

        # Verify linearized_probit_prob properties
        eta_val = np.array([-3.0, 0.0, 2.5], dtype=np.float64)
        J_val = np.array([[1.0, 0.5], [0.2, -0.3], [1.2, -0.8]], dtype=np.float64)
        p_zero = pj.linearized_probit_prob(eta_val, J_val, np.zeros((2, 2)))
        np.testing.assert_allclose(p_zero, 1.0 / (1.0 + np.exp(-eta_val)), atol=1e-12)
        p_unc = pj.linearized_probit_prob(eta_val, J_val, np.eye(2) * 2.0)
        # Positive variance shrinks probabilities strictly toward 0.5
        self.assertGreater(p_unc[0], p_zero[0])
        self.assertAlmostEqual(p_unc[1], 0.5, places=12)
        self.assertLess(p_unc[2], p_zero[2])

    def test_3_discrete_latent_exact_cdm_and_lca_recovery(self) -> None:
        """model.discrete_latent() performs exact 2^K enumeration and recovers CDM parameters & mastery probs."""
        rng = np.random.default_rng(2026)
        N, J, K = 360, 10, 2
        # All 2^K = 4 binary attribute profiles
        states_np = np.array(list(itertools.product([0.0, 1.0], repeat=K)), dtype=np.float64)
        C = states_np.shape[0]
        true_pi = np.array([0.20, 0.30, 0.20, 0.30], dtype=np.float64)
        true_cls = rng.choice(C, size=N, p=true_pi)
        true_alpha = states_np[true_cls]  # [N, K]

        # Known Q-matrix (10 x 2): 4 items measure k0, 4 measure k1, 2 measure both
        Q = np.array([
            [1, 0], [1, 0], [1, 0], [1, 0],
            [0, 1], [0, 1], [0, 1], [0, 1],
            [1, 1], [1, 1],
        ], dtype=np.float64)
        # Additive CDM logits: eta_ij = b0_j + sum_k Q_jk * delta_jk * alpha_ik
        b0_true = np.full(J, -1.6)
        slope_true = np.full(J, 3.0)
        req_count = Q.sum(axis=1)  # [J]
        # Conjunctive DINA indicator: prod_k alpha_ik^{Q_jk}
        conj_true = (true_alpha @ Q.T >= req_count[None, :] - 1e-8).astype(np.float64)  # [N, J]
        eta_true = b0_true[None, :] + slope_true[None, :] * conj_true
        y_np = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta_true))).astype(np.float64)

        y_t = torch.as_tensor(y_np, dtype=torch.float64)
        Q_t = torch.as_tensor(Q, dtype=torch.float64)
        req_t = torch.as_tensor(req_count, dtype=torch.float64)

        m = pj.Model(n_units=N, name="dina_cdm")
        m.param("pi", pj.Dirichlet(torch.full((C,), 2.0, dtype=torch.float64)), shape=(C,))
        m.param("b0", pj.Normal(-1.0, 2.0), shape=(J,))
        m.param("delta", pj.LogNormal(0.5, 0.7), shape=(J,))
        m.discrete_latent("alpha", states_np, log_prior_fn=lambda p: torch.log(torch.clamp(p["pi"], min=1e-12)))

        @m.predictor(family="bernoulli_logit", y=y_t)
        def pred(params, latent):
            # latent["alpha"]: [N, C, K]
            alpha = latent["alpha"]
            # Conjunctive indicator [N, C, J]
            mastered = ((alpha @ Q_t.T) >= (req_t - 1e-8)).to(torch.float64)
            return params["b0"] + params["delta"] * mastered

        chk = m.check()
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["n_states"], C)

        res = m.fit(method="cvb", curvature="ggn", S_draws=300, seed=1)
        self.assertTrue(res.converged)
        self.assertIsNotNone(res.unit_probs)
        self.assertEqual(res.unit_probs.shape, (N, C))
        np.testing.assert_allclose(res.unit_probs.sum(axis=1), np.ones(N), atol=1e-10)
        self.assertEqual(res.unit_mean.shape, (N, K))

        # Check mastery classification accuracy
        pred_alpha = (res.unit_mean >= 0.5).astype(np.float64)
        attr_acc = float(np.mean(pred_alpha == true_alpha))
        self.assertGreater(attr_acc, 0.85, f"Attribute mastery accuracy too low: {attr_acc:.3f}")

        # Check class prevalence recovery
        pi_est = np.array([res.coef()[f"pi[{c+1}]"] for c in range(C)])
        self.assertLess(float(np.max(np.abs(pi_est - true_pi))), 0.12)

    def test_4_fit_curvature_ggn_vs_hessian_modes_and_diagnostics(self) -> None:
        """Model.fit(curvature='ggn'|'hessian') returns valid FitResult with min_eig_raw & finite log_evidence."""
        torch.manual_seed(11)
        rng = np.random.default_rng(11)
        N, J = 120, 6
        th_true = rng.normal(0.0, 1.0, size=N)
        b_true = np.linspace(-0.9, 0.9, J)
        y_np = rng.binomial(1, 1.0 / (1.0 + np.exp(-(1.3 * th_true[:, None] - b_true[None, :])))).astype(np.float64)
        y_t = torch.as_tensor(y_np, dtype=torch.float64)

        # Mode 2: Marginal Score GGN (using only @model.log_likelihood, with Layer 3 hyper + nn.Module)
        net = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, J))
        m_score = pj.Model(n_units=N, name="mode2_score_ggn")
        m_score.hyper("sigma_w", pj.HalfNormal(1.0))
        m_score.param("a", pj.LogNormal(0.0, 0.5), shape=(J,))
        m_score.param("b", pj.Normal(0.0, 1.5), shape=(J,))
        m_score.latent("theta", pj.Normal(0.0, 1.0))
        m_score.add_module("net", net, prior_sd="sigma_w")

        @m_score.log_likelihood
        def ll(params, latent, modules):
            th = latent["theta"].unsqueeze(-1)
            eta = params["a"] * th + modules["net"](th) - params["b"]
            return pj.bernoulli_logit_loglik(y_t.unsqueeze(1), eta).sum(dim=-1)

        res_ggn = m_score.fit(method="cvb", curvature="ggn", n_gh=7, outer_gh=3, S_draws=200, seed=1)
        res_hess = m_score.fit(method="cvb", curvature="hessian", n_gh=7, outer_gh=3, S_draws=200, seed=1)

        for r, expected_curv, expected_detail in [
            (res_ggn, "ggn", "marginal_score_ggn"),
            (res_hess, "hessian", "observed_hessian"),
        ]:
            self.assertTrue(math.isfinite(r.log_evidence))
            self.assertEqual(r.diagnostics["curvature"], expected_curv)
            self.assertEqual(r.diagnostics["curvature_detail"], expected_detail)
            self.assertIn("min_eig_raw", r.diagnostics)
            self.assertIn("damping_added", r.diagnostics)
            self.assertTrue(math.isfinite(r.diagnostics["min_eig_raw"]))
            self.assertGreater(abs(float(np.corrcoef(th_true, r.unit_mean[:, 0])[0, 1])), 0.6)

        # GGN must have strictly positive raw min eigenvalue and zero damping
        self.assertGreater(res_ggn.diagnostics["min_eig_raw"], 0.0)
        self.assertEqual(res_ggn.diagnostics["damping_added"], 0.0)


def _build_linear_2pl(y_t: torch.Tensor, n_units: int, n_items: int) -> pj.Model:
    """2PL with identity-bijector priors so that eta = a * theta - b is linear in u given theta."""
    m = pj.Model(n_units=n_units, name="linear_2pl_louis")
    m.param("a", pj.Normal(1.0, 1.0), shape=(n_items,))
    m.param("b", pj.Normal(0.0, 1.5), shape=(n_items,))
    m.latent("theta", pj.Normal(0.0, 1.0))

    @m.predictor(family="bernoulli_logit", y=y_t)
    def eta_2pl(params, latent):
        return params["a"] * latent["theta"].unsqueeze(-1) - params["b"]

    return m


def _neg_marginal_ll_hessian(m: pj.Model, fr: dict, u_hat: np.ndarray) -> np.ndarray:
    """Exact autograd Hessian of the frozen-node marginal negative log-likelihood (no prior)."""
    lj_of_u = fr["lj_of_u"]

    def neg_ll(u_v: torch.Tensor) -> torch.Tensor:
        return -torch.logsumexp(lj_of_u(u_v), dim=1).sum()

    H = torch.autograd.functional.hessian(neg_ll, torch.as_tensor(u_hat, dtype=torch.float64)).numpy()
    return 0.5 * (H + H.T)


class TestLouisGGNAndFisherMC(unittest.TestCase):
    N, J, N_GH = 200, 6, 11

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(31)
        th = rng.normal(0.0, 1.0, size=cls.N)
        a_true = np.linspace(0.8, 1.6, cls.J)
        b_true = np.linspace(-1.0, 1.0, cls.J)
        p_true = 1.0 / (1.0 + np.exp(-(th[:, None] * a_true[None, :] - b_true[None, :])))
        cls.y_np = rng.binomial(1, p_true).astype(np.float64)
        cls.m = _build_linear_2pl(torch.as_tensor(cls.y_np), cls.N, cls.J)
        cls.res = cls.m.fit(method="cvb", curvature="ggn", n_gh=cls.N_GH, S_draws=50, seed=1)
        cls.u_hat = cls.res.diagnostics["u_hat"]
        cls.parts = cls.m.curvature_parts(cls.u_hat, n_gh=cls.N_GH, fisher_mc_draws=32, seed=3)

    def test_5a_louis_identity_2pl_equals_observed_hessian(self) -> None:
        """2PL (canonical link, linear in u given theta): H_comp - I_miss == exact observed marginal Hessian."""
        H_obs = _neg_marginal_ll_hessian(self.m, self.parts["frozen"], self.u_hat)
        H_louis = self.parts["H_comp"] - self.parts["I_miss"]
        rel = float(np.max(np.abs(H_louis - H_obs)) / np.max(np.abs(H_obs)))
        print(f"\n  [Louis identity 2PL] relative max |H_comp - I_miss - H_obs| = {rel:.3e}")
        self.assertLess(rel, 1e-6)

    def test_5b_imiss_psd_and_auto_gamma_one(self) -> None:
        """I_miss is PSD; auto gamma = 1 when the observed marginal Hessian is PD; fit() records diagnostics."""
        I_miss = self.parts["I_miss"]
        scale = float(np.max(np.abs(I_miss)))
        self.assertGreaterEqual(float(np.linalg.eigvalsh(I_miss)[0]), -1e-10 * scale)
        H_obs = _neg_marginal_ll_hessian(self.m, self.parts["frozen"], self.u_hat)
        self.assertGreater(float(np.linalg.eigvalsh(H_obs)[0]), 0.0)
        self.assertGreaterEqual(self.parts["louis_gamma"], 1.0 - 1e-6)
        self.assertEqual(self.parts["louis_whiten"], "H_comp")

        res_l = self.m.fit(method="cvb", curvature="louis_ggn", n_gh=self.N_GH, S_draws=50, seed=1)
        d = res_l.diagnostics
        self.assertEqual(d["curvature"], "louis_ggn")
        self.assertGreaterEqual(d["louis_gamma"], 1.0 - 1e-6)
        self.assertTrue(0.0 < d["imiss_trace_ratio"] < 1.0)
        self.assertGreater(d["min_eig_raw"], 0.0)
        self.assertEqual(d["damping_added"], 0.0)
        self.assertTrue(math.isfinite(res_l.log_evidence))

    def test_5c_neural_irt_louis_residual_curvature(self) -> None:
        """Neural MLP IRT: H_comp - I_miss - H_obs == R (network residual curvature); auto gamma in (0, 1], PD."""
        torch.manual_seed(5)
        rng = np.random.default_rng(5)
        N, J = 150, 5
        th = rng.normal(0.0, 1.0, size=N)
        p_true = 1.0 / (1.0 + np.exp(-(1.4 * np.tanh(th[:, None]) * np.linspace(0.8, 1.5, J) - np.linspace(-0.7, 0.7, J))))
        y_t = torch.as_tensor(rng.binomial(1, p_true).astype(np.float64))
        net = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, J))
        m = pj.Model(n_units=N, name="mlp_irt_louis")
        m.latent("theta", pj.Normal(0.0, 1.0))
        m.add_module("net", net, prior_sd=1.0)

        @m.predictor(family="bernoulli_logit", y=y_t)
        def eta_fn(params, latent, modules):
            return modules["net"](latent["theta"].unsqueeze(-1))

        res = m.fit(method="cvb", curvature="ggn", n_gh=9, S_draws=50, seed=1)
        u_hat = res.diagnostics["u_hat"]
        parts = m.curvature_parts(u_hat, n_gh=9)
        fr = parts["frozen"]
        H_obs = _neg_marginal_ll_hessian(m, fr, u_hat)

        # Independent residual curvature R = sum_i sum_q r_iq sum_j (y_ij - p_iqj) d^2 eta_iqj / du^2
        h0 = torch.zeros(0, dtype=torch.float64)
        dev = torch.device("cpu")
        u_t = torch.as_tensor(u_hat, dtype=torch.float64)

        def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
            p_v, m_v, _, _ = m._unpack_env(u_v, h0, dev)
            return m._call_pred(p_v, fr["latents_of"](p_v), m_v)  # [N, Q, J]

        with torch.no_grad():
            p_hat = torch.sigmoid(eta_of_u(u_t))
            coef = fr["r_w"].unsqueeze(-1) * (y_t.unsqueeze(1) - p_hat)
        R = torch.autograd.functional.hessian(lambda uv: (coef * eta_of_u(uv)).sum(), u_t).numpy()
        R = 0.5 * (R + R.T)
        lhs = parts["H_comp"] - parts["I_miss"] - H_obs
        rel = float(np.max(np.abs(lhs - R)) / np.max(np.abs(H_obs)))
        print(f"\n  [Louis identity MLP] relative max |H_comp - I_miss - H_obs - R| = {rel:.3e}, max|R|/max|H_obs| = "
              f"{float(np.max(np.abs(R)) / np.max(np.abs(H_obs))):.3e}")
        self.assertLess(rel, 1e-6)

        res_l = m.fit(method="cvb", curvature="louis_ggn", n_gh=9, S_draws=50, seed=1)
        gam = res_l.diagnostics["louis_gamma"]
        self.assertTrue(0.0 < gam <= 1.0)
        self.assertGreater(res_l.diagnostics["min_eig_raw"], 0.0)
        self.assertEqual(res_l.diagnostics["damping_added"], 0.0)

    def test_5d_fisher_mc_psd_and_close_to_exact_expected_fisher(self) -> None:
        """MC expected marginal Fisher is PSD and within 15% (Frobenius) of the exact 2^J-enumeration Fisher."""
        I_mc = self.parts["I_mc"]
        self.assertGreaterEqual(float(np.linalg.eigvalsh(I_mc)[0]), -1e-10 * float(np.max(np.abs(I_mc))))

        patterns = np.array(list(itertools.product([0.0, 1.0], repeat=self.J)), dtype=np.float64)
        m_pat = _build_linear_2pl(torch.as_tensor(patterns), patterns.shape[0], self.J)
        pp = m_pat.curvature_parts(self.u_hat, n_gh=self.N_GH)
        with torch.no_grad():
            log_p = torch.logsumexp(pp["frozen"]["lj_of_u"](torch.as_tensor(self.u_hat)), dim=1).numpy()
        p_pat = np.exp(log_p)
        self.assertAlmostEqual(float(p_pat.sum()), 1.0, places=6)
        G = pp["scores"]
        I_exact = self.N * (G.T * p_pat[None, :]) @ G
        rel = float(np.linalg.norm(I_mc - I_exact) / np.linalg.norm(I_exact))
        print(f"\n  [Fisher MC] relative Frobenius |I_mc - I_exact| / |I_exact| = {rel:.3f}")
        self.assertLess(rel, 0.15)

        res_f = self.m.fit(method="cvb", curvature="fisher_mc", fisher_mc_draws=8, n_gh=self.N_GH, S_draws=50, seed=1)
        self.assertEqual(res_f.diagnostics["curvature"], "fisher_mc")
        self.assertGreater(res_f.diagnostics["min_eig_raw"], 0.0)
        self.assertTrue(math.isfinite(res_f.log_evidence))


def _build_sparse_grouped_2pl(seed: int = 77) -> tuple[pj.Model, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Build a 4-group banded-prior 2PL model with person-specific covariates:
      - G = 4 disjoint groups of examinees, J = 4 items per group (q_u = 32: a[4,4] + b[4,4])
      - Banded RW1 prior linking b[g, :] with b[g-1, :] so full posterior Hessian is block-tridiagonal
      - Exact sparse structure with n_colors << q_u
    """
    rng = np.random.default_rng(seed)
    G, J, n_per_g = 4, 4, 24
    N = G * n_per_g
    grp_np = np.repeat(np.arange(G), n_per_g)
    th_true = rng.normal(0.0, 1.0, size=N)
    x_cov = rng.normal(0.0, 0.4, size=(N, 1))
    a_true = rng.uniform(0.9, 1.5, size=(G, J))
    b_true = np.linspace(-0.8, 0.8, J)[None, :] + np.linspace(-0.3, 0.3, G)[:, None]
    eta_true = a_true[grp_np] * (th_true[:, None] + x_cov) - b_true[grp_np]
    y_np = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta_true))).astype(np.float64)

    grp_t = torch.as_tensor(grp_np, dtype=torch.long)
    x_t = torch.as_tensor(x_cov, dtype=torch.float64)
    y_t = torch.as_tensor(y_np, dtype=torch.float64)

    m = pj.Model(n_units=N, name="sparse_grouped_2pl")
    m.param("a", pj.Normal(1.0, 1.0), shape=(G, J))
    m.param("b", pj.Normal(0.0, 1.5), shape=(G, J))
    m.latent("theta", pj.Normal(0.0, 1.0))

    @m.log_prior
    def rw_prior(params):
        diff = params["b"][1:] - params["b"][:-1]
        return -0.5 * (diff ** 2).sum() / (0.8 ** 2)

    @m.predictor(family="bernoulli_logit", y=y_t)
    def eta_fn(params, latent):
        # a[grp_t]: [N, J], b[grp_t]: [N, J], theta: [N, Q] -> eta: [N, Q, J]
        th_shift = latent["theta"].unsqueeze(-1) + x_t.unsqueeze(1)
        return params["a"][grp_t].unsqueeze(1) * th_shift - params["b"][grp_t].unsqueeze(1)

    return m, y_np, grp_np, x_t


class TestChunkedSparseCurvatureAndPredictLinearized(unittest.TestCase):
    def test_6a_chunked_vs_unchunked_louis_ggn_and_fisher_mc(self) -> None:
        """Chunked (unit_chunk_size=17) vs unchunked (10000) Louis-GGN and Fisher MC match to < 1e-12."""
        m, _, _, _ = _build_sparse_grouped_2pl(seed=77)
        res_full = m.fit(method="cvb", curvature="louis_ggn", n_gh=7, S_draws=40, unit_chunk_size=10000, sparse=False, seed=1)
        res_chk = m.fit(method="cvb", curvature="louis_ggn", n_gh=7, S_draws=40, unit_chunk_size=17, sparse=False, seed=1)
        self.assertAlmostEqual(res_full.log_evidence, res_chk.log_evidence, places=10)

        u_hat = res_full.diagnostics["u_hat"]
        p_full = m.curvature_parts(u_hat, n_gh=7, fisher_mc_draws=6, seed=5, unit_chunk_size=10000)
        p_chk = m.curvature_parts(u_hat, n_gh=7, fisher_mc_draws=6, seed=5, unit_chunk_size=17)

        for key in ("H_comp", "I_miss", "scores", "I_mc"):
            diff = float(np.max(np.abs(p_full[key] - p_chk[key])))
            self.assertLess(diff, 1e-12, f"Chunked vs unchunked mismatch on {key}: {diff:.3e}")

    def test_6b_sparse_louis_ggn_vs_dense_exact_match(self) -> None:
        """Matrix-free colored sparse Louis-GGN matches dense Louis-GGN to < 1e-10 on all sparse entries."""
        m, _, _, _ = _build_sparse_grouped_2pl(seed=88)
        res_dn = m.fit(method="cvb", curvature="louis_ggn", n_gh=7, S_draws=40, sparse=False, seed=1)
        res_sp = m.fit(method="cvb", curvature="louis_ggn", n_gh=7, S_draws=40, sparse=True, seed=1)

        self.assertFalse(res_dn.diagnostics["sparse_used"])
        self.assertTrue(res_sp.diagnostics["sparse_used"])
        self.assertLess(res_sp.diagnostics["n_colors"], m.q_u)
        self.assertEqual(res_sp.diagnostics["curvature_used"], "louis_ggn")
        self.assertEqual(res_sp.diagnostics["curvature_detail"], "sparse_louis_ggn")

        # Direct matrix comparison at identical u_hat
        u_hat = res_dn.diagnostics["u_hat"]
        h0 = np.zeros(0, dtype=np.float64)
        dev = torch.device("cpu")
        Z_t, lw_adj_t = m._gh_tensors(7, dev)
        rows, cols, colors = m._probe_sparsity(u_hat, h0, Z_t, lw_adj_t, dev)
        self.assertLess(len(colors), m.q_u)

        parts = m.curvature_parts(u_hat, n_gh=7)
        H_dense = parts["H_comp"] - parts["I_miss"] + parts["H_prior"]
        H_dense = 0.5 * (H_dense + H_dense.T)
        H_sp, info_sp = m._sparse_louis_ggn(u_hat, h0, parts["frozen"], rows, cols, colors, gamma=1.0, include_prior=True)

        H_sp_arr = H_sp.toarray()
        entry_err = float(np.max(np.abs(H_sp_arr[rows, cols] - H_dense[rows, cols])))
        full_err = float(np.max(np.abs(H_sp_arr - H_dense)))
        print(f"\n  [Sparse Louis-GGN] q_u={m.q_u}, n_colors={len(colors)}, entry_err={entry_err:.3e}, full_err={full_err:.3e}")
        self.assertLess(entry_err, 1e-10)
        self.assertLess(full_err, 1e-10)
        self.assertAlmostEqual(info_sp["imiss_trace_ratio"], parts["imiss_trace_ratio"], places=10)

        # FitResult log_evidence & cov_u match dense
        self.assertAlmostEqual(res_sp.log_evidence, res_dn.log_evidence, places=10)
        cov_err = float(np.max(np.abs(res_sp.diagnostics["cov_u"] - res_dn.diagnostics["cov_u"])))
        self.assertLess(cov_err, 1e-10)

        # predict_linearized via sparse banded RCM solve matches dense cov_u to < 1e-10
        th_grid = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
        pred_dn = m.predict_linearized(res_dn, lambda p: p["a"][0].unsqueeze(0) * th_grid.unsqueeze(-1) - p["b"][0])
        pred_sp = m.predict_linearized(res_sp, lambda p: p["a"][0].unsqueeze(0) * th_grid.unsqueeze(-1) - p["b"][0])
        self.assertLess(float(np.max(np.abs(pred_sp["eta_sd"] - pred_dn["eta_sd"]))), 1e-10)
        self.assertLess(float(np.max(np.abs(pred_sp["prob_mean"] - pred_dn["prob_mean"]))), 1e-10)

    def test_6c_sparse_fisher_mc_vs_dense_exact_match(self) -> None:
        """Edge-accumulated sparse Fisher MC matches dense Fisher MC to < 1e-11 on all sparse entries."""
        m, _, _, _ = _build_sparse_grouped_2pl(seed=99)
        res_dn = m.fit(method="cvb", curvature="fisher_mc", fisher_mc_draws=6, n_gh=7, S_draws=40, sparse=False, seed=11)
        res_sp = m.fit(method="cvb", curvature="fisher_mc", fisher_mc_draws=6, n_gh=7, S_draws=40, sparse=True, seed=11)

        self.assertFalse(res_dn.diagnostics["sparse_used"])
        self.assertTrue(res_sp.diagnostics["sparse_used"])
        self.assertEqual(res_sp.diagnostics["curvature_detail"], "sparse_fisher_mc")

        u_hat = res_dn.diagnostics["u_hat"]
        h0 = np.zeros(0, dtype=np.float64)
        dev = torch.device("cpu")
        Z_t, lw_adj_t = m._gh_tensors(7, dev)
        rows, cols, colors = m._probe_sparsity(u_hat, h0, Z_t, lw_adj_t, dev)

        parts = m.curvature_parts(u_hat, n_gh=7, fisher_mc_draws=6, seed=11)
        I_mc_dense = parts["I_mc"]
        H_dense = I_mc_dense + parts["H_prior"]
        I_mc_sp = m._sparse_fisher_mc(
            u_hat, h0, parts["frozen"], rows, cols,
            fisher_mc_draws=6, seed=11, unit_chunk_size=19, colors=colors, include_prior=False,
        )
        H_sp = m._sparse_fisher_mc(
            u_hat, h0, parts["frozen"], rows, cols,
            fisher_mc_draws=6, seed=11, unit_chunk_size=19, colors=colors, include_prior=True,
        )
        i_err = float(np.max(np.abs(I_mc_sp.toarray()[rows, cols] - I_mc_dense[rows, cols])))
        h_err = float(np.max(np.abs(H_sp.toarray()[rows, cols] - H_dense[rows, cols])))
        print(f"\n  [Sparse Fisher MC] q_u={m.q_u}, entry_err(I_mc)={i_err:.3e}, entry_err(I_mc+H_p)={h_err:.3e}")
        self.assertLess(i_err, 1e-11)
        self.assertLess(h_err, 1e-11)
        self.assertAlmostEqual(res_sp.log_evidence, res_dn.log_evidence, places=10)

    def test_6d_predict_linearized_bernoulli_and_normal(self) -> None:
        """Model.predict_linearized() matches exact MacKay probit (bernoulli_logit) and analytical variance (normal)."""
        rng = np.random.default_rng(123)
        N, P = 100, 3
        X = np.column_stack([np.ones(N), rng.normal(size=(N, P - 1))])
        beta_true = np.array([-0.4, 1.1, -0.8])
        y_bin = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ beta_true)))).astype(np.float64)
        X_t = torch.as_tensor(X, dtype=torch.float64)
        X_new = np.array([[1.0, -1.5, 0.5], [1.0, 0.0, 0.0], [1.0, 1.8, -1.2]], dtype=np.float64)
        X_new_t = torch.as_tensor(X_new, dtype=torch.float64)

        # 1. Bernoulli-logit
        m_bin = pj.Model(n_units=N, name="linpred_bin")
        m_bin.param("beta", pj.Normal(0.0, 2.0), shape=(P,))

        @m_bin.predictor(family="bernoulli_logit", y=y_bin)
        def eta_bin(params):
            return X_t @ params["beta"]

        res_b = m_bin.fit(method="cvb", curvature="louis_ggn", S_draws=100, seed=1)
        pred_b = m_bin.predict_linearized(res_b, lambda p: X_new_t @ p["beta"], family="bernoulli_logit", level=0.95)
        for k in ("eta_mean", "eta_sd", "eta_lower", "eta_upper", "prob_mean", "prob_lower", "prob_upper"):
            self.assertIn(k, pred_b)
            self.assertEqual(pred_b[k].shape, (3,))

        cov_u = res_b.diagnostics["cov_u"]
        u_hat = res_b.diagnostics["u_hat"]
        p_ref = pj.linearized_probit_prob(X_new @ u_hat, X_new, cov_u)
        np.testing.assert_allclose(pred_b["prob_mean"], p_ref, atol=1e-12)
        self.assertTrue(np.all(pred_b["prob_lower"] < pred_b["prob_mean"]))
        self.assertTrue(np.all(pred_b["prob_mean"] < pred_b["prob_upper"]))

        # Verify triangular-solve path (cov_u=None) matches dense cov_u path to < 1e-12
        res_b_nocov = pj.FitResult(
            par_names=res_b.par_names, estimate=res_b.estimate, sd=res_b.sd, vcov=res_b.vcov,
            draws=res_b.draws, log_evidence=res_b.log_evidence, converged=res_b.converged,
            unit_mean=res_b.unit_mean, unit_sd=res_b.unit_sd,
            diagnostics={**res_b.diagnostics, "cov_u": None},
        )
        pred_b_tri = m_bin.predict_linearized(res_b_nocov, lambda p: X_new_t @ p["beta"], family="bernoulli_logit", level=0.95)
        np.testing.assert_allclose(pred_b_tri["eta_sd"], pred_b["eta_sd"], atol=1e-12)
        np.testing.assert_allclose(pred_b_tri["prob_mean"], pred_b["prob_mean"], atol=1e-12)

        # 2. Normal family
        sigma_true = 0.5
        y_norm = X @ beta_true + rng.normal(0.0, sigma_true, size=N)
        m_norm = pj.Model(n_units=N, name="linpred_norm")
        m_norm.param("beta", pj.Normal(0.0, 2.0), shape=(P,))

        @m_norm.predictor(family="normal", y=y_norm, sigma=sigma_true)
        def eta_norm(params):
            return X_t @ params["beta"]

        res_n = m_norm.fit(method="cvb", curvature="hessian", S_draws=100, seed=1)
        pred_n = m_norm.predict_linearized(res_n, lambda p: X_new_t @ p["beta"], family="normal", level=0.90)
        self.assertNotIn("prob_mean", pred_n)
        # Exact conjugate Gaussian posterior covariance: (X^T X / sigma^2 + I / 4)^{-1}
        prec_exact = (X.T @ X) / (sigma_true ** 2) + np.eye(P) / 4.0
        cov_exact = np.linalg.inv(prec_exact)
        sd_exact = np.sqrt(np.diag(X_new @ cov_exact @ X_new.T))
        np.testing.assert_allclose(pred_n["eta_sd"], sd_exact, atol=1e-6)
        z90 = float(1.6448536269514722)
        np.testing.assert_allclose(pred_n["eta_upper"] - pred_n["eta_mean"], z90 * pred_n["eta_sd"], atol=1e-10)

    def test_6e_curvature_auto_routing_and_explicit_louis_gamma(self) -> None:
        """curvature='auto' routes classical -> hessian, neural+@predictor -> louis_ggn, neural no-pred -> ggn."""
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        N, J = 120, 5
        th = rng.normal(0.0, 1.0, size=N)
        p_true = 1.0 / (1.0 + np.exp(-(1.3 * th[:, None] - np.linspace(-0.8, 0.8, J)[None, :])))
        y_t = torch.as_tensor(rng.binomial(1, p_true).astype(np.float64))

        # 1. Classical model (no nn.Module) -> hessian
        m_cls = _build_linear_2pl(y_t, N, J)
        r_cls = m_cls.fit(method="cvb", curvature="auto", n_gh=7, S_draws=40, seed=1)
        self.assertEqual(r_cls.diagnostics["curvature_requested"], "auto")
        self.assertEqual(r_cls.diagnostics["curvature_used"], "hessian")
        self.assertFalse(r_cls.diagnostics["fallback_to_fisher_mc"])

        # 2. Neural model WITH @predictor -> louis_ggn
        net1 = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, J))
        m_nn = pj.Model(n_units=N, name="auto_neural_pred")
        m_nn.latent("theta", pj.Normal(0.0, 1.0))
        m_nn.add_module("net", net1, prior_sd=1.0)

        @m_nn.predictor(family="bernoulli_logit", y=y_t)
        def eta_nn(params, latent, modules):
            return modules["net"](latent["theta"].unsqueeze(-1))

        r_nn = m_nn.fit(method="cvb", curvature="auto", n_gh=7, S_draws=40, seed=1)
        self.assertEqual(r_nn.diagnostics["curvature_requested"], "auto")
        self.assertEqual(r_nn.diagnostics["curvature_used"], "louis_ggn")
        self.assertFalse(r_nn.diagnostics["fallback_to_fisher_mc"])
        self.assertIsNotNone(r_nn.diagnostics["louis_gamma"])
        self.assertIsNotNone(r_nn.diagnostics["imiss_trace_ratio"])

        # Explicit louis_gamma=0.8 is honored without overriding to fisher_mc
        r_gam = m_nn.fit(method="cvb", curvature="louis_ggn", louis_gamma=0.8, n_gh=7, S_draws=40, seed=1)
        self.assertEqual(r_gam.diagnostics["curvature_used"], "louis_ggn")
        self.assertAlmostEqual(r_gam.diagnostics["louis_gamma"], 0.8, places=12)
        self.assertFalse(r_gam.diagnostics["fallback_to_fisher_mc"])

        # 3. Neural model WITHOUT @predictor -> Marginal Score GGN fallback
        net2 = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, J))
        m_nopred = pj.Model(n_units=N, name="auto_neural_nopred")
        m_nopred.latent("theta", pj.Normal(0.0, 1.0))
        m_nopred.add_module("net", net2, prior_sd=1.0)

        @m_nopred.log_likelihood
        def ll_nopred(params, latent, modules):
            eta = modules["net"](latent["theta"].unsqueeze(-1))
            return pj.bernoulli_logit_loglik(y_t.unsqueeze(1), eta).sum(dim=-1)

        r_np = m_nopred.fit(method="cvb", curvature="auto", n_gh=7, S_draws=40, seed=1)
        self.assertEqual(r_np.diagnostics["curvature_requested"], "auto")
        self.assertEqual(r_np.diagnostics["curvature_used"], "ggn")
        self.assertEqual(r_np.diagnostics["curvature_detail"], "marginal_score_ggn")

    def test_6f_discrete_latent_sparse_louis_and_auto_fallback(self) -> None:
        """Sparse Louis-GGN matches dense on discrete-latent models with shared eta & class-prior Fisher."""
        rng = np.random.default_rng(2027)
        N, J, K = 160, 6, 2
        states_np = np.array(list(itertools.product([0.0, 1.0], repeat=K)), dtype=np.float64)
        C = states_np.shape[0]
        Q = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, 1]], dtype=np.float64)
        cls = rng.choice(C, size=N, p=[0.25, 0.25, 0.25, 0.25])
        alpha = states_np[cls]
        conj = (alpha @ Q.T >= Q.sum(axis=1)[None, :] - 1e-8).astype(np.float64)
        y_np = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-1.4 + 2.8 * conj)))).astype(np.float64)
        y_t = torch.as_tensor(y_np, dtype=torch.float64)
        Q_t = torch.as_tensor(Q, dtype=torch.float64)
        req_t = torch.as_tensor(Q.sum(axis=1), dtype=torch.float64)

        m = pj.Model(n_units=N, name="disc_sparse_louis")
        m.param("pi", pj.Dirichlet(torch.full((C,), 2.0, dtype=torch.float64)), shape=(C,))
        m.param("b0", pj.Normal(-1.0, 2.0), shape=(J,))
        m.param("delta", pj.Normal(2.0, 1.5), shape=(J,))
        m.discrete_latent("alpha", states_np, log_prior_fn=lambda p: torch.log(torch.clamp(p["pi"], min=1e-12)))

        @m.predictor(family="bernoulli_logit", y=y_t)
        def pred(params, latent):
            # Shared [1, C, J] predictor
            alpha_1 = latent["alpha"][:1]
            mastered = ((alpha_1 @ Q_t.T) >= (req_t - 1e-8)).to(torch.float64)
            return params["b0"] + params["delta"] * mastered

        res_dn = m.fit(method="cvb", curvature="louis_ggn", S_draws=40, sparse=False, seed=1)
        res_sp = m.fit(method="cvb", curvature="louis_ggn", S_draws=40, sparse=True, seed=1)
        u_hat = res_dn.diagnostics["u_hat"]
        h0 = np.zeros(0, dtype=np.float64)
        dev = torch.device("cpu")
        rows, cols, colors = m._probe_sparsity(u_hat, h0, None, None, dev)
        parts = m.curvature_parts(u_hat)
        H_dense = 0.5 * ((parts["H_comp"] - parts["I_miss"] + parts["H_prior"]) + (parts["H_comp"] - parts["I_miss"] + parts["H_prior"]).T)
        H_sp, _ = m._sparse_louis_ggn(u_hat, h0, parts["frozen"], rows, cols, colors, gamma=1.0, include_prior=True)
        err = float(np.max(np.abs(H_sp.toarray()[rows, cols] - H_dense[rows, cols])))
        self.assertLess(err, 1e-10)
        self.assertAlmostEqual(res_sp.log_evidence, res_dn.log_evidence, places=9)

        # Verify automatic fallback to fisher_mc when raw H_comp - I_miss + H_prior is not PD
        # (both dense and sparse modes, when louis_gamma=None)
        orig_louis_parts = m._louis_parts

        def non_pd_louis_parts(*args, **kwargs):
            p_out = orig_louis_parts(*args, **kwargs)
            p_out["I_miss"] = p_out["H_comp"] + p_out["H_prior"] + np.eye(m.q_u)
            return p_out

        with mock.patch.object(m, "_louis_parts", side_effect=non_pd_louis_parts):
            r_fb_dn = m.fit(method="cvb", curvature="louis_ggn", fisher_mc_draws=4, S_draws=30, sparse=False, seed=1)
        self.assertTrue(r_fb_dn.diagnostics["fallback_to_fisher_mc"])
        self.assertEqual(r_fb_dn.diagnostics["curvature_used"], "fisher_mc")
        self.assertEqual(r_fb_dn.diagnostics["curvature_detail"], "fisher_mc_fallback")

        orig_sparse_louis = m._sparse_louis_ggn

        def non_pd_sparse_louis(*args, **kwargs):
            H_s, info_s = orig_sparse_louis(*args, **kwargs)
            return (-H_s).tocsc(), info_s

        with mock.patch.object(m, "_sparse_louis_ggn", side_effect=non_pd_sparse_louis):
            r_fb_sp = m.fit(method="cvb", curvature="louis_ggn", fisher_mc_draws=4, S_draws=30, sparse=True, seed=1)
        self.assertTrue(r_fb_sp.diagnostics["fallback_to_fisher_mc"])
        self.assertEqual(r_fb_sp.diagnostics["curvature_used"], "fisher_mc")
        self.assertEqual(r_fb_sp.diagnostics["curvature_detail"], "sparse_fisher_mc_fallback")


if __name__ == "__main__":
    unittest.main()

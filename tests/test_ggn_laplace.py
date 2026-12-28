"""Unit tests for GGN-Laplace (Predictor-Space & Marginal Score), Linearized Probit, and Discrete Layer 1."""

from __future__ import annotations

import itertools
import math
import unittest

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


if __name__ == "__main__":
    unittest.main()

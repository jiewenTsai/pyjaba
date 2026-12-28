"""Unit tests for pyjaba.model: native pj.Model API, Priors, nn.Module via functional_call, cvb & gva."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

import pyjaba as pj


class TestNativeModel(unittest.TestCase):
    def test_all_prior_classes_log_prob(self) -> None:
        x_r = torch.tensor([0.2, -0.3], dtype=torch.float64)
        x_p = torch.tensor([0.5, 1.5], dtype=torch.float64)
        x_u = torch.tensor([0.3, 0.7], dtype=torch.float64)
        x_s = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        R = torch.tensor([[1.0, 0.3], [0.3, 1.0]], dtype=torch.float64)

        priors_and_x = [
            (pj.Normal(0.0, 1.0), x_r),
            (pj.LogNormal(0.0, 0.5), x_p),
            (pj.HalfNormal(1.0), x_p),
            (pj.HalfT(3.0, 1.0), x_p),
            (pj.StudentT(4.0, 0.0, 1.0), x_r),
            (pj.Gamma(2.0, 1.0), x_p),
            (pj.Exponential(1.0), x_p),
            (pj.Beta(2.0, 2.0), x_u),
            (pj.Uniform(-2.0, 2.0), x_r),
            (pj.Dirichlet(torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)), x_s),
            (pj.LKJCorr(2.0), R),
            (pj.InvWishart(5.0, torch.eye(2, dtype=torch.float64)), R),
        ]
        for pr, x in priors_and_x:
            lp = pr.log_prob(x)
            self.assertTrue(math.isfinite(float(lp.item())), f"{pr} produced non-finite log_prob")

    def test_linear_regression_with_layer3_hyper_cvb_and_gva(self) -> None:
        rng = np.random.default_rng(101)
        n = 150
        x = rng.normal(0.0, 1.0, size=n)
        true_b0, true_b1, true_sd = 1.2, -0.8, 0.4
        y = true_b0 + true_b1 * x + rng.normal(0.0, true_sd, size=n)

        x_t = torch.as_tensor(x, dtype=torch.float64)
        y_t = torch.as_tensor(y, dtype=torch.float64)

        m = pj.Model(n_units=0, name="linreg")
        m.hyper("sigma", pj.HalfNormal(1.0))
        m.param("b0", pj.Normal(0.0, 5.0))
        m.param("b1", pj.Normal(0.0, 5.0))

        @m.log_likelihood
        def ll(params):
            mu = params["b0"] + params["b1"] * x_t
            return pj.normal_loglik(y_t, mu, params["sigma"]).sum()

        chk = m.check()
        self.assertTrue(chk["ok"])
        self.assertIn("pyjaba.Model('linreg'", str(m))
        self.assertTrue(m.to_svg().startswith("<svg"))

        res_cvb = m.fit(method="cvb", outer_gh=5, S_draws=400, seed=1)
        self.assertTrue(res_cvb.converged)
        c = res_cvb.coef()
        self.assertAlmostEqual(c["b0"], true_b0, delta=0.15)
        self.assertAlmostEqual(c["b1"], true_b1, delta=0.15)
        self.assertAlmostEqual(c["sigma"], true_sd, delta=0.15)

        res_gva = m.fit(method="gva", K=8, steps=250, lr=0.05, S_draws=200, seed=1)
        self.assertTrue(res_gva.converged)
        self.assertAlmostEqual(res_gva.coef()["b1"], true_b1, delta=0.25)

    def test_add_module_nn_functional_call_cvb_and_gva(self) -> None:
        torch.manual_seed(9)
        rng = np.random.default_rng(9)
        N, J = 100, 6
        theta_true = rng.normal(0.0, 1.0, size=N)
        b_true = np.linspace(-0.8, 0.8, J)
        eta_true = 1.2 * theta_true[:, None] - b_true[None, :]
        y_mat = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta_true))).astype(np.float64)
        y_t = torch.as_tensor(y_mat, dtype=torch.float64)

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 3),
            torch.nn.Tanh(),
            torch.nn.Linear(3, J),
        )

        m = pj.Model(n_units=N, name="neural_irt_test")
        m.param("a", pj.LogNormal(0.0, 0.5), shape=(J,))
        m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
        m.latent("theta", pj.Normal(0.0, 1.0))
        m.add_module("net", net, prior_sd=0.5)

        @m.log_likelihood
        def ll(params, latent, modules):
            th = latent["theta"].unsqueeze(-1)
            eta = params["a"] * th + modules["net"](th) - params["b"]
            return pj.bernoulli_logit_loglik(y_t.unsqueeze(1), eta).sum(dim=-1)

        chk = m.check(n_gh=7)
        self.assertTrue(chk["ok"])
        self.assertGreater(chk["grad_norm_u"], 0.0)

        res_cvb = m.fit(method="cvb", n_gh=7, S_draws=200, seed=1)
        self.assertTrue(res_cvb.converged)
        self.assertTrue(np.isfinite(res_cvb.log_evidence))
        self.assertEqual(res_cvb.unit_mean.shape, (N, 1))
        self.assertGreater(abs(float(np.corrcoef(theta_true, res_cvb.unit_mean[:, 0])[0, 1])), 0.6)

        res_gva = m.fit(method="gva", K=8, steps=200, lr=0.04, S_draws=150, seed=1)
        self.assertTrue(res_gva.converged)
        self.assertEqual(res_gva.unit_mean.shape, (N, 1))
        self.assertGreater(abs(float(np.corrcoef(theta_true, res_gva.unit_mean[:, 0])[0, 1])), 0.55)


if __name__ == "__main__":
    unittest.main()

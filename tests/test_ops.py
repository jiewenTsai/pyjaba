"""Unit tests for pyjaba.ops: bijectors, priors, outcomes, GH grids, PSIS, LKJ stability, registries."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

import pyjaba as pj
from pyjaba.ops import (
    BIJECTOR_REGISTRY,
    OUTCOME_REGISTRY,
    PRIOR_REGISTRY,
    bernoulli_logit_loglik,
    biject_block,
    bijector_facts,
    bijector_of,
    corr_cholesky_from_unc,
    cov_cholesky_from_unc,
    gh_grid_nd,
    gh_rule_standard_normal,
    log_prior_block,
    normal_loglik,
    ordered_logistic_loglik,
    ordered_transform,
    outcome_loglik_safe,
    partial_credit_loglik,
    poisson_log_loglik,
    psis_smooth_log_weights,
    register_bijector,
    register_outcome,
    register_prior,
    reshape_fortran,
)


class TestOps(unittest.TestCase):
    def test_bijectors_and_negative_uniform_interval(self) -> None:
        u = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
        # Negative interval Uniform(-2, 2)
        p_args = [torch.tensor(-2.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)]
        blk = {"bijector": "interval", "fix_vals": None, "ordered_axis": None}
        nat, lj, aux, free_nat = biject_block(u, blk, (3,), p_args)
        self.assertIsNone(aux)
        self.assertIsNone(free_nat)
        self.assertTrue(bool(torch.all((nat > -2.0) & (nat < 2.0))))
        self.assertAlmostEqual(float(nat[1].item()), 0.0, places=12)
        # Check exact Jacobian via autograd
        jac_ad = torch.autograd.functional.jacobian(
            lambda x: biject_block(x, blk, (3,), p_args)[0], u.detach()
        )
        expected_lj = float(torch.slogdet(jac_ad)[1].item())
        self.assertAlmostEqual(float(lj.item()), expected_lj, places=10)

        # Log, logit, simplex, ordered
        for bij_name, shp, dim in [("log", (3,), 3), ("logit", (3,), 3), ("simplex", (4,), 3)]:
            x = torch.linspace(-0.8, 0.8, dim, dtype=torch.float64)
            n_val, lj_val, _, _ = biject_block(x, {"bijector": bij_name, "fix_vals": None, "ordered_axis": None}, shp, [])
            self.assertEqual(tuple(n_val.shape), shp)
            self.assertTrue(math.isfinite(float(lj_val.item())))
            if bij_name == "simplex":
                self.assertAlmostEqual(float(n_val.sum().item()), 1.0, places=12)

        # Ordered transform strictly increasing along axis 2
        x_ord = torch.tensor([[0.0, -0.5, 0.2], [1.0, 0.0, -1.0]], dtype=torch.float64)
        nat_ord, lj_ord = ordered_transform(x_ord, axis_1based=2)
        self.assertTrue(bool(torch.all(nat_ord[:, 1:] > nat_ord[:, :-1])))
        self.assertTrue(math.isfinite(float(lj_ord.item())))

    def test_elementwise_bijectors(self) -> None:
        u = torch.tensor([-40.0, -3.0, 0.0, 2.5, 40.0], dtype=torch.float64)
        lo, hi = torch.tensor(-1.0, dtype=torch.float64), torch.tensor(3.0, dtype=torch.float64)
        p, lj_p = torch.sigmoid(u), -F.softplus(-u) - F.softplus(u)
        for name, p_args, nat, lj in [
            ("identity", [], u, 0.0 * u), ("log", [], torch.exp(u), u), ("logit", [], p, lj_p),
            ("interval", [lo, hi], lo + (hi - lo) * p, math.log(4.0) + lj_p), ("interval", [], p, lj_p),
        ]:
            got = biject_block(u, {"bijector": name, "fix_vals": None, "ordered_axis": None}, (5,), p_args)
            self.assertTrue(torch.allclose(got[0], nat, rtol=1e-14, atol=0.0), name)
            self.assertAlmostEqual(float(got[1]), float(lj.sum()), places=12)
            self.assertTrue(bijector_facts(name)[1])
        self.assertFalse(bijector_facts("simplex")[1])

    def test_a_bijector_states_its_size(self) -> None:
        for name, shp, n in [("log", (2, 4), 8), ("simplex", (4,), 3), ("simplex", (2, 4), 6), ("corr", (3, 3), 3), ("cov", (3, 3), 6)]:
            self.assertEqual(bijector_facts(name)[0](shp), n)
            nat = biject_block(torch.zeros(n, dtype=torch.float64), {"bijector": name}, shp, [])[0]  # it takes that many
            self.assertEqual(tuple(nat.shape), shp)
        with self.assertRaisesRegex(ValueError, r'@register_bijector\("softplus"\)'):
            bijector_of("softplus")

    def test_lkj_corr_extreme_stability(self) -> None:
        # Extreme |u| = 50 must remain completely finite in value AND gradient!
        u_ext = torch.tensor([50.0, -50.0, 50.0], dtype=torch.float64, requires_grad=True)
        R, L, log_jac = corr_cholesky_from_unc(u_ext, D=3)
        self.assertTrue(bool(torch.isfinite(R).all()))
        self.assertTrue(bool(torch.isfinite(L).all()))
        self.assertTrue(bool(torch.isfinite(log_jac)))
        lp = log_prior_block(R, log_jac, "lkj_corr", [torch.tensor(2.0, dtype=torch.float64)], aux_chol=L)
        self.assertTrue(bool(torch.isfinite(lp)))
        grad = torch.autograd.grad(lp, u_ext)[0]
        self.assertTrue(bool(torch.isfinite(grad).all()))

        # Covariance Cholesky bijector + InvWishart prior
        u_cov = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
        Phi, Lc, lj_c = cov_cholesky_from_unc(u_cov, D=2)
        lp_iw = log_prior_block(
            Phi, lj_c, "inv_wishart",
            [torch.tensor(5.0, dtype=torch.float64), torch.eye(2, dtype=torch.float64)],
            aux_chol=Lc,
        )
        self.assertTrue(bool(torch.isfinite(lp_iw)))

    def test_priors_and_outcomes(self) -> None:
        zero_lj = torch.tensor(0.0, dtype=torch.float64)
        x_pos = torch.tensor([0.5, 1.5], dtype=torch.float64)
        x_unit = torch.tensor([0.2, 0.8], dtype=torch.float64)
        t = lambda v: torch.tensor(v, dtype=torch.float64)

        for dist, x, args in [
            ("normal", x_pos, [t(0.0), t(1.0)]),
            ("lognormal", x_pos, [t(0.0), t(0.5)]),
            ("half_normal", x_pos, [t(1.0)]),
            ("half_t", x_pos, [t(3.0), t(1.0)]),
            ("gamma", x_pos, [t(2.0), t(1.0)]),
            ("exponential", x_pos, [t(1.5)]),
            ("beta", x_unit, [t(2.0), t(3.0)]),
            ("uniform", x_unit, [t(-2.0), t(2.0)]),
            ("student_t", x_pos, [t(4.0), t(0.0), t(1.0)]),
        ]:
            val = log_prior_block(x, zero_lj, dist, args)
            self.assertTrue(math.isfinite(float(val.item())), f"Prior {dist} non-finite")

        # Outcomes
        y_bin = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
        eta = torch.tensor([-0.5, 0.3, 1.2], dtype=torch.float64)
        mask = torch.tensor([True, True, True])
        ll_b = outcome_loglik_safe(y_bin, eta, mask, "bernoulli", "logit", {})
        self.assertTrue(torch.allclose(ll_b, bernoulli_logit_loglik(y_bin, eta)))

        ll_n = outcome_loglik_safe(y_bin, eta, mask, "normal", "identity", {"sd": torch.ones_like(eta)})
        self.assertTrue(torch.allclose(ll_n, normal_loglik(y_bin, eta, torch.ones_like(eta))))

        ll_p = outcome_loglik_safe(y_bin, eta, mask, "poisson", "log", {})
        self.assertTrue(torch.allclose(ll_p, poisson_log_loglik(y_bin, eta)))

        y_ord = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        cuts = torch.tensor([-0.7, 0.7], dtype=torch.float64)
        ll_ol = ordered_logistic_loglik(y_ord, eta, cuts)
        ll_pc = partial_credit_loglik(y_ord, eta, cuts)
        self.assertTrue(bool(torch.isfinite(ll_ol).all() and torch.isfinite(ll_pc).all()))

    def test_gh_grids_and_psis(self) -> None:
        z1, lw1 = gh_rule_standard_normal(11)
        w1 = np.exp(lw1)
        self.assertAlmostEqual(float(np.sum(w1)), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(w1 * z1)), 0.0, places=12)
        self.assertAlmostEqual(float(np.sum(w1 * z1 ** 2)), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(w1 * z1 ** 4)), 3.0, places=11)

        Z2, lw2 = gh_grid_nd(2, 5)
        self.assertEqual(Z2.shape, (25, 2))
        self.assertAlmostEqual(float(np.sum(np.exp(lw2))), 1.0, places=12)

        # PSIS on well-behaved importance ratios: target N(0.3, 0.8^2), proposal N(0, 1)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=1000)
        log_p = -0.5 * ((x - 0.3) / 0.8) ** 2 - math.log(0.8)
        log_q = -0.5 * x ** 2
        w, k_hat, log_z = psis_smooth_log_weights(log_p - log_q)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
        self.assertLess(k_hat, 0.5)
        self.assertAlmostEqual(log_z, 0.0, delta=0.06)

    def test_registry_extensibility(self) -> None:
        try:
            @register_bijector("_test_softplus")
            def _bij_sp(unc, shp, p_args):
                return reshape_fortran(F.softplus(unc), shp), (-F.softplus(-unc)).sum(), None

            @register_prior("_test_laplace")
            def _pr_lap(x, nat, log_jac, args, aux_chol):
                sc = args[0]
                return (-torch.log(2.0 * sc) - torch.abs(x) / sc).sum() + log_jac

            @register_outcome("_test_gauss")
            def _out_g(y, eta, valid_mask, link, extra):
                return -0.5 * (y - eta) ** 2

            u = torch.tensor([0.5, -0.5], dtype=torch.float64)
            nat, lj, _, _ = biject_block(u, {"bijector": "_test_softplus", "fix_vals": None, "ordered_axis": None}, (2,), [])
            self.assertTrue(bool(torch.all(nat > 0.0)))
            lp = log_prior_block(nat, lj, "_test_laplace", [torch.tensor(1.0, dtype=torch.float64)])
            self.assertTrue(math.isfinite(float(lp.item())))
            ll = outcome_loglik_safe(
                torch.tensor([1.0, 2.0], dtype=torch.float64),
                torch.tensor([1.0, 1.5], dtype=torch.float64),
                torch.tensor([True, True]),
                "_test_gauss", "identity", {},
            )
            self.assertAlmostEqual(float(ll.sum().item()), -0.125, places=12)
        finally:
            BIJECTOR_REGISTRY.pop("_test_softplus", None)
            PRIOR_REGISTRY.pop("_test_laplace", None)
            OUTCOME_REGISTRY.pop("_test_gauss", None)

    def test_shared_layer3_outer_aghq_and_psis(self) -> None:
        from pyjaba.solvers_cvb import integrate_h

        # Exact 2D Gaussian log-posterior: log p(h) = -0.5 * (h - mu)^T P (h - mu) + const
        mu_true = np.array([0.4, -0.7], dtype=np.float64)
        P_true = np.array([[4.0, 0.8], [0.8, 2.5]], dtype=np.float64)
        c_true = -3.2
        sign, ldP = np.linalg.slogdet(P_true)
        self.assertEqual(sign, 1.0)
        log_ev_exact = c_true + 0.5 * (2.0 * math.log(2.0 * math.pi) - float(ldP))

        def neg_lp(h: np.ndarray) -> float:
            d = h - mu_true
            return float(0.5 * (d @ P_true @ d) - c_true)

        def eval_node(h: np.ndarray, maxit: int):
            return -neg_lp(h), h * 0.5, 0.2, True

        def evaluate(h, max_iter):
            value, u, sd, ok = eval_node(h, max_iter)
            return value, u, np.eye(len(u)) / sd, ok

        for method, points, tol in (("aghq", 25, 1e-10), ("psis", 200, 0.05)):
            draws_u, draws_h, log_ev, info = integrate_h(
                evaluate, mu_true, P_true, -neg_lp(mu_true), method, n_points=5, outer_draws=200, k_stop=0.7, draws=4000, rng=np.random.default_rng(11),
            )
            self.assertEqual((info["outer_method"], info["outer_nodes"], info["inner_failures"]), (method, points, 0))
            self.assertAlmostEqual(log_ev, log_ev_exact, delta=tol)
            np.testing.assert_allclose(draws_h.mean(axis=0), mu_true, atol=0.05)
            self.assertEqual(draws_u.shape, (4000, 2))
        self.assertLess(info["pareto_k_h"], 0.5)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for pyjaba.dsl: parser, JabaDSLError, visualization, 2PL/GRM/GLMM/LCA fitting & custom solver."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import pyjaba as pj
from pyjaba import FitResult, JabaDSLError, SOLVER_REGISTRY, register_solver


class TestDSLAndGraph(unittest.TestCase):
    def _make_2pl_data(self, N: int = 120, J: int = 6, seed: int = 11):
        rng = np.random.default_rng(seed)
        a_true = np.exp(rng.normal(0.1, 0.25, size=J))
        b_true = np.linspace(-1.0, 1.0, J)
        th_true = rng.normal(0.0, 1.0, size=N)
        person = np.repeat(np.arange(1, N + 1, dtype=np.int64), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int64), N)
        eta = a_true[item - 1] * (th_true[person - 1] - b_true[item - 1])
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
        return {"N": N, "J": J, "person": person, "item": item, "y": y}, a_true, b_true, th_true

    def test_dsl_errors_line_col_and_suggestions(self) -> None:
        data = {"N": 10, "y": np.zeros(10)}

        # Misspelled distribution name -> suggests 'normal'
        bad_dist = "mu ~ norml(0, 1)\ny ~ normal(mu, 1)"
        with self.assertRaises(JabaDSLError) as ctx:
            pj.graph(bad_dist, data)
        err_msg = str(ctx.exception)
        self.assertIn("line 1", err_msg)
        self.assertIn("^", err_msg)
        self.assertIn("normal", err_msg)

        # Misspelled variable name -> suggests 'beta0'
        bad_var = "beta0 ~ normal(0, 1)\ny ~ normal(bta0, 1)"
        with self.assertRaises(JabaDSLError) as ctx2:
            pj.graph(bad_var, data)
        self.assertIn("line 2", str(ctx2.exception))
        self.assertIn("beta0", str(ctx2.exception))

        # Syntax error using '=' instead of '<-'
        bad_syntax = "eta = 1 + 2\ny ~ normal(eta, 1)"
        with self.assertRaises(JabaDSLError) as ctx3:
            pj.graph(bad_syntax, data)
        self.assertIn("<-", str(ctx3.exception))

    def test_check_summary_mermaid_dot_svg_and_2pl_fit(self) -> None:
        data, a_true, b_true, th_true = self._make_2pl_data(N=120, J=6)
        code = """
        # Multiline expression & comments test
        a     ~ lognormal(0, 0.5, dim = J)
        b     ~ normal(0, 1.5, dim = J)
        theta ~ normal(0, 1, dim = N)
        eta   <- a[item] * (
                   theta[person] - b[item]
                 )
        y     ~ bernoulli(logit = eta, observed = TRUE)
        """
        g = pj.graph(code, data).integrate_out("theta")

        # Printing & visualizations
        s = str(g)
        self.assertIn("JabaGraph", s)
        self.assertIn("Layer 1 (Latent)", s)
        self.assertIn("theta", s)

        mmd = g.mermaid()
        self.assertTrue(mmd.startswith("flowchart TD"))
        self.assertIn("subgraph L1", mmd)

        dot = g.dot()
        self.assertTrue(dot.startswith("digraph pyjaba_graph"))
        self.assertIn("cluster_l1", dot)

        svg = g.to_svg()
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("</svg>", svg)
        self.assertEqual(svg, g._repr_svg_())

        with tempfile.TemporaryDirectory() as td:
            out_svg = os.path.join(td, "dag.svg")
            ret = g.plot(out_svg)
            self.assertEqual(ret, out_svg)
            self.assertTrue(os.path.exists(out_svg))

        # Dry-run autograd check
        chk = pj.check(g)
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["d_theta"], 1)
        self.assertEqual(chk["dim_u"], 12)
        self.assertEqual(chk["dim_h"], 0)

        # CVB fit & recovery
        res = pj.fit(g, method="cvb", n_gh=9, S_draws=300, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(np.isfinite(res.log_evidence))
        coef = res.coef()
        b_est = np.array([coef[f"b[{j}]"] for j in range(1, 7)])
        self.assertGreater(float(np.corrcoef(b_true, b_est)[0, 1]), 0.85)
        self.assertGreater(float(np.corrcoef(th_true, res.unit_mean[:, 0])[0, 1]), 0.65)

        # Legacy `quadrature(...)` wrapper backward compatibility
        legacy_code = """
        a     ~ lognormal(0, 0.5, dim = J)
        b     ~ normal(0, 1.5, dim = J)
        theta ~ quadrature(normal(0, 1, dim = N))
        y     ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
        """
        g_leg = pj.graph(legacy_code, data)
        self.assertEqual(g_leg.spec["counts"]["d_theta"], 1)
        self.assertTrue(g_leg.check()["ok"])

    def test_grm_ordered_logistic_and_fix(self) -> None:
        rng = np.random.default_rng(5)
        N, J, K = 100, 4, 3
        theta = rng.normal(0, 1, size=N)
        a_true = np.array([1.1, 1.3, 0.9, 1.2])
        cut_true = np.array([[-0.8, 0.8]] * J)
        person = np.repeat(np.arange(1, N + 1, dtype=np.int64), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int64), N)
        eta = a_true[item - 1] * theta[person - 1]
        c0 = cut_true[item - 1, 0]
        c1 = cut_true[item - 1, 1]
        p1 = 1.0 / (1.0 + np.exp(eta - c0))
        p3 = 1.0 / (1.0 + np.exp(c1 - eta))
        p2 = np.clip(1.0 - p1 - p3, 1e-6, 1.0)
        u = rng.uniform(size=len(eta))
        y = np.where(u < p1, 1.0, np.where(u < p1 + p2, 2.0, 3.0))

        data = {"N": N, "J": J, "K": K, "person": person, "item": item, "y": y}
        code = """
        a     ~ lognormal(0, 0.5, dim = J)
        cut   ~ ordered(normal(0, 1.5, dim = c(J, K - 1)), axis = 2)
        theta ~ normal(0, 1, dim = N)
        y     ~ ordered_logistic(a[item] * theta[person], cut[item, ])
        """
        g = pj.graph(code, data).integrate_out("theta")
        self.assertTrue(g.check()["ok"])
        res = g.fit(method="cvb", n_gh=9, S_draws=200, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(np.isfinite(res.log_evidence))

        # Test .fix() fixes entry 1 of `a` to 1.0
        g_fix = g.fix(a=[1.0, np.nan, np.nan, np.nan])
        res_fix = g_fix.fit(method="cvb", n_gh=7, S_draws=100, seed=1)
        self.assertAlmostEqual(res_fix.coef()["a[1]"], 1.0, places=10)

    def test_poisson_glmm_layer3_and_discrete_lca(self) -> None:
        # Poisson GLMM with Layer 3 sigma_u
        rng = np.random.default_rng(19)
        G, m = 40, 5
        group = np.repeat(np.arange(1, G + 1, dtype=np.int64), m)
        x = rng.normal(0, 1, size=G * m)
        u_true = rng.normal(0, 0.5, size=G)
        y = rng.poisson(np.exp(0.7 - 0.5 * x + u_true[group - 1])).astype(np.float64)

        code_glmm = """
        beta0   ~ normal(0, 5)
        beta1   ~ normal(0, 2)
        sigma_u ~ half_normal(1)
        u       ~ normal(0, sigma_u, dim = G)
        y       ~ poisson(log = beta0 + beta1 * x + u[group])
        """
        g_glmm = pj.graph(code_glmm, {"G": G, "group": group, "x": x, "y": y}).integrate_out("u")
        self.assertEqual(g_glmm.spec["counts"]["dim_h"], 1)
        self.assertEqual(g_glmm.spec["counts"]["d_theta"], 1)
        res_glmm = g_glmm.fit(method="cvb", n_gh=9, outer_gh=5, S_draws=200, seed=1)
        self.assertTrue(res_glmm.converged)
        self.assertAlmostEqual(res_glmm.coef()["beta1"], -0.5, delta=0.25)

        # Discrete 2-class LCA
        N, J, C = 120, 6, 2
        cls = rng.choice([0, 1], size=N, p=[0.4, 0.6])
        logits_true = np.column_stack([np.full(J, -1.5), np.full(J, 1.5)])
        person = np.repeat(np.arange(1, N + 1, dtype=np.int64), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int64), N)
        p_y = 1.0 / (1.0 + np.exp(-logits_true[item - 1, cls[person - 1]]))
        y_lca = rng.binomial(1, p_y).astype(np.float64)

        code_lca = """
        pi    ~ dirichlet(c(2, 2), dim = C)
        alpha ~ normal(0, 2, dim = c(J, C))
        c     ~ enumerate(categorical(prob = pi, dim = N))
        y     ~ bernoulli(logit = alpha[item, c[person]])
        """
        g_lca = pj.graph(code_lca, {"N": N, "J": J, "C": C, "person": person, "item": item, "y": y_lca})
        self.assertEqual(g_lca.spec["counts"]["C_classes"], 2)
        self.assertEqual(g_lca.spec["counts"]["d_theta"], 0)
        res_lca = g_lca.fit(method="cvb", outer_gh=3, S_draws=200, seed=1)
        self.assertTrue(res_lca.converged)
        self.assertTrue(np.isfinite(res_lca.log_evidence))

    def test_custom_registered_solver(self) -> None:
        data, _, _, _ = self._make_2pl_data(N=40, J=4)
        code = """
        a     ~ lognormal(0, 0.5, dim = J)
        b     ~ normal(0, 1.5, dim = J)
        theta ~ normal(0, 1, dim = N)
        y     ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
        """
        g = pj.graph(code, data).integrate_out("theta")
        try:
            @register_solver("_test_dummy")
            def _solve_dummy(eng, **kwargs):
                u0, h0 = eng._smart_init()
                val, _, _, _ = eng.eval_neg_log_post(u0, h0, need_grad=False)
                draws = eng._to_natural_batch(u0[None, :], h0[None, :])
                est = draws[0]
                p = len(est)
                return FitResult(
                    par_names=eng.par_names, estimate=est, sd=np.zeros(p),
                    vcov=np.zeros((p, p)), draws=draws, log_evidence=-val,
                    converged=True, unit_mean=None, unit_sd=None,
                    diagnostics={"method": "_test_dummy", "fit_sec": 0.0},
                )

            res = g.fit(method="_test_dummy")
            self.assertEqual(res.diagnostics["method"], "_test_dummy")
            self.assertTrue(np.isfinite(res.log_evidence))
        finally:
            SOLVER_REGISTRY.pop("_test_dummy", None)

    def test_engine_cvb_curvature_modes_rasch_and_2pl(self) -> None:
        # Rasch (identity bijector, canonical link): Louis-GGN == exact Observed Hessian!
        data, _, _, _ = self._make_2pl_data(N=80, J=5)
        code_rasch = """
        b     ~ normal(0, 2, dim = J)
        theta ~ normal(0, 1, dim = N)
        y     ~ bernoulli(logit = theta[person] - b[item])
        """
        g = pj.graph(code_rasch, data).integrate_out("theta")
        r_hess = g.fit(method="cvb", n_gh=11, S_draws=400, seed=7, curvature="hessian")
        r_louis = g.fit(method="cvb", n_gh=11, S_draws=400, seed=7, curvature="louis_ggn")
        r_ggn = g.fit(method="cvb", n_gh=11, S_draws=400, seed=7, curvature="ggn")
        r_mc = g.fit(method="cvb", n_gh=11, S_draws=400, seed=7, curvature="fisher_mc", fisher_mc_draws=24)

        self.assertEqual(r_hess.diagnostics["curvature_used"], "hessian")
        self.assertEqual(r_louis.diagnostics["curvature_used"], "louis_ggn")
        self.assertEqual(r_ggn.diagnostics["curvature_used"], "ggn")
        self.assertEqual(r_mc.diagnostics["curvature_used"], "fisher_mc")
        # Rasch: R == 0 -> Louis-GGN log_evidence and SD match exact Hessian tightly
        self.assertAlmostEqual(r_louis.log_evidence, r_hess.log_evidence, places=4)
        self.assertLess(np.max(np.abs(r_louis.sd - r_hess.sd)), 1e-3)
        # Pure GGN omits I_miss -> strictly tighter (smaller) SD than Louis-GGN / Hessian
        self.assertTrue(np.all(r_ggn.sd < r_hess.sd))
        # Fisher MC stays strictly PD and finite
        self.assertTrue(np.isfinite(r_mc.log_evidence))
        self.assertTrue(np.all(r_mc.sd > 0.0))

    def test_pipe_manifest_and_latent_syntax(self):
        rng = np.random.default_rng(77)
        N, J = 35, 6
        b_true = np.linspace(-1.0, 1.0, J)
        th = rng.normal(0.0, 1.0, size=N)
        person = np.repeat(np.arange(1, N + 1), J)
        item = np.tile(np.arange(1, J + 1), N)
        p = 1.0 / (1.0 + np.exp(-(th[person - 1] - b_true[item - 1])))
        y = rng.binomial(1, p).astype(float)
        data = {"y": y, "person": person, "item": item, "N": N, "J": J}

        code_obs = """
            b     ~ normal(0, 2, dim = J)
            theta ~ quadrature(normal(0, 1, dim = N))
            eta   <- theta[person] - b[item]
            y     ~ bernoulli(logit = eta, observed = TRUE)
        """
        code_pipe = """
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- theta[person] - b[item]
            y     ~ bernoulli(logit = eta) |> manifest()
        """

        r_obs = pj.graph(code_obs, data).fit(method="cvb", points=11)
        r_pipe = pj.graph(code_pipe, data).fit(method="cvb", points=11)
        self.assertTrue(r_pipe.converged)
        self.assertAlmostEqual(r_pipe.log_evidence, r_obs.log_evidence, places=6)
        np.testing.assert_allclose(r_pipe.estimate, r_obs.estimate, atol=1e-5)
        np.testing.assert_allclose(r_pipe.sd, r_obs.sd, atol=1e-5)

        # Reject conflicting observed = TRUE and |> manifest()
        bad_code = """
            b ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) |> manifest()
        """
        with self.assertRaises(JabaDSLError):
            pj.graph(bad_code, data)

        # Reject manifest() combined with latent()
        bad_code2 = """
            b ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = theta[person] - b[item]) |> manifest() |> latent()
        """
        with self.assertRaises(JabaDSLError):
            pj.graph(bad_code2, data)

    def test_iwvi_unified_mc_gh_gvaq_and_matmul(self):
        rng = np.random.default_rng(123)
        N, J, P = 60, 6, 2
        b_true = np.linspace(-0.9, 0.9, J)
        beta_true = np.array([0.6, -0.5])
        th = rng.normal(0.0, 1.0, size=N)
        person = np.repeat(np.arange(1, N + 1), J)
        item = np.tile(np.arange(1, J + 1), N)
        X_long = rng.normal(0.0, 1.0, size=(N * J, P))
        eta = th[person - 1] - b_true[item - 1] + X_long @ beta_true
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        data = {"y": y, "person": person, "item": item, "X": X_long, "N": N, "J": J, "P": P}

        # 1. Test long-format X %*% beta + |> latent() + |> manifest()
        code = """
            b     ~ normal(0, 2, dim = J)
            beta  ~ normal(0, 2, dim = P)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- theta[person] - b[item] + X %*% beta
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, data)
        r_cvb = g.fit(method="cvb", n_gh=11, S_draws=200, seed=1)
        r_gvaq1 = g.fit(method="iwvi", K=1, rule="gh", points=11, steps=200, S_draws=200, seed=1)
        r_gvaq2 = g.fit(method="iwvi", K=1, rule="gh", points=11, steps=200, S_draws=200, seed=999)
        r_iw_gh = g.fit(method="iwvi", K=16, rule="gh", points=11, steps=200, S_draws=200, seed=1)
        r_iw1 = g.fit(method="iwvi", K=1, rule="mc", batch=0, steps=300, lr=0.05, S_draws=200, seed=1)
        r_iw8 = g.fit(method="iwvi", K=8, rule="mc", batch=40, steps=300, lr=0.05, S_draws=200, seed=1)

        self.assertTrue(r_cvb.converged)
        self.assertTrue(r_gvaq1.converged)
        self.assertTrue(r_iw_gh.converged)
        self.assertEqual(r_gvaq1.diagnostics["objective"], "gvaq")
        self.assertEqual(r_gvaq2.diagnostics["objective"], "gvaq")
        self.assertEqual(r_iw_gh.diagnostics["objective"], "iwvi_gh")
        self.assertEqual(r_gvaq1.diagnostics["optimizer"], "lbfgs")
        self.assertEqual(r_iw1.diagnostics["objective"], "elbo")
        self.assertEqual(r_iw8.diagnostics["objective"], "iwvi")

        # gvaq() == iwvi(K=1, rule='gh') is 100% deterministic across seeds
        self.assertAlmostEqual(r_gvaq1.log_evidence, r_gvaq2.log_evidence, places=7)
        # Importance-weighted GH-VI tightens the bound strictly over GVAQ ELBO
        self.assertGreaterEqual(r_iw_gh.log_evidence, r_gvaq1.log_evidence - 1e-4)
        self.assertGreater(np.corrcoef(r_gvaq1.estimate, r_cvb.estimate)[0, 1], 0.99)
        self.assertGreater(np.corrcoef(r_iw_gh.estimate, r_cvb.estimate)[0, 1], 0.99)
        self.assertGreater(np.corrcoef(r_iw8.estimate, r_cvb.estimate)[0, 1], 0.95)
        self.assertGreater(np.corrcoef(r_iw1.estimate, r_cvb.estimate)[0, 1], 0.90)

        # 2. Person-level X [N, P] unindexed X %*% beta in multi-item model (r_max > 1)
        X_person = rng.normal(0.0, 1.0, size=(N, P))
        eta2 = th[person - 1] - b_true[item - 1] + (X_person @ beta_true)[person - 1]
        y2 = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta2))).astype(float)
        data2 = {"y": y2, "person": person, "item": item, "X": X_person, "N": N, "J": J, "P": P}
        r_pmat = pj.graph(code, data2).fit(method="cvb", n_gh=9, S_draws=100, seed=2)
        self.assertTrue(r_pmat.converged)
        self.assertTrue(np.all(np.isfinite(r_pmat.estimate)))

    def test_iwvi_gh_2pl_no_quadrature_gaming_and_matches_cvb(self):
        """Regression test: variational-anchored iwvi(K>1, rule='gh') never games GH weights on 2PL."""
        rng = np.random.default_rng(2026)
        N, J = 200, 8
        a_t = np.exp(np.linspace(-0.35, 0.35, J))
        b_t = np.linspace(-1.2, 1.2, J)
        th = rng.normal(0.0, 1.0, size=N)
        person = np.repeat(np.arange(1, N + 1), J)
        item = np.tile(np.arange(1, J + 1), N)
        eta = a_t[item - 1] * (th[person - 1] - b_t[item - 1])
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        code = """
            a     ~ lognormal(0, 0.5, dim = J)
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- a[item] * (theta[person] - b[item])
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, {"y": y, "person": person, "item": item, "N": N, "J": J})
        r_cvb = g.fit(method="cvb", n_gh=11, S_draws=300, seed=1)
        r_200 = g.fit(method="iwvi", K=16, rule="gh", points=11, steps=200, S_draws=300, seed=1)
        r_600 = g.fit(method="iwvi", K=16, rule="gh", points=11, steps=600, S_draws=300, seed=1)
        self.assertTrue(r_200.converged)
        self.assertTrue(r_600.converged)
        self.assertEqual(r_200.diagnostics["se_method"], "marginal_gh_hess")
        # Close to CVB for any number of steps; iwvi stays at the mode of (u, h) and cvb reports the mean
        self.assertLess(float(np.max(np.abs(r_200.estimate - r_cvb.estimate))), 0.15)
        self.assertLess(float(np.max(np.abs(r_600.estimate - r_cvb.estimate))), 0.15)
        self.assertGreater(float(np.corrcoef(r_600.estimate, r_cvb.estimate)[0, 1]), 0.998)
        se_ratio = float(np.mean(r_600.sd) / np.mean(r_cvb.sd))
        self.assertGreater(se_ratio, 0.90)
        self.assertLess(se_ratio, 1.10)


if __name__ == "__main__":
    unittest.main()

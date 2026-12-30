"""Checking, printing and drawing a model; graded, Poisson and latent class graphs; curvature modes; solvers; iwvi()."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import pyjaba as pj
from pyjaba import FitResult, SOLVER_REGISTRY, register_solver
from stored_graphs import load_graph


class TestGraph(unittest.TestCase):
    def _make_2pl(self, N: int, J: int, seed: int = 11):
        rng = np.random.default_rng(seed)
        a_true = np.exp(rng.normal(0.1, 0.25, size=J))
        b_true = np.linspace(-1.0, 1.0, J)
        th_true = rng.normal(0.0, 1.0, size=N)
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-a_true * (th_true[:, None] - b_true)))).astype(np.float64)
        m = pj.Model(n_units=N)
        m.param("a", pj.LogNormal(0.0, 0.5), shape=J).param("b", pj.Normal(0.0, 1.5), shape=J).latent("theta")
        m.predictor(lambda p, lat: p["a"] * (lat["theta"].unsqueeze(-1) - p["b"]), y=y)
        return m, b_true, th_true

    def test_names_of_the_model_language_say_what_to_use(self) -> None:
        for name in ("graph", "fit", "check", "jaba_data", "align_loadings", "JabaDSLError"):
            with self.assertRaisesRegex(AttributeError, "pyjaba.Model in Python, or in R with jaba.graph"):
                getattr(pj, name)

    def test_check_summary_mermaid_dot_svg_and_2pl_fit(self) -> None:
        g, b_true, th_true = self._make_2pl(N=120, J=6)

        # Printing & visualizations
        s = str(g)
        self.assertIn("pyjaba.Model", s)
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
        chk = g.check()
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["d_theta"], 1)
        self.assertEqual(chk["dim_u"], 12)
        self.assertEqual(chk["dim_h"], 0)

        # CVB fit & recovery
        res = g.fit(method="cvb", n_points=9, draws=300, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(np.isfinite(res.log_evidence))
        coef = res.coef()
        b_est = np.array([coef[f"b[{j}]"] for j in range(1, 7)])
        self.assertGreater(float(np.corrcoef(b_true, b_est)[0, 1]), 0.85)
        self.assertGreater(float(np.corrcoef(th_true, res.unit_mean[:, 0])[0, 1]), 0.65)

    def test_a_compiled_graph_shows_its_variables_and_parents(self) -> None:
        g = load_graph("structure_hierarchical")
        self.assertEqual(
            {nd["name"]: (nd["layer"], nd["parents"]) for nd in g._node_meta},
            {
                "mu": ("layer3_h", []), "tau": ("layer3_h", []), "b": ("layer2_u", ["mu", "tau"]),
                "theta": ("layer1", []), "y": ("outcome", ["b", "theta"]),
            },
        )
        self.assertIn("n_tau --> n_b", g.mermaid())
        self.assertIn("ordered(normal)", load_graph("graded").summary())
        self.assertIn("(6x3)", load_graph("structure_classes").dot())

    def test_grm_ordered_logistic_and_fix(self) -> None:
        g = load_graph("graded")
        self.assertTrue(g.check()["ok"])
        res = g.fit(method="cvb", n_points=9, draws=200, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(np.isfinite(res.log_evidence))

        res_fix = load_graph("graded_first_slope_fixed").fit(method="cvb", n_points=7, draws=100, seed=1)
        self.assertAlmostEqual(res_fix.coef()["a[1]"], 1.0, places=10)

    def test_poisson_glmm_layer3_and_discrete_lca(self) -> None:
        # Poisson GLMM with Layer 3 sigma_u
        g_glmm = load_graph("poisson_glmm")
        self.assertEqual(g_glmm.spec["counts"]["dim_h"], 1)
        self.assertEqual(g_glmm.spec["counts"]["d_theta"], 1)
        res_glmm = g_glmm.fit(method="cvb", n_points=9, outer_n_points=5, draws=200, seed=1)
        self.assertTrue(res_glmm.converged)
        self.assertAlmostEqual(res_glmm.coef()["beta1"], -0.5, delta=0.25)

        # Discrete 2-class LCA
        g_lca = load_graph("latent_classes")
        self.assertEqual(g_lca.spec["counts"]["C_classes"], 2)
        self.assertEqual(g_lca.spec["counts"]["d_theta"], 0)
        res_lca = g_lca.fit(method="cvb", outer_n_points=3, draws=200, seed=1)
        self.assertTrue(res_lca.converged)
        self.assertTrue(np.isfinite(res_lca.log_evidence))

    def test_an_argument_is_used_or_refused(self) -> None:
        g = load_graph("rasch_30x5")
        for error, message, kw in (
            (TypeError, "`S_draws` is now `draws`", dict(method="cvb", S_draws=10)),
            (TypeError, "`points` is now `n_points`", dict(method="iwvi", points=9)),
            (TypeError, "unknown argument `K`", dict(method="cvb", K=2)),
            (ValueError, "does not use `lr`", dict(method="iwvi", rule="gh", K=1, lr=0.1)),
            (ValueError, "does not use `hidden`", dict(method="iwvi", hidden=8)),
            (ValueError, "no standard errors of type se = 'schur'", dict(method="iwvi", K=4, se="schur")),
            (ValueError, "no standard errors of type se = 'typo'", dict(method="iwvi", K=1, se="typo")),
            (ValueError, "has one way", dict(method="iwvi", amortized=True, K=8)),
            (ValueError, "n_points of at least 5", dict(method="iwvi", rule="gh", K=1, n_points=3)),
        ):
            with self.assertRaisesRegex(error, message):
                g.fit(**kw)

    def test_custom_registered_solver(self) -> None:
        g, _, _ = self._make_2pl(N=40, J=4)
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
        g = load_graph("rasch_80x5")
        r_hess = g.fit(method="cvb", n_points=11, draws=400, seed=7, curvature="hessian")
        r_louis = g.fit(method="cvb", n_points=11, draws=400, seed=7, curvature="louis_ggn")
        r_ggn = g.fit(method="cvb", n_points=11, draws=400, seed=7, curvature="ggn")
        r_mc = g.fit(method="cvb", n_points=11, draws=400, seed=7, curvature="fisher_mc", fisher_draws=24)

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

    def test_iwvi_unified_mc_gh_gvaq_and_matmul(self):
        # 1. Long-format X %*% beta
        g = load_graph("rasch_covariates")
        r_cvb = g.fit(method="cvb", n_points=11, draws=200, seed=1)
        r_gvaq1 = g.fit(method="iwvi", K=1, rule="gh", n_points=11, max_iter=200, draws=200, seed=1)
        r_gvaq2 = g.fit(method="iwvi", K=1, rule="gh", n_points=11, max_iter=200, draws=200, seed=999)
        r_iw_gh = g.fit(method="iwvi", K=16, rule="gh", n_points=11, max_iter=200, draws=200, seed=1)
        r_iw1 = g.fit(method="iwvi", K=1, rule="mc", batch_size=0, max_iter=300, lr=0.05, draws=200, seed=1)
        r_iw8 = g.fit(method="iwvi", K=8, rule="mc", batch_size=40, max_iter=300, lr=0.05, draws=200, seed=1)

        self.assertTrue(r_cvb.converged)
        self.assertTrue(r_gvaq1.converged)
        self.assertTrue(r_iw_gh.converged)
        self.assertEqual(r_gvaq1.diagnostics["objective"], "gvaq")
        self.assertEqual(r_gvaq2.diagnostics["objective"], "gvaq")
        self.assertEqual(r_iw_gh.diagnostics["objective"], "iwvi_gh")
        self.assertEqual(r_gvaq1.diagnostics["optimizer"], "natural gradient, lbfgs")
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
        r_pmat = load_graph("rasch_person_covariates").fit(method="cvb", n_points=9, draws=100, seed=2)
        self.assertTrue(r_pmat.converged)
        self.assertTrue(np.all(np.isfinite(r_pmat.estimate)))

    def test_iwvi_gh_2pl_no_quadrature_gaming_and_matches_cvb(self):
        """Regression test: variational-anchored iwvi(K>1, rule='gh') never games GH weights on 2PL."""
        g = load_graph("2pl_200x8")
        r_cvb = g.fit(method="cvb", n_points=11, draws=300, seed=1)
        r_200 = g.fit(method="iwvi", K=16, rule="gh", n_points=11, max_iter=200, draws=300, seed=1)
        r_600 = g.fit(method="iwvi", K=16, rule="gh", n_points=11, max_iter=600, draws=300, seed=1)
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

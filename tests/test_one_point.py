"""u and h at one point: `mml()`, and `iwvi(K = 1, rule = "gh")` solved by natural gradient steps for each unit."""

import copy
import unittest

import numpy as np
import torch

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.solvers_vi import LinearUnits, NormalUnits, _setup_1d
from stored_graphs import load_graph


class TestNormalUnits(unittest.TestCase):
    def test_the_bound_is_stationary_for_every_unit(self):
        for name in ("2pl_150x8", "graded", "poisson_glmm", "structure_normal_with_sd", "three_latent_columns"):
            with self.subTest(name):
                g = load_graph(name)
                eng = GLLVAMPyTorchEngine(g._spec, g._clean_data)
                prob, _, how = _setup_1d(eng, "full", 1, "auto")
                psi = np.concatenate(eng._smart_init()) + 0.2
                for units in (LinearUnits(prob, how), NormalUnits(prob, how["loss"], how["chunks"])):  # the second works for any loss
                    phi = units(psi)
                    self.assertTrue(units.solved)
                    seen = eng.has_obs_unit.numpy()
                    g_phi = prob._value_and_grad(how["loss"], psi, phi, how["chunks"])[2]
                    self.assertLess(np.abs(g_phi[seen]).max(), 1e-5)

    def test_diagonal_covariance(self):
        full, diag = (load_graph("three_latent_columns").fit("iwvi", K=1, rule="gh", cov=c, seed=1) for c in ("full", "diag"))
        self.assertTrue(full.converged and diag.converged)
        self.assertLessEqual(diag.log_evidence, full.log_evidence + 1e-8)

    def test_a_symmetric_start_does_not_stop_on_the_saddle(self):
        r = load_graph("two_correlated_latents").fit("iwvi", K=1, rule="gh", seed=1)
        self.assertTrue(r.converged)
        self.assertGreater(r.log_evidence, -246.73)


class TestImportanceWeights(unittest.TestCase):
    def test_in_layers_it_agrees_with_quadrature(self):
        for name in ("2pl_150x8", "graded", "poisson_glmm", "structure_normal_with_sd"):
            with self.subTest(name):
                g = load_graph(name)
                r, exact = g.fit("iwvi", draws=4000, seed=1), g.fit("iwvi", K=8, rule="gh", draws=4000, seed=1)
                self.assertTrue(r.converged)
                self.assertEqual(r.diagnostics["K"], 64)
                self.assertLess(np.abs((r.estimate - exact.estimate) / exact.sd).max(), 0.2)
                self.assertLess(np.abs(r.sd / exact.sd - 1.0).max(), 0.1)
                self.assertLess(abs(r.log_evidence - exact.log_evidence), 0.3)

    def test_adam_that_stops_early_is_not_converged(self):
        g = load_graph("2pl_200x8")
        early, late = (g.fit("iwvi", batch_size=0, max_iter=m, seed=1) for m in (15, 800))
        self.assertFalse(early.converged)
        self.assertTrue(late.converged)
        self.assertGreater(early.diagnostics["distance_sd"], 4 * late.diagnostics["distance_sd"])


class TestCompiled(unittest.TestCase):
    def test_the_curvature_runs_when_the_kernels_are_compiled(self):
        """`compile="auto"` turns this on for large data only."""
        g = load_graph("2pl_150x8")
        for method, kw in (("mml", {}), ("iwvi", {}), ("iwvi", dict(K=1, rule="gh")), ("cvb", dict(draws=50))):
            with self.subTest(method, **kw):
                a, b = (g.fit(method, seed=1, compile=c, **kw) for c in (True, "off"))
                self.assertTrue(a.diagnostics["torch_compile"])
                np.testing.assert_allclose(a.sd, b.sd, atol=1e-4)


class TestMml(unittest.TestCase):
    def test_gradient_is_zero_and_the_curvature_is_that_of_the_likelihood(self):
        for name in ("2pl_150x8", "graded", "latent_classes", "2pl_latent_regression", "poisson_glmm"):
            with self.subTest(name):
                g = load_graph(name)
                r = g.fit("mml")
                self.assertTrue(r.converged)
                self.assertGreater(r.log_evidence, g.fit("cvb", draws=50, seed=1).log_evidence)
                self.assertLess(r.diagnostics["newton_decrease"], 1e-3)
                self.assertTrue(np.all(r.sd >= 0.0) and np.isfinite(r.vcov).all())

    def test_it_leaves_a_saddle(self):
        r = load_graph("quadratic_predictor").fit("mml")
        self.assertTrue(r.converged)
        self.assertGreater(r.diagnostics["saddles_left"], 0)

    def test_what_the_data_do_not_determine_is_not_converged(self):
        for name in ("structure_classes", "3pl_400x10", "two_correlated_latents"):
            with self.subTest(name):
                self.assertFalse(load_graph(name).fit("mml").converged)

    def test_random_effects_stay_a_distribution(self):
        """b ~ normal(mu, tau): b gets a normal distribution, and mu, tau and the slopes one point."""
        fit = load_graph("2pl_hierarchical_500x20").fit("mml")
        self.assertTrue(fit.converged)
        self.assertEqual(fit.diagnostics["normal"], ["b"])
        full = load_graph("2pl_hierarchical_500x20").fit("cvb", draws=4000)
        at = {k: i for i, k in enumerate(full.par_names)}
        same = [at[k] for k in fit.par_names]
        self.assertLess(np.abs((fit.estimate - full.estimate[same]) / full.sd[same]).max(), 0.8)
        self.assertLess(np.abs(np.log(fit.sd / full.sd[same])).max(), 0.35)


class ParameterAtItsBound(unittest.TestCase):
    def test_a_random_effect_sd_of_zero_is_reported_and_has_no_sd(self):
        g = load_graph("2pl_hierarchical_500x20")
        d, r = g._clean_data, np.random.default_rng(3)
        person = np.asarray(d["person"]).ravel().astype(int)
        theta = r.normal(size=person.max() + 1)
        d["y"] = (r.uniform(size=len(person)) < 1 / (1 + np.exp(0.3 - theta[person]))).astype(float)  # all items the same
        for prior in (False, True):
            f = g.fit(parameters="point", prior=prior, seed=1)
            tau = f.par_names.index("tau")
            self.assertTrue(f.converged)
            self.assertEqual(f.diagnostics["at_bound"], ["tau"])
            self.assertLess(f.estimate[tau], 1e-3)
            self.assertTrue(np.isnan(f.sd[tau]))
            self.assertTrue(np.isfinite(np.delete(f.sd, tau)).all())


class NothingIsJudgedAtTheStart(unittest.TestCase):
    def test_a_number_that_does_not_move_at_the_start_still_counts(self):
        # the intercept is -b^2 and b starts at 0, where its derivative is 0: the start is a saddle, not the answer
        g = load_graph("2pl_200x6")
        spec = copy.deepcopy(g._spec)
        eta = spec["outcomes"][0]["eta_ast"]
        eta["args"][-1] = {"kind": "call", "fn": "*", "args": [eta["args"][-1], copy.deepcopy(eta["args"][-1])]}
        f = pj.SpecGraph(spec, g._clean_data).fit(parameters="point")
        self.assertTrue(f.converged)
        self.assertGreater(f.log_evidence, -783.5)

    def test_too_few_nodes_stop(self):
        with self.assertRaisesRegex(ValueError, "at least 3"):
            load_graph("2pl_200x6").fit(parameters="point", n_points=1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

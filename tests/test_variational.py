"""One entry: a family for each layer of unknowns. See variational.py."""

import unittest

import numpy as np
from scipy import optimize

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.variational import WAYS, choose_way
from stored_graphs import load_graph


class TestWays(unittest.TestCase):
    def test_the_graph_decides_what_is_not_given(self):
        self.assertEqual(choose_way(3), ("exact", "normal", "exact"))
        self.assertEqual(choose_way(4), ("normal", "point", "point"))
        self.assertEqual(choose_way(1, parameters="point"), ("exact", "point", "point"))
        for way in WAYS:
            self.assertEqual(choose_way(1, *way), way)
        with self.assertRaisesRegex(ValueError, 'no way with theta = "normal", parameters = "normal"'):
            choose_way(1, "normal", "normal", "point")

    def test_it_is_the_solver_of_the_way(self):
        g = load_graph("graded")
        for kw, method, own in (({}, "cvb", {}), ({"parameters": "point", "prior": False}, "mml", {}), ({"theta": "normal", "K": 1}, "iwvi", {"K": 1, "rule": "gh"})):
            with self.subTest(method):
                a, b = g.fit(seed=1, **kw), g.fit(method, seed=1, **own)
                np.testing.assert_array_equal(a.estimate, b.estimate)
                np.testing.assert_array_equal(a.sd, b.sd)
                self.assertLess(a.diagnostics["distance_sd"], 1e-2)

    def test_a_setting_of_another_way_is_an_error(self):
        g = load_graph("graded")
        with self.assertRaisesRegex(ValueError, "does not use `K`"):
            g.fit(K=4)
        with self.assertRaisesRegex(ValueError, "prior = False"):
            g.fit(prior=False)


class TestPosteriorMode(unittest.TestCase):
    def test_against_a_direct_search_on_the_natural_scale(self):
        """The priors count as densities of the parameters themselves: no Jacobian of the transformation."""
        g = load_graph("graded")
        fit = g.fit(parameters="point", n_points=21)
        self.assertTrue(fit.converged)
        eng = GLLVAMPyTorchEngine(g._spec, g._clean_data, n_points=21)
        import torch

        def loss(x):
            lp = lambda j: float(sum(eng._unpack_env(torch.tensor(x[: eng.q_u]), torch.tensor(x[eng.q_u:]), jacobian=j)[1:]))
            value, gu, gh, _ = eng.eval_neg_log_post(x[: eng.q_u], x[eng.q_u:])
            return value + lp(True) - lp(False)

        best = optimize.minimize(loss, np.concatenate(eng._smart_init()), method="L-BFGS-B", options={"maxfun": 200000, "maxiter": 2000, "ftol": 1e-14})
        value = eng.eval_neg_log_post(best.x[: eng.q_u], best.x[eng.q_u:])[0]
        prior = float(sum(eng._unpack_env(torch.tensor(best.x[: eng.q_u]), torch.tensor(best.x[eng.q_u:]))[1:]))
        np.testing.assert_allclose(fit.log_evidence, -value - prior, atol=1e-3)  # the likelihood alone
        np.testing.assert_allclose(fit.estimate, eng._to_natural_batch(best.x[None, : eng.q_u], best.x[None, eng.q_u:])[0], atol=2e-3)

    def test_families_for_single_parameters(self):
        g = load_graph("2pl_150x8")
        some, all_normal, none = g.fit(parameters={"b": "normal"}), g.fit(draws=4000), g.fit(parameters="point")
        self.assertEqual(some.diagnostics["normal"], ["b"])
        self.assertTrue(some.converged)
        a = [i for i, k in enumerate(none.par_names) if k.startswith("a")]
        at = [some.par_names.index(none.par_names[i]) for i in a]
        self.assertLess(np.abs((some.estimate[at] - none.estimate[a]) / none.sd[a]).max(), 0.5)
        self.assertLess(np.abs((some.estimate[at] - all_normal.estimate[a]) / none.sd[a]).max(), 1.0)
        with self.assertRaisesRegex(ValueError, "cannot get a normal"):
            g.fit(parameters={"theta": "normal"})


class TestSampledNodes(unittest.TestCase):
    def test_against_quadrature(self):
        """The nodes for more than three latent variables, where quadrature gives the answer."""
        for name, kw in (("2pl_150x8", dict(parameters="point", prior=False)), ("rasch_unknown_scale", dict(parameters="normal"))):
            with self.subTest(name):
                g = load_graph(name)
                exact, nodes = g.fit(seed=1, draws=20000, **kw), g.fit(theta="normal", K=256, seed=1, draws=20000, **kw)
                self.assertTrue(nodes.converged)
                self.assertGreater(nodes.diagnostics["ess_min"], 100)
                self.assertLess(np.abs((nodes.estimate - exact.estimate) / exact.sd).max(), 0.1)
                self.assertLess(np.abs(nodes.log_evidence - exact.log_evidence), 0.3)

    def test_one_sample_has_no_random_effects(self):
        with self.assertRaisesRegex(ValueError, "K = 1"):
            load_graph("2pl_hierarchical_500x20").fit(theta="normal", parameters="normal", K=1)


if __name__ == "__main__":
    unittest.main()

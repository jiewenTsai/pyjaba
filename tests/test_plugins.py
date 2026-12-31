"""The teaching plugins in examples/plugins give the answers of the built-in iwvi()."""

import runpy
import unittest
from pathlib import Path

import numpy as np
import torch

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.plugin import VariationalProblem, variational_objective
from stored_graphs import load_graph

PLUGINS = Path(__file__).resolve().parents[1] / "examples" / "plugins"


class TestTeachingPlugins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("gvaq", "gva", "amvi"):
            runpy.run_path(str(PLUGINS / f"{name}.py"))
        cls.g = load_graph("2pl_200x6")
        cls.ref = cls.g.fit(method="iwvi", K=1, rule="gh", n_points=15, draws=4000, seed=1)

    def test_gvaq_is_iwvi_with_one_point_and_quadrature(self):
        r = self.g.fit(method="gvaq", n_points=15, draws=4000, seed=1)
        self.assertAlmostEqual(r.log_evidence, self.ref.log_evidence, places=4)
        np.testing.assert_allclose(r.estimate, self.ref.estimate, atol=1e-3)
        np.testing.assert_allclose(r.sd, self.ref.sd, rtol=0.02)

    def test_gva_agrees_up_to_monte_carlo_error(self):
        r = self.g.fit(method="gva", K=64, draws=1000, seed=1)
        self.assertTrue(r.converged)
        self.assertLess(np.abs((r.estimate - self.ref.estimate) / self.ref.sd).max(), 0.5)

    def test_amvi_reaches_the_same_bound(self):
        r = self.g.fit(method="amvi", max_iter=200, hidden=32, polish=200, draws=1000, seed=1)
        self.assertAlmostEqual(r.log_evidence, self.ref.log_evidence, places=1)
        self.assertGreaterEqual(r.diagnostics["amortization_gap"], 0.0)

    def test_eta_moments_are_those_of_the_linear_predictor(self):
        prob = VariationalProblem(GLLVAMPyTorchEngine(*self.g.to_spec()))
        ctx = prob.eval_context(*prob.init_tensors(requires_grad=False))  # q(z) = N(0, exp(-0.35)^2) for every person
        m = ctx.eta_moments()[0]
        a, b = ctx.params["a"].numpy(), ctx.params["b"].numpy()
        np.testing.assert_allclose(m["eta_mean"][0, 0].numpy(), -b, atol=1e-12)
        np.testing.assert_allclose(m["eta_var"][0, 0].numpy(), (a * np.exp(-0.35)) ** 2, rtol=1e-12)

    def test_a_plugin_stops_when_the_joint_density_has_no_mode(self):
        with self.assertRaisesRegex(ValueError, "unknown scale"):
            load_graph("rasch_unknown_scale").fit(method="gvaq")

    def test_what_a_plugin_must_say(self):
        eng = GLLVAMPyTorchEngine(*self.g.to_spec())
        prob = VariationalProblem(eng)
        psi, phi = prob.init_tensors(requires_grad=False)
        with self.assertRaisesRegex(TypeError, "converged"):
            prob.finish(psi, phi, 0.0)
        with self.assertRaisesRegex(ValueError, "se is"):
            prob.finish(psi, phi, 0.0, converged=True, se="shcur")
        with self.assertRaisesRegex(ValueError, "per unit"):
            prob.finish(psi, np.zeros(eng.n_units * 3), 0.0, converged=True)
        self.assertTrue(np.isnan(prob.finish(psi, phi, 0.0, converged=True, se="none").sd).all())
        with self.assertRaisesRegex(TypeError, "argument `draws`"):
            variational_objective("clash")(lambda ctx, draws=16: ctx.kl_neg)
        z1, z2 = (lambda c: (c.sample_z(8), c.sample_z(8)))(prob.eval_context(psi, phi, crn_cache={}))
        self.assertGreater(float((z1 - z2).abs().max()), 0.1)

    def test_a_distribution_of_your_own_for_theta(self):
        runpy.run_path(str(PLUGINS / "shash.py"))
        exact = self.g.fit(parameters="point", seed=1)
        r = self.g.fit(method="shash", seed=1)
        self.assertTrue(r.converged)
        self.assertGreater(r.log_evidence, self.ref.log_evidence + 0.05)  # a wider family: a smaller gap than the best normal
        self.assertLess(np.abs((r.estimate - exact.estimate) / exact.sd).max(), 0.05)
        np.testing.assert_allclose(r.unit_mean, exact.unit_mean, atol=0.02)
        np.testing.assert_allclose(r.unit_sd, exact.unit_sd, rtol=0.03)
        N = torch.distributions.Normal
        for q, n, error, text in (
            (lambda phi: 3, 1, TypeError, "torch.distributions"), (lambda phi: N(phi[:, 0], 1.0), 1, ValueError, "batch_shape"),
            (lambda phi: N(phi, 1.0), 1, AttributeError, "ctx.kl_neg"), (lambda phi: N(phi, 1.0), 0, ValueError, "n_phi"),
        ):
            variational_objective("mine", q=q, n_phi=n)(lambda ctx: ctx.kl_neg)
            with self.assertRaisesRegex(error, text):
                self.g.fit(method="mine")


if __name__ == "__main__":
    unittest.main()

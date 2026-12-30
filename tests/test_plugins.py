"""The teaching plugins in examples/plugins give the answers of the built-in iwvi()."""

import runpy
import unittest
from pathlib import Path

import numpy as np

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.plugin import VariationalProblem
from stored_graphs import load_graph

PLUGINS = Path(__file__).resolve().parents[1] / "examples" / "plugins"


class TestTeachingPlugins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("gvaq", "gva", "amvi"):
            runpy.run_path(str(PLUGINS / f"{name}.py"))
        cls.g = load_graph("2pl_200x6")
        cls.ref = cls.g.fit(method="iwvi", K=1, rule="gh", points=15, S_draws=4000, seed=1)

    def test_gvaq_is_iwvi_with_one_point_and_quadrature(self):
        r = self.g.fit(method="gvaq", points=15, S_draws=4000, seed=1)
        self.assertAlmostEqual(r.log_evidence, self.ref.log_evidence, places=4)
        np.testing.assert_allclose(r.estimate, self.ref.estimate, atol=1e-3)
        np.testing.assert_allclose(r.sd, self.ref.sd, rtol=0.02)

    def test_gva_agrees_up_to_monte_carlo_error(self):
        r = self.g.fit(method="gva", K=64, S_draws=1000, seed=1)
        self.assertTrue(r.converged)
        self.assertLess(np.abs((r.estimate - self.ref.estimate) / self.ref.sd).max(), 0.5)

    def test_amvi_reaches_the_same_bound(self):
        r = self.g.fit(method="amvi", steps=200, hidden=32, polish=200, S_draws=1000, seed=1)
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


if __name__ == "__main__":
    unittest.main()

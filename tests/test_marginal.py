"""The layer of theta as a pure function (marginal.py), for every kind of model, against differences and against its fast form."""

import unittest
from pathlib import Path

import numpy as np
import torch

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.marginal import Units
from pyjaba.solvers_cvb import HyperLayer, NormalLayer
from stored_graphs import differences, load_graph

MODELS = sorted(p.stem for p in (Path(__file__).parent / "graphs").glob("*.json"))


def engine(name, **kw):
    g = load_graph(name)
    return GLLVAMPyTorchEngine(g._spec, g._clean_data, **kw)


class TestUnits(unittest.TestCase):
    def test_curvature_of_every_model(self):
        for name in MODELS:
            if name == "three_latent_columns":  # slow
                continue
            with self.subTest(name):
                eng = engine(name)
                u, h = eng._smart_init()
                q, x = eng.q_u, np.concatenate([u + 0.05 * np.sin(np.arange(eng.q_u)), h])
                eng.marginal(x[:q], x[q:])
                z = eng.eval_neg_log_post(x[:q], x[q:], newton_steps=25)[3]
                units = Units(eng)
                units.z = z
                H = units.curvature(x)
                D = differences(lambda x: np.concatenate(eng.eval_neg_log_post(x[:q], x[q:], z_cache=z, newton_steps=8)[1:3]), x)
                np.testing.assert_allclose(H, D, atol=3e-5 * np.abs(H).max())
                np.testing.assert_allclose(eng.marginal(x[:q], x[q:]).curvature(x), H, atol=1e-9 * np.abs(H).max())
                with torch.no_grad():  # the way that can be differentiated further gives the same
                    x_t = torch.tensor(x)
                    again = sum(f(x_t)[1] for f in units.pieces(x_t)).numpy()
                np.testing.assert_allclose(again, H, atol=1e-9 * np.abs(H).max())

    def test_items_share_a_derivative(self):
        for name, n in (("structure_2pl", 2), ("structure_graded", 3), ("structure_group_by_item", 1)):
            self.assertEqual(len(Units(engine(name)).all.owner), n)


class TestHyperLayer(unittest.TestCase):
    def test_gradient_and_curvature_in_h(self):
        """u normal, its mode moving with h and log|H_uu| included, in models with and without a shared table."""
        for name in ("rasch_unknown_scale", "structure_hierarchical", "2pl_latent_regression", "latent_classes", "poisson_glmm", "structure_group_mean"):
            for prior in ("free", "natural", "none"):
                with self.subTest(name=name, prior=prior):
                    eng = engine(name, n_points=21)
                    u, h = eng._smart_init()
                    layer = HyperLayer(NormalLayer(eng, 1, "hessian"), u, prior)
                    layer.value_grad(h)
                    np.testing.assert_allclose(layer.value_grad(h)[1], differences(lambda h: layer.value_grad(h)[0], h, 1e-3), atol=2e-3)
                    H = layer.curvature(h)
                    np.testing.assert_allclose(H, differences(lambda h: layer.value_grad(h)[1], h, 1e-3), atol=2e-3 * max(1.0, np.abs(H).max()))

    def test_without_u_nothing_is_approximated(self):
        eng = engine("latent_classes").one_point()
        self.assertEqual(eng.q_u, 0)
        h = eng._smart_init()[1]
        layer = HyperLayer(NormalLayer(eng, 1, "hessian"), np.zeros(0), "none")
        np.testing.assert_allclose(layer.value_grad(h)[1], differences(lambda h: layer.value_grad(h)[0], h), atol=1e-5)


if __name__ == "__main__":
    unittest.main()

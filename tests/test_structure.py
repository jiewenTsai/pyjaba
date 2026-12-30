"""The structure read from the expressions covers every derivative that is not zero, and the Hessian built on it is exact."""

import unittest

import numpy as np
import torch

from pyjaba.engine import GLLVAMPyTorchEngine
from stored_graphs import load_graph

MODELS = (
    "2pl", "shared_slope", "hierarchical", "graded", "group_mean", "normal_with_sd", "two_latents", "group_by_item",
    "classes", "classes_first",
)


def engine(name):
    return GLLVAMPyTorchEngine(*load_graph(f"structure_{name}").to_spec())


class TestStructure(unittest.TestCase):
    def test_the_reads_and_links_cover_every_nonzero_derivative(self):
        for name in MODELS:
            with self.subTest(name):
                eng = engine(name)
                reads, link = eng._response_reads(), eng._response_groups()[2]
                for seed in range(3):
                    rng = np.random.default_rng(seed)
                    h = torch.as_tensor(rng.normal(0, 0.3, eng.dim_h))
                    u = torch.as_tensor(rng.normal(0, 0.5, eng.q_u))

                    for grid, _, kw in eng._layer1_grids(eng._freeze_layer1_posterior(u.numpy(), h.numpy(), own=True)):  # one for each class
                        z = torch.as_tensor(rng.normal(size=(eng.n_units, 1, grid.shape[2])))

                        def terms(v):
                            return torch.cat(eng._unit_elements(z, eng._unpack_env(v, h)[0], **kw), dim=2)[:, 0]

                        jac = torch.autograd.functional.jacobian(terms, u).permute(2, 0, 1)
                        self.assertFalse(bool(((jac != 0) & ~reads).any()))
                        hess = torch.autograd.functional.hessian(lambda v: terms(v).sum() + eng._unpack_env(v, h)[1], u).numpy()
                        self.assertFalse(bool(((np.abs(hess) > 1e-12) & ~link).any()))

    def test_items_share_a_derivative(self):
        self.assertEqual(len(engine("2pl")._response_groups()[0]), 2)
        self.assertEqual(len(engine("graded")._response_groups()[0]), 3)
        self.assertEqual(len(engine("group_by_item")._response_groups()[0]), 1)

    def test_louis_hessian_is_the_second_derivative_of_the_marginal(self):
        for name in MODELS:
            with self.subTest(name):
                eng = engine(name)
                u, h = np.random.default_rng(1).normal(0, 0.2, eng.q_u), np.zeros(eng.dim_h)
                zc = eng.eval_neg_log_post(u, h, need_grad=False, newton_steps=25)[3]
                H = eng._louis_hessian(u, h, zc)
                step = 1e-4 * np.random.default_rng(2).normal(size=eng.q_u)
                g = [eng.eval_neg_log_post(u + s * step, h, z_cache=zc, need_grad=True, newton_steps=0)[1] for s in (1, -1)]
                np.testing.assert_allclose(H @ step, 0.5 * (g[0] - g[1]), rtol=2e-3, atol=2e-6)


if __name__ == "__main__":
    unittest.main()

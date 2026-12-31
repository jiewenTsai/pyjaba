"""The structure read from the expressions covers every derivative that is not zero."""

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
                reads = eng._response_reads()
                flat = reads.reshape(eng.q_u, -1).to(torch.float32)
                link = ((flat @ flat.T) > 0).numpy() | eng._prior_links()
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


if __name__ == "__main__":
    unittest.main()

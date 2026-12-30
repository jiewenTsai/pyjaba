"""How the parameters of a model make the rows of the core (`core.py`), and the chain rule back to them.

The predictor must be linear in the latent variables, its other arguments must not read them, and all units must share the nodes
(`shared_nodes.py`). A row is what the responses to one item read. Everything is read from the expressions and the index columns.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .core import Core
from .ops import compiled_kernels
from .sparse_hess import grad_rows

FAMILIES = ("bernoulli", "bern", "ordered_logistic", "ordlogit")


class Rows:
    """The rows of one outcome: `numbers(u, h)` gives (c, o, x), and the core works on them."""

    def __init__(self, eng: Any, nodes: Any, first: np.ndarray, row: np.ndarray, ov: Dict[str, Any]):
        self.eng, self.nodes, self.ov = eng, nodes, ov
        pk = nodes.packs[ov["name"]]
        at = torch.as_tensor(first, device=eng.device)
        env = {k: v[:, :, at] if v.ndim >= 3 and v.shape[2] == len(row) else v for k, v in pk["env"].items()}
        self.pack = {**pk, "env": env, "mask": pk["mask"][:, :, at]}
        self.row = torch.as_tensor(row, device=eng.device)
        self.y = pk["env"][ov["name"]].reshape(-1).to(torch.float64)
        self.n_rows = len(first)
        cells = nodes.cells.to(torch.long)
        self.cells = torch.where(cells < 0, len(row), cells)
        self.core: Optional[Core] = None
        self.use: Optional[torch.Tensor] = None

    @staticmethod
    def build(eng: Any) -> Optional["Rows"]:
        """None when the core does not cover the model."""
        from .solvers_vi import _is_eta_affine_in_theta  # it imports the engine

        nodes = eng._shared
        if nodes is None or eng.d_theta == 0 or eng.l1_disc or len(eng.outcomes) != 1 or eng.q_u + eng.dim_h == 0:
            return None
        ov = eng.outcomes[0]
        if ov["dist"] not in FAMILIES or (ov["dist"] in ("bernoulli", "bern") and ov["link"] == "identity") or not _is_eta_affine_in_theta(eng):
            return None
        _, first, row = np.unique(nodes.reads[ov["name"]], axis=0, return_index=True, return_inverse=True)
        return Rows(eng, nodes, first, row.reshape(-1), ov)

    def numbers(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """([P, I]: slopes, intercept, other arguments of each row; the log prior) for x = (u, h)."""
        eng, d = self.eng, self.eng.d_theta
        env, lp_u, lp_h = eng._unpack_env(x[: eng.q_u], x[eng.q_u :])
        axis = torch.cat([torch.zeros((1, d), device=eng.device), torch.eye(d, device=eng.device)]).unsqueeze(0)
        own = {**{k: v for k, v in env.items() if k not in self.pack["env"]}, **self.pack["env"]}
        eta, extra = eng._eval_outcome_asts(self.pack, own, eng._build_l1_cont_tensors(axis, env), 1)
        eta = eta[0].expand(d + 1, self.n_rows)
        parts, layout = [eta[1:] - eta[:1], eta[:1]], []
        for name in sorted(extra):
            v = extra[name]
            wide = name == "cut"
            v = v.reshape(-1, v.shape[-1]) if wide else v.reshape(-1, 1)
            parts.append(v.expand(self.n_rows, v.shape[1]).T)
            layout.append((name, v.shape[1] if wide else 0))
        if self.core is None:
            self.core = Core(self.ov["dist"], self.ov["link"], tuple(layout))
        return torch.cat(parts), lp_u + lp_h

    def _split(self, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.eng.d_theta
        return n[:d].T, n[d], n[d + 1 :].T

    @compiled_kernels(False)  # torch.compile has no second derivatives
    def curvature(self, x: np.ndarray, prior: bool = True) -> np.ndarray:
        """Exact Hessian of -log p(y | u, h) in x = (u, h), minus that of the log prior unless `prior` is False."""
        eng, p = self.eng, len(x)
        x_t = torch.tensor(x, dtype=torch.float64, device=eng.device, requires_grad=True)
        n, lp = self.numbers(x_t)
        if self.use is None:  # which numbers the parameters move: the others stay out of the products
            moved = (grad_rows(n.reshape(-1), x_t, torch.eye(n.numel(), device=eng.device), n.numel()) != 0).any(dim=1)
            self.use = torch.nonzero(moved).reshape(-1)
        use, z, log_w = self.use, self.nodes.z[0], self.nodes.log_w
        with torch.no_grad():
            T, G, F = self.core.table(*self._split(n.detach()), self.y, self.row, z)
            size = max(16, 200_000 // max(1, len(log_w) * self.cells.shape[1]))
            out = [self.core.units(T, G, self.row, c, use, self.n_rows, log_w) for c in self.cells.split(size)]
            H_n = self.core.curvature(F, sum(o[1] for o in out), self.row, use, self.n_rows) - sum(o[3] for o in out)
        g_n = -sum(o[2] for o in out)
        J = grad_rows(n.reshape(-1)[use], x_t, torch.eye(len(use), device=eng.device), n.numel())
        inner = (g_n * n.reshape(-1)[use]).sum() - (lp if prior else 0.0 * lp)
        g = torch.autograd.grad(inner, x_t, create_graph=True)[0]
        H = J.T @ H_n @ J + grad_rows(g, x_t, torch.eye(p, device=eng.device), n.numel())
        return (0.5 * (H + H.T)).cpu().numpy()

"""The marginal likelihood as one pure function of tensors: value, gradient and exact curvature.

It knows a family of responses, not a model. A row (an item, or an item in a group) has numbers: slopes c, an intercept o and the
other arguments x of the family, such as cut points. The predictor at node z is c'z + o. A cell is a row with one value of y. A model
says how its parameters make the rows, and the chain rule does the rest (`rows.py`).

Nothing here is derived by hand. The log-likelihood is the one of `ops.py`; its derivatives in the predictor and in x come from
`torch.func`, inside the function. So the whole can be compiled, or exported to a file that runs without Python (`export_core()`).
"""

from __future__ import annotations

from typing import Any, List, Tuple

import torch
import torch.fx.experimental.proxy_tensor

from .ops import OUTCOME_REGISTRY


class Core(torch.nn.Module):
    """`extra`: (name, width) of the other arguments of the family; width 0 is one number, without an axis."""

    def __init__(self, dist: str, link: str, extra: Tuple[Tuple[str, int], ...] = ()):
        super().__init__()
        self.dist, self.link, self.extra = dist, link, tuple(extra)

    def loglik(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """log p(y | v) for each element; v [..., 1 + E] is the predictor and then x."""
        x, at = {}, 1
        for name, width in self.extra:
            x[name] = v[..., at : at + width] if width else v[..., at]
            at += max(1, width)
        eta = v[..., 0]
        return OUTCOME_REGISTRY[self.dist](y.expand(eta.shape), eta, torch.ones_like(eta, dtype=torch.bool), self.link, x)

    def cells(self, c, o, x, y, row, z) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """log p of each cell at each node [S, M], and its first [S, M, L] and second [S, M, L, L] derivatives in v."""
        eta = z @ c[row].T + o[row]
        v = torch.cat([eta.unsqueeze(2), x[row].unsqueeze(0).expand(z.shape[0], y.shape[0], x.shape[1])], dim=2)
        total = lambda v: self.loglik(v, y).sum()  # the elements do not meet, so one pass gives the derivatives of all
        first = torch.func.grad(total)
        second = [torch.func.grad(lambda v, k=k: first(v)[..., k].sum())(v) for k in range(v.shape[2])]
        return self.loglik(v, y), first(v), torch.stack(second, dim=3)

    def table(self, c, o, x, y, row, z) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What all units share: log p of each cell [S, M], its slopes [P, M, S] and curvature [M, S, P, P] in (c, o, x) of its row."""
        T, g, H = self.cells(c, o, x, y, row, z)
        B = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)  # d eta / d (c, o)
        G = torch.cat([g[:, :, :1] * B.unsqueeze(1), g[:, :, 1:]], dim=2)
        top = H[:, :, :1, :1] * B[:, None, :, None] * B[:, None, None, :]
        side = H[:, :, :1, 1:] * B[:, None, :, None]
        F = torch.cat([torch.cat([top, side], dim=3), torch.cat([side.transpose(2, 3), H[:, :, 1:, 1:]], dim=3)], dim=2)
        return T, G.permute(2, 1, 0).contiguous(), F.transpose(0, 1).contiguous()

    def units(self, T, G, row, cells, use, n_rows, log_w) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """For some units: log-likelihood, expected counts of the cells [M, S], expected score [U] and the covariance of the score.

        `cells` [N, K] is the cell of each response, M for none. `use`: the numbers p * n_rows + row that move at all.
        """
        N, M, S = cells.shape[0], T.shape[1], T.shape[0]
        unit = torch.arange(N, device=cells.device).unsqueeze(1).expand(N, cells.shape[1])
        W = torch.zeros((N, M + 1), dtype=T.dtype, device=T.device).index_put((unit, cells), torch.ones_like(T[:1, :1]).squeeze(), accumulate=True)[:, :M]
        joint = W @ T.T + log_w
        ll = torch.logsumexp(joint, dim=1)
        r = torch.exp(joint - ll.unsqueeze(1))
        rows, U, P = row[torch.clamp(cells, max=M - 1)], use.shape[0], G.shape[0]
        place = torch.full((P * n_rows,), U, device=cells.device).index_put((use,), torch.arange(U, device=cells.device)).reshape(P, n_rows)
        G = torch.cat([G, torch.zeros_like(G[:, :1])], dim=1)
        score = torch.zeros(((U + 1) * N, S), dtype=T.dtype, device=T.device)  # the last place takes what does not move
        for g, at in zip(G.unbind(0), place.unbind(0)):
            score.index_add_(0, (at[rows] * N + unit).reshape(-1), g[cells.reshape(-1)])
        score = score[: U * N].reshape(U, N * S)
        root = r.sqrt().reshape(-1)
        half = score * root
        mean = (half * root).reshape(U, N, S).sum(dim=2)
        return ll.sum(), W.T @ r, mean.sum(dim=1), half @ half.T - mean @ mean.T

    def curvature(self, F, counts, row, use, n_rows) -> torch.Tensor:
        """Expected complete-data curvature [U, U]: a block for each row."""
        P = F.shape[2]
        block = torch.zeros((n_rows, P, P), dtype=F.dtype, device=F.device).index_add(0, row, (counts[:, :, None, None] * F).sum(dim=1))
        p, i = use // n_rows, use % n_rows
        return -block[i.unsqueeze(1), p.unsqueeze(1), p] * (i.unsqueeze(1) == i)

    def forward(self, c, o, x, y, row, cells, use, z, log_w) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-log-likelihood, its gradient [U] and Hessian [U, U] in the numbers `use` of the rows.

        c [I, d], o [I], x [I, E] are the rows; y [M], row [M] the cells; cells [N, K] the responses; z [S, d], log_w [S] the nodes.
        """
        T, G, F = self.table(c, o, x, y, row, z)
        ll, counts, score, cov = self.units(T, G, row, cells, use, c.shape[0], log_w)
        return -ll, -score, self.curvature(F, counts, row, use, c.shape[0]) - cov


def export_core(core: Core, example: List[torch.Tensor], path: str) -> str:
    """Compile the core ahead of time into the file `path` (.pt2). Units, rows, cells, responses and nodes can have any number."""
    N, K, I, M, S = (torch.export.Dim(k, min=2) for k in ("units", "responses", "rows", "cells", "nodes"))
    U = torch.export.Dim("numbers", min=2)
    shapes = ({0: I}, {0: I}, {0: I}, {0: M}, {0: M}, {0: N, 1: K}, {0: U}, {0: S}, {0: S})
    # First write the derivatives out as ordinary operations: the exporter does not follow `torch.func` itself
    plain = torch.fx.experimental.proxy_tensor.make_fx(core, tracing_mode="symbolic")(*example)
    with torch.no_grad():
        program = torch.export.export(plain, tuple(example), dynamic_shapes=shapes)
    return torch._inductor.aoti_compile_and_package(program, package_path=path)

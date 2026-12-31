"""The layer of theta, integrated out: -log p(y, u, h) as a pure function of x = (u, h) that returns its value and its Hessian.

The layers above need nothing else. All derivatives come from automatic differentiation. `Rows` (`rows.py`) is the fast form for
models whose responses to one item share a table; `Units` below is the form for every other model.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .ops import compiled_kernels
from .sparse_hess import grad_rows, group_seeds, star_coloring

Piece = Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def _along(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, ways: torch.Tensor, size: int, last: bool = False) -> torch.Tensor:
    """The derivatives of f at x along each row of `ways`; `size` numbers in f limit how many go together.

    `last`: nothing differentiates the result again. Then two passes of plain autograd give the same numbers faster.
    """
    if last:
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            out = f(x)
            dummy = torch.zeros_like(out, requires_grad=True)
            return grad_rows(torch.autograd.grad(out, x, dummy, create_graph=True)[0], dummy, ways, size)
    return torch.func.vmap(lambda w: torch.func.jvp(f, (x,), (w,))[1], chunk_size=max(1, 8_000_000 // max(1, size)))(ways)


def _products(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, ways: torch.Tensor, size: int, last: bool = False) -> torch.Tensor:
    """The Hessian of a number f(x) times each row of `ways`."""
    if last:
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            return grad_rows(torch.autograd.grad(f(x), x, create_graph=True)[0], x, ways, size)
    return _along(torch.func.grad(f), x, ways, size)


class Marginal:
    """What both forms share. `pieces(x)`: pure functions x -> (value, Hessian) whose sum is -log p(y, x), with nodes that fit x."""

    eng: Any
    last = False  # does nothing differentiate the pieces? See `_along()`

    def pieces(self, x: torch.Tensor) -> List[Piece]:
        raise NotImplementedError

    @compiled_kernels(False)
    def curvature(self, x: np.ndarray) -> np.ndarray:
        """The Hessian in x = (u, h)."""
        x_t = torch.tensor(x, dtype=torch.float64, device=self.eng.device)
        with torch.no_grad():
            self.last = True
            try:
                H = sum(f(x_t)[1] for f in self.pieces(x_t))
            finally:
                self.last = False
        return (0.5 * (H + H.T)).cpu().numpy()

    @compiled_kernels(False)
    def profile(self, x: np.ndarray, hessian: bool = False) -> np.ndarray:
        """The next layer: the gradient in h of -log p(h | y), or its Hessian, at x = (u(h), h) with u(h) the mode.

        u gets a normal distribution (Laplace), so this is phi(x) = L + log|H_uu| / 2 along the modes. The pieces are added up one at
        a time: the gradient of log|H| / 2 is that of <M, H> / 2 with M = H^-1 held.
        """
        q, x_t = self.eng.q_u, torch.tensor(x, dtype=torch.float64, device=self.eng.device)
        with torch.no_grad():
            pieces = self.pieces(x_t)
            H = sum(f(x_t)[1] for f in pieces)
            M = torch.linalg.inv(H[:q, :q])
            half_trace = lambda f, M: lambda x: 0.5 * (M * f(x)[1][:q, :q]).sum()

            def phi(f: Piece) -> Callable[[torch.Tensor], torch.Tensor]:
                def value(x: torch.Tensor) -> torch.Tensor:
                    L, H = f(x)
                    return L + 0.5 * (M * H[:q, :q]).sum()

                return torch.func.grad(value)

            g = sum(phi(f)(x_t) for f in pieces)
            back = M @ g[:q]
            if not hessian:
                return (g[q:] - H[q:, :q] @ back).cpu().numpy()  # du / dh = -M H_uh
            ways = torch.cat([-M @ H[:q, q:], torch.eye(len(x) - q, device=x_t.device)]).T  # along the modes, one h at a time
            size = max(p.numel() for p in (H, x_t)) * len(x)
            dH = sum(_along(lambda x: f(x)[1], x_t, ways, size) for f in pieces)
            dM = -M @ dH[:, :q, :q] @ M
            dg = sum(
                _along(phi(f), x_t, ways, size) + torch.func.vmap(lambda dM: torch.func.grad(half_trace(f, dM))(x_t), chunk_size=8)(dM)
                for f in pieces
            )
            out = dg[:, q:] - dH[:, q:, :q] @ back - (H[q:, :q] @ (dM @ g[:q] + dg[:, :q] @ M).T).T
        return (0.5 * (out + out.T)).cpu().numpy()


class Units(Marginal):
    """Every model. The Hessian is E[complete-data Hessian] - sum_i Cov(score_i) over the posterior of theta (Louis' identity).

    Numbers of x that no response shares are differentiated together (`owner`), and columns of the complete-data Hessian that do not
    meet come from one product (`star_coloring()`). Both are read from the expressions and the index columns.
    """

    def __init__(self, eng: Any, held: Optional[List[Tuple[torch.Tensor, torch.Tensor, Any]]] = None):
        """`held`: nodes z [B, S, d] and log weights [B, S] for the units idx, in place of those of the quadrature."""
        self.eng, self.P, self.held = eng, eng.q_u + eng.dim_h, held
        self.direct = eng.d_theta == 0 and eng.C_classes == 1  # nothing to integrate
        reads = eng._response_reads(by_unit=self.direct, with_h=True)  # [P, N, K]
        table = None if self.direct or held is not None else eng._shared
        if table is not None:  # what each cell reads
            i, k = torch.nonzero(table.cells >= 0, as_tuple=True)
            cells = torch.zeros((self.P, table.n_cells), dtype=torch.bool, device=eng.device)
            cells[:, table.cells[i, k].to(torch.long)] = reads[:, i, k]
            reads = cells.unsqueeze(1)
            self.W = torch.zeros((eng.n_units, table.n_cells), device=eng.device).index_put((i, table.cells[i, k].to(torch.long)), torch.ones(len(i), device=eng.device), accumulate=True)
        self.owner: List[torch.Tensor] = []
        for j, mine in enumerate(reads):
            o = next((o for o in self.owner if bool((o[mine] == self.P).all())), None)
            if o is None:
                o = torch.full(mine.shape, self.P, dtype=torch.long, device=eng.device)  # P: nobody
                self.owner.append(o)
            o[mine] = j
        flat = reads.reshape(self.P, -1).to(torch.float32)
        link = ((flat @ flat.T) > 0).cpu().numpy() | np.eye(self.P, dtype=bool)
        groups, hub = star_coloring(link)
        eye = torch.eye(self.P + 1, device=eng.device)[:, : self.P]
        self.picks = torch.stack([eye[torch.unique(o)].sum(dim=0) for o in self.owner])
        self.seeds = torch.as_tensor(group_seeds(self.P, groups), device=eng.device)
        # where each entry of the Hessian is among the products [groups, P]; the last place is 0
        at = np.full((self.P, self.P), len(groups) * self.P)
        for c, grp in enumerate(groups):
            for j in grp:
                at[link[j], j] = c * self.P + np.nonzero(link[j])[0]
        at[hub] = at[:, hub].T
        self.at = torch.as_tensor(at, device=eng.device)
        self.z: Any = None

    def _env(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.eng._unpack_env(x[: self.eng.q_u], x[self.eng.q_u :])[0]

    def pieces(self, x: torch.Tensor) -> List[Piece]:
        eng, env = self.eng, self._env(x)
        if self.direct:
            loglik = lambda x: eng._eval_unit_mll_vector(x[: eng.q_u], x[eng.q_u :], {})
            one = torch.ones(eng.n_units, device=eng.device)
            return [self.prior, lambda x: (-loglik(x).sum(), self._hessian(loglik, one, x))]
        if self.held is not None:
            return [self.prior, *(self._own([(z, {})], log_w, idx) for z, log_w, idx in self.held)]
        table = eng._shared_nodes(env)
        if table is not None:
            grids = [(table.z, kw) for kw in eng._classes()]
            parts = [self._shared(grids, table.log_w.repeat(eng.C_classes), self.W[i]) for i, _ in table.parts]
        else:
            parts, modes = [], []
            for idx in eng._unit_chunks():
                with torch.enable_grad():  # the modes of the units come from derivatives in theta
                    grids, log_w, z = eng._own_nodes(env, self.z, 6 if self.z is None else 4, idx)
                parts.append(self._own(grids, log_w, idx))
                modes.append(z)
            if eng.d_theta > 0:
                self.z = [torch.cat(m) for m in zip(*modes)] if eng.l1_disc else torch.cat(modes)
        return [self.prior, *parts]

    def prior(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = lambda x: -sum(self.eng._unpack_env(x[: self.eng.q_u], x[self.eng.q_u :])[1:])
        return f(x), _products(f, x, torch.eye(self.P, device=x.device), self.P, self.last)

    def _hessian(self, terms: Callable[[torch.Tensor], torch.Tensor], w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The Hessian of -sum(w * terms(x)) with w held."""
        products = _products(lambda x: -(w * terms(x)).sum(), x, self.seeds, w.numel(), self.last)
        return torch.cat([products.reshape(-1), x.new_zeros(1)])[self.at]

    def _own(self, grids: Any, log_w: torch.Tensor, idx: Any) -> Piece:
        """Units with nodes of their own."""
        eng, P = self.eng, self.P
        seen = (eng.has_obs_unit if idx is None else eng.has_obs_unit[idx]).to(torch.float64).unsqueeze(1)
        log_w = log_w + torch.cat([-0.5 * (z ** 2).sum(dim=2) - 0.5 * eng.d_theta * np.log(2.0 * np.pi) for z, _ in grids], dim=1)
        B = len(seen)
        terms = lambda x: (lambda env: torch.cat([torch.cat(eng._unit_elements(z, env, unit_idx=idx, **kw), dim=2) for z, kw in grids], dim=1))(self._env(x))
        rows = torch.arange(B, device=eng.device).unsqueeze(1)
        at = [((o if idx is None else o[idx]) * B + rows).reshape(-1) for o in self.owner]

        def piece(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            el = terms(x)  # [B, S, K]
            joint = el.sum(dim=2) + log_w
            r = torch.softmax(joint, dim=1) * seen
            score = 0.0  # [P, B, S]
            for d, i in zip(_along(terms, x, self.picks, el.numel(), self.last), at):
                d = d.transpose(1, 2).reshape(-1, el.shape[1])
                score = score + d.new_zeros(((P + 1) * B, el.shape[1])).index_add(0, i, d)
            score = score[: P * B].reshape(P, B, -1)
            mean = (score * r).sum(dim=2)
            cov = (score * r).reshape(P, -1) @ score.reshape(P, -1).T - mean @ mean.T
            return -(torch.logsumexp(joint, dim=1) * seen[:, 0]).sum(), self._hessian(terms, r.unsqueeze(2), x) - cov

        return piece

    def _shared(self, grids: Any, log_w: torch.Tensor, W: torch.Tensor) -> Piece:
        """Units that read the same table of cells [S, M] at the same nodes."""
        eng, P = self.eng, self.P
        table = lambda x: eng._shared.table(self._env(x), grids)
        own = [torch.nn.functional.one_hot(o[0], P + 1)[:, :P].to(torch.float64) for o in self.owner]
        seen = (W.sum(dim=1) > 0).to(torch.float64)

        def piece(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            T = table(x)
            joint = W @ T.T + log_w
            r = torch.softmax(joint, dim=1) * seen.unsqueeze(1)
            second = torch.einsum("is,im,in->smn", r, W, W)
            A, mean = 0.0, 0.0
            for d, o in zip(_along(table, x, self.picks, T.numel(), self.last), own):
                A, mean = A + d.unsqueeze(1) * o.T, mean + ((r @ d) * W) @ o
            cov = ((A @ second).transpose(0, 1).reshape(P, -1)) @ A.transpose(0, 1).reshape(P, -1).T - mean.T @ mean
            return -(torch.logsumexp(joint, dim=1) * seen).sum(), self._hessian(table, r.T @ W, x) - cov

        return piece

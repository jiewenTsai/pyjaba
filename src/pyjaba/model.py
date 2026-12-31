"""
Native Python API: declare a model whose parts may be `torch.nn.Module` networks.

`Model` only declares. Each call (`hyper`, `param`, `latent`, `add_module`, ...) adds a node to the
graph; network weights are Layer 2 blocks with a Normal prior, and the user's
Python functions are opaque "native" nodes. The one engine (`engine.py`) then does all inference.

Example:
    m = pj.Model(n_units=N)
    m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
    m.latent("theta", pj.Normal(0.0, 1.0))
    m.add_module("net", torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, J)), prior_sd=1.0)

    @m.predictor(family="bernoulli_logit", y=y)
    def eta(params, latent, modules):
        return modules["net"](latent["theta"].unsqueeze(-1)) - params["b"]

    res = m.fit(method="cvb")
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass, fields
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy import special

from .ast_eval import eval_ast
from .engine import FitResult
from .ops import log_prior_block, register_outcome
from .spec_graph import SpecGraph
from .variational import choose_way

ParamArg = Union[float, int, np.ndarray, torch.Tensor, str]  # a string names another node


# ---------------------------------------------------------------------------
# Priors: a name in the engine's prior registry, a bijector, and arguments
# ---------------------------------------------------------------------------

class Prior:
    dist_name: ClassVar[str] = "normal"
    bijector: ClassVar[str] = "identity"

    def args(self) -> List[ParamArg]:
        return [getattr(self, f.name) for f in fields(self)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        args = [
            env[a] if isinstance(a, str) else torch.as_tensor(a, dtype=torch.float64, device=x.device)
            for a in self.args()
        ]
        return log_prior_block(x, x.new_zeros(()), self.dist_name, args)

    def unc_dim(self, shape: Tuple[int, ...]) -> int:
        d = shape[0] if shape else 1
        n = math.prod(shape)
        return {"simplex": max(1, n - 1), "corr": d * (d - 1) // 2, "cov": d * (d + 1) // 2}.get(self.bijector, n)

    def label(self) -> str:
        return f"{type(self).__name__}({', '.join(str(a) if np.ndim(a) == 0 else '...' for a in self.args())})"


@dataclass(frozen=True)
class Normal(Prior):
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0


@dataclass(frozen=True)
class LogNormal(Prior):
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0
    dist_name: ClassVar[str] = "lognormal"
    bijector: ClassVar[str] = "log"


@dataclass(frozen=True)
class HalfNormal(Prior):
    scale: ParamArg = 1.0
    dist_name: ClassVar[str] = "half_normal"
    bijector: ClassVar[str] = "log"


@dataclass(frozen=True)
class HalfT(Prior):
    df: ParamArg = 3.0
    scale: ParamArg = 1.0
    dist_name: ClassVar[str] = "half_t"
    bijector: ClassVar[str] = "log"


@dataclass(frozen=True)
class StudentT(Prior):
    df: ParamArg = 3.0
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0
    dist_name: ClassVar[str] = "student_t"


@dataclass(frozen=True)
class Gamma(Prior):
    concentration: ParamArg = 2.0
    rate: ParamArg = 2.0
    dist_name: ClassVar[str] = "gamma"
    bijector: ClassVar[str] = "log"


@dataclass(frozen=True)
class Exponential(Prior):
    rate: ParamArg = 1.0
    dist_name: ClassVar[str] = "exponential"
    bijector: ClassVar[str] = "log"


@dataclass(frozen=True)
class Beta(Prior):
    concentration1: ParamArg = 2.0
    concentration0: ParamArg = 2.0
    dist_name: ClassVar[str] = "beta"
    bijector: ClassVar[str] = "logit"


@dataclass(frozen=True)
class Uniform(Prior):
    low: ParamArg = 0.0
    high: ParamArg = 1.0
    dist_name: ClassVar[str] = "uniform"
    bijector: ClassVar[str] = "interval"


@dataclass(frozen=True)
class Dirichlet(Prior):
    concentration: ParamArg = 1.0
    dist_name: ClassVar[str] = "dirichlet"
    bijector: ClassVar[str] = "simplex"


@dataclass(frozen=True)
class LKJCorr(Prior):
    eta: ParamArg = 1.0
    dist_name: ClassVar[str] = "lkj_corr"
    bijector: ClassVar[str] = "corr"


@dataclass(frozen=True)
class InvWishart(Prior):
    df: ParamArg = 3.0
    scale: ParamArg = 1.0
    dist_name: ClassVar[str] = "inv_wishart"
    bijector: ClassVar[str] = "cov"


@register_outcome("log_lik")
def _out_log_lik(y, eta, valid_mask, link, extra):
    """The outcome of `@model.log_likelihood`: the function already returns the log density."""
    return eta


def _call(fn: Callable[..., Any], *args: Any) -> Any:
    """Call `fn` with as many leading arguments as it declares."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    n = sum(p.kind in kinds for p in inspect.signature(fn).parameters.values())
    return fn(*args[: max(1, n)])


def _var(name: str) -> Dict[str, Any]:
    return {"kind": "var", "name": name}


def _as_shape(shape: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    return (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)


class Model(SpecGraph):
    """
    A 3-layer model declared in Python: hyperparameters (`hyper`), parameters (`param`) and networks
    (`add_module`), and per-unit latents (`latent` or `discrete_latent`), with one outcome given by
    `@predictor` (a linear predictor for a known family) or `@log_likelihood` (any log density).
    """

    def __init__(self, n_units: int = 0, name: str = "pyjaba_model"):
        self.n_units = int(n_units)
        self.name = str(name)
        self._h: List[Dict[str, Any]] = []
        self._u: List[Dict[str, Any]] = []
        self._latents: List[Dict[str, Any]] = []
        self._states: Optional[torch.Tensor] = None  # [C] or [C, K] table of a discrete latent
        self._state_prior: Optional[Callable[..., torch.Tensor]] = None
        self._modules: Dict[str, Tuple[torch.nn.Module, List[Dict[str, Any]], List[Tuple[str, torch.Size]]]] = {}
        self._prior_fn: Optional[Callable[..., torch.Tensor]] = None
        self._outcome: Optional[Dict[str, Any]] = None
        self._data: Dict[str, np.ndarray] = {"@unit": np.arange(self.n_units).reshape(-1, 1, 1)}
        self._names: set = set()
        self._seed = 1

    # --- Declarations: each adds a node ---

    def _node(self, name: str, prior: Prior, shape: Union[int, Sequence[int]], **extra: Any) -> Dict[str, Any]:
        shp = _as_shape(shape)
        if prior.bijector in ("corr", "cov") and len(shp) == 1:
            shp = (shp[0], shp[0])
        return {
            "var": name, "dist": prior.dist_name, "bijector": prior.bijector, "label": prior.label(),
            "dim": math.prod(shp), "shape": list(shp) or [1], "unc_dim": prior.unc_dim(shp),
            "ordered_axis": None, "fix_vals": None,
            "arg_asts": [self._arg(f"{name}@{i}", a) for i, a in enumerate(prior.args())],
            **extra,
        }

    def _arg(self, key: str, value: ParamArg) -> Dict[str, Any]:
        """A prior argument as a graph node: another node, a constant, or a data array stored under `key`."""
        if isinstance(value, str):
            return _var(value)
        arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        if arr.ndim == 0:
            return {"kind": "const", "val": float(arr)}
        self._data[key] = arr.astype(np.float64)
        return _var(key)

    def _register_name(self, name: str) -> None:
        if name in self._names:
            raise ValueError(f"Duplicate symbol '{name}' in Model '{self.name}'.")
        self._names.add(name)

    def hyper(self, name: str, prior: Prior, shape: Union[int, Tuple[int, ...]] = ()) -> "Model":
        """Layer 3 hyperparameter, integrated by outer AGHQ / PSIS."""
        self._register_name(name)
        self._h.append(self._node(name, prior, shape))
        return self

    def param(
        self, name: str, prior: Prior, shape: Union[int, Tuple[int, ...]] = (),
        ordered: bool = False, ordered_axis: int = 1,
    ) -> "Model":
        """Layer 2 parameter block, integrated by the Laplace approximation."""
        self._register_name(name)
        blk = self._node(name, prior, shape)
        if ordered:
            blk.update(ordered_axis=int(ordered_axis), unc_dim=blk["dim"], label=f"ordered({blk['label']})")
        self._u.append(blk)
        return self

    def add_module(self, name: str, nn_module: torch.nn.Module, prior_sd: ParamArg = 1.0) -> "Model":
        """A network: every weight tensor is a Layer 2 block with prior Normal(0, prior_sd)."""
        if not isinstance(nn_module, torch.nn.Module):
            raise TypeError(f"add_module() expects a torch.nn.Module, got {type(nn_module).__name__}.")
        weights = [(nm, p.shape) for nm, p in nn_module.named_parameters()]
        if sum(shape.numel() for _, shape in weights) == 0:
            raise ValueError(f"Module '{name}' has zero trainable parameters.")
        self._register_name(name)
        blocks = [self._node(f"{name}.{nm}", Normal(0.0, prior_sd), shape.numel()) for nm, shape in weights]
        self._modules[name] = (copy.deepcopy(nn_module).to(torch.float64), blocks, weights)
        return self

    def _check_latent(self, what: str, other: bool) -> None:
        if other:
            raise ValueError("Cannot mix continuous .latent() and .discrete_latent() in the same pyjaba.Model.")
        if self.n_units <= 0:
            raise ValueError(f"Model.{what}() requires n_units > 0 in Model(n_units=...).")

    def latent(self, name: str, prior: Prior = Normal(0.0, 1.0), shape: Union[int, Tuple[int, ...]] = ()) -> "Model":
        """Layer 1 per-unit continuous latent, integrated out. The outcome function sees it as `[N, Q, *shape]`."""
        if not isinstance(prior, Normal):
            raise ValueError(
                f"Model.latent() currently supports only Normal priors (got {type(prior).__name__}); "
                "reparameterize your latent from Normal(0, 1) inside the outcome function."
            )
        self._check_latent("latent", self._states is not None)
        self._register_name(name)
        nd = self._node(name, prior, shape)
        mean, sd = nd["arg_asts"]
        self._latents.append({**nd, "n_cols": nd["dim"], "mean_ast": mean, "sd_ast": sd, "event": _as_shape(shape)})
        return self

    def discrete_latent(
        self, name: str, states: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        log_prior_fn: Optional[Callable[..., torch.Tensor]] = None,
    ) -> "Model":
        """
        Layer 1 per-unit discrete latent, integrated by enumerating the rows of `states` (`[C, K]` or `[C]`).

        The outcome function sees it as `[N, C, K]` (or `[N, C]`). `log_prior_fn(params[, modules])` returns
        log weights `[C]` or `[N, C]`; the default is uniform.
        """
        if self._states is not None:
            raise ValueError("Only one discrete_latent() is supported per Model; pass the joint state table [C, K].")
        self._check_latent("discrete_latent", bool(self._latents))
        st = torch.as_tensor(np.asarray(states), dtype=torch.float64).clone()
        if st.ndim not in (1, 2) or st.shape[0] < 2:
            raise ValueError(f"discrete_latent() `states` must be [C] or [C, K] with C >= 2, got shape {tuple(st.shape)}.")
        self._register_name(name)
        self._states, self._state_name, self._state_prior = st, name, log_prior_fn
        return self

    def _set_outcome(self, **outcome: Any) -> None:
        if self._outcome is not None:
            raise ValueError("A Model has one outcome: register either @predictor or @log_likelihood, once.")
        self._outcome = outcome

    def log_likelihood(self, fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """Decorator: `fn(params[, latent[, modules]])` returns the log density, `[N, Q]` with latents, else any shape."""
        self._set_outcome(fn=fn, dist="log_lik", link="identity", y=None, sigma=None)
        return fn

    def predictor(
        self, fn: Optional[Callable[..., torch.Tensor]] = None, *, family: str = "bernoulli_logit",
        y: Optional[Union[np.ndarray, torch.Tensor]] = None, sigma: Optional[ParamArg] = None,
    ) -> Callable[..., Any]:
        """
        Decorator: `fn(params[, latent[, modules]])` returns the linear predictor of `y` (NaN = missing),
        `[N, Q, ...]` with latents. `family` is "bernoulli_logit" or "normal" (with standard deviation `sigma`).
        """
        fam = str(family).lower()
        if fam not in ("bernoulli_logit", "normal"):
            raise ValueError(f"predictor() supports family='bernoulli_logit' or 'normal', got '{family}'.")
        if y is None:
            raise ValueError("predictor() needs the data `y`; use @model.log_likelihood for a likelihood of your own.")

        def _register(pred_fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
            dist, link = ("normal", "identity") if fam == "normal" else ("bernoulli", "logit")
            y_np = torch.as_tensor(y, dtype=torch.float64).detach().cpu().numpy().copy()
            self._set_outcome(fn=pred_fn, dist=dist, link=link, y=y_np, sigma=1.0 if sigma is None else sigma)
            return pred_fn

        return _register if fn is None else _register(fn)

    def log_prior(self, fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """Decorator: an extra log-prior factor `fn(params[, modules])`."""
        self._prior_fn = fn
        return fn

    # --- The user's functions as native graph nodes ---

    def _split_env(self, env: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Callable[..., Any]]]:
        """Engine environment -> (`params`, `modules`) as the user's functions see them."""
        params = {b["var"]: env[b["var"]] for b in self._h + self._u}

        def bind(name: str) -> Callable[..., Any]:
            net, blocks, weights = self._modules[name]
            w = {nm: env[b["var"]].reshape(shape) for b, (nm, shape) in zip(blocks, weights)}
            dev = env[blocks[0]["var"]].device

            def cast(v: Any) -> Any:
                return v.to(dtype=torch.float64, device=dev) if isinstance(v, torch.Tensor) else v

            return lambda *a, **k: torch.func.functional_call(
                net.to(dev), w, tuple(cast(v) for v in a), {nm: cast(v) for nm, v in k.items()}
            )

        return params, {name: bind(name) for name in self._modules}

    def _eval_units(self, fn: Callable[..., torch.Tensor], env: Dict[str, torch.Tensor], l1: Any) -> torch.Tensor:
        """
        Call `fn(params, latent, modules)` on all N units, as it is written, and return the units
        and latent values the engine asked for.
        """
        params, modules = self._split_env(env)
        if self._states is not None:
            code = l1[self._state_name]  # 1-based state numbers: every state [1, C, 1], or one per unit [N, 1, 1]
            st = self._states.to(code.device)
            out = _call(fn, params, {self._state_name: st.expand(self.n_units, *st.shape)}, modules)
            if code.shape[1] == len(st):
                return out
            out = out.expand(self.n_units, *out.shape[1:])
            return out[torch.arange(self.n_units, device=code.device), code[:, 0, 0] - 1].unsqueeze(1)
        if not self._latents:
            return _call(fn, params, {}, modules)
        unit = env["@unit"].reshape(-1)
        subset = unit.numel() < self.n_units
        latent = {}
        for nd in self._latents:
            v = l1[nd["var"]]
            if subset:
                v = v.new_zeros(self.n_units, *v.shape[1:]).index_copy(0, unit, v)
            latent[nd["var"]] = v.reshape(*v.shape[:2], *nd["event"])
        out = _call(fn, params, latent, modules)
        return out[unit] if subset and out.shape[0] == self.n_units else out

    def _outcome_node(self) -> Tuple[Dict[str, Any], np.ndarray]:
        """The outcome in the engine's layout: `[N, nodes, responses]`, or a flat vector without latents."""
        o, by_unit = self._outcome, bool(self._latents) or self._states is not None
        names = [_var(b["var"]) for b in self._h + self._u]
        weights = [_var(b["var"]) for _, blocks, _ in self._modules.values() for b in blocks]
        latents = [_var(nd["var"]) for nd in self._latents]
        extra: Dict[str, Any] = {}
        if o["y"] is None:
            y = np.zeros((self.n_units, 1, 1) if by_unit else 1)

            def shape_out(t: torch.Tensor) -> torch.Tensor:
                return t.reshape(*t.shape[:2], -1).sum(-1, keepdim=True) if by_unit else t.sum().reshape(1)
        else:
            y = o["y"].reshape(self.n_units, 1, -1) if by_unit else o["y"].reshape(-1)
            # a network inside a predictor: the engine may use the Gauss-Newton part of the curvature
            weights = [{"kind": "call", "fn": "nn_module", "args": weights}] if weights else []

            def shape_out(t: torch.Tensor) -> torch.Tensor:
                return t.reshape(*t.shape[:2], -1) if by_unit else t.expand(o["y"].shape).reshape(-1)

            if o["dist"] == "normal":
                sd = self._arg("@sigma", o["sigma"])
                extra["sd"] = sd if by_unit else {
                    "kind": "native", "args": [sd],
                    "fn": lambda env, l1, n: shape_out(eval_ast(sd, env, context="param", device=env["@unit"].device)),
                }
        eta = {
            "kind": "native", "args": names + weights + latents,
            "fn": lambda env, l1=None, n_units=None: shape_out(self._eval_units(o["fn"], env, l1)),
        }
        return {
            "name": "@outcome", "dist": o["dist"], "link": o["link"], "n_obs": int(y.size), "plate": None,
            "obs_cols": [], "eta_ast": eta, "extra_asts": extra,
        }, y

    # --- The graph (read by SpecGraph: check, summary, plot, fit) ---

    @property
    def _spec(self) -> Dict[str, Any]:
        rng = np.random.default_rng(self._seed + 17)
        nets = [b for _, blocks, _ in self._modules.values() for b in blocks]
        nets = [{**b, "init": rng.normal(0.0, 0.15, size=b["dim"])} for b in nets]  # break hidden-unit symmetry
        layer2 = self._u + nets
        outcomes = [self._outcome_node()[0]] if self._outcome else []
        by_unit = bool(self._latents) or self._states is not None
        disc, factors = [], []
        if self._states is not None:
            prob: Dict[str, Any] = {"kind": "const_vec", "val": [0.0] * len(self._states)}
            if self._state_prior is not None:
                prob = {
                    "kind": "native", "args": [_var(b["var"]) for b in self._h + layer2],
                    "fn": lambda env, l1=None, n_units=None: _call(self._state_prior, *self._split_env(env)),
                }
            disc = [{"var": self._state_name, "dist": "categorical", "n_cols": 1, "prob_link": "logit", "prob_ast": prob}]
        if self._prior_fn is not None:
            factors = [{
                "kind": "native", "args": [_var(b["var"]) for b in self._h + layer2],
                "fn": lambda env, l1=None, n_units=None: _call(self._prior_fn, *self._split_env(env)),
            }]
        n_obs = sum(o["n_obs"] for o in outcomes)
        return {
            "schema_version": "1.0", "certified": True,
            "counts": {
                "d_theta": self.d_theta, "C_classes": max(1, self.n_states), "dim_h": self.dim_h, "q_u": self.q_u,
                "n_units": self.n_units if by_unit else n_obs, "n_obs": n_obs,
            },
            "outcomes": outcomes, "layer1_cont": self._latents, "layer1_disc": disc,
            "layer2_u": layer2, "layer3_h": self._h, "prior_factors": factors,
        }

    @property
    def _clean_data(self) -> Dict[str, np.ndarray]:
        if self._outcome is None:
            raise RuntimeError("No outcome registered. Decorate a function with `@model.predictor(y=...)` or `@model.log_likelihood`.")
        node, y = self._outcome_node()
        return {**self._data, node["name"]: y}

    @property
    def dim_h(self) -> int:
        return sum(b["unc_dim"] for b in self._h)

    @property
    def q_u(self) -> int:
        return sum(b["unc_dim"] for b in self._u) + sum(b["dim"] for _, bs, _ in self._modules.values() for b in bs)

    @property
    def d_theta(self) -> int:
        return sum(nd["n_cols"] for nd in self._latents)

    @property
    def n_states(self) -> int:
        return 0 if self._states is None else len(self._states)

    def _title(self) -> str:
        return f"pyjaba.Model('{self.name}'"

    @property
    def _node_meta(self) -> List[Dict[str, Any]]:
        def node(name: str, layer: str, dist: str, shape: Sequence[int], parents: List[str]) -> Dict[str, Any]:
            shape_str = f"({'x'.join(str(s) for s in shape)})"
            return {"name": name, "layer": layer, "dist": dist, "shape_str": shape_str, "parents": parents}

        def refs(b: Dict[str, Any]) -> List[str]:
            return [a["name"] for a in b["arg_asts"] if a["kind"] == "var" and a["name"] in self._names]

        out = [node(b["var"], "layer3_h", b["label"], b["shape"], refs(b)) for b in self._h]
        out += [node(b["var"], "layer2_u", b["label"], b["shape"], refs(b)) for b in self._u]
        for name, (_, blocks, _) in self._modules.items():
            n_w = sum(b["dim"] for b in blocks)
            out.append(node(name, "layer2_u", f"nn.Module({n_w}w)", [n_w], refs(blocks[0])))
        out += [node(b["var"], "layer1", b["label"], [self.n_units, *b["event"]], refs(b)) for b in self._latents]
        if self._states is not None:
            out.append(node(self._state_name, "layer1", f"Discrete({self.n_states})", [self.n_units, *self._states.shape], []))
        if self._outcome is not None:
            fn_name = getattr(self._outcome["fn"], "__name__", "outcome")
            shape = [self.n_units] if self._outcome["y"] is None else self._outcome["y"].shape
            out.append(node(fn_name, "outcome", self._outcome["dist"], shape, [nd["name"] for nd in out]))
        return out

    # --- Inference: hand the graph to the engine ---

    def check(self, **kwargs: Any) -> Dict[str, Any]:
        """Dry run: finite log density and gradients at the starting values."""
        return {**super().check(**kwargs), "n_states": self.n_states}

    def fit(self, method: str = "variational", seed: int = 1, **kwargs: Any) -> FitResult:
        """
        Fit with any engine solver; `kwargs` go to it (see `variational.solve_variational`).

        `curvature="ggn" | "louis_ggn" | "fisher_mc"` needs `@predictor`; `@log_likelihood` uses the Hessian.
        """
        o = self._outcome
        if o is not None and o["y"] is None and str(kwargs.get("curvature", "auto")).lower() not in ("auto", "hessian"):
            raise ValueError(
                f"curvature='{kwargs['curvature']}' needs a linear predictor: register the outcome with "
                "@model.predictor(family=..., y=...), or use curvature='hessian'."
            )
        normal = method == "variational" and choose_way(self._spec["counts"]["d_theta"], *(kwargs.get(k) for k in ("theta", "parameters", "hyper")))[0] == "normal"
        if method == "iwvi" or normal:
            if str(kwargs.get("rule") or "mc") == "mc" and not kwargs.get("amortized"):
                kwargs.setdefault("batch_size", max(1, self.n_units))  # a native outcome is evaluated on all units
        self._seed = int(seed)
        res = super().fit(method=method, seed=seed, **kwargs)
        st = res._laplace_state
        if st is not None:
            res.diagnostics.update(u_hat=st["u_hat"], h_hat=st["h_hat"])
            if self._states is not None:
                post = st["engine"]._freeze_layer1_posterior(st["u_hat"], st["h_hat"])["r_post"].cpu().numpy()
                table = self._states.numpy().reshape(self.n_states, -1)
                res.unit_probs, res.unit_mean = post, post @ table
                res.unit_sd = np.sqrt(np.maximum(post @ table ** 2 - res.unit_mean ** 2, 0.0))
        return res

    def predict_curve(
        self, result: FitResult, eta_fn: Callable[..., torch.Tensor],
        family: str = "bernoulli_logit", level: float = 0.95,
    ) -> Dict[str, np.ndarray]:
        """
        Delta method for `eta_fn(params[, modules])`: mean, sd and interval of eta, and for
        `family="bernoulli_logit"` the probability averaged over eta (MacKay's probit approximation).
        """
        if family not in ("bernoulli_logit", "normal"):
            raise ValueError(f"predict_curve() supports family='bernoulli_logit' or 'normal', got '{family}'.")
        out = result.predict_curve(level=level, eta_fn=lambda env: _call(eta_fn, *self._split_env(env)))
        if family == "bernoulli_logit":
            out["prob_mean"] = special.expit(out["eta_mean"] / np.sqrt(1.0 + (math.pi / 8.0) * out["eta_sd"] ** 2))
            out["prob_lower"] = special.expit(out["eta_lower"])
            out["prob_upper"] = special.expit(out["eta_upper"])
        return out

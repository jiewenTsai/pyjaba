# Extending `pyjaba` (and `jaba.torch`)

`pyjaba` exposes **5 decorator registries** so researchers and package authors can add custom inference algorithms, priors, likelihoods, parameter bijectors, and AST math functions without modifying core engine code.

All 5 core registries are shared verbatim with `jaba.torch`'s bundled Python worker (`inst/python/jaba_py/`).

---

## 1. Custom Solvers (`@register_solver`)

Start with the four commented plugins in [`examples/plugins/`](examples/plugins). They need no engine internals:

| File | You write | Same answer from |
|---|---|---|
| `gvaq.py` | the objective of one unit, one line | `fit(theta="normal", K=1)` |
| `gva.py` | the same objective by Monte Carlo, for any predictor | the same, up to simulation error |
| `parts.py` | which parts to use: two objectives, one after the other | `fit(theta="normal", K=64)` |
| `amvi.py` | a training loop with a neural encoder | `fit(theta="normal", amortized=True)` |

Run the file once (`import gvaq`, or `runpy.run_path("examples/plugins/gvaq.py")`), then `g.fit(method="gvaq")`. `gvaq` and `amvi`
need a predictor that the engine can read: a `pj.SpecGraph`, not a `pj.Model`. In R:
`register_torch_solver("gvaq", file = system.file("plugins/gvaq.py", package = "jaba.torch"))`.

### Your objective, our optimiser, or the other way round

A fit has three parts, and each can be replaced:

| Part | Yours | Ready-made |
|---|---|---|
| objective of one unit | `@variational_objective` | `ctx.elbo_1d_gh()`, `ctx.log_joint(z)`, `ctx.entropy`, ... |
| layer: solves the units, returns value, gradient, curvature | any object with `value_grad(x)`, `curvature(x)`, `moved(x)` | `prob.normal_units(objective)`, `HyperLayer`, `Units` |
| optimiser of the outer parameters | `prob.settle(layer, search=yours)`, or a loop of your own | `prob.settle(layer)`: natural gradient steps |

`@variational_objective` uses natural gradient steps for the units and for the parameters. Nothing is asked of the objective but a
maximum in the mean and covariance of each unit; one without it (an importance-weighted bound on fixed draws) needs
`optimizer="lbfgs"` or a loop of your own. [`parts.py`](examples/plugins/parts.py) puts the parts together by hand.

What the objective gets, for N units and d latent dimensions (`z` is standard normal under the prior):

| `ctx.` | Shape | What it is |
|---|---|---|
| `params["b"]` | as in the model | a parameter on its own scale |
| `sample_z(K, return_log_q=True)` | `[N, K, d]`, `[N, K]` | draws of q, and log q of each |
| `log_joint(z)` | `[N, K]` | log p(answers of the unit, z) |
| `log_lik(z)` | `[N, K]` | log p(answers of the unit given z) |
| `mu`, `log_sd`, `L` | `[N, d]`, `[N, d]`, `[N, d, d]` | the normal q: mean, log sd, Cholesky factor |
| `kl_neg`, `entropy` | `[N]` | minus the distance of the normal q from the prior; its entropy |
| `elbo_1d_gh()` | `[N]` | the bound for a normal q, by quadrature, for a linear predictor |

Return one number for each unit, `[N]`: larger is better.

### Another distribution for theta

Give `q`, a function that turns `n_phi` free numbers for each unit into a `torch.distributions` object. They start at 0:

```python
from torch.distributions import StudentT

@variational_objective("robust", q=lambda phi: StudentT(5.0, phi[:, :1], 0.7 * phi[:, 1:].exp()), n_phi=2)
def robust(ctx, K=1000):
    z, log_q = ctx.sample_z(K, return_log_q=True)
    return (ctx.log_joint(z) - log_q).mean(dim=1)
```

PyTorch draws, gives log q and all derivatives. When the distribution has quantiles (`icdf()`: `Normal`, `Uniform`, `Weibull`, and
any `TransformedDistribution` of them), `sample_z()` uses evenly spread points and `K = 64` is enough; `StudentT` has none, so it needs
many random draws. [`shash.py`](examples/plugins/shash.py) makes a skewed q this way.

The rest of this section shows the lowest level, a solver that works on the engine itself.

Register a new solver `fn(engine, seed=1, ...) -> FitResult`. `m.fit(method=..., ...)` passes its arguments on, and one that the solver does not name is an error:

```python
import time
import numpy as np
from scipy import optimize
import pyjaba as pj
from pyjaba import FitResult, register_solver

@register_solver("map_only")
def solve_map_only(eng, seed=1):
    t0 = time.perf_counter()
    u0, h0 = eng._smart_init()
    q_u, dim_h = eng.q_u, eng.dim_h
    x0 = np.concatenate([u0, h0])

    def obj(x):
        val, gu, gh, _ = eng.eval_neg_log_post(x[:q_u], x[q_u:], need_grad=True)
        return val, np.concatenate([gu, gh])

    opt = optimize.minimize(obj, x0, method="L-BFGS-B", jac=True)
    draws_nat = eng._to_natural_batch(opt.x[:q_u][None, :], opt.x[q_u:][None, :])
    est = draws_nat[0]
    p = len(est)
    return FitResult(
        par_names=eng.par_names,
        estimate=est,
        sd=np.zeros(p),
        vcov=np.zeros((p, p)),
        draws=draws_nat,
        log_evidence=-float(opt.fun),
        converged=bool(opt.success),
        unit_mean=None,
        unit_sd=None,
        diagnostics={"method": "map_only", "fit_sec": time.perf_counter() - t0},
    )

# Now usable directly via m.fit(method="map_only")!
```

---

## 2. Custom Priors (`@register_prior`)

Signature: `fn(x, nat, log_jac, args, aux_chol) -> scalar Tensor`

A prior is a log density, and its registration says two things about its arguments:

- `location`: the position in `args` of the argument that only moves the density (leave it out when there is none). A
  parameter read by any other argument is an unknown scale or shape: the joint density then has no mode, and a solver
  that maximises over both stops and says what to use instead.
- `elementwise=True`: the elements of `x` are independent given the arguments. This keeps the curvature sparse. Leave it
  out when the elements depend on each other (a random walk, a multivariate normal).

```python
import torch
from pyjaba import register_prior

@register_prior("laplace_prior", "double_exp", location=0, elementwise=True)
def _prior_laplace(x, nat, log_jac, args, aux_chol):
    loc = args[0] if len(args) >= 1 else torch.tensor(0.0, dtype=torch.float64, device=x.device)
    scale = torch.clamp(args[1] if len(args) >= 2 else torch.tensor(1.0, dtype=torch.float64, device=x.device), min=1e-12)
    lp = -torch.log(2.0 * scale) - torch.abs(x - loc) / scale
    return lp.sum() + log_jac
```

A prior that is a `torch.distributions` class with independent elements needs no function: add one row to `TORCH_PRIORS`
in `ops.py` (the class, torch's argument names in our order, the defaults). The argument that torch calls `loc` is the location.

A name that is not registered stops with the line to write: `@register_prior("gumbel")`.

---

## 3. Custom Outcomes (`@register_outcome`)

Signature: `fn(y, eta, valid_mask, link, extra) -> elementwise log-lik Tensor`

```python
import torch
from pyjaba import register_outcome

@register_outcome("shifted_normal")
def _out_shifted_normal(y, eta, valid_mask, link, extra):
    y_s = torch.where(valid_mask, y.to(torch.float64), torch.zeros_like(eta))
    eta_s = torch.where(valid_mask, eta, torch.zeros_like(eta))
    sd = torch.clamp(extra.get("sd", torch.ones_like(eta_s)), min=1e-12)
    return -0.5 * ((y_s - eta_s) / sd) ** 2 - torch.log(sd)
```

---

## 4. Custom Bijectors (`@register_bijector`)

Because `pyjaba` uses a single unified PyTorch bijector path for both autograd and post-sampling natural-scale draws, registering a bijector once automatically keeps optimization, Hessian evaluation, and posterior draws 100% consistent.

The built-in `identity`, `log` and `interval` are transforms of `torch.distributions`, which also give the log Jacobian: a new one of this kind is one row in the list above `_bij_logit` in `ops.py`, for example `("above_one", td.biject_to(constraints.greater_than(1.0)))`. Anything else is a function:

```python
import torch
import torch.nn.functional as F
from pyjaba import register_bijector
from pyjaba.ops import reshape_fortran

@register_bijector("softplus_positive", elementwise=True)
def _bij_softplus_pos(unc, shp, p_args):
    nat = F.softplus(unc)
    # d/du softplus(u) = sigmoid(u); log sigmoid(u) = -softplus(-u)
    log_jac = (-F.softplus(-unc)).sum()
    return reshape_fortran(nat, shp), log_jac, None
```

The registration also says two things about the transform:

- `elementwise=True`: each element moves alone. Then single elements can be fixed, and the
  curvature stays sparse.
- `size`: how many unconstrained numbers a variable of a shape has, when it is not one for each element:
  `@register_bijector("my_simplex", size=lambda shp: shp[0] - 1)`. `Prior.unc_dim()` reads it.

---

## 5. Custom AST Operators (`@register_op`)

Add new functions that the expressions of a compiled graph can call:

```python
import torch
from pyjaba import register_op

@register_op("gelu")
def _op_gelu(x):
    return torch.nn.functional.gelu(x)
```

---

## Syncing Extensions into `jaba.torch` (R Package)

`jaba.torch` bundles the core Python engine (`ops.py`, `sparse_hess.py`, `ast_eval.py`, `engine.py`, `worker.py`) inside `gh_latest/jaba.torch/inst/python/jaba_py/`.

After editing or registering built-in solvers/priors/outcomes/ops in `gh_latest/pyjaba/src/pyjaba/`:

1. Run the sync script from the workspace root:
   ```bash
   bash scripts/sync_pyjaba.sh
   ```
2. Verify zero drift in CI:
   ```bash
   bash scripts/sync_pyjaba.sh --check
   ```
3. Because `worker.py` dispatches dynamically through `SOLVER_REGISTRY`, any newly registered solver in `engine.py` is automatically announced in the worker's startup banner (`ready$solvers`) and immediately callable from R without modifying `worker.py`.

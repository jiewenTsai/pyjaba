"""
A model as a compiled graph: check it, print it, draw it, fit it.

`SpecGraph(spec, data)` takes a graph as `jaba.graph::graph_gllvam_spec()` writes it; `pyjaba.Model` builds one from
Python declarations.
"""

from __future__ import annotations

import copy
import html
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .ast_eval import ast_names
from .engine import FitResult, GLLVAMPyTorchEngine


_LAYER_STYLE = {
    "layer3_h": ("#FFF3E0", "#E65100", "Layer 3: Hyperparameters"),
    "layer2_u": ("#E3F2FD", "#1565C0", "Layer 2: Parameters / Modules"),
    "layer1":   ("#F3E5F5", "#6A1B9A", "Layer 1: Integrated Latents"),
    "outcome":  ("#E8F5E9", "#2E7D32", "Observed Outcomes"),
}


def render_dag_svg(
    node_infos: List[Dict[str, Any]],
    edges: List[Tuple[str, str]],
    title: str = "pyjaba Graphical Model",
) -> str:
    """
    Pure-Python zero-dependency layered DAG SVG renderer.
    Displays cleanly inline in Jupyter (`_repr_svg_()`) and saves directly to `.svg`.
    """
    layer_order = ["layer3_h", "layer2_u", "layer1", "outcome"]
    by_layer: Dict[str, List[Dict[str, Any]]] = {k: [] for k in layer_order}
    for nd in node_infos:
        lk = nd["layer"] if nd["layer"] in by_layer else "layer2_u"
        by_layer[lk].append(nd)
    active_layers = [lk for lk in layer_order if by_layer[lk]]

    box_w = 172
    box_h = 54
    h_gap = 28
    v_gap = 64
    pad_x = 40
    pad_top = 64
    pad_bottom = 52

    max_cols = max((len(by_layer[lk]) for lk in active_layers), default=1)
    content_w = max(560, max_cols * box_w + max(0, max_cols - 1) * h_gap)
    svg_w = content_w + 2 * pad_x
    svg_h = pad_top + len(active_layers) * box_h + max(0, len(active_layers) - 1) * v_gap + pad_bottom

    pos: Dict[str, Tuple[float, float]] = {}
    for row_idx, lk in enumerate(active_layers):
        row_nodes = by_layer[lk]
        row_w = len(row_nodes) * box_w + max(0, len(row_nodes) - 1) * h_gap
        start_x = pad_x + (content_w - row_w) / 2.0
        y = pad_top + row_idx * (box_h + v_gap)
        for col_idx, nd in enumerate(row_nodes):
            x = start_x + col_idx * (box_w + h_gap)
            pos[nd["name"]] = (x, y)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" style="font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #FFFFFF;">',
        "  <defs>",
        '    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#607D8B"/>',
        "    </marker>",
        "  </defs>",
        f'  <text x="{svg_w / 2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="#212121">{html.escape(title)}</text>',
    ]

    # Subtle layer bands & labels
    for row_idx, lk in enumerate(active_layers):
        y = pad_top + row_idx * (box_h + v_gap)
        fill_c, stroke_c, label = _LAYER_STYLE[lk]
        lines.append(
            f'  <rect x="14" y="{y - 14:.1f}" width="{svg_w - 28}" height="{box_h + 24}" '
            f'rx="8" fill="{fill_c}" fill-opacity="0.32" stroke="{stroke_c}" stroke-opacity="0.22" stroke-dasharray="4 3"/>'
        )
        lines.append(
            f'  <text x="24" y="{y - 2:.1f}" font-size="10" font-weight="600" fill="{stroke_c}">{html.escape(label)}</text>'
        )

    # Edges (smooth cubic Beziers)
    for src, dst in edges:
        if src not in pos or dst not in pos:
            continue
        sx, sy = pos[src]
        dx, dy = pos[dst]
        x1 = sx + box_w / 2.0
        y1 = sy + box_h
        x2 = dx + box_w / 2.0
        y2 = dy
        if abs(sy - dy) < 1e-3:
            # Same-layer horizontal edge (arc slightly above)
            x1 = sx + box_w if dx > sx else sx
            y1 = sy + box_h / 2.0
            x2 = dx if dx > sx else dx + box_w
            y2 = dy + box_h / 2.0
            cx = (x1 + x2) / 2.0
            cy = y1 - 24.0
            d_path = f"M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}"
        else:
            if dy < sy:
                y1, y2 = sy, dy + box_h
            mid_y = (y1 + y2) / 2.0
            d_path = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {mid_y:.1f}, {x2:.1f} {mid_y:.1f}, {x2:.1f} {y2:.1f}"
        lines.append(
            f'  <path d="{d_path}" fill="none" stroke="#607D8B" stroke-width="1.5" marker-end="url(#arrow)"/>'
        )

    # Nodes
    for nd in node_infos:
        nm = nd["name"]
        x, y = pos[nm]
        lk = nd["layer"] if nd["layer"] in _LAYER_STYLE else "layer2_u"
        fill_c, stroke_c, _ = _LAYER_STYLE[lk]
        rx = "26" if lk == "layer1" else "10"
        sw = "2.4" if lk == "outcome" else "1.6"
        lines.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="{rx}" '
            f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="{sw}"/>'
        )
        if lk == "outcome":
            lines.append(
                f'  <rect x="{x + 3.5:.1f}" y="{y + 3.5:.1f}" width="{box_w - 7}" height="{box_h - 7}" rx="7" '
                f'fill="none" stroke="{stroke_c}" stroke-width="0.9" stroke-opacity="0.65"/>'
            )
        sub = f"{nd.get('dist', '')}  {nd.get('shape_str', '')}".strip()
        if len(sub) > 26:
            sub = sub[:23] + "..."
        lines.append(
            f'  <text x="{x + box_w / 2:.1f}" y="{y + 23:.1f}" text-anchor="middle" '
            f'font-size="13" font-weight="700" fill="#1A1A1A">{html.escape(nm)}</text>'
        )
        lines.append(
            f'  <text x="{x + box_w / 2:.1f}" y="{y + 41:.1f}" text-anchor="middle" '
            f'font-size="10.5" fill="#424242">{html.escape(sub)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


class SpecGraph:
    """
    A model as a compiled graph (Schema v1.0) and its data. Checking, printing, drawing and fitting read only these.
    """

    def __init__(self, spec: Mapping[str, Any], data: Mapping[str, np.ndarray]):
        self._spec, self._clean_data = dict(spec), dict(data)

    def _title(self) -> str:
        return f"SpecGraph (schema v{self._spec['schema_version']}"

    @property
    def _node_meta(self) -> List[Dict[str, Any]]:
        """One row per variable: name, layer, distribution, shape, and the variables its expressions read."""
        s = self._spec
        rows = [(b, layer, b["shape"]) for layer in ("layer3_h", "layer2_u") for b in s[layer]]
        rows += [(b, "layer1", b["shape"]) for b in s["layer1_cont"] + s["layer1_disc"]]
        rows += [({"var": o["name"], **o}, "outcome", [o["n_obs"]]) for o in s["outcomes"]]
        names, out = {b["var"] for b, _, _ in rows}, []
        for b, layer, shape in rows:
            asts = [v for k, v in b.items() if k.endswith("_ast")]
            asts += [*b.get("arg_asts", []), *b.get("extra_asts", {}).values()]
            out.append({
                "name": b["var"], "layer": layer, "shape_str": f"({'x'.join(str(n) for n in shape)})",
                "dist": f"ordered({b['dist']})" if b.get("ordered_axis") else b["dist"],
                "parents": sorted(set().union(*(ast_names(a) for a in asts)) & names),
            })
        return out

    @property
    def _edges(self) -> List[Tuple[str, str]]:
        return [(p, nd["name"]) for nd in self._node_meta for p in nd["parents"]]

    @property
    def spec(self) -> Dict[str, Any]:
        """Return a deep copy of the Schema v1.0 GLLVAM specification dictionary."""
        return copy.deepcopy(self._spec)

    def to_spec(self) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Return `(spec, clean_data)` ready for `GLLVAMPyTorchEngine`."""
        return copy.deepcopy(self._spec), dict(self._clean_data)

    # --- Dry-Run Verification & Diagnostics ---

    def check(self, n_gh: int = 7, threads: int = 1, device: str = "cpu") -> Dict[str, Any]:
        """
        Compile the model and execute a single PyTorch float64 forward + backward autograd pass
        at initial values, verifying shapes, finite log-density, finite gradients, and layer partition.
        """
        eng = GLLVAMPyTorchEngine(self._spec, self._clean_data, n_gh=n_gh, threads=threads, device=device)
        u0, h0 = eng._smart_init()
        neg_lp, gu, gh, _ = eng.eval_neg_log_post(u0, h0, need_grad=True, newton_steps=2)

        lp_val = -float(neg_lp)
        gu_ok = bool(np.all(np.isfinite(gu))) if gu.size > 0 else True
        gh_ok = bool(np.all(np.isfinite(gh))) if gh.size > 0 else True
        lp_ok = bool(math.isfinite(lp_val))
        ok = lp_ok and gu_ok and gh_ok

        grad_norm_u = float(np.linalg.norm(gu)) if gu.size > 0 else 0.0
        grad_norm_h = float(np.linalg.norm(gh)) if gh.size > 0 else 0.0
        c = self._spec["counts"]

        l1_c = [b["var"] for b in self._spec["layer1_cont"]]
        l1_d = [b["var"] for b in self._spec["layer1_disc"]]
        l2_u = [b["var"] for b in self._spec["layer2_u"]]
        l3_h = [b["var"] for b in self._spec["layer3_h"]]
        outs = [o["name"] for o in self._spec["outcomes"]]

        lines = [
            f"pyjaba.check() {'PASSED' if ok else 'FAILED'} (schema v{self._spec['schema_version']}, certified={self._spec['certified']})",
            f"  Layer 3 (Hyperparameters, dim_h={c['dim_h']}): {', '.join(l3_h) or 'none'}",
            f"  Layer 2 (Parameters, q_u={c['q_u']}, colors={eng.n_colors}): {', '.join(l2_u) or 'none'}",
            f"  Layer 1 (Latents, d_theta={c['d_theta']}, C_classes={c['C_classes']}): {', '.join(l1_c + l1_d) or 'none'}",
            f"  Outcomes (n_units={c['n_units']}, n_obs={c['n_obs']}): {', '.join(outs)}",
            f"  Initial log-posterior = {lp_val:.4f} (finite={lp_ok})",
            f"  Autograd norms: ||grad_u|| = {grad_norm_u:.4f} (finite={gu_ok}), ||grad_h|| = {grad_norm_h:.4f} (finite={gh_ok})",
        ]
        report = "\n".join(lines)
        if not ok:
            raise RuntimeError(report)

        return {
            "ok": ok,
            "log_post": lp_val,
            "grad_norm_u": grad_norm_u,
            "grad_norm_h": grad_norm_h,
            "layer1_cont": l1_c,
            "layer1_disc": l1_d,
            "layer2_u": l2_u,
            "layer3_h": l3_h,
            "outcomes": outs,
            "d_theta": c["d_theta"],
            "C_classes": c["C_classes"],
            "dim_u": c["q_u"],
            "dim_h": c["dim_h"],
            "n_units": c["n_units"],
            "n_obs": c["n_obs"],
            "n_colors": eng.n_colors,
            "report": report,
        }

    # --- Printing & Visualizations ---

    def summary(self) -> str:
        """Return a clean English ASCII table of all nodes, layers, distributions, shapes, and parents."""
        c = self._spec["counts"]
        layer_labels = {
            "layer3_h": "Layer 3 (Hyper)",
            "layer2_u": "Layer 2 (Param)",
            "layer1":   "Layer 1 (Latent)",
            "outcome":  "Outcome",
        }
        lines = [
            f"{self._title()}, d_theta={c['d_theta']}, C={c['C_classes']}, "
            f"q_u={c['q_u']}, dim_h={c['dim_h']}, n_units={c['n_units']}, n_obs={c['n_obs']})",
            f"  {'Node':<14s} {'Layer':<18s} {'Distribution':<26s} {'Shape':<10s} {'Parents'}",
            "  " + "-" * 84,
        ]
        for nd in self._node_meta:
            parents_str = ", ".join(nd["parents"]) if nd["parents"] else "-"
            dist_s = nd["dist"][:25]
            lines.append(
                f"  {nd['name']:<14s} {layer_labels[nd['layer']]:<18s} {dist_s:<26s} {nd['shape_str']:<10s} {parents_str}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def mermaid(self) -> str:
        """Return a valid Mermaid `flowchart TD` diagram string with layer subgraphs and styling."""
        lines = [
            "flowchart TD",
            "  classDef hyper fill:#FFF3E0,stroke:#E65100,stroke-width:1.5px,color:#1A1A1A;",
            "  classDef param fill:#E3F2FD,stroke:#1565C0,stroke-width:1.5px,color:#1A1A1A;",
            "  classDef latent fill:#F3E5F5,stroke:#6A1B9A,stroke-width:1.5px,color:#1A1A1A;",
            "  classDef outcome fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1A1A1A;",
        ]
        cls_map = {
            "layer3_h": ("L3", "Layer 3: Hyperparameters", "hyper"),
            "layer2_u": ("L2", "Layer 2: Parameters", "param"),
            "layer1":   ("L1", "Layer 1: Integrated Latents", "latent"),
            "outcome":  ("OUT", "Observed Outcomes", "outcome"),
        }
        for lk in ("layer3_h", "layer2_u", "layer1", "outcome"):
            sub_nodes = [nd for nd in self._node_meta if nd["layer"] == lk]
            if not sub_nodes:
                continue
            sg_id, sg_title, css = cls_map[lk]
            lines.append(f'  subgraph {sg_id}["{sg_title}"]')
            for nd in sub_nodes:
                lbl = f"{nd['name']}\\n{nd['dist']} {nd['shape_str']}".replace('"', "'")
                nid = f"n_{nd['name'].replace('.', '_')}"
                if lk == "layer1":
                    lines.append(f'    {nid}(["{lbl}"]):::{css}')
                else:
                    lines.append(f'    {nid}["{lbl}"]:::{css}')
            lines.append("  end")
        for src, dst in self._edges:
            s_id = f"n_{src.replace('.', '_')}"
            d_id = f"n_{dst.replace('.', '_')}"
            lines.append(f"  {s_id} --> {d_id}")
        return "\n".join(lines)

    def dot(self) -> str:
        """Return a valid Graphviz DOT diagram string with layer clusters."""
        lines = [
            "digraph pyjaba_graph {",
            '  rankdir=TB;',
            '  node [fontname="Helvetica", fontsize=11, style="filled"];',
        ]
        style_map = {
            "layer3_h": ("cluster_l3", "Layer 3: Hyperparameters", "#FFF3E0", "#E65100", "box"),
            "layer2_u": ("cluster_l2", "Layer 2: Parameters", "#E3F2FD", "#1565C0", "box"),
            "layer1":   ("cluster_l1", "Layer 1: Integrated Latents", "#F3E5F5", "#6A1B9A", "ellipse"),
            "outcome":  ("cluster_out", "Observed Outcomes", "#E8F5E9", "#2E7D32", "box"),
        }
        for lk in ("layer3_h", "layer2_u", "layer1", "outcome"):
            sub_nodes = [nd for nd in self._node_meta if nd["layer"] == lk]
            if not sub_nodes:
                continue
            cid, title, fillc, colorc, shape = style_map[lk]
            lines.append(f'  subgraph {cid} {{')
            lines.append(f'    label="{title}"; style=dashed; color="{colorc}";')
            for nd in sub_nodes:
                lbl = f"{nd['name']}\\n{nd['dist']} {nd['shape_str']}".replace('"', '\\"')
                extra = ", peripheries=2" if lk == "outcome" else ""
                lines.append(
                    f'    "{nd["name"]}" [label="{lbl}", shape={shape}, fillcolor="{fillc}", color="{colorc}"{extra}];'
                )
            lines.append("  }")
        for src, dst in self._edges:
            lines.append(f'  "{src}" -> "{dst}";')
        lines.append("}")
        return "\n".join(lines)

    def to_svg(self, title: str = "pyjaba Graphical Model") -> str:
        """Render the layered graphical model as a standalone zero-dependency SVG string."""
        return render_dag_svg(self._node_meta, self._edges, title=title)

    def _repr_svg_(self) -> str:
        return self.to_svg()

    def plot(self, path: Optional[str] = None, title: str = "pyjaba Graphical Model") -> str:
        """
        Render the model DAG to SVG. If `path` is provided, writes the SVG file and returns `path`;
        otherwise returns the SVG markup string.
        """
        svg = self.to_svg(title=title)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(svg)
            return str(path)
        return svg

    # --- Fitting ---

    def fit(
        self,
        method: str = "cvb",
        n_gh: int = 11,
        threads: int = 1,
        device: str = "cpu",
        **kwargs: Any,
    ) -> FitResult:
        """Compile and fit this graphical model using the specified solver (default `'cvb'`)."""
        if "points" in kwargs:
            n_gh = int(kwargs.pop("points"))
        if "S" in kwargs and "S_draws" not in kwargs:
            kwargs["S_draws"] = int(kwargs.pop("S"))
        if "M" in kwargs and "M_psis" not in kwargs:
            kwargs["M_psis"] = int(kwargs.pop("M"))
        eng = GLLVAMPyTorchEngine(self._spec, self._clean_data, n_gh=n_gh, threads=threads, device=device)
        self._last_engine = eng
        return eng.fit(method=method, **kwargs)

    def predict_curve(
        self,
        result: FitResult,
        outcome: Optional[str] = None,
        theta: Optional[Any] = None,
        level: float = 0.95,
        eta_fn: Optional[Any] = None,
    ) -> Dict[str, np.ndarray]:
        """Curves with intervals from a `cvb()` fit, by the delta method (see the engine)."""
        return result.predict_curve(outcome=outcome, theta=theta, level=level, eta_fn=eta_fn)

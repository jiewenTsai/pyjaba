"""
pyjaba DSL parser, validator, GLLVAM Schema v1.0 compiler, diagnostics, and visualization.

Provides the exact `jaba.graph` modeling syntax in pure Python:
    g = pj.graph(model_code, data).integrate_out("theta")
    g.check()
    print(g)
    g.plot("graph.svg")
    res = g.fit(method="cvb")

Also supports legacy inline wrappers (`quadrature(...)`, `enumerate(...)`, `laplace(...)`,
`ordered(..., axis=...)`, `fix(..., values)`), rich line/column error reporting with spelling
suggestions (`JabaDSLError`), and zero-dependency SVG / Mermaid / Graphviz DOT rendering.
"""

from __future__ import annotations

import copy
import difflib
import html
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

from .ast_eval import OP_REGISTRY
from .engine import FitResult, GLLVAMPyTorchEngine
from .ops import BIJECTOR_REGISTRY, OUTCOME_REGISTRY, PRIOR_REGISTRY


# ---------------------------------------------------------------------------
# Rich Error Class with Source Line, Caret Pointer & Spelling Suggestions
# ---------------------------------------------------------------------------

class JabaDSLError(ValueError):
    """Syntax or semantic error in a pyjaba model specification with exact source location."""

    def __init__(
        self,
        message: str,
        source: str = "",
        line: Optional[int] = None,
        col: Optional[int] = None,
        suggestion: Optional[str] = None,
    ):
        self.raw_message = message
        self.source = source
        self.line = line
        self.col = col
        self.suggestion = suggestion
        super().__init__(self._format())

    def _format(self) -> str:
        parts: List[str] = []
        if self.line is not None and self.col is not None:
            parts.append(f"JabaDSLError at line {self.line}, col {self.col}: {self.raw_message}")
        elif self.line is not None:
            parts.append(f"JabaDSLError at line {self.line}: {self.raw_message}")
        else:
            parts.append(f"JabaDSLError: {self.raw_message}")

        if self.source and self.line is not None:
            lines = self.source.splitlines()
            if 1 <= self.line <= len(lines):
                src_line = lines[self.line - 1]
                prefix = f"  {self.line:>3d} | "
                parts.append(prefix + src_line)
                if self.col is not None and self.col >= 1:
                    caret_pad = " " * (len(prefix) + self.col - 1)
                    parts.append(caret_pad + "^")

        if self.suggestion:
            parts.append(f"  Hint: {self.suggestion}")
        return "\n".join(parts)


def _suggest(name: str, candidates: Sequence[str], kind: str = "name") -> Optional[str]:
    matches = difflib.get_close_matches(name, sorted(set(candidates)), n=3, cutoff=0.55)
    if matches:
        quoted = ", ".join(f"'{m}'" for m in matches)
        return f"Did you mean {kind} {quoted}?"
    return None


# ---------------------------------------------------------------------------
# Tokenizer (tracks exact 1-based line & col on every token)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


_TWO_CHAR_OPS = {"<-", "|>", "<=", ">=", "==", "!="}
_SINGLE_CHAR_TOKS = {
    "~": "TILDE",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "^": "CARET",
    ":": "COLON",
    "=": "EQ",
    ",": "COMMA",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ";": "SEMI",
}


def _tokenize(source: str) -> List[Token]:
    tokens: List[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1
    bracket_depth = 0

    while i < n:
        ch = source[i]

        # Horizontal whitespace
        if ch in " \t\r":
            i += 1
            col += 1
            continue

        # Comments (# ...)
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Newlines (suppressed inside (...) or [...])
        if ch == "\n":
            if bracket_depth == 0:
                tokens.append(Token("NEWLINE", "\n", line, col))
            i += 1
            line += 1
            col = 1
            continue

        # Matrix multiplication operator %*%
        if source[i : i + 3] == "%*%":
            tokens.append(Token("MATMUL", "%*%", line, col))
            i += 3
            col += 3
            continue

        # Two-character operators
        two = source[i : i + 2]
        if two in _TWO_CHAR_OPS:
            if two == "<-":
                kind = "ASSIGN"
            elif two == "|>":
                kind = "PIPE"
            else:
                kind = "CMP"
            tokens.append(Token(kind, two, line, col))
            i += 2
            col += 2
            continue

        # String literal
        if ch in ("'", '"'):
            quote = ch
            start_line, start_col = line, col
            i += 1
            col += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    buf.append(source[i + 1])
                    i += 2
                    col += 2
                    continue
                if c == quote:
                    i += 1
                    col += 1
                    closed = True
                    break
                if c == "\n":
                    raise JabaDSLError("Unterminated string literal.", source, start_line, start_col)
                buf.append(c)
                i += 1
                col += 1
            if not closed:
                raise JabaDSLError("Unterminated string literal.", source, start_line, start_col)
            tokens.append(Token("STRING", "".join(buf), start_line, start_col))
            continue

        # Numbers (int, float, scientific notation)
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_col = col
            start_i = i
            has_dot = ch == "."
            i += 1
            col += 1
            while i < n:
                c = source[i]
                if c.isdigit():
                    i += 1
                    col += 1
                elif c == "." and not has_dot:
                    has_dot = True
                    i += 1
                    col += 1
                else:
                    break
            if i < n and source[i] in ("e", "E"):
                j = i + 1
                if j < n and source[j] in ("+", "-"):
                    j += 1
                if j < n and source[j].isdigit():
                    while j < n and source[j].isdigit():
                        j += 1
                    col += j - i
                    i = j
            if i < n and source[i] == "L":
                # R integer suffix e.g. 1L
                i += 1
                col += 1
                val_str = source[start_i : i - 1]
            else:
                val_str = source[start_i:i]
            tokens.append(Token("NUMBER", val_str, line, start_col))
            continue

        # Identifiers & keywords (R allows dots in identifiers)
        if ch.isalpha() or ch == "_":
            start_col = col
            start_i = i
            i += 1
            col += 1
            while i < n and (source[i].isalnum() or source[i] in ("_", ".")):
                i += 1
                col += 1
            ident = source[start_i:i]
            if ident in ("TRUE", "FALSE"):
                tokens.append(Token("BOOL", ident, line, start_col))
            elif ident == "NA":
                tokens.append(Token("NA", ident, line, start_col))
            elif ident == "NULL":
                tokens.append(Token("NULL", ident, line, start_col))
            elif ident == "Inf":
                tokens.append(Token("INF", ident, line, start_col))
            else:
                tokens.append(Token("IDENT", ident, line, start_col))
            continue

        # Single-char tokens
        if ch in _SINGLE_CHAR_TOKS:
            kind = _SINGLE_CHAR_TOKS[ch]
            if kind in ("LPAREN", "LBRACKET"):
                bracket_depth += 1
            elif kind in ("RPAREN", "RBRACKET"):
                bracket_depth = max(0, bracket_depth - 1)
            tokens.append(Token(kind, ch, line, col))
            i += 1
            col += 1
            continue

        raise JabaDSLError(f"Unexpected character {ch!r}.", source, line, col)

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Nodes (every node tracks exact source line & col)
# ---------------------------------------------------------------------------

@dataclass
class ExprNode:
    line: int
    col: int


@dataclass
class ConstNode(ExprNode):
    val: Any


@dataclass
class VarNode(ExprNode):
    name: str


@dataclass
class UnaryNode(ExprNode):
    op: str
    operand: ExprNode


@dataclass
class BinOpNode(ExprNode):
    op: str
    left: ExprNode
    right: ExprNode


@dataclass
class CallNode(ExprNode):
    fn: str
    args: List[Tuple[Optional[str], ExprNode]]


@dataclass
class IndexNode(ExprNode):
    target: ExprNode
    indices: List[Optional[ExprNode]]  # None represents empty slice `slice_all`


@dataclass
class StmtNode:
    lhs: str
    op: str  # "~" or "<-"
    rhs: ExprNode
    line: int
    col: int


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, source: str, tokens: List[Token]):
        self.source = source
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _skip_seps(self) -> None:
        while self._peek().kind in ("NEWLINE", "SEMI"):
            self._advance()

    def _skip_newlines(self) -> None:
        while self._peek().kind == "NEWLINE":
            self._advance()

    def _expect(self, kind: str, desc: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind:
            expected = desc or kind
            got = f"{tok.value!r}" if tok.value else tok.kind
            raise JabaDSLError(f"Expected {expected}, got {got}.", self.source, tok.line, tok.col)
        return self._advance()

    def parse_program(self) -> List[StmtNode]:
        stmts: List[StmtNode] = []
        self._skip_seps()
        while self._peek().kind != "EOF":
            stmts.append(self._parse_stmt())
            tok = self._peek()
            if tok.kind not in ("NEWLINE", "SEMI", "EOF"):
                raise JabaDSLError(
                    f"Unexpected token {tok.value!r} after statement (expected newline or ';').",
                    self.source,
                    tok.line,
                    tok.col,
                )
            self._skip_seps()
        return stmts

    def _parse_stmt(self) -> StmtNode:
        lhs_tok = self._expect("IDENT", "variable name on left-hand side")
        op_tok = self._peek()
        if op_tok.kind not in ("TILDE", "ASSIGN"):
            hint = "Use '~' for stochastic distributions or '<-' for deterministic definitions."
            if op_tok.kind == "EQ":
                hint = "Use '<-' instead of '=' for deterministic definitions, or '~' for distributions."
            raise JabaDSLError(
                f"Expected '~' or '<-' after '{lhs_tok.value}', got {op_tok.value!r}.",
                self.source,
                op_tok.line,
                op_tok.col,
                suggestion=hint,
            )
        self._advance()
        self._skip_newlines()
        rhs = self._parse_pipe()
        return StmtNode(lhs=lhs_tok.value, op=op_tok.value, rhs=rhs, line=lhs_tok.line, col=lhs_tok.col)

    def _parse_pipe(self) -> ExprNode:
        expr = self._parse_add()
        while self._peek().kind == "PIPE":
            pipe_tok = self._advance()
            self._skip_newlines()
            rhs = self._parse_add()
            if not isinstance(rhs, CallNode):
                raise JabaDSLError(
                    "Right-hand side of '|>' must be a call such as manifest(), latent(), ordered(), or fix(...).",
                    self.source, pipe_tok.line, pipe_tok.col,
                )
            expr = CallNode(
                line=rhs.line, col=rhs.col, fn=rhs.fn,
                args=[(None, expr)] + list(rhs.args),
            )
        return expr

    def _parse_add(self) -> ExprNode:
        left = self._parse_mul()
        while self._peek().kind in ("PLUS", "MINUS"):
            op_tok = self._advance()
            self._skip_newlines()
            right = self._parse_mul()
            left = BinOpNode(line=op_tok.line, col=op_tok.col, op=op_tok.value, left=left, right=right)
        return left

    def _parse_mul(self) -> ExprNode:
        left = self._parse_matmul()
        while self._peek().kind in ("STAR", "SLASH"):
            op_tok = self._advance()
            self._skip_newlines()
            right = self._parse_matmul()
            left = BinOpNode(line=op_tok.line, col=op_tok.col, op=op_tok.value, left=left, right=right)
        return left

    def _parse_matmul(self) -> ExprNode:
        left = self._parse_unary()
        while self._peek().kind == "MATMUL":
            op_tok = self._advance()
            self._skip_newlines()
            right = self._parse_unary()
            left = BinOpNode(line=op_tok.line, col=op_tok.col, op="%*%", left=left, right=right)
        return left

    def _parse_unary(self) -> ExprNode:
        tok = self._peek()
        if tok.kind in ("PLUS", "MINUS"):
            self._advance()
            operand = self._parse_unary()
            return UnaryNode(line=tok.line, col=tok.col, op=tok.value, operand=operand)
        return self._parse_seq()

    def _parse_seq(self) -> ExprNode:
        left = self._parse_power()
        if self._peek().kind == "COLON":
            op_tok = self._advance()
            right = self._parse_power()
            return BinOpNode(line=op_tok.line, col=op_tok.col, op=":", left=left, right=right)
        return left

    def _parse_power(self) -> ExprNode:
        base = self._parse_postfix()
        if self._peek().kind == "CARET":
            op_tok = self._advance()
            exp = self._parse_unary()  # right-associative, allows x^-2
            return BinOpNode(line=op_tok.line, col=op_tok.col, op="^", left=base, right=exp)
        return base

    def _parse_postfix(self) -> ExprNode:
        node = self._parse_primary()
        while self._peek().kind == "LBRACKET":
            lb = self._advance()
            indices: List[Optional[ExprNode]] = []
            if self._peek().kind == "RBRACKET":
                raise JabaDSLError("Empty indexing '[]' is not allowed.", self.source, lb.line, lb.col)
            while True:
                if self._peek().kind in ("COMMA", "RBRACKET"):
                    indices.append(None)
                else:
                    indices.append(self._parse_add())
                if self._peek().kind == "COMMA":
                    self._advance()
                else:
                    break
            self._expect("RBRACKET", "']'")
            node = IndexNode(line=lb.line, col=lb.col, target=node, indices=indices)
        return node

    def _parse_primary(self) -> ExprNode:
        tok = self._peek()
        if tok.kind == "NUMBER":
            self._advance()
            val = float(tok.value)
            return ConstNode(line=tok.line, col=tok.col, val=val)
        if tok.kind == "BOOL":
            self._advance()
            return ConstNode(line=tok.line, col=tok.col, val=(tok.value == "TRUE"))
        if tok.kind == "NA":
            self._advance()
            return ConstNode(line=tok.line, col=tok.col, val=math.nan)
        if tok.kind == "NULL":
            self._advance()
            return ConstNode(line=tok.line, col=tok.col, val=None)
        if tok.kind == "INF":
            self._advance()
            return ConstNode(line=tok.line, col=tok.col, val=math.inf)
        if tok.kind == "STRING":
            self._advance()
            return ConstNode(line=tok.line, col=tok.col, val=tok.value)
        if tok.kind == "LPAREN":
            self._advance()
            expr = self._parse_add()
            self._expect("RPAREN", "')'")
            return expr
        if tok.kind == "IDENT":
            self._advance()
            if self._peek().kind == "LPAREN":
                return self._parse_call(tok)
            return VarNode(line=tok.line, col=tok.col, name=tok.value)
        got = f"{tok.value!r}" if tok.value else tok.kind
        raise JabaDSLError(f"Unexpected token {got} in expression.", self.source, tok.line, tok.col)

    def _parse_call(self, fn_tok: Token) -> CallNode:
        self._expect("LPAREN", "'('")
        args: List[Tuple[Optional[str], ExprNode]] = []
        if self._peek().kind != "RPAREN":
            while True:
                if self._peek().kind == "IDENT" and self._peek(1).kind == "EQ":
                    k_tok = self._advance()
                    self._advance()  # '='
                    val_expr = self._parse_add()
                    args.append((k_tok.value, val_expr))
                else:
                    args.append((None, self._parse_add()))
                if self._peek().kind == "COMMA":
                    self._advance()
                    if self._peek().kind == "RPAREN":
                        break
                else:
                    break
        self._expect("RPAREN", "')'")
        return CallNode(line=fn_tok.line, col=fn_tok.col, fn=fn_tok.value, args=args)


def parse_dsl(source: str) -> List[StmtNode]:
    """Tokenize and parse a jaba.graph-compatible model string into statement ASTs."""
    if not isinstance(source, str) or not source.strip():
        raise JabaDSLError("Model code must be a non-empty string.", source or "")
    tokens = _tokenize(source)
    stmts = _Parser(source, tokens).parse_program()
    if not stmts:
        raise JabaDSLError("Model code contains no statements.", source)
    return stmts


# ---------------------------------------------------------------------------
# AST Helpers (symbol extraction, static evaluation, inlining, JSON export)
# ---------------------------------------------------------------------------

_WRAPPER_FNS = {"quadrature", "laplace", "enumerate", "latent", "ordered", "fix", "manifest"}
_KNOWN_L1_DISTS = {"normal", "multi_normal", "mvnorm", "categorical", "cat", "bernoulli", "bern"}
_BIJECTOR_FOR_DIST = {
    "normal": "identity",
    "student_t": "identity",
    "t": "identity",
    "flat": "identity",
    "lognormal": "log",
    "half_normal": "log",
    "half_t": "log",
    "gamma": "log",
    "exponential": "log",
    "beta": "logit",
    "uniform": "interval",
    "dirichlet": "simplex",
    "lkj_corr": "corr",
    "lkj": "corr",
    "lkj_corr_cholesky": "corr_cholesky",
    "inv_wishart": "cov",
}

_BUILTIN_DSL_FUNCS = {
    "sum", "prod", "mean", "c", "cbind", "rowSums", "colSums", "t",
    "rep", "seq", "diag", "matrix", "inv_logit",
}


def _all_vars(expr: ExprNode) -> Set[str]:
    out: Set[str] = set()
    if isinstance(expr, VarNode):
        out.add(expr.name)
    elif isinstance(expr, UnaryNode):
        out |= _all_vars(expr.operand)
    elif isinstance(expr, BinOpNode):
        out |= _all_vars(expr.left)
        out |= _all_vars(expr.right)
    elif isinstance(expr, CallNode):
        for _, a in expr.args:
            out |= _all_vars(a)
    elif isinstance(expr, IndexNode):
        out |= _all_vars(expr.target)
        for ix in expr.indices:
            if ix is not None:
                out |= _all_vars(ix)
    return out


def _collect_var_nodes(expr: ExprNode) -> List[VarNode]:
    out: List[VarNode] = []
    if isinstance(expr, VarNode):
        out.append(expr)
    elif isinstance(expr, UnaryNode):
        out.extend(_collect_var_nodes(expr.operand))
    elif isinstance(expr, BinOpNode):
        out.extend(_collect_var_nodes(expr.left))
        out.extend(_collect_var_nodes(expr.right))
    elif isinstance(expr, CallNode):
        for _, a in expr.args:
            out.extend(_collect_var_nodes(a))
    elif isinstance(expr, IndexNode):
        out.extend(_collect_var_nodes(expr.target))
        for ix in expr.indices:
            if ix is not None:
                out.extend(_collect_var_nodes(ix))
    return out


def _collect_call_nodes(expr: ExprNode) -> List[CallNode]:
    out: List[CallNode] = []
    if isinstance(expr, UnaryNode):
        out.extend(_collect_call_nodes(expr.operand))
    elif isinstance(expr, BinOpNode):
        out.extend(_collect_call_nodes(expr.left))
        out.extend(_collect_call_nodes(expr.right))
    elif isinstance(expr, CallNode):
        out.append(expr)
        for _, a in expr.args:
            out.extend(_collect_call_nodes(a))
    elif isinstance(expr, IndexNode):
        out.extend(_collect_call_nodes(expr.target))
        for ix in expr.indices:
            if ix is not None:
                out.extend(_collect_call_nodes(ix))
    return out


def _eval_static(expr: ExprNode, data: Mapping[str, Any], source: str) -> Any:
    """Evaluate a static constant/data expression (for dim=..., axis=..., fix=..., etc.)."""
    if isinstance(expr, ConstNode):
        return expr.val
    if isinstance(expr, VarNode):
        if expr.name in data:
            v = data[expr.name]
            if isinstance(v, np.ndarray) and v.ndim == 0:
                return v.item()
            if isinstance(v, np.ndarray) and v.size == 1:
                return v.reshape(-1)[0].item()
            return v
        raise JabaDSLError(
            f"Unknown symbol '{expr.name}' in static dimension/attribute expression.",
            source, expr.line, expr.col,
            suggestion=_suggest(expr.name, list(data.keys()), kind="data key"),
        )
    if isinstance(expr, UnaryNode):
        val = _eval_static(expr.operand, data, source)
        return -np.asarray(val) if expr.op == "-" else np.asarray(val)
    if isinstance(expr, BinOpNode):
        l = np.asarray(_eval_static(expr.left, data, source), dtype=np.float64)
        r = np.asarray(_eval_static(expr.right, data, source), dtype=np.float64)
        if expr.op == "+":
            res = l + r
        elif expr.op == "-":
            res = l - r
        elif expr.op == "*":
            res = l * r
        elif expr.op == "/":
            res = l / r
        elif expr.op == "^":
            res = l ** r
        elif expr.op == ":":
            return np.arange(int(l.item()), int(r.item()) + 1)
        else:
            raise JabaDSLError(f"Unsupported static operator '{expr.op}'.", source, expr.line, expr.col)
        return res.item() if res.ndim == 0 else res
    if isinstance(expr, CallNode):
        fn = expr.fn
        if fn == "c":
            vals = []
            for _, a in expr.args:
                ev = _eval_static(a, data, source)
                if isinstance(ev, (list, tuple, np.ndarray)):
                    vals.extend(np.asarray(ev).ravel().tolist())
                else:
                    vals.append(ev)
            return vals
        if fn == "rep":
            ev = [_eval_static(a, data, source) for _, a in expr.args]
            return np.repeat(ev[0], int(ev[1])).tolist()
        if fn == "diag":
            ev = [_eval_static(a, data, source) for _, a in expr.args]
            if len(ev) == 1:
                n_d = int(ev[0])
                return np.eye(n_d, dtype=np.float64)
            return float(ev[0]) * np.eye(int(ev[1]), dtype=np.float64)
        raise JabaDSLError(f"Unsupported function '{fn}' in static expression.", source, expr.line, expr.col)
    raise JabaDSLError("Cannot statically evaluate expression.", source, expr.line, expr.col)


def _ast_to_json(expr: ExprNode) -> Dict[str, Any]:
    """Convert an ExprNode to the Schema v1.0 JSON AST consumed by `pyjaba.ast_eval.eval_ast`."""
    if isinstance(expr, ConstNode):
        val = expr.val
        if isinstance(val, bool):
            return {"kind": "const", "val": 1.0 if val else 0.0}
        if isinstance(val, (int, float)):
            if not math.isfinite(float(val)):
                raise JabaDSLError(f"Non-finite constant '{val}' in model AST.", line=expr.line, col=expr.col)
            return {"kind": "const", "val": float(val)}
        raise JabaDSLError(f"Unsupported constant value {val!r} in model AST.", line=expr.line, col=expr.col)
    if isinstance(expr, VarNode):
        return {"kind": "var", "name": expr.name}
    if isinstance(expr, UnaryNode):
        if expr.op == "+":
            return _ast_to_json(expr.operand)
        return {"kind": "call", "fn": "neg", "args": [_ast_to_json(expr.operand)]}
    if isinstance(expr, BinOpNode):
        return {"kind": "call", "fn": expr.op, "args": [_ast_to_json(expr.left), _ast_to_json(expr.right)]}
    if isinstance(expr, IndexNode):
        idx_json = [{"kind": "slice_all"} if ix is None else _ast_to_json(ix) for ix in expr.indices]
        return {"kind": "index", "target": _ast_to_json(expr.target), "idx": idx_json}
    if isinstance(expr, CallNode):
        fn = "plogis" if expr.fn == "inv_logit" else expr.fn
        return {"kind": "call", "fn": fn, "args": [_ast_to_json(a) for _, a in expr.args]}
    raise JabaDSLError(f"Unsupported AST node {type(expr).__name__}.")


def _expr_to_str(expr: ExprNode) -> str:
    if isinstance(expr, ConstNode):
        if isinstance(expr.val, bool):
            return "TRUE" if expr.val else "FALSE"
        if isinstance(expr.val, float) and math.isnan(expr.val):
            return "NA"
        if isinstance(expr.val, float) and expr.val.is_integer():
            return str(int(expr.val))
        return str(expr.val)
    if isinstance(expr, VarNode):
        return expr.name
    if isinstance(expr, UnaryNode):
        return f"{expr.op}{_expr_to_str(expr.operand)}"
    if isinstance(expr, BinOpNode):
        return f"({_expr_to_str(expr.left)} {expr.op} {_expr_to_str(expr.right)})"
    if isinstance(expr, IndexNode):
        ix = ", ".join("" if a is None else _expr_to_str(a) for a in expr.indices)
        return f"{_expr_to_str(expr.target)}[{ix}]"
    if isinstance(expr, CallNode):
        parts = [f"{k}={_expr_to_str(v)}" if k else _expr_to_str(v) for k, v in expr.args]
        return f"{expr.fn}({', '.join(parts)})"
    return "?"


def _substitute_expr(expr: ExprNode, env_map: Dict[str, ExprNode]) -> ExprNode:
    """Substitute deterministic variable references in an ExprNode."""
    if isinstance(expr, VarNode):
        if expr.name in env_map:
            return env_map[expr.name]
        return expr
    if isinstance(expr, UnaryNode):
        return UnaryNode(expr.line, expr.col, expr.op, _substitute_expr(expr.operand, env_map))
    if isinstance(expr, BinOpNode):
        return BinOpNode(
            expr.line, expr.col, expr.op,
            _substitute_expr(expr.left, env_map),
            _substitute_expr(expr.right, env_map),
        )
    if isinstance(expr, CallNode):
        return CallNode(
            expr.line, expr.col, expr.fn,
            [(k, _substitute_expr(v, env_map)) for k, v in expr.args],
        )
    if isinstance(expr, IndexNode):
        # If indexing a deterministic variable like eta[i], push index inside if appropriate
        new_target = _substitute_expr(expr.target, env_map)
        new_indices = [None if ix is None else _substitute_expr(ix, env_map) for ix in expr.indices]
        return IndexNode(expr.line, expr.col, new_target, new_indices)
    return expr


def _scan_indexing(exprs: Sequence[ExprNode], data_names: Set[str]) -> Tuple[Set[str], Set[str], Dict[str, Set[str]]]:
    index_cols: Set[str] = set()
    indexed_targets: Set[str] = set()
    target_index_map: Dict[str, Set[str]] = {}

    def walk(e: ExprNode) -> None:
        if isinstance(e, IndexNode):
            if isinstance(e.target, VarNode):
                tnm = e.target.name
                indexed_targets.add(tnm)
                for ix in e.indices:
                    if ix is not None:
                        d_syms = _all_vars(ix) & data_names
                        if d_syms:
                            index_cols.update(d_syms)
                            target_index_map.setdefault(tnm, set()).update(d_syms)
            else:
                walk(e.target)
            for ix in e.indices:
                if ix is not None:
                    walk(ix)
        elif isinstance(e, UnaryNode):
            walk(e.operand)
        elif isinstance(e, BinOpNode):
            walk(e.left)
            walk(e.right)
        elif isinstance(e, CallNode):
            for _, a in e.args:
                walk(a)

    for ex in exprs:
        walk(ex)
    return index_cols, indexed_targets, target_index_map


# ---------------------------------------------------------------------------
# Pure-Python Zero-Dependency Layered DAG SVG Renderer
# ---------------------------------------------------------------------------

_LAYER_STYLE = {
    "layer3_h": ("#FFF3E0", "#E65100", "Layer 3: Hyperparameters"),
    "layer2_u": ("#E3F2FD", "#1565C0", "Layer 2: Parameters / Modules"),
    "layer1":   ("#F3E5F5", "#6A1B9A", "Layer 1: Integrated Latents"),
    "derived":  ("#ECEFF1", "#455A64", "Deterministic / Derived"),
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
    layer_order = ["layer3_h", "layer2_u", "layer1", "derived", "outcome"]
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
        rx = "26" if lk == "layer1" else ("4" if lk == "derived" else "10")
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


# ---------------------------------------------------------------------------
# Parsed Node Representation & JabaGraph
# ---------------------------------------------------------------------------

@dataclass
class _ParsedNode:
    name: str
    op: str  # "~" or "<-"
    raw_rhs: ExprNode
    dist: Optional[str] = None
    dist_args: List[Tuple[Optional[str], ExprNode]] = field(default_factory=list)
    wrapper_l1: Optional[str] = None  # "quadrature", "enumerate", "laplace"
    ordered_axis: Optional[int] = None
    fix_vals_expr: Optional[ExprNode] = None
    observed_flag: bool = False
    dim_expr: Optional[ExprNode] = None
    line: int = 1
    col: int = 1


def _unwrap_stochastic_rhs(expr: ExprNode, source: str) -> Tuple[
    str,
    List[Tuple[Optional[str], ExprNode]],
    Optional[str],
    Optional[int],
    Optional[ExprNode],
    bool,
    Optional[ExprNode],
]:
    """Unwrap quadrature/laplace/enumerate/latent/ordered/fix/manifest wrappers around a distribution call."""
    wrapper_l1: Optional[str] = None
    ordered_axis: Optional[int] = None
    fix_vals_expr: Optional[ExprNode] = None
    manifest_flag: bool = False
    cur = expr

    while isinstance(cur, CallNode) and cur.fn in _WRAPPER_FNS:
        fn = cur.fn
        if fn in ("quadrature", "laplace", "enumerate", "latent"):
            if not cur.args:
                raise JabaDSLError(f"Wrapper '{fn}()' requires a distribution argument.", source, cur.line, cur.col)
            wrapper_l1 = fn
            cur = cur.args[0][1]
        elif fn == "manifest":
            if len(cur.args) != 1:
                raise JabaDSLError(
                    "Modifier 'manifest()' takes no extra arguments; write 'y ~ dist(...) |> manifest()'.",
                    source, cur.line, cur.col,
                )
            manifest_flag = True
            cur = cur.args[0][1]
        elif fn == "ordered":
            if not cur.args:
                raise JabaDSLError("Wrapper 'ordered()' requires a distribution argument.", source, cur.line, cur.col)
            ax_expr = None
            for k, v in cur.args[1:]:
                if k == "axis" or k is None:
                    ax_expr = v
                    break
            ordered_axis = int(ax_expr.val) if isinstance(ax_expr, ConstNode) else -1
            cur = cur.args[0][1]
        elif fn == "fix":
            if len(cur.args) < 2:
                raise JabaDSLError("Wrapper 'fix(dist, values)' requires two arguments.", source, cur.line, cur.col)
            fix_vals_expr = cur.args[1][1]
            cur = cur.args[0][1]

    if manifest_flag and (wrapper_l1 is not None or ordered_axis is not None or fix_vals_expr is not None):
        raise JabaDSLError(
            "Modifier 'manifest()' is for observed outcomes and cannot be combined with latent/ordered/fix modifiers.",
            source, cur.line, cur.col,
        )

    if not isinstance(cur, CallNode):
        raise JabaDSLError(
            "Right-hand side of '~' must be a distribution call such as normal(0, 1) or bernoulli(logit = eta).",
            source, cur.line, cur.col,
        )

    dist = cur.fn
    observed_arg: Optional[bool] = None
    dim_expr: Optional[ExprNode] = None
    dist_args: List[Tuple[Optional[str], ExprNode]] = []
    for k, v in cur.args:
        if k == "observed":
            if isinstance(v, ConstNode) and isinstance(v.val, bool):
                observed_arg = v.val
            else:
                observed_arg = True
        elif k == "dim":
            dim_expr = v
        else:
            dist_args.append((k, v))

    if manifest_flag and observed_arg is not None:
        raise JabaDSLError(
            "Do not combine 'observed =' and '|> manifest()' on the same statement.",
            source, cur.line, cur.col,
        )
    observed_flag = True if manifest_flag else bool(observed_arg)

    return dist, dist_args, wrapper_l1, ordered_axis, fix_vals_expr, observed_flag, dim_expr


def _canonical_prior_args(
    dist: str,
    raw_args: List[Tuple[Optional[str], ExprNode]],
    inline_fn,
    source: str,
    line: int,
    col: int,
) -> List[Dict[str, Any]]:
    """Map named/positional prior arguments to the canonical order expected by `ops.PRIOR_REGISTRY`."""
    named: Dict[str, ExprNode] = {}
    pos: List[ExprNode] = []
    for k, v in raw_args:
        if k in ("dim", "observed", "lower", "upper"):
            continue
        if k is not None:
            named[k] = v
        else:
            pos.append(v)

    def get_arg(keys: Sequence[str], p_idx: int, default: Optional[float] = None) -> Optional[ExprNode]:
        for k in keys:
            if k in named:
                return named[k]
        if p_idx < len(pos):
            return pos[p_idx]
        if default is not None:
            return ConstNode(line, col, float(default))
        return None

    # Validate unknown named arguments for standard priors
    allowed_keys_map = {
        "normal": {"mean", "mu", "sd", "sigma"},
        "lognormal": {"meanlog", "mean", "mu", "sdlog", "sd", "sigma"},
        "half_normal": {"sd", "sigma"},
        "half_t": {"df", "nu", "sd", "sigma", "scale"},
        "gamma": {"shape", "alpha", "rate", "beta", "scale"},
        "exponential": {"rate", "lambda"},
        "beta": {"shape1", "alpha", "a", "shape2", "beta", "b"},
        "uniform": {"min", "lower", "a", "max", "upper", "b"},
        "dirichlet": {"alpha", "concentration"},
        "lkj_corr": {"eta", "shape"},
        "lkj": {"eta", "shape"},
        "lkj_corr_cholesky": {"eta", "shape"},
        "inv_wishart": {"df", "nu", "Sigma", "S", "scale", "Psi"},
        "student_t": {"df", "nu", "mean", "mu", "loc", "sd", "sigma", "scale"},
        "t": {"df", "nu", "mean", "mu", "loc", "sd", "sigma", "scale"},
        "flat": set(),
    }
    if dist in allowed_keys_map:
        allowed = allowed_keys_map[dist]
        for k in named:
            if k not in allowed:
                raise JabaDSLError(
                    f"Unknown argument '{k}' for prior '{dist}()'.",
                    source, line, col,
                    suggestion=_suggest(k, sorted(allowed), kind="argument"),
                )

    if dist == "normal":
        exprs = [get_arg(("mean", "mu"), 0, 0.0), get_arg(("sd", "sigma"), 1, 1.0)]
    elif dist == "lognormal":
        exprs = [get_arg(("meanlog", "mean", "mu"), 0, 0.0), get_arg(("sdlog", "sd", "sigma"), 1, 1.0)]
    elif dist == "half_normal":
        exprs = [get_arg(("sd", "sigma"), 0, 1.0)]
    elif dist == "half_t":
        exprs = [get_arg(("df", "nu"), 0, 3.0), get_arg(("sd", "sigma", "scale"), 1, 1.0)]
    elif dist == "gamma":
        sh = get_arg(("shape", "alpha"), 0, 2.0)
        rt = get_arg(("rate", "beta"), 1, None)
        if rt is None:
            sc = named.get("scale")
            rt = BinOpNode(line, col, "/", ConstNode(line, col, 1.0), sc) if sc is not None else ConstNode(line, col, 2.0)
        exprs = [sh, rt]
    elif dist == "exponential":
        exprs = [get_arg(("rate", "lambda"), 0, 1.0)]
    elif dist == "beta":
        exprs = [get_arg(("shape1", "alpha", "a"), 0, 2.0), get_arg(("shape2", "beta", "b"), 1, 2.0)]
    elif dist == "uniform":
        exprs = [get_arg(("min", "lower", "a"), 0, 0.0), get_arg(("max", "upper", "b"), 1, 1.0)]
    elif dist == "dirichlet":
        exprs = [get_arg(("alpha", "concentration"), 0, 1.0)]
    elif dist in ("lkj_corr", "lkj", "lkj_corr_cholesky"):
        exprs = [get_arg(("eta", "shape"), 0, 1.0)]
    elif dist == "inv_wishart":
        exprs = [get_arg(("df", "nu"), 0, 3.0), get_arg(("Sigma", "S", "scale", "Psi"), 1, 1.0)]
    elif dist in ("student_t", "t"):
        exprs = [
            get_arg(("df", "nu"), 0, 3.0),
            get_arg(("mean", "mu", "loc"), 1, 0.0),
            get_arg(("sd", "sigma", "scale"), 2, 1.0),
        ]
    else:
        exprs = [v for _, v in raw_args]

    return [_ast_to_json(inline_fn(e)) for e in exprs if e is not None]


def _extract_outcome_spec(
    pnode: _ParsedNode,
    inline_fn,
    source: str,
) -> Tuple[str, str, ExprNode, Dict[str, ExprNode]]:
    """Extract (canonical_dist, link, eta_expr, extra_exprs) for an observed outcome node."""
    dist = pnode.dist or ""
    named: Dict[str, ExprNode] = {}
    pos: List[ExprNode] = []
    for k, v in pnode.dist_args:
        if k is not None:
            named[k] = v
        else:
            pos.append(v)

    def get_a(keys: Sequence[str], idx: int, default: Optional[ExprNode] = None) -> Optional[ExprNode]:
        for k in keys:
            if k in named:
                return named[k]
        if idx < len(pos):
            return pos[idx]
        return default

    extra: Dict[str, ExprNode] = {}

    if dist in ("bernoulli", "bern"):
        if "logit" in named:
            return "bernoulli", "logit", inline_fn(named["logit"]), extra
        if "probit" in named:
            return "bernoulli", "probit", inline_fn(named["probit"]), extra
        if "cloglog" in named:
            return "bernoulli", "cloglog", inline_fn(named["cloglog"]), extra
        p_raw = get_a(("prob", "p"), 0)
        if p_raw is None:
            raise JabaDSLError(f"Outcome '{pnode.name} ~ {dist}()' requires logit= or prob=.", source, pnode.line, pnode.col)
        p_in = inline_fn(p_raw)
        if isinstance(p_in, CallNode) and p_in.fn in ("inv_logit", "plogis", "ilogit", "expit"):
            return "bernoulli", "logit", p_in.args[0][1], extra
        if isinstance(p_in, CallNode) and p_in.fn in ("pnorm", "phi", "iprobit"):
            return "bernoulli", "probit", p_in.args[0][1], extra
        if isinstance(p_in, CallNode) and p_in.fn == "icloglog":
            return "bernoulli", "cloglog", p_in.args[0][1], extra
        return "bernoulli", "identity", p_in, extra

    if dist == "bernoulli_3pl":
        eta = get_a(("logit", "eta"), 0)
        g = get_a(("g", "guess", "c"), 1)
        if eta is None or g is None:
            raise JabaDSLError("bernoulli_3pl requires logit and g arguments.", source, pnode.line, pnode.col)
        return "bernoulli_3pl", "logit", inline_fn(eta), {"g": inline_fn(g)}

    if dist == "bernoulli_4pl":
        eta = get_a(("logit", "eta"), 0)
        g = get_a(("g", "guess", "c"), 1)
        u = get_a(("u", "upper", "d"), 2)
        if eta is None or g is None or u is None:
            raise JabaDSLError("bernoulli_4pl requires logit, g, and u arguments.", source, pnode.line, pnode.col)
        return "bernoulli_4pl", "logit", inline_fn(eta), {"g": inline_fn(g), "u": inline_fn(u)}

    if dist in ("normal", "lognormal"):
        mu = get_a(("mean", "mu", "meanlog"), 0)
        sd = get_a(("sd", "sigma", "sdlog"), 1)
        if mu is None or sd is None:
            raise JabaDSLError(f"Outcome '{pnode.name} ~ {dist}()' requires mean and sd.", source, pnode.line, pnode.col)
        return dist, "identity", inline_fn(mu), {"sd": inline_fn(sd)}

    if dist == "poisson":
        if "log" in named or "log_rate" in named:
            e = named.get("log", named.get("log_rate"))
            return "poisson", "log", inline_fn(e), extra
        lam = get_a(("rate", "lambda", "mu"), 0)
        if lam is None:
            raise JabaDSLError("poisson outcome requires log= or rate argument.", source, pnode.line, pnode.col)
        lam_in = inline_fn(lam)
        if isinstance(lam_in, CallNode) and lam_in.fn == "exp":
            return "poisson", "log", lam_in.args[0][1], extra
        return "poisson", "identity", lam_in, extra

    if dist in ("neg_binomial", "negative_binomial"):
        if "log" in named or "log_mu" in named:
            eta = named.get("log", named.get("log_mu"))
            link = "log"
        else:
            eta = get_a(("mu", "mean"), 0)
            link = "identity"
        phi = get_a(("phi", "size", "dispersion"), 1 if link == "identity" else 0)
        if eta is None or phi is None:
            raise JabaDSLError(f"Outcome '{dist}()' requires log/mu and phi/size.", source, pnode.line, pnode.col)
        eta_in = inline_fn(eta)
        if link == "identity" and isinstance(eta_in, CallNode) and eta_in.fn == "exp":
            link = "log"
            eta_in = eta_in.args[0][1]
        return "neg_binomial", link, eta_in, {"phi": inline_fn(phi)}

    if dist in ("ordered_logistic", "ordlogit"):
        eta = get_a(("eta", "logit", "loc"), 0)
        cut = get_a(("cut", "cutpoints", "c", "thresholds"), 1)
        if eta is None or cut is None:
            raise JabaDSLError(f"Outcome '{dist}()' requires eta and cutpoints.", source, pnode.line, pnode.col)
        return "ordered_logistic", "logit", inline_fn(eta), {"cut": inline_fn(cut)}

    if dist in ("ordered_probit", "ordprobit"):
        eta = get_a(("eta", "probit", "loc"), 0)
        cut = get_a(("cut", "cutpoints", "c", "thresholds"), 1)
        if eta is None or cut is None:
            raise JabaDSLError(f"Outcome '{dist}()' requires eta and cutpoints.", source, pnode.line, pnode.col)
        return "ordered_probit", "probit", inline_fn(eta), {"cut": inline_fn(cut)}

    if dist in ("partial_credit", "pcm", "gpcm"):
        eta = get_a(("eta", "theta", "loc"), 0)
        steps = get_a(("steps", "cut", "b", "thresholds"), 1)
        disc = get_a(("disc", "a", "slope"), 2)
        if eta is None or steps is None:
            raise JabaDSLError(f"Outcome '{dist}()' requires eta and steps.", source, pnode.line, pnode.col)
        extra["cut"] = inline_fn(steps)
        if disc is not None:
            extra["disc"] = inline_fn(disc)
        return "partial_credit", "logit", inline_fn(eta), extra

    if dist in ("categorical", "cat"):
        if "logit" in named:
            return "categorical", "logit", inline_fn(named["logit"]), extra
        p_raw = get_a(("prob", "p"), 0)
        if p_raw is None:
            raise JabaDSLError("categorical outcome requires logit= or prob=.", source, pnode.line, pnode.col)
        return "categorical", "identity", inline_fn(p_raw), extra

    if dist in ("binomial", "binom"):
        size = get_a(("size", "n", "trials"), 0)
        if "logit" in named:
            return "binomial", "logit", inline_fn(named["logit"]), {"size": inline_fn(size)}
        p_raw = get_a(("prob", "p"), 1)
        if size is None or p_raw is None:
            raise JabaDSLError("binomial outcome requires size and prob/logit.", source, pnode.line, pnode.col)
        p_in = inline_fn(p_raw)
        if isinstance(p_in, CallNode) and p_in.fn in ("inv_logit", "plogis", "ilogit", "expit"):
            return "binomial", "logit", p_in.args[0][1], {"size": inline_fn(size)}
        return "binomial", "identity", p_in, {"size": inline_fn(size)}

    if dist in ("exponential", "exp"):
        if "log" in named:
            return "exponential", "log", inline_fn(named["log"]), extra
        rate = get_a(("rate", "lambda"), 0)
        if rate is None:
            raise JabaDSLError("exponential outcome requires rate or log=.", source, pnode.line, pnode.col)
        return "exponential", "identity", inline_fn(rate), extra

    if dist == "gamma":
        shape = get_a(("shape", "alpha"), 0)
        if "log" in named:
            return "gamma", "log", inline_fn(named["log"]), {"shape": inline_fn(shape)}
        rate = get_a(("rate", "beta"), 1)
        if shape is None or rate is None:
            raise JabaDSLError("gamma outcome requires shape and rate (or log=).", source, pnode.line, pnode.col)
        return "gamma", "identity", inline_fn(rate), {"shape": inline_fn(shape), "rate": inline_fn(rate)}

    if dist == "beta":
        if "logit" in named:
            eta = named["logit"]
            phi = get_a(("phi", "precision"), 0)
            return "beta", "logit", inline_fn(eta), {"phi": inline_fn(phi)}
        mu = get_a(("mu", "mean"), 0)
        phi = get_a(("phi", "precision"), 1)
        if mu is None or phi is None:
            raise JabaDSLError("beta outcome requires logit/mu and phi.", source, pnode.line, pnode.col)
        return "beta", "identity", inline_fn(mu), {"phi": inline_fn(phi)}

    if dist in ("student_t", "t"):
        df = get_a(("df", "nu"), 0)
        mu = get_a(("mean", "mu", "loc"), 1)
        sd = get_a(("sd", "sigma", "scale"), 2)
        if df is None or mu is None or sd is None:
            raise JabaDSLError("student_t outcome requires df, mean, and sd.", source, pnode.line, pnode.col)
        return "student_t", "identity", inline_fn(mu), {"df": inline_fn(df), "sd": inline_fn(sd)}

    # Custom registered outcome via @register_outcome
    if dist in OUTCOME_REGISTRY:
        eta = pos[0] if pos else next(iter(named.values()))
        ex = {k: inline_fn(v) for k, v in named.items() if v is not eta}
        return dist, "identity", inline_fn(eta), ex

    all_dists = sorted(set(OUTCOME_REGISTRY.keys()) | set(PRIOR_REGISTRY.keys()))
    raise JabaDSLError(
        f"Unknown outcome distribution '{dist}'.",
        source, pnode.line, pnode.col,
        suggestion=_suggest(dist, all_dists, kind="distribution"),
    )


class SpecGraph:
    """
    A model as a graph: `_spec` (Schema v1.0), `_clean_data`, `_node_meta` and `_edges`.

    `JabaGraph` builds these from DSL text and `pyjaba.Model` from Python declarations;
    checking, printing, drawing and fitting read only the graph, so both share this class.
    """

    def _title(self) -> str:
        return f"JabaGraph (schema v{self._spec['schema_version']}"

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
            "derived":  "Derived",
            "outcome":  "Outcome",
        }
        lines = [
            f"{self._title()}, d_theta={c['d_theta']}, C={c['C_classes']}, "
            f"q_u={c['q_u']}, dim_h={c['dim_h']}, n_units={c['n_units']}, n_obs={c['n_obs']})",
            f"  {'Node':<14s} {'Layer':<18s} {'Distribution / Expr':<26s} {'Shape':<10s} {'Parents'}",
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
            "  classDef derived fill:#ECEFF1,stroke:#455A64,stroke-width:1.2px,color:#1A1A1A;",
            "  classDef outcome fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1A1A1A;",
        ]
        cls_map = {
            "layer3_h": ("L3", "Layer 3: Hyperparameters", "hyper"),
            "layer2_u": ("L2", "Layer 2: Parameters", "param"),
            "layer1":   ("L1", "Layer 1: Integrated Latents", "latent"),
            "derived":  ("DER", "Derived", "derived"),
            "outcome":  ("OUT", "Observed Outcomes", "outcome"),
        }
        for lk in ("layer3_h", "layer2_u", "layer1", "derived", "outcome"):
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
            "derived":  ("cluster_der", "Derived", "#ECEFF1", "#455A64", "note"),
            "outcome":  ("cluster_out", "Observed Outcomes", "#E8F5E9", "#2E7D32", "box"),
        }
        for lk in ("layer3_h", "layer2_u", "layer1", "derived", "outcome"):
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


class JabaGraph(SpecGraph):
    """
    Compiled graphical model created from `jaba.graph`-compatible DSL syntax + data dict.

    Supports fluent layer configuration (`.integrate_out(...)`, `.fix(...)`),
    dry-run autograd verification (`.check()`), tabular inspection (`print(g)`),
    visualizations (`.to_svg()`, `.plot()`, `.mermaid()`, `.dot()`), and
    3-layer inference (`.fit(method="cvb"|"iwvi"|...)`).
    """

    def __init__(
        self,
        source: str,
        data: Mapping[str, Any],
        integrated_vars: Optional[Sequence[str]] = None,
        fixed_map: Optional[Dict[str, Any]] = None,
    ):
        self.source = source
        self.raw_data: Dict[str, Any] = {k: v for k, v in data.items()}
        self._integrated_vars: List[str] = list(integrated_vars) if integrated_vars else []
        self._fixed_map: Dict[str, Any] = dict(fixed_map) if fixed_map else {}

        self.stmts = parse_dsl(source)
        self.nodes: Dict[str, _ParsedNode] = {}
        self.node_order: List[str] = []
        self._parse_nodes()
        self._validate_symbols()
        self._spec: Optional[Dict[str, Any]] = None
        self._clean_data: Optional[Dict[str, np.ndarray]] = None
        self._node_meta: List[Dict[str, Any]] = []
        self._edges: List[Tuple[str, str]] = []
        self._compile_spec()

    def _parse_nodes(self) -> None:
        for st in self.stmts:
            if st.lhs in self.nodes:
                raise JabaDSLError(
                    f"Duplicate definition of node '{st.lhs}'.",
                    self.source, st.line, st.col,
                )
            if st.op == "~":
                dist, d_args, w_l1, ord_ax, fix_ex, obs_flag, dim_ex = _unwrap_stochastic_rhs(st.rhs, self.source)
                pnode = _ParsedNode(
                    name=st.lhs, op="~", raw_rhs=st.rhs, dist=dist, dist_args=d_args,
                    wrapper_l1=w_l1, ordered_axis=ord_ax, fix_vals_expr=fix_ex,
                    observed_flag=obs_flag, dim_expr=dim_ex, line=st.line, col=st.col,
                )
                if w_l1 in ("quadrature", "enumerate", "latent") and st.lhs not in self._integrated_vars:
                    self._integrated_vars.append(st.lhs)
            else:
                pnode = _ParsedNode(name=st.lhs, op="<-", raw_rhs=st.rhs, line=st.line, col=st.col)
            self.nodes[st.lhs] = pnode
            self.node_order.append(st.lhs)

    def _validate_symbols(self) -> None:
        known_syms = set(self.nodes.keys()) | set(self.raw_data.keys())
        known_dists = set(PRIOR_REGISTRY.keys()) | set(OUTCOME_REGISTRY.keys()) | _KNOWN_L1_DISTS
        known_funcs = set(OP_REGISTRY.keys()) | _BUILTIN_DSL_FUNCS | _WRAPPER_FNS

        for nm in self.node_order:
            pn = self.nodes[nm]
            if pn.op == "~":
                if pn.dist not in known_dists:
                    raise JabaDSLError(
                        f"Unknown distribution '{pn.dist}' for node '{nm}'.",
                        self.source, pn.line, pn.col,
                        suggestion=_suggest(pn.dist or "", sorted(known_dists), kind="distribution"),
                    )
                exprs_to_check = [v for _, v in pn.dist_args]
                if pn.dim_expr is not None:
                    exprs_to_check.append(pn.dim_expr)
                if pn.fix_vals_expr is not None:
                    exprs_to_check.append(pn.fix_vals_expr)
            else:
                exprs_to_check = [pn.raw_rhs]

            for ex in exprs_to_check:
                for vn in _collect_var_nodes(ex):
                    if vn.name not in known_syms:
                        raise JabaDSLError(
                            f"Unknown variable '{vn.name}' referenced in definition of '{nm}'.",
                            self.source, vn.line, vn.col,
                            suggestion=_suggest(vn.name, sorted(known_syms), kind="variable"),
                        )
                for cn in _collect_call_nodes(ex):
                    if cn.fn not in known_funcs and cn.fn not in known_dists:
                        raise JabaDSLError(
                            f"Unknown function '{cn.fn}()' referenced in definition of '{nm}'.",
                            self.source, cn.line, cn.col,
                            suggestion=_suggest(cn.fn, sorted(known_funcs), kind="function"),
                        )

        for iv in self._integrated_vars:
            if iv not in self.nodes:
                raise JabaDSLError(
                    f"Cannot integrate_out('{iv}'): variable '{iv}' is not defined in the model.",
                    self.source,
                    suggestion=_suggest(iv, self.node_order, kind="node"),
                )
            if self.nodes[iv].op != "~":
                raise JabaDSLError(
                    f"Cannot integrate_out('{iv}'): '{iv}' is a deterministic ('<-') node, not a stochastic latent.",
                    self.source, self.nodes[iv].line, self.nodes[iv].col,
                )

    def integrate_out(self, *names: str) -> "JabaGraph":
        """Return a new JabaGraph marking the specified stochastic variable(s) as Layer 1 integrated latents."""
        new_int = list(self._integrated_vars)
        for nm in names:
            if nm not in new_int:
                new_int.append(nm)
        return JabaGraph(self.source, self.raw_data, integrated_vars=new_int, fixed_map=self._fixed_map)

    def fix(self, **kwargs: Any) -> "JabaGraph":
        """Return a new JabaGraph fixing selected entries of parameter(s) (use np.nan / None for free entries)."""
        new_fix = dict(self._fixed_map)
        for k, v in kwargs.items():
            if k not in self.nodes:
                raise JabaDSLError(
                    f"Cannot fix('{k}'): parameter '{k}' is not defined in the model.",
                    self.source,
                    suggestion=_suggest(k, self.node_order, kind="node"),
                )
            new_fix[k] = v
        return JabaGraph(self.source, self.raw_data, integrated_vars=self._integrated_vars, fixed_map=new_fix)

    def _resolve_shape(self, pn: _ParsedNode) -> Tuple[int, ...]:
        if pn.dim_expr is not None:
            val = _eval_static(pn.dim_expr, self.raw_data, self.source)
            if isinstance(val, (list, tuple, np.ndarray)):
                shp = tuple(int(round(float(x))) for x in np.asarray(val).ravel())
            else:
                shp = (int(round(float(val))),)
            if pn.dist in ("lkj_corr", "lkj", "lkj_corr_cholesky", "inv_wishart") and len(shp) == 1:
                return (shp[0], shp[0])
            return shp

        if pn.name in self.raw_data:
            arr = np.asarray(self.raw_data[pn.name])
            return (1,) if arr.ndim == 0 else tuple(int(s) for s in arr.shape)

        # Infer shape for structured distributions without explicit dim=
        if pn.dist == "dirichlet" and pn.dist_args:
            try:
                av = _eval_static(pn.dist_args[0][1], self.raw_data, self.source)
                arr = np.asarray(av)
                if arr.ndim >= 1 and arr.size > 1:
                    return (int(arr.size),)
            except Exception:
                pass
        if pn.dist == "inv_wishart" and len(pn.dist_args) >= 2:
            try:
                sv = np.asarray(_eval_static(pn.dist_args[1][1], self.raw_data, self.source))
                if sv.ndim == 2:
                    return (int(sv.shape[0]), int(sv.shape[1]))
            except Exception:
                pass
        if pn.dist in ("multi_normal", "mvnorm"):
            try:
                mu_v = np.asarray(_eval_static(pn.dist_args[0][1], self.raw_data, self.source))
                if mu_v.ndim == 1:
                    return (int(mu_v.shape[0]),)
            except Exception:
                pass
        return (1,)

    def _compile_spec(self) -> None:
        # 1. Build deterministic inliner
        det_map: Dict[str, ExprNode] = {}
        derived_names: List[str] = []
        for nm in self.node_order:
            pn = self.nodes[nm]
            if pn.op == "<-":
                inlined_rhs = _substitute_expr(pn.raw_rhs, det_map)
                det_map[nm] = inlined_rhs
                derived_names.append(nm)

        def inline_fn(ex: ExprNode) -> ExprNode:
            return _substitute_expr(ex, det_map)

        # 2. Identify outcomes vs Layer 1 vs Layer 2 vs Layer 3
        outcome_names: List[str] = []
        l1_cont_names: List[str] = []
        l1_disc_names: List[str] = []
        unobs_stoch: List[str] = []

        integrated_set = set(self._integrated_vars)
        for nm in self.node_order:
            pn = self.nodes[nm]
            if pn.op != "~":
                continue
            is_obs = pn.observed_flag or (nm in self.raw_data and nm not in integrated_set)
            if is_obs:
                if nm not in self.raw_data:
                    raise JabaDSLError(
                        f"Outcome '{nm}' is marked observed=TRUE but '{nm}' is missing from `data`.",
                        self.source, pn.line, pn.col,
                        suggestion=_suggest(nm, list(self.raw_data.keys()), kind="data key"),
                    )
                outcome_names.append(nm)
            elif nm in integrated_set:
                if pn.dist in ("normal", "multi_normal", "mvnorm"):
                    l1_cont_names.append(nm)
                elif pn.dist in ("categorical", "cat", "bernoulli", "bern"):
                    l1_disc_names.append(nm)
                else:
                    raise JabaDSLError(
                        f"Integrated Layer 1 latent '{nm}' uses unsupported distribution '{pn.dist}'. "
                        "Use normal, multi_normal, categorical, or bernoulli.",
                        self.source, pn.line, pn.col,
                    )
            else:
                unobs_stoch.append(nm)

        if not outcome_names:
            raise JabaDSLError(
                "Model has no observed outcome nodes. Supply the outcome variable in `data` or mark it `observed = TRUE`.",
                self.source,
            )

        # Resolve shapes
        dim_map: Dict[str, List[int]] = {}
        for nm in self.node_order:
            pn = self.nodes[nm]
            if pn.op == "~":
                dim_map[nm] = list(self._resolve_shape(pn))
            else:
                dim_map[nm] = []

        # Extract outcome ASTs
        outcome_extracted: Dict[str, Tuple[str, str, ExprNode, Dict[str, ExprNode]]] = {}
        eta_vars_all: Set[str] = set()
        extra_vars_all: Set[str] = set()
        for ov in outcome_names:
            dist_o, link_o, eta_o, extra_o = _extract_outcome_spec(self.nodes[ov], inline_fn, self.source)
            outcome_extracted[ov] = (dist_o, link_o, eta_o, extra_o)
            eta_vars_all |= _all_vars(eta_o)
            for ev in extra_o.values():
                extra_vars_all |= _all_vars(ev)

        # Determine parents of every stochastic node (through inlined expressions)
        stoch_parents: Dict[str, Set[str]] = {}
        for nm in self.node_order:
            pn = self.nodes[nm]
            if pn.op == "~":
                if nm in outcome_extracted:
                    _, _, eta_o, extra_o = outcome_extracted[nm]
                    p_syms = _all_vars(eta_o)
                    for ev in extra_o.values():
                        p_syms |= _all_vars(ev)
                    stoch_parents[nm] = p_syms & set(self.nodes.keys())
                else:
                    p_syms = set()
                    for _, a in pn.dist_args:
                        p_syms |= _all_vars(inline_fn(a))
                    stoch_parents[nm] = p_syms & set(self.nodes.keys())

        # Classify unobserved non-L1 stochastic nodes into Layer 3 (h) vs Layer 2 (u)
        l1_all = set(l1_cont_names) | set(l1_disc_names)
        parents_of_l1_or_l2: Set[str] = set()
        for nm in l1_cont_names + l1_disc_names + unobs_stoch:
            parents_of_l1_or_l2 |= stoch_parents.get(nm, set())

        l3_names: List[str] = []
        l2_names: List[str] = []
        for nm in unobs_stoch:
            pn = self.nodes[nm]
            shp = dim_map[nm]
            nat_dim = int(math.prod(shp))
            is_hyper = (
                (nm in parents_of_l1_or_l2 and nm not in eta_vars_all)
                or (nm in extra_vars_all and nm not in eta_vars_all and nat_dim <= 3)
                or (pn.dist in ("lkj_corr", "lkj", "lkj_corr_cholesky", "inv_wishart") and nm not in eta_vars_all)
            )
            if is_hyper:
                l3_names.append(nm)
            else:
                l2_names.append(nm)

        # Scan all inlined ASTs for index columns & indexed targets
        all_inlined_exprs: List[ExprNode] = []
        for ov in outcome_names:
            _, _, eta_o, extra_o = outcome_extracted[ov]
            all_inlined_exprs.append(eta_o)
            all_inlined_exprs.extend(extra_o.values())
        for nm in l1_cont_names + l1_disc_names + l2_names + l3_names:
            for _, a in self.nodes[nm].dist_args:
                all_inlined_exprs.append(inline_fn(a))

        data_keys = set(self.raw_data.keys())
        index_cols_set, indexed_targets, target_index_map = _scan_indexing(all_inlined_exprs, data_keys)

        # Primary Layer 1 plate detection
        all_l1_list = l1_cont_names + l1_disc_names
        primary_plate: Optional[str] = None
        for lv in all_l1_list:
            cands = target_index_map.get(lv, set())
            if cands:
                primary_plate = sorted(cands)[0]
                break

        def find_first_l1_plate(expr: ExprNode, n_ov: int) -> Optional[str]:
            found: List[str] = []

            def walk(e: ExprNode) -> None:
                if found:
                    return
                if isinstance(e, IndexNode) and isinstance(e.target, VarNode) and e.target.name in all_l1_list:
                    if e.indices and isinstance(e.indices[0], VarNode):
                        cn = e.indices[0].name
                        if cn in self.raw_data and np.asarray(self.raw_data[cn]).size == n_ov:
                            found.append(cn)
                            return
                if isinstance(e, UnaryNode):
                    walk(e.operand)
                elif isinstance(e, BinOpNode):
                    walk(e.left)
                    walk(e.right)
                elif isinstance(e, CallNode):
                    for _, a in e.args:
                        walk(a)
                elif isinstance(e, IndexNode):
                    walk(e.target)
                    for ix in e.indices:
                        if ix is not None:
                            walk(ix)

            walk(expr)
            return found[0] if found else None

        # Outcomes spec
        outcomes_spec: List[Dict[str, Any]] = []
        all_obs_cols: Set[str] = set()
        for ov in outcome_names:
            dist_o, link_o, eta_o, extra_o = outcome_extracted[ov]
            y_arr = np.asarray(self.raw_data[ov])
            n_ov = int(y_arr.size)
            ov_plate = find_first_l1_plate(eta_o, n_ov)
            if ov_plate is None and primary_plate is not None and np.asarray(self.raw_data[primary_plate]).size == n_ov:
                ov_plate = primary_plate
            ov_vars = {ov} | _all_vars(eta_o)
            for ev in extra_o.values():
                ov_vars |= _all_vars(ev)
            ov_obs_cols = [
                vn for vn in sorted(ov_vars)
                if vn in self.raw_data
                and np.asarray(self.raw_data[vn]).ndim == 1
                and np.asarray(self.raw_data[vn]).size == n_ov
                and not (vn in indexed_targets and vn != ov)
            ]
            if ov_plate and ov_plate not in ov_obs_cols:
                ov_obs_cols.append(ov_plate)
            all_obs_cols.update(ov_obs_cols)
            outcomes_spec.append({
                "name": ov,
                "dist": dist_o,
                "link": link_o,
                "n_obs": n_ov,
                "plate": ov_plate,
                "obs_cols": ov_obs_cols,
                "eta_ast": _ast_to_json(eta_o),
                "extra_asts": {ek: _ast_to_json(ev) for ek, ev in extra_o.items()},
            })

        n_obs = outcomes_spec[0]["n_obs"]
        index_cols = set(index_cols_set)
        if primary_plate:
            index_cols.add(primary_plate)
        for ovs in outcomes_spec:
            if ovs["plate"]:
                index_cols.add(ovs["plate"])
        index_cols &= data_keys

        # Clean data arrays
        clean_data: Dict[str, np.ndarray] = {}
        data_manifest: Dict[str, Dict[str, Any]] = {}
        for k, raw_v in self.raw_data.items():
            if isinstance(raw_v, (str, bytes)):
                continue
            arr = np.asarray(raw_v)
            if k in outcome_names:
                a_f = arr.astype(np.float64, copy=False)
                if np.any(np.isinf(a_f)):
                    raise JabaDSLError(f"Observed outcome '{k}' contains Inf/-Inf.", self.source)
                clean_data[k] = a_f
            elif k in index_cols:
                a_f = arr.astype(np.float64, copy=False)
                if np.any(~np.isfinite(a_f)) or np.any(a_f != np.round(a_f)) or np.any(a_f < 1):
                    raise JabaDSLError(
                        f"Index column '{k}' must contain finite 1-based positive integers.",
                        self.source,
                    )
                clean_data[k] = a_f.astype(np.int64)
            else:
                if np.issubdtype(arr.dtype, np.bool_):
                    clean_data[k] = arr.astype(np.float64)
                elif np.issubdtype(arr.dtype, np.integer):
                    clean_data[k] = arr.astype(np.int64)
                elif np.issubdtype(arr.dtype, np.floating):
                    a_f = arr.astype(np.float64, copy=False)
                    if np.any(np.isinf(a_f)):
                        raise JabaDSLError(f"Data variable '{k}' contains Inf/-Inf.", self.source)
                    clean_data[k] = a_f
                else:
                    continue

            a_clean = clean_data[k]
            is_sc = (a_clean.ndim == 0) or (
                a_clean.ndim == 1 and a_clean.size == 1 and k not in indexed_targets and k not in all_obs_cols
            )
            data_manifest[k] = {
                "dtype": "int32" if np.issubdtype(a_clean.dtype, np.integer) else "float64",
                "order": "F",
                "shape": list(a_clean.shape) if a_clean.ndim > 0 else [1],
                "is_scalar": bool(is_sc),
            }

        # Derive n_units
        if all_l1_list:
            n_units = int(dim_map[all_l1_list[0]][0])
        elif primary_plate and primary_plate in clean_data:
            n_units = int(np.max(clean_data[primary_plate]))
        else:
            n_units = n_obs

        # Layer 1 continuous specs
        l1_cont_specs: List[Dict[str, Any]] = []
        d_theta = 0
        for lv in l1_cont_names:
            pn = self.nodes[lv]
            shp = dim_map[lv]
            ncol_k = shp[1] if len(shp) >= 2 else 1
            d_theta += ncol_k
            named_a = {k: v for k, v in pn.dist_args if k is not None}
            pos_a = [v for k, v in pn.dist_args if k is None]
            mu_e = named_a.get("mean", named_a.get("mu", pos_a[0] if pos_a else ConstNode(pn.line, pn.col, 0.0)))
            if pn.dist in ("multi_normal", "mvnorm"):
                cov_e = named_a.get("cov")
                sd_e = named_a.get("sd", named_a.get("sigma"))
                corr_e = named_a.get("corr")
                if cov_e is None and corr_e is None and len(pos_a) >= 2:
                    cov_e = pos_a[1]
                l1_cont_specs.append({
                    "var": lv,
                    "dist": "multi_normal",
                    "dim": int(math.prod(shp)),
                    "shape": shp,
                    "n_cols": ncol_k,
                    "plate": primary_plate,
                    "mean_ast": _ast_to_json(inline_fn(mu_e)),
                    "cov_ast": _ast_to_json(inline_fn(cov_e)) if cov_e is not None else None,
                    "sd_ast": _ast_to_json(inline_fn(sd_e)) if sd_e is not None else None,
                    "corr_ast": _ast_to_json(inline_fn(corr_e)) if corr_e is not None else None,
                })
            else:
                sd_e = named_a.get("sd", named_a.get("sigma", pos_a[1] if len(pos_a) >= 2 else ConstNode(pn.line, pn.col, 1.0)))
                l1_cont_specs.append({
                    "var": lv,
                    "dist": "normal",
                    "dim": int(math.prod(shp)),
                    "shape": shp,
                    "n_cols": ncol_k,
                    "plate": primary_plate,
                    "mean_ast": _ast_to_json(inline_fn(mu_e)),
                    "sd_ast": _ast_to_json(inline_fn(sd_e)),
                })

        # Layer 1 discrete specs
        l1_disc_specs: List[Dict[str, Any]] = []
        C_classes = 1
        for dv in l1_disc_names:
            pn = self.nodes[dv]
            shp = dim_map[dv]
            ncol_k = shp[1] if len(shp) >= 2 else 1
            named_a = {k: v for k, v in pn.dist_args if k is not None}
            pos_a = [v for k, v in pn.dist_args if k is None]
            has_logit = "logit" in named_a
            if has_logit:
                prob_e = named_a["logit"]
            elif "prob" in named_a:
                prob_e = named_a["prob"]
            elif "p" in named_a:
                prob_e = named_a["p"]
            elif pos_a:
                prob_e = pos_a[0]
            else:
                raise JabaDSLError(
                    f"Discrete latent '{dv} ~ {pn.dist}()' requires prob= or logit= argument.",
                    self.source, pn.line, pn.col,
                )
            prob_in = inline_fn(prob_e)
            if pn.dist in ("bernoulli", "bern"):
                c_k = 1 << ncol_k
            else:
                # Infer C from prob variable dim or data
                c_k = None
                if isinstance(prob_in, VarNode):
                    if prob_in.name in dim_map and dim_map[prob_in.name]:
                        c_k = int(dim_map[prob_in.name][-1])
                    elif prob_in.name in self.raw_data:
                        c_k = int(np.asarray(self.raw_data[prob_in.name]).shape[-1])
                elif isinstance(prob_in, CallNode) and prob_in.fn == "c":
                    c_k = len(prob_in.args)
                if c_k is None:
                    raise JabaDSLError(
                        f"Cannot infer number of discrete classes for '{dv}'; specify `dim = K` on its probability parameter.",
                        self.source, pn.line, pn.col,
                    )
            C_classes *= c_k
            l1_disc_specs.append({
                "var": dv,
                "dist": "bernoulli" if pn.dist in ("bernoulli", "bern") else "categorical",
                "dim": int(math.prod(shp)),
                "shape": shp,
                "n_cols": ncol_k,
                "plate": primary_plate,
                "n_classes": c_k,
                "prob_link": "logit" if has_logit else "prob",
                "prob_ast": _ast_to_json(prob_in),
            })

        # Layer 2 & Layer 3 blocks
        def build_block(var_name: str, layer_tag: str) -> Dict[str, Any]:
            pn = self.nodes[var_name]
            dist = pn.dist or "normal"
            bij = _BIJECTOR_FOR_DIST.get(dist, "identity")
            shp = dim_map[var_name]
            nat_dim = int(math.prod(shp))

            fix_vals: Optional[List[Optional[float]]] = None
            if var_name in self._fixed_map:
                raw_fv = self._fixed_map[var_name]
            elif pn.fix_vals_expr is not None:
                raw_fv = _eval_static(pn.fix_vals_expr, self.raw_data, self.source)
            else:
                raw_fv = None

            if raw_fv is not None:
                arr_fv = np.asarray(raw_fv, dtype=np.float64).ravel(order="F")
                if arr_fv.size == 1 and nat_dim > 1:
                    arr_fv = np.full(nat_dim, float(arr_fv[0]), dtype=np.float64)
                if arr_fv.size != nat_dim:
                    raise JabaDSLError(
                        f"fix() length {arr_fv.size} does not match parameter '{var_name}' dimension {nat_dim}.",
                        self.source, pn.line, pn.col,
                    )
                fix_vals = [None if (v is None or np.isnan(v)) else float(v) for v in arr_fv]

            if fix_vals is not None:
                unc_dim = sum(1 for v in fix_vals if v is None)
            elif bij == "simplex":
                unc_dim = nat_dim - 1
            elif bij in ("corr", "corr_cholesky") and len(shp) == 2:
                unc_dim = shp[0] * (shp[0] - 1) // 2
            elif bij == "cov" and len(shp) == 2:
                unc_dim = shp[0] * (shp[0] + 1) // 2
            else:
                unc_dim = nat_dim

            resolved_ord_axis = pn.ordered_axis
            if resolved_ord_axis == -1:
                if len(shp) == 1:
                    resolved_ord_axis = 1
                elif len(shp) == 2:
                    resolved_ord_axis = 2
                else:
                    raise JabaDSLError(
                        f"ordered() on {len(shp)}D '{var_name}' requires explicit axis = ...",
                        self.source, pn.line, pn.col,
                    )
            return {
                "var": var_name,
                "layer": layer_tag,
                "dist": dist,
                "bijector": bij,
                "dim": nat_dim,
                "shape": shp,
                "unc_dim": int(unc_dim),
                "ordered_axis": resolved_ord_axis,
                "fix_vals": fix_vals,
                "arg_asts": _canonical_prior_args(dist, pn.dist_args, inline_fn, self.source, pn.line, pn.col),
            }

        l2_blocks = [build_block(v, "layer2_u") for v in l2_names]
        l3_blocks = [build_block(v, "layer3_h") for v in l3_names]

        # Symbolic Layer 2 Hessian sparsity pattern
        hess_pattern = self._build_hessian_pattern(
            l2_blocks, outcome_names, outcomes_spec, outcome_extracted,
            l1_cont_names + l1_disc_names, inline_fn, target_index_map, clean_data,
        )

        self._spec = {
            "schema_version": "1.0",
            "certified": True,
            "counts": {
                "d_theta": int(d_theta),
                "C_classes": int(C_classes),
                "dim_h": int(sum(b["unc_dim"] for b in l3_blocks)),
                "q_u": int(sum(b["unc_dim"] for b in l2_blocks)),
                "n_units": int(n_units),
                "n_obs": int(n_obs),
            },
            "primary_plate": primary_plate,
            "index_cols": sorted(index_cols),
            "obs_cols": sorted(all_obs_cols),
            "indexed_data_cols": sorted(indexed_targets & data_keys),
            "outcomes": outcomes_spec,
            "layer1_cont": l1_cont_specs,
            "layer1_disc": l1_disc_specs,
            "layer2_u": l2_blocks,
            "layer3_h": l3_blocks,
            "derived": derived_names,
            "dim_map": dim_map,
            "hessian_pattern": hess_pattern,
            "data_manifest": data_manifest,
        }
        self._clean_data = clean_data

        # Build human-readable node metadata and DAG edges for summary/mermaid/dot/svg
        node_set = set(self.nodes.keys())
        layer_lookup: Dict[str, str] = {}
        for v in l3_names:
            layer_lookup[v] = "layer3_h"
        for v in l2_names:
            layer_lookup[v] = "layer2_u"
        for v in l1_cont_names + l1_disc_names:
            layer_lookup[v] = "layer1"
        for v in derived_names:
            layer_lookup[v] = "derived"
        for v in outcome_names:
            layer_lookup[v] = "outcome"

        self._node_meta = []
        self._edges = []
        for nm in self.node_order:
            pn = self.nodes[nm]
            lk = layer_lookup[nm]
            if pn.op == "<-":
                raw_parents = sorted(_all_vars(pn.raw_rhs) & node_set - {nm})
                dist_label = "<- " + _expr_to_str(pn.raw_rhs)
                if len(dist_label) > 34:
                    dist_label = dist_label[:31] + "..."
                shp_str = "derived"
            else:
                raw_p: Set[str] = set()
                for _, a in pn.dist_args:
                    raw_p |= _all_vars(a)
                raw_parents = sorted((raw_p & node_set) - {nm})
                dist_label = pn.dist or ""
                if pn.ordered_axis is not None:
                    dist_label = f"ordered({dist_label})"
                shp = dim_map.get(nm, [1])
                shp_str = "(" + "x".join(str(s) for s in shp) + ")" if shp else "(1)"
            for p in raw_parents:
                self._edges.append((p, nm))
            self._node_meta.append({
                "name": nm,
                "layer": lk,
                "dist": dist_label,
                "shape": dim_map.get(nm, []),
                "shape_str": shp_str,
                "parents": raw_parents,
            })

    def _build_hessian_pattern(
        self,
        u_blocks: List[Dict[str, Any]],
        obs_names: List[str],
        outcomes_spec: List[Dict[str, Any]],
        outcome_extracted: Dict[str, Tuple[str, str, ExprNode, Dict[str, ExprNode]]],
        l1_vars: List[str],
        inline_fn,
        target_index_map: Dict[str, Set[str]],
        clean_data: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        u_meta: Dict[str, Dict[str, Any]] = {}
        off = 0
        for blk in u_blocks:
            ud = int(blk["unc_dim"])
            u_meta[blk["var"]] = {
                "offset": off,
                "dim": ud,
                "bijector": blk["bijector"],
                "has_fix": blk["fix_vals"] is not None,
                "has_ord": blk["ordered_axis"] is not None,
                "shape": blk["shape"],
            }
            off += ud
        q_u = off
        if q_u == 0:
            return {"q_u": 0, "rows": [], "cols": []}

        adj: List[Set[int]] = [set() for _ in range(q_u)]

        def add_clique(idx_list: Sequence[int]) -> None:
            uniq = sorted(set(idx_list))
            k = len(uniq)
            if k <= 1:
                return
            for a in range(k - 1):
                ia = uniq[a]
                for b in range(a + 1, k):
                    adj[ia].add(uniq[b])

        for blk in u_blocks:
            m = u_meta[blk["var"]]
            if (blk["bijector"] in ("simplex", "corr", "corr_cholesky", "cov") or m["has_ord"]) and m["dim"] > 1:
                add_clique(range(m["offset"], m["offset"] + m["dim"]))

        u_names = set(u_meta.keys())
        for blk in u_blocks:
            v = blk["var"]
            p_vars: Set[str] = set()
            for _, a in self.nodes[v].dist_args:
                p_vars |= _all_vars(inline_fn(a))
            p_vars = (p_vars & u_names) - {v}
            if p_vars:
                mv = u_meta[v]
                v_idx = list(range(mv["offset"], mv["offset"] + mv["dim"]))
                for pv in p_vars:
                    mp = u_meta[pv]
                    add_clique(v_idx + list(range(mp["offset"], mp["offset"] + mp["dim"])))

        lik_vars: Set[str] = set()
        for ov in obs_names:
            _, _, eta_o, extra_o = outcome_extracted[ov]
            lik_vars |= _all_vars(eta_o)
            for ev in extra_o.values():
                lik_vars |= _all_vars(ev)
        for lv in l1_vars:
            for _, a in self.nodes[lv].dist_args:
                lik_vars |= _all_vars(inline_fn(a))

        obs_lens = {ov["n_obs"] for ov in outcomes_spec}
        single_obs_len = len(obs_lens) == 1
        n_obs = outcomes_spec[0]["n_obs"]
        unit_col = outcomes_spec[0]["plate"]

        var_index_col: Dict[str, str] = {}
        global_u_vars: List[str] = []
        for blk in u_blocks:
            v = blk["var"]
            m = u_meta[v]
            if m["dim"] == 0:
                continue
            cols_v = sorted(target_index_map.get(v, set()) & set(clean_data.keys()))
            if (
                single_obs_len
                and blk["bijector"] not in ("simplex", "corr", "corr_cholesky", "cov")
                and not m["has_fix"]
                and not m["has_ord"]
                and len(m["shape"]) == 1
                and len(cols_v) == 1
                and clean_data[cols_v[0]].size == n_obs
            ):
                var_index_col[v] = cols_v[0]
            elif v in lik_vars:
                global_u_vars.append(v)

        global_idx0: List[int] = []
        for v in global_u_vars:
            m = u_meta[v]
            global_idx0.extend(range(m["offset"], m["offset"] + m["dim"]))
        if len(global_idx0) > 1:
            add_clique(global_idx0)

        if var_index_col:
            col_vecs = {v: clean_data[cn].astype(np.int64).ravel() for v, cn in var_index_col.items()}
            if unit_col and unit_col in clean_data:
                u_arr = clean_data[unit_col].astype(np.int64).ravel()
                groups: Dict[int, List[int]] = {}
                for r_i, u_val in enumerate(u_arr):
                    groups.setdefault(int(u_val), []).append(r_i)
                row_groups = list(groups.values())
            else:
                row_groups = [[r_i] for r_i in range(n_obs)]

            seen_sigs: Set[Tuple[int, ...]] = set()
            for rows in row_groups:
                touched: List[int] = []
                for v, cvec in col_vecs.items():
                    m = u_meta[v]
                    vals = np.unique(cvec[rows])
                    for val in vals:
                        if 1 <= val <= m["dim"]:
                            touched.append(m["offset"] + int(val) - 1)
                if touched:
                    sig = tuple(sorted(set(global_idx0 + touched)))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        add_clique(sig)

        rows_out = list(range(q_u))
        cols_out = list(range(q_u))
        for i in range(q_u):
            for nb in sorted(adj[i]):
                if nb > i:
                    rows_out.extend([i, nb])
                    cols_out.extend([nb, i])
        return {"q_u": q_u, "rows": rows_out, "cols": cols_out}


# ---------------------------------------------------------------------------
# Top-level Convenience Functions (pystan / pyjags / jaba.graph ergonomics)
# ---------------------------------------------------------------------------

def graph(code: str, data: Mapping[str, Any]) -> JabaGraph:
    """Create a `JabaGraph` from a `jaba.graph`-compatible model string and data dictionary."""
    return JabaGraph(code, data)


def compile_model(
    code: str,
    data: Mapping[str, Any],
    integrate_out: Optional[Sequence[str]] = None,
) -> JabaGraph:
    """Compile a `jaba.graph`-compatible model string into a `JabaGraph` (optionally integrating out latents)."""
    g = JabaGraph(code, data)
    if integrate_out:
        g = g.integrate_out(*integrate_out)
    return g


def check(g: Union[JabaGraph, Any], **kwargs: Any) -> Dict[str, Any]:
    """Run a dry-run compilation and autograd check on a `JabaGraph` or native `Model`."""
    return g.check(**kwargs)


def fit(g: Union[JabaGraph, Any], method: str = "cvb", **kwargs: Any) -> FitResult:
    """Fit a `JabaGraph` or native `Model` using the specified solver (default `'cvb'`)."""
    return g.fit(method=method, **kwargs)


def jaba_data(
    resp: Any,
    time: Optional[Any] = None,
    log_time: Optional[Any] = None,
    cov: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Convert a wide [N, J] response matrix (with optional NaN missingness,
    response times, and person-level covariates [N, P]) into the canonical
    1-based long-format dictionary expected by `pyjaba.graph()`.
    """
    if time is not None and log_time is not None:
        raise ValueError("jaba_data(): supply either `time` (seconds) or `log_time`, not both.")
    Y = np.asarray(resp, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[0] < 1 or Y.shape[1] < 1:
        raise ValueError(f"jaba_data(): `resp` must be a non-empty 2D [N, J] matrix, got shape {Y.shape}.")
    L = None
    if time is not None:
        T = np.asarray(time, dtype=np.float64)
        if T.shape != Y.shape:
            raise ValueError(f"jaba_data(): `time` shape {T.shape} does not match `resp` shape {Y.shape}.")
        if np.any(np.isfinite(T) & (T <= 0.0)):
            raise ValueError("jaba_data(): `time` must be strictly positive.")
        L = np.where(np.isfinite(T), np.log(np.where(np.isfinite(T), T, 1.0)), np.nan)
    elif log_time is not None:
        L = np.asarray(log_time, dtype=np.float64)
        if L.shape != Y.shape:
            raise ValueError(f"jaba_data(): `log_time` shape {L.shape} does not match `resp` shape {Y.shape}.")

    X = None
    if cov is not None:
        X = np.asarray(cov, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"jaba_data(): `cov` has {X.shape[0]} rows, expected {Y.shape[0]}.")
        if not np.all(np.isfinite(X)):
            raise ValueError("jaba_data(): `cov` contains NaN or Inf.")

    has_y = np.isfinite(Y).any(axis=1)
    has_t = np.isfinite(L).any(axis=1) if L is not None else np.zeros(Y.shape[0], dtype=bool)
    keep = has_y | has_t
    if not np.all(keep):
        Y = Y[keep]
        if L is not None:
            L = L[keep]
        if X is not None:
            X = X[keep]

    N, J = Y.shape
    p_idx, i_idx = np.where(np.isfinite(Y))
    out: Dict[str, Any] = {
        "y": Y[p_idx, i_idx].astype(np.float64, copy=False),
        "person": (p_idx + 1).astype(np.int64),
        "item": (i_idx + 1).astype(np.int64),
        "N": int(N),
        "J": int(J),
    }
    if L is not None:
        pt, it = np.where(np.isfinite(L))
        lt = L[pt, it].astype(np.float64, copy=False)
        out["lt"] = lt
        out["person_t"] = (pt + 1).astype(np.int64)
        out["item_t"] = (it + 1).astype(np.int64)
        out["lt_mean"] = float(np.mean(lt)) if lt.size > 0 else 0.0
        out["lt_sd"] = float(np.std(lt, ddof=1)) if lt.size > 1 else 1.0
    if X is not None:
        out["X"] = X.astype(np.float64, copy=False)
        out["P"] = int(X.shape[1])
    return out


def align_loadings(
    loadings: Any,
    reference: Optional[Any] = None,
    rotate: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resolve sign-flipping and orthogonal rotational indeterminacy in a [J, D]
    factor-loading matrix (MIRT / FA). When `reference` is given, computes the
    orthogonal Procrustes matrix R minimizing ||loadings @ R - reference||_F;
    otherwise canonicalizes column signs so the largest-magnitude entry in each
    column is positive. Returns (aligned_loadings, R_matrix).
    """
    A = np.asarray(loadings, dtype=np.float64)
    was_1d = A.ndim == 1
    if was_1d:
        A = A[:, None]
    D = A.shape[1]
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if ref.ndim == 1:
            ref = ref[:, None]
        if ref.shape != A.shape:
            raise ValueError(f"align_loadings(): reference shape {ref.shape} != loadings shape {A.shape}.")
        if rotate and D > 1:
            U, _, Vt = np.linalg.svd(A.T @ ref)
            R = U @ Vt
        else:
            signs = np.where(np.sum(A * ref, axis=0) < 0.0, -1.0, 1.0)
            R = np.diag(signs)
    else:
        signs = np.ones(D, dtype=np.float64)
        for d in range(D):
            idx = int(np.argmax(np.abs(A[:, d])))
            if A[idx, d] < 0.0:
                signs[d] = -1.0
        R = np.diag(signs)
    aligned = A @ R
    return (aligned[:, 0] if was_1d else aligned), R


def align_classes(
    probs: Any,
    reference: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resolve discrete latent-class label-switching on a [C, ...] class profile
    array (or length-C class-proportion vector). When `reference` is given,
    solves the optimal permutation minimizing L2 distance via linear sum
    assignment; otherwise orders classes by increasing mean profile.
    Returns (aligned_array, permutation_indices).
    """
    from scipy.optimize import linear_sum_assignment

    P = np.asarray(probs, dtype=np.float64)
    C = P.shape[0]
    flat = P.reshape(C, -1)
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64).reshape(C, -1)
        if ref.shape != flat.shape:
            raise ValueError(f"align_classes(): reference shape {ref.shape} != probs shape {flat.shape}.")
        cost = np.sum((flat[:, None, :] - ref[None, :, :]) ** 2, axis=2)
        row_ind, col_ind = linear_sum_assignment(cost)
        perm = np.empty(C, dtype=np.int64)
        perm[col_ind] = row_ind
    else:
        perm = np.argsort(flat.mean(axis=1), kind="mergesort").astype(np.int64)
    return P[perm], perm

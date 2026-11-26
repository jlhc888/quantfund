"""Portfolio construction v2 core (SPEC-12 §12.1-§12.4; Riskfolio-Lib re-implemented, ADR-13 scipy HiGHS).

First principles
1. Allocate on the measure you are judged on. Governance is drawdown-based, so tail (CVaR) and drawdown (CDaR)
   allocators are first-class; both are LINEAR programs, and with Gaussian scenarios they reduce to min-variance.
2. Constraints belong INSIDE the optimiser. Clip-and-rescale is no longer optimal and can break other targets
   (scaling gross re-introduces sector net). An L1 turnover budget makes the cost budget a hard limit.
3. Never trade a silently relaxed book: an infeasible rule set raises ``Infeasible`` naming the binding rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize



# ---------------------------------------------------------------- §12.1 interface
@dataclass(frozen=True)
class LinearConstraints:
    """A w ≤ b over ``names`` (row labels in ``rows``), plus gross / turnover / tracking-error budgets."""

    A: np.ndarray
    b: np.ndarray
    rows: list[str]
    names: list[str]
    gross_max: float | None = None
    turnover_max: float | None = None  # Σ|w − w_prev| ≤ τ (total L1, the meaning a cost budget needs)
    te_max: float | None = None
    benchmark: pd.Series | None = None

    @classmethod
    def empty(cls, names) -> LinearConstraints:
        return cls(np.zeros((0, len(names))), np.zeros(0), [], list(names))

    def violations(self, w: pd.Series, w_prev: pd.Series | None = None, tol: float = 1e-9) -> list[str]:
        x = w.reindex(self.names).fillna(0.0).to_numpy()
        out = [self.rows[i] for i in np.flatnonzero(self.A @ x > self.b + tol)]
        if self.gross_max is not None and np.abs(x).sum() > self.gross_max + tol:
            out.append("gross")
        if self.turnover_max is not None:
            prev = (w_prev if w_prev is not None else pd.Series(0.0, index=self.names)).reindex(self.names).fillna(0)
            if np.abs(x - prev.to_numpy()).sum() > self.turnover_max + tol:
                out.append("turnover")
        return out


@dataclass(frozen=True)
class AllocContext:
    cov: pd.DataFrame | None
    returns: pd.DataFrame | None = None  # scenario matrix T × N (trailing window, ≤ t)
    mu: pd.Series | None = None
    w_prev: pd.Series | None = None
    constraints: LinearConstraints | None = None
    bounds: tuple[float, float] = (0.0, 1.0)

    @property
    def names(self) -> list[str]:
        return list(self.cov.index if self.cov is not None else self.returns.columns)


Allocator = Callable[[AllocContext], pd.Series]


def wrap(legacy) -> Allocator:
    """Adapt a SPEC-05 allocator (cov, **kw) -> weights to the context interface (AC-05.2.x still hold)."""

    def alloc(ctx: AllocContext, **kw) -> pd.Series:
        return legacy(ctx.cov, max_weight=ctx.bounds[1], **kw)

    alloc.__name__ = getattr(legacy, "__name__", "wrapped")
    return alloc


class Infeasible(Exception):
    def __init__(self, binding: list[str]):
        super().__init__(f"infeasible constraint set; binding rows: {binding}")
        self.binding = binding


# ---------------------------------------------------------------- §12.2 tail-risk LPs
_HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def _budget_lp(n: int, ctx: AllocContext, extra_cols: int):
    """Common long-only budget rows: Σw = 1, optional A w ≤ b and turnover (aux t ≥ ±(w − w_prev))."""
    A_eq = sparse.hstack([sparse.csr_matrix(np.ones((1, n))), sparse.csr_matrix((1, extra_cols))])
    rows, rhs = [], []
    lc = ctx.constraints
    if lc is not None and len(lc.b):
        rows.append(sparse.hstack([sparse.csr_matrix(lc.A), sparse.csr_matrix((len(lc.b), extra_cols))]))
        rhs.append(lc.b)
    return A_eq, rows, rhs


def _solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, names) -> np.ndarray:
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=_HIGHS)
    if res.status == 2:
        raise Infeasible(["lp"])
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return res.x


def _with_turnover(A_ub_blocks, b_blocks, n, total_cols, ctx, w_cols):
    """Append turnover rows when the context asks for it. Returns (blocks, rhs, extra_bounds)."""
    lc = ctx.constraints
    if lc is None or lc.turnover_max is None:
        return A_ub_blocks, b_blocks, []
    prev = (ctx.w_prev if ctx.w_prev is not None else pd.Series(0.0, index=ctx.names)).reindex(ctx.names).fillna(0)
    p = prev.to_numpy()
    I = sparse.identity(n, format="csr")
    pad_l = sparse.csr_matrix((n, total_cols - n))
    # w − t ≤ p ; −w − t ≤ −p ; Σt ≤ τ    (t appended as the last n columns)
    up = sparse.hstack([I, pad_l, -I])
    dn = sparse.hstack([-I, pad_l, -I])
    tot = sparse.hstack([sparse.csr_matrix((1, total_cols)), sparse.csr_matrix(np.ones((1, n)))])
    return A_ub_blocks + [up, dn, tot], b_blocks + [p, -p, np.array([lc.turnover_max])], [(0, None)] * n


def min_cvar(ctx: AllocContext, alpha: float = 0.05) -> pd.Series:
    """Rockafellar-Uryasev: min ζ + Σu_t/(αT) s.t. u_t ≥ −r_tᵀw − ζ, u ≥ 0, Σw = 1, bounds, A w ≤ b."""
    R = ctx.returns.reindex(columns=ctx.names).fillna(0.0).to_numpy()
    T, n = R.shape
    ncol = n + 1 + T
    c = np.r_[np.zeros(n), 1.0, np.full(T, 1 / (alpha * T))]
    A1 = sparse.hstack([sparse.csr_matrix(-R), sparse.csr_matrix(-np.ones((T, 1))), -sparse.identity(T)])
    A_eq, rows, rhs = _budget_lp(n, ctx, 1 + T)
    blocks, b = [A1, *rows], [np.zeros(T), *rhs]
    blocks, b, tb = _with_turnover(blocks, b, n, ncol, ctx, n)
    k = len(tb)
    blocks = [sparse.hstack([B, sparse.csr_matrix((B.shape[0], k))]) if B.shape[1] < ncol + k else B for B in blocks]
    A_eq = sparse.hstack([A_eq, sparse.csr_matrix((1, k))])
    bounds = [ctx.bounds] * n + [(None, None)] + [(0, None)] * T + tb
    cc = np.r_[c, np.zeros(k)]
    x = _solve_lp(cc, sparse.vstack(blocks), np.concatenate(b), A_eq, [1.0], bounds, ctx.names)
    w = pd.Series(x[:n], index=ctx.names)
    w.attrs["objective"] = float(cc @ x)
    return w


def min_cdar(ctx: AllocContext, alpha: float = 0.05) -> pd.Series:
    """Chekhlov-Uryasev-Zabarankin CDaR LP on UNCOMPOUNDED cumulative returns X_t = C_t w (C_0 = 0):
    u_t ≥ X_t, u_t ≥ u_{t−1}, u ≥ 0 (running peak); z_t ≥ u_t − X_t − ζ, z ≥ 0; min ζ + Σz/(αT).
    Realised performance is always measured with COMPOUNDED drawdown (risk.measures.cdar(..., compounded=True))."""
    R = ctx.returns.reindex(columns=ctx.names).fillna(0.0).to_numpy()
    T, n = R.shape
    C = np.cumsum(R, axis=0)
    ncol = n + 1 + T + T  # w, ζ, z, u
    It = sparse.identity(T, format="csr")
    zeroT1 = sparse.csr_matrix((T, 1))
    zeroTT = sparse.csr_matrix((T, T))
    # C w − u ≤ 0
    a1 = sparse.hstack([sparse.csr_matrix(C), zeroT1, zeroTT, -It])
    # u_{t−1} − u_t ≤ 0
    shift = sparse.diags([np.ones(T - 1)], [-1], shape=(T, T), format="csr") - It
    a2 = sparse.hstack([sparse.csr_matrix((T, n)), zeroT1, zeroTT, shift])
    # u − C w − ζ − z ≤ 0
    a3 = sparse.hstack([sparse.csr_matrix(-C), -sparse.csr_matrix(np.ones((T, 1))), -It, It])
    A_eq, rows, rhs = _budget_lp(n, ctx, 1 + 2 * T)
    blocks, b = [a1, a2, a3, *rows], [np.zeros(T), np.zeros(T), np.zeros(T), *rhs]
    blocks, b, tb = _with_turnover(blocks, b, n, ncol, ctx, n)
    k = len(tb)
    blocks = [sparse.hstack([B, sparse.csr_matrix((B.shape[0], k))]) if B.shape[1] < ncol + k else B for B in blocks]
    A_eq = sparse.hstack([A_eq, sparse.csr_matrix((1, k))])
    c = np.r_[np.zeros(n), 1.0, np.full(T, 1 / (alpha * T)), np.zeros(T), np.zeros(k)]
    bounds = [ctx.bounds] * n + [(None, None)] + [(0, None)] * T + [(0, None)] * T + tb
    x = _solve_lp(c, sparse.vstack(blocks), np.concatenate(b), A_eq, [1.0], bounds, ctx.names)
    w = pd.Series(x[:n], index=ctx.names)
    w.attrs["objective"] = float(c @ x)
    return w


# ---------------------------------------------------------------- §12.3 generalised risk budgeting
RM = Literal["mv", "cvar", "cdar", "evar"]


def _tail_weights(losses: np.ndarray, alpha: float) -> np.ndarray:
    """RU subgradient weights π_t: 1/(αT) on the worst ⌊αT⌋ losses, the fractional rest on the next one."""
    T = len(losses)
    k = alpha * T
    order = np.argsort(-losses, kind="mergesort")
    pi = np.zeros(T)
    n = int(np.floor(k))
    pi[order[:n]] = 1.0 / k
    if n < T and k > n:
        pi[order[n]] = (k - n) / k
    return pi


def risk_and_grad(w: np.ndarray, ctx: AllocContext, rm: RM, alpha: float) -> tuple[float, np.ndarray]:
    """R(w) and its (sub)gradient for a positively homogeneous (degree-1) risk measure."""
    if rm == "mv":
        S = ctx.cov.reindex(index=ctx.names, columns=ctx.names).to_numpy()
        s = float(np.sqrt(w @ S @ w))
        return s, S @ w / s
    Rm = ctx.returns.reindex(columns=ctx.names).fillna(0.0).to_numpy()
    if rm == "cvar":
        L = -(Rm @ w)
        pi = _tail_weights(L, alpha)
        return float(pi @ L), -(pi @ Rm)
    if rm == "cdar":
        C = np.vstack([np.zeros(Rm.shape[1]), np.cumsum(Rm, axis=0)])
        X = C @ w
        peak_idx = np.zeros(len(X), dtype=int)
        best = 0
        for t in range(len(X)):
            if X[t] > X[best]:
                best = t
            peak_idx[t] = best
        d = (X[peak_idx] - X)[1:]
        G = (C[peak_idx] - C)[1:]
        pi = _tail_weights(d, alpha)
        return float(pi @ d), pi @ G
    if rm == "evar":
        from scipy.optimize import minimize_scalar
        from scipy.special import logsumexp, softmax

        r = Rm @ w
        T = len(r)
        f = lambda lz: np.exp(lz) * (logsumexp(-r / np.exp(lz)) - np.log(T * alpha))  # noqa: E731
        sc = max(np.std(r), 1e-12)
        lz = minimize_scalar(f, bounds=(np.log(sc) - 12, np.log(sc) + 12), method="bounded",
                             options={"xatol": 1e-12}).x
        q = softmax(-r / np.exp(lz))
        return float(f(lz)), -(q @ Rm)
    raise ValueError(rm)


def risk_contributions(w: pd.Series, ctx: AllocContext, rm: RM = "mv", alpha: float = 0.05) -> pd.Series:
    """Euler contributions w_i ∂_i R(w); they sum to R(w) for a degree-1 homogeneous measure."""
    x = w.reindex(ctx.names).fillna(0.0).to_numpy()
    _, g = risk_and_grad(x, ctx, rm, alpha)
    return pd.Series(x * g, index=ctx.names)


def risk_budget(ctx: AllocContext, budgets: pd.Series | None = None, rm: RM = "mv", alpha: float = 0.05,
                tol: float = 1e-12) -> pd.Series:
    """min_y R(y) − Σ b_i log y_i over y > 0, then w = y / Σy. At the optimum y_i ∂_iR(y) = b_i, so the risk
    contributions are proportional to the budgets (Roncalli; Cajas for CVaR/CDaR/EVaR)."""
    names = ctx.names
    b = (budgets.reindex(names).fillna(0.0) if budgets is not None else pd.Series(1.0, index=names)).to_numpy()
    b = b / b.sum()
    act = b > 0
    if rm == "mv":
        S = ctx.cov.reindex(index=names, columns=names).to_numpy()
        y0 = 1 / np.sqrt(np.diag(S))
    else:
        Rm = ctx.returns.reindex(columns=names).fillna(0.0).to_numpy()
        y0 = 1 / np.maximum(Rm.std(axis=0), 1e-12)
    y0 = y0 / y0[act].sum()
    idx = np.flatnonzero(act)

    def full(z):
        y = np.zeros(len(names))
        y[idx] = np.exp(z)
        return y

    def obj(z):
        y = full(z)
        R, g = risk_and_grad(y, ctx, rm, alpha)
        return R - b[idx] @ z, y[idx] * g[idx] - b[idx]

    res = minimize(obj, np.log(y0[idx]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "ftol": tol, "gtol": 1e-12})
    y = full(res.x)
    if rm in ("cvar", "cdar"):  # non-smooth: polish with damped multiplicative steps toward y_i ∂_iR = b_i
        target = b / b.sum()

        def err(yv):
            R, g = risk_and_grad(yv, ctx, rm, alpha)
            rc = yv * g / R
            return np.abs(rc[idx] - target[idx]).max(), rc

        best_e, rc = err(y)
        best = y.copy()
        for _ in range(400):
            ratio = np.ones_like(y)
            ratio[idx] = np.clip(target[idx] / np.maximum(rc[idx], 1e-12), 0.5, 2.0) ** 0.3
            y = y * ratio
            e, rc = err(y)
            if e < best_e:
                best_e, best = e, y.copy()
            if best_e < 1e-5:
                break
        y = best
    return pd.Series(y / y.sum(), index=names)


# ---------------------------------------------------------------- §12.4 constraints inside the solver
ConstraintRow = dict  # {"kind": factor|sector|asset|net|gross|beta, "name", "sign": "<="|">=", "value", "enabled"}


def build_linear(rows: list[ConstraintRow], names: list[str], exposures: pd.DataFrame | None = None,
                 sectors: pd.Series | None = None, betas: pd.Series | None = None,
                 turnover_max: float | None = None, te_max: float | None = None,
                 benchmark: pd.Series | None = None) -> LinearConstraints:
    A, b, labels, gross = [], [], [], None
    for r in rows:
        if not r.get("enabled", True):
            continue
        kind, name, sign, val = r["kind"], r.get("name", ""), r.get("sign", "<="), float(r["value"])
        if kind == "gross":
            gross = val if gross is None else min(gross, val)
            continue
        if kind == "net":
            a = np.ones(len(names))
        elif kind == "asset":
            a = np.array([1.0 if n == name else 0.0 for n in names])
        elif kind == "sector":
            a = (sectors.reindex(names) == name).astype(float).to_numpy()
        elif kind == "factor":
            a = exposures.reindex(names)[name].fillna(0.0).to_numpy()
        elif kind == "beta":
            a = betas.reindex(names).fillna(1.0).to_numpy()
        else:
            raise ValueError(f"unknown constraint kind {kind}")
        s = 1.0 if sign == "<=" else -1.0
        A.append(s * a)
        b.append(s * val)
        labels.append(f"{kind}:{name}{sign}{val:g}")
    A = np.array(A) if A else np.zeros((0, len(names)))
    return LinearConstraints(A, np.array(b, float), labels, list(names), gross, turnover_max, te_max, benchmark)


def _book_lp_parts(lc: LinearConstraints, w_prev: np.ndarray, max_w: float):
    """Variables x = [p (n), q (n), d (n)] with w = p − q, d ≥ |w − w_prev|. Returns A_ub, b_ub, labels, bounds."""
    n = len(lc.names)
    I = np.eye(n)
    blocks, rhs, labels = [], [], []
    if len(lc.b):
        blocks.append(np.hstack([lc.A, -lc.A, np.zeros((len(lc.b), n))]))
        rhs.append(lc.b)
        labels += lc.rows
    if lc.gross_max is not None:
        blocks.append(np.r_[np.ones(n), np.ones(n), np.zeros(n)][None, :])
        rhs.append([lc.gross_max])
        labels.append("gross")
    if lc.turnover_max is not None:
        blocks += [np.hstack([I, -I, -I]), np.hstack([-I, I, -I]), np.r_[np.zeros(2 * n), np.ones(n)][None, :]]
        rhs += [w_prev, -w_prev, [lc.turnover_max]]
        labels += [f"turnover_aux:{i}" for i in range(2 * n)] + ["turnover"]
    A = np.vstack(blocks) if blocks else np.zeros((0, 3 * n))
    b = np.concatenate([np.asarray(x, float) for x in rhs]) if rhs else np.zeros(0)
    bounds = [(0, max_w)] * (2 * n) + [(0, None)] * n
    return A, b, labels, bounds


def _binding_rows(A, b, labels, bounds, n_vars) -> list[str]:
    """Elastic LP: minimise total slack; rows that need slack are the binding (conflicting) ones."""
    m = len(b)
    c = np.r_[np.zeros(n_vars), np.ones(m)]
    A_el = np.hstack([A, -np.eye(m)])
    res = linprog(c, A_ub=A_el, b_ub=b, bounds=list(bounds) + [(0, None)] * m, method="highs", options=_HIGHS)
    if res.status != 0:
        return ["bounds"]
    s = res.x[n_vars:]
    out = sorted({labels[i] if not labels[i].startswith("turnover_aux") else "turnover"
                  for i in np.flatnonzero(s > 1e-9)})
    return out or ["bounds"]


def optimize_book(mu: pd.Series, cov: pd.DataFrame, lc: LinearConstraints, w_prev: pd.Series | None = None,
                  risk_aversion: float = 10.0, max_weight: float = 0.1) -> pd.Series:
    """Long-short book: max μᵀw − ½λ wᵀΣw subject to every enabled row, |w_i| ≤ max_weight, gross and
    turnover budgets — all inside the solver. SLSQP finds the optimum; a final L1-projection LP (HiGHS, 1e-10
    tolerances) lands it exactly on the feasible set. Infeasible rule sets raise ``Infeasible``."""
    names = lc.names
    n = len(names)
    prev = (w_prev if w_prev is not None else pd.Series(0.0, index=names)).reindex(names).fillna(0.0).to_numpy()
    A, b, labels, bounds = _book_lp_parts(lc, prev, max_weight)
    feas = linprog(np.zeros(3 * n), A_ub=A if len(b) else None, b_ub=b if len(b) else None, bounds=bounds,
                   method="highs", options=_HIGHS)
    if feas.status == 2:
        raise Infeasible(_binding_rows(A, b, labels, bounds, 3 * n))
    if lc.turnover_max is not None and lc.turnover_max <= 1e-12:
        return pd.Series(prev, index=names)
    m = mu.reindex(names).fillna(0.0).to_numpy()
    S = cov.reindex(index=names, columns=names).fillna(0.0).to_numpy()

    def split(x):
        return x[:n] - x[n: 2 * n]

    scale = float(np.mean(np.diag(S))) or 1.0  # daily variances (~1e-4) sit below SLSQP tolerances unscaled
    pen = 1e-8  # tiny L1 so p and q are never both positive

    def obj(x):
        w = split(x)
        g_w = (-m + risk_aversion * S @ w) / scale
        f = (-m @ w + 0.5 * risk_aversion * w @ S @ w) / scale + pen * x[: 2 * n].sum()
        return f, np.r_[g_w + pen, -g_w + pen, np.zeros(n)]

    cons = [{"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A}] if len(b) else []
    if lc.te_max is not None and lc.benchmark is not None:
        wb = lc.benchmark.reindex(names).fillna(0.0).to_numpy()
        cons.append({"type": "ineq", "fun": lambda x: lc.te_max**2 - (split(x) - wb) @ S @ (split(x) - wb)})
    x0 = feas.x
    res = minimize(obj, x0, jac=True, bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": 1000, "ftol": 1e-12})
    w_star = split(res.x if res.success or res.status == 9 else x0)
    # L1 projection: min Σ(e⁺+e⁻) s.t. p − q − e⁺ + e⁻ = w*, all rows
    nv = 3 * n
    c = np.r_[np.zeros(nv), np.ones(2 * n)]
    A_eq = np.hstack([np.eye(n), -np.eye(n), np.zeros((n, n)), -np.eye(n), np.eye(n)])
    A_ub = np.hstack([A, np.zeros((len(b), 2 * n))]) if len(b) else None
    pr = linprog(c, A_ub=A_ub, b_ub=b if len(b) else None, A_eq=A_eq, b_eq=w_star,
                 bounds=bounds + [(0, None)] * (2 * n), method="highs", options=_HIGHS)
    if pr.status != 0:
        raise Infeasible(_binding_rows(A, b, labels, bounds, nv))
    return pd.Series(split(pr.x[:nv]), index=names)

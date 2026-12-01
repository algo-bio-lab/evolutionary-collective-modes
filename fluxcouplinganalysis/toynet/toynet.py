"""PSAMM-style flux coupling on a 4-reaction toy network with growth = v2 + v4 >= 0.999 * max.

Own LPs (scipy linprog) instead of PSAMM, following PSAMM's FluxCouplingProblem (Charnes-Cooper ratio LP)
with the fixes from ../flux_coupling.py: both signs of v_j, infeasible vs unbounded, round-off.
"""
from math import inf, isfinite
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

RXNS = ["R1", "R2", "R3", "R4"]  # R1: -> X, R2: X -> (growth), R3: X -> Y, R4: Y -> (growth)
METS = ["X", "Y"]
S = np.array([[1, -1, -1, 0],
              [0, 0, 1, -1]], dtype=float)
LB = np.array([-1000, -1000, -1000, -1000], dtype=float)
UB = np.array([10, 1000, 1000, 1000], dtype=float)  # uptake (R1 forward) capped at 10
GROWTH = np.array([0, 1, 0, 1], dtype=float)  # g = v2 + v4
FRACTION = 0.999  # psamm-model fluxcoupling default
n = len(RXNS)


def fba():
    """Maximum growth subject to S v = 0, LB <= v <= UB."""
    res = linprog(-GROWTH, A_eq=S, b_eq=np.zeros(len(METS)), bounds=list(zip(LB, UB)))
    return -res.fun


def fva(g_min, decimals=6):
    """Min and max of each flux subject to g >= g_min."""
    kw = dict(A_ub=-GROWTH[None], b_ub=[-g_min], A_eq=S, b_eq=np.zeros(len(METS)), bounds=list(zip(LB, UB)))
    return [(r, *(round(sense * linprog(sense * np.eye(n)[i], **kw).fun, decimals) + 0.0 for sense in (1, -1)))
            for i, r in enumerate(RXNS)]


def ratio_range(c1, c2, g_min, decimals=6):
    """Range (lo, hi, zero) of (c1 . v) / (c2 . v) over flux states with c2 . v != 0 and g >= g_min, or None if c2 . v
    is always 0. zero says whether the ratio can be 0: the c2 . v > 0 and < 0 ranges can be disjoint, so lo <= 0 <= hi
    alone (as in ../flux_coupling.py) is not enough.

    Charnes-Cooper variables x = [w, t] with w = v * t: S w = 0, LB t <= w <= UB t, g(w) >= g_min t, c2 . w = s, t >= 0.
    """
    z = np.zeros((n, 1))
    A_ub = np.vstack([np.hstack([np.eye(n), -UB[:, None]]),          # w - UB t <= 0
                      np.hstack([-np.eye(n), LB[:, None]]),          # LB t - w <= 0
                      np.hstack([-GROWTH, [g_min]])[None]])          # g_min t - g(w) <= 0
    obj, ranges = np.append(c1, 0), []
    for s in (1, -1):
        kw = dict(A_ub=A_ub, b_ub=np.zeros(len(A_ub)), A_eq=np.vstack([np.hstack([S, z[:len(METS)]]), np.append(c2, 0)]),
                  b_eq=np.append(np.zeros(len(METS)), s), bounds=[(None, None)] * n + [(0, None)])
        if linprog(np.zeros(n + 1), **kw).status != 0:  # infeasible: c2 . v never equals s * (positive)
            continue
        ends = []
        for sense, unb in ((1, -inf), (-1, inf)):
            res = linprog(sense * obj, **kw)
            ends.append(round(sense * res.fun, decimals) if res.status == 0 else unb)
        ranges.append(sorted(e * s + 0.0 for e in ends))  # v1 / v2 = -w1 when w2 = -1; + 0.0 drops -0.0
    return (min(r[0] for r in ranges), max(r[1] for r in ranges), any(r[0] <= 0 <= r[1] for r in ranges)) if ranges else None


def classify(lo, hi, zero):
    """Coupling class of v1 to v2 from ratio_range (rules of classify() in ../flux_coupling.py, with the zero flag)."""
    if lo == hi == 0:
        return "Inconsistent"  # v1 = 0 whenever v2 != 0
    if zero:  # v1 can be 0 while v2 != 0
        return "DirectionalForward" if isfinite(lo) and isfinite(hi) else "Uncoupled"  # v1 != 0 => v2 != 0
    if isfinite(lo) and isfinite(hi):
        return "Full" if hi - lo < 1e-6 else "Partial"
    return "DirectionalReverse"  # v2 != 0 => v1 != 0


def coupling(g_min):
    """Return (fva, growth coupling, all ordered pairs, coupled sets) under g >= g_min."""
    fv = pl.DataFrame(fva(g_min), schema=["reaction", "min", "max"], orient="row")
    unblocked = [i for i, (_, lo, hi) in enumerate(fva(g_min)) if not lo == hi == 0]
    e = np.eye(n)
    growth = pl.DataFrame([(RXNS[i], *rng[:2], classify(*rng)) for i in range(n) for rng in [ratio_range(e[i], GROWTH, g_min)]],
                          schema=["reaction", "lower_ratio", "upper_ratio", "coupling"], orient="row")
    pairs, group = [], {i: {i} for i in unblocked}
    for i in unblocked:
        for j in unblocked:
            if i != j:
                lo, hi, zero = ratio_range(e[i], e[j], g_min)
                cls = classify(lo, hi, zero)
                if cls in ("Full", "Partial"):
                    merged = group[i] | group[j]
                    group.update(dict.fromkeys(merged, merged))
                pairs.append((RXNS[i], RXNS[j], lo, hi, cls))
    pairs = pl.DataFrame(pairs, schema=["reaction1", "reaction2", "lower_ratio", "upper_ratio", "coupling"], orient="row")
    sets = sorted({id(g): sorted(RXNS[k] for k in g) for g in group.values() if len(g) > 1}.values(), key=lambda g: (-len(g), g))
    sets = pl.DataFrame([(k, len(g), ";".join(g)) for k, g in enumerate(sets, 1)],
                        schema=["set_id", "size", "reactions"], orient="row")
    return fv, growth, pairs, sets


if __name__ == "__main__":
    here = Path(__file__).parent
    g_max = fba()
    g_min = FRACTION * g_max
    tables = dict(zip(["fva", "growth_coupling", "pairwise_coupling", "coupled_sets"], coupling(g_min)))
    with pl.Config(tbl_rows=-1, fmt_str_lengths=100, tbl_hide_dataframe_shape=True):
        print("Stoichiometric matrix:")
        print(pl.DataFrame(S, schema=RXNS).with_columns(pl.Series("metabolite", METS)).select("metabolite", *RXNS))
        print(f"max growth (v2 + v4) = {g_max:g}; constraint v2 + v4 >= {g_min:g}")
        for name, d in tables.items():
            print(f"\n{name}:")
            print(d)
            d.write_csv(here / f"toynet_{name}.csv")

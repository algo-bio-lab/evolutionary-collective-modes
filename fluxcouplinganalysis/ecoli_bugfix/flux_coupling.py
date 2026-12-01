"""Flux coupling analysis (PSAMM) with fixes for PSAMM's None handling and solver round-off.

Copy of ../flux_coupling.py that also fixes ratio ranges whose v2 > 0 and v2 < 0 parts are disjoint (zero flag).
"""
import sys
from math import inf, isfinite
from pathlib import Path

import polars as pl
from psamm import fluxanalysis, fluxcoupling
from psamm.datasource.sbml import SBMLReader
from psamm.lpsolver import generic, lp

C = fluxcoupling.CouplingClass


def load_model(path):
    """Read an SBML model; return (NativeModel, MetabolicModel)."""
    with open(path) as f:
        native = SBMLReader(f, strict=False, ignore_boundary=True).create_model()
    return native, native.create_metabolic_model()


class CouplingProblem(fluxcoupling.FluxCouplingProblem):
    """PSAMM's flux coupling LP with a ratio_range() that replaces solve().

    PSAMM's solve(r1, r2) fixes v2 = +1 only and returns None both when the LP is infeasible and when
    it is unbounded. ratio_range() tests feasibility first (zero objective), so a failed min/max means
    unbounded. It also covers v2 = -1 and rounds away solver noise (e.g. 1e-16 -> 0).
    """

    def ratio_range(self, r1, r2, decimals=6):
        """Range (lo, hi, zero) of v1 / v2 over flux states with v2 != 0 (+-inf = unbounded), or None if v2 is always 0.

        zero says whether the ratio can be 0: the v2 = +1 and v2 = -1 ranges can be disjoint, so lo <= 0 <= hi alone
        is not enough.
        """
        v1, ranges = self._vbow(r1), []
        for s in (1, -1):
            fix, = self._prob.add_linear_constraints(self._vbow(r2) == s)
            self._prob.set_objective(0)
            if self._prob.solve_unchecked(lp.ObjectiveSense.Minimize).success:
                self._prob.set_objective(v1)
                ends = [round(res.get_value(v1), decimals) if res.success else unb
                        for sense, unb in ((lp.ObjectiveSense.Minimize, -inf), (lp.ObjectiveSense.Maximize, inf))
                        for res in [self._prob.solve_unchecked(sense)]]
                ranges.append(sorted(e * s + 0.0 for e in ends))  # v1 / v2 = -v1 when v2 = -1; + 0.0 drops -0.0
            fix.delete()
        return (min(r[0] for r in ranges), max(r[1] for r in ranges), any(r[0] <= 0 <= r[1] for r in ranges)) if ranges else None


def classify(lo, hi, zero):
    """Coupling class of r1 to r2 from the v1 / v2 range (fixes PSAMM's classify_coupling)."""
    if lo == hi == 0:
        return C.Inconsistent  # v1 = 0 whenever v2 != 0
    if zero:  # v1 can be 0 while v2 != 0
        return C.DirectionalForward if isfinite(lo) and isfinite(hi) else C.Uncoupled  # v1 != 0 => v2 != 0
    if isfinite(lo) and isfinite(hi):
        return C.Full if hi - lo < 1e-6 else C.Partial
    return C.DirectionalReverse  # v2 != 0 => v1 != 0


def biomass_flux_coupling(mm, biomass, solver=None):
    """Couple each reaction r (v1) to biomass (v2) with no growth threshold; one row per reaction."""
    p = CouplingProblem(mm, {}, solver or generic.Solver())
    rows = [(r, *rng[:2], classify(*rng).name) for r in sorted(set(mm.reactions) - {biomass})
            for rng in [p.ratio_range(r, biomass)]]
    return pl.DataFrame(rows, schema=["reaction", "lower_ratio", "upper_ratio", "coupling"], orient="row")


def flux_coupling(mm, biomass, solver=None):
    """Recreate `psamm-model fluxcoupling` (all pairs, biomass >= 0.999 * FBA optimum) with the fixes.

    Blocked reactions are dropped. Like the CLI, Full/Partial pairs are merged into coupled sets and
    pairs already inside one set are skipped (members of a set share all coupling relations).
    Returns (pairs, sets): the coupled (non-Uncoupled, non-Inconsistent) pairs and the sets (size > 1).
    """
    solver = solver or generic.Solver()
    opt = dict(fluxanalysis.flux_balance(mm, biomass, tfba=False, solver=solver))[biomass]
    p = CouplingProblem(mm, {biomass: 0.999 * opt}, solver)
    rxns = [r for r in sorted(mm.reactions) if p.ratio_range(r, r)]
    group, pairs = {r: {r} for r in rxns}, []
    for i, r1 in enumerate(rxns):
        if len(group[r1]) > 1:  # already coupled to an earlier reaction, which covers it
            continue
        for r2 in rxns[i + 1:]:
            if group[r2] is group[r1]:
                continue
            lo, hi, zero = p.ratio_range(r1, r2)
            cls = classify(lo, hi, zero)
            if cls in (C.Full, C.Partial):
                merged = group[r1] | group[r2]
                group.update(dict.fromkeys(merged, merged))
            if cls not in (C.Uncoupled, C.Inconsistent):
                pairs.append((r1, r2, lo, hi, cls.name))
    sets = sorted({id(g): sorted(g) for g in group.values() if len(g) > 1}.values(), key=lambda g: (-len(g), g))
    return (pl.DataFrame(pairs, schema=["reaction1", "reaction2", "lower_ratio", "upper_ratio", "coupling"], orient="row"),
            pl.DataFrame([(i, len(g), ";".join(g)) for i, g in enumerate(sets, 1)],
                         schema=["set_id", "size", "reactions"], orient="row"))


if __name__ == "__main__":
    here = Path(__file__).parent
    for path in map(Path, sys.argv[1:] or sorted((here.parent / "BiGGModelsXML").glob("*.xml"))):
        native, mm = load_model(path)
        bio = native.biomass_reaction
        df = biomass_flux_coupling(mm, bio)
        pairs, sets = flux_coupling(mm, bio)
        for name, d in (("flux_coupling", df), ("pairwise_coupling", pairs), ("coupled_sets", sets)):
            d.write_csv(here / f"{path.stem}_{name}.csv")
        print(f"{path.name} (biomass: {bio})")
        print(df.group_by("coupling").len().sort("len", descending=True))
        print(pairs.group_by("coupling").len().sort("len", descending=True))
        with pl.Config(fmt_str_lengths=1000, tbl_rows=-1):
            print(sets)

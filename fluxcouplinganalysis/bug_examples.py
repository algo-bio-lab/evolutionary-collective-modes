"""Show that PSAMM's fluxcoupling CLI misclassifies pairs, using explicit flux states as proof.

Each example compares PSAMM's own calls (FluxCouplingProblem.solve + classify_coupling, as used by
`psamm-model fluxcoupling` with biomass >= 0.999 * optimum) with flux_coupling.py. Witness flux
vectors come from a plain FBA LP and are checked directly against S v = 0 and the bounds with numpy.
"""
import numpy as np
from psamm import fluxanalysis, fluxcoupling
from psamm.lpsolver import generic, lp

from flux_coupling import CouplingProblem, classify, load_model

MAX, MIN = lp.ObjectiveSense.Maximize, lp.ObjectiveSense.Minimize
native, mm = load_model("BiGGModelsXML/e_coli_core.xml")
bio, solver = native.biomass_reaction, generic.Solver()
opt = dict(fluxanalysis.flux_balance(mm, bio, tfba=False, solver=solver))[bio]
thresholds = {bio: 0.999 * opt}
psamm_fc, fixed_fc = fluxcoupling.FluxCouplingProblem(mm, thresholds, solver), CouplingProblem(mm, thresholds, solver)

rxns, cpds = sorted(mm.reactions), sorted(mm.compounds, key=str)
S = np.zeros((len(cpds), len(rxns)))
for (c, r), val in mm.matrix.items():
    S[cpds.index(c), rxns.index(r)] = float(val)
lb, ub = (np.array([float(getattr(mm.limits[r], k)) for r in rxns]) for k in ("lower", "upper"))
lb[rxns.index(bio)] = 0.999 * opt


def witness(objective, sense, *constraints):
    """Valid flux state (biomass >= 0.999 * opt) optimising `objective`; constraints are f(flux_var) -> expr."""
    p = fluxanalysis.FluxBalanceProblem(mm, solver)
    p.prob.add_linear_constraints(p.get_flux_var(bio) >= 0.999 * opt, *(f(p.get_flux_var) for f in constraints))
    p.prob.set_objective(p.get_flux_var(objective) if objective else 0)
    if not p.prob.solve_unchecked(sense).success:
        return None
    v = np.array([p.get_flux(r) for r in rxns])
    assert np.abs(S @ v).max() < 1e-6 and (v >= lb - 1e-6).all() and (v <= ub + 1e-6).all()
    return dict(zip(rxns, v))


def compare(r1, r2):
    old, new = psamm_fc.solve(r1, r2), fixed_fc.ratio_range(r1, r2)
    print(f"\n{r1} (v1) vs {r2} (v2)\n  PSAMM: v1/v2 in {old} -> {fluxcoupling.classify_coupling(old).name}"
          f"\n  fixed: v1/v2 in {new} -> {classify(*new).name}")


print("1. Round-off: a ratio bound of ~1e-16 counts as nonzero, so a range touching 0 becomes 'Partial'."
      "\n   The sign of the noise depends on the LP history, so scan pairs in CLI order for the first case.")
r1, r2 = next((a, b) for i, a in enumerate(rxns) for b in rxns[i + 1:]
              if fluxcoupling.classify_coupling(psamm_fc.solve(a, b)).name in ("Partial", "Full")
              and classify(*fixed_fc.ratio_range(a, b)).name not in ("Partial", "Full"))
compare(r1, r2)
v = max((witness(r2, sense, lambda x: x(r1) == 0) for sense in (MAX, MIN)), key=lambda w: abs(w[r2]))
print(f"  Proof: a valid state has {r1} = 0 and {r2} = {v[r2]:.3f}, so v1/v2 = 0 is attainable (not Partial)."
      "\n  The CLI merges Partial pairs into coupled sets, so this puts reactions in the wrong set.")

print("\n2. One-sided None: an unbounded range that includes 0 ([-inf, 0]) is labelled 'Directional'.")
compare("R_ACALD", "R_ADK1")
v1, v2 = witness("R_ADK1", MAX, lambda x: x("R_ACALD") == 0), witness("R_ACALD", MIN, lambda x: x("R_ADK1") == 0)
print(f"  Proof: ADK1 = {v1['R_ADK1']:.3f} with ACALD = 0, and ACALD = {v2['R_ACALD']:.3f} with ADK1 = 0."
      "\n  Neither reaction forces the other, so they are Uncoupled.")

print("\n3. Infeasible read as unbounded: solve() fixes v2 = +1 only. If r2 only runs in reverse, both LPs are"
      "\n   infeasible, solve() returns (None, None) and classify_coupling calls the pair 'Uncoupled'.")
compare("R_ACKr", "R_ACt2r")
vmax, vmin = witness("R_ACt2r", MAX), witness("R_ACt2r", MIN)
gap = [witness(None, MAX, lambda x, d=d: x("R_ACKr") - x("R_ACt2r") == d) is not None for d in (1e-3, -1e-3)]
print(f"  Proof: max ACt2r = {vmax['R_ACt2r']:.3f} (reverse only). A state with ACKr - ACt2r = +-0.001 exists: {gap}."
      f"\n  So ACKr = ACt2r always (e.g. ACKr = {vmin['R_ACKr']:.3f}, ACt2r = {vmin['R_ACt2r']:.3f}): Full coupling, ratio 1, not Uncoupled.")

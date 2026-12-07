"""
Leave-one-LED-out (LOO) physics re-solve: the second branch of the gated hybrid.

When one LED is blocked its tone often still arrives by reflection, so the hybrid
A-DPDOA + RSS solve sees a detected but biased phase and fails (INCONSISTENT_FIT),
or a tilted phone loses one LED from its field of view (TONE_NOT_DETECTED). Solving
again without each LED in turn and keeping the lowest-cost fit recovers most of those
poses with physics alone (7 Dec 2026 check, 480 poses: blocked-LED median error
1.36 m -> 4.1 cm).

Distance differences arrive as d_j - d_ref for one reference LED. Dropping the
reference is still possible because d_j - d_k = (d_j - d_ref) - (d_k - d_ref) exactly,
so every subset is re-referenced to its own first LED.
"""
from typing import Any, Dict, Optional, Tuple

import numpy as np


def ranges_from_differences(distance_differences: Dict[Tuple[int, int], float]) -> Dict[int, float]:
    """{led: d_led - d_ref} from {(j, ref): d_j - d_ref}, with d_ref - d_ref = 0. One common reference."""
    refs = {int(ref) for (_, ref) in distance_differences}
    if len(refs) != 1:
        raise ValueError(f"expected one reference LED, got {sorted(refs)}")
    ref = refs.pop()
    out = {ref: 0.0}
    out.update({int(j): float(v) for (j, _), v in distance_differences.items()})
    return out


def rereference(rel: Dict[int, float], keep) -> Dict[Tuple[int, int], float]:
    """Distance differences of the kept LEDs, referenced to the first kept LED."""
    keep = [k for k in keep if k in rel]
    if len(keep) < 2:
        return {}
    ref = keep[0]
    return {(j, ref): rel[j] - rel[ref] for j in keep[1:]}


def loo_resolve(solver, distance_differences: Dict[Tuple[int, int], float], rss: Dict[int, float],
                normal: Optional[np.ndarray] = None, height_prior_m: Optional[float] = None,
                detected: Optional[Dict[int, bool]] = None) -> Dict[str, Any]:
    """
    Hybrid re-solve on every subset that drops one LED; keeps the fit with the lowest
    cost per measurement.

    detected: {led: tone stands 20 dB clear of the noise}. When exactly one LED is not
    detected, only the subset without it is solved, since its phase is noise. This is the
    physically right subset and costs one solve instead of four, but on the 7 Dec sample
    it did not rescue more poses (32% vs 31% within 10 cm of 192 three-LED poses): most
    of those also have a blocked LED heard by reflection, so two LEDs are bad and the
    pose belongs to the learned fallback.

    solver: a HybridPositionSolver (IntegratedVLCLEngine._hybrid_solver(env) builds the
    engine's own one). Returns position, cost per measurement of the best and second-best
    subsets, the gap between them (large when exactly one LED is bad), the dropped LED, and
    every subset's result under "subsets".
    """
    rel = ranges_from_differences(distance_differences)
    leds = sorted(set(rel) | {int(k) for k in rss})
    undetected = [k for k in leds if detected is not None and not detected.get(k, True)]
    drops = undetected if len(undetected) == 1 else leds
    subsets = []
    for drop in drops:
        keep = [k for k in leds if k != drop]
        dd = rereference(rel, keep)
        r = {k: float(rss[k]) for k in keep if k in rss}
        n_meas = len(dd) + len(r)
        p, meta = solver.solve(dd, r, normal, height_prior_m)
        c = float(meta.get("cost", np.nan))
        cpm = c / n_meas if n_meas and np.isfinite(c) else np.inf
        subsets.append({"drop": drop, "position": np.asarray(p, float), "cost_per_meas": cpm,
                        "success": bool(meta.get("success", False)), "meta": meta})
    order = sorted(range(len(subsets)), key=lambda i: subsets[i]["cost_per_meas"])
    best = subsets[order[0]]
    second = subsets[order[1]]["cost_per_meas"] if len(order) > 1 else np.inf
    cov = best["meta"].get("covariance")
    return {
        "position": best["position"],
        "drop": best["drop"],
        "cost_per_meas": best["cost_per_meas"],
        "cost_gap": float(second - best["cost_per_meas"]) if np.isfinite(second) else np.inf,
        "success": best["success"],
        "sigma_xy": float(np.sqrt(cov[0, 0] + cov[1, 1])) if cov is not None else float("nan"),
        "subsets": subsets,
    }

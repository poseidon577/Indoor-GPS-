"""
Milestone 1 of the gated hybrid: how far physics alone gets with a rule gate (G0).

Cascade G0 (no learning):
  1. hybrid fix if the hybrid solver says VALID (base_hybrid_ok);
  2. otherwise the leave-one-LED-out (LOO) fix if its cost per measurement is at most
     a threshold chosen on the tuning rooms (largest threshold whose accepted fixes are
     over 10 cm at most --max-false-accept of the time);
  3. otherwise no answer (the later milestones put DeepSets here).

Also scored on the same poses: RSS trilateration, the paper's 2D A-DPDOA, the hybrid
alone, LOO alone, and an oracle cascade that knows which physics fix is within 10 cm
(an upper bound for any gate over these two fixes, not a method).

Usage (from backend/):
    PYTHONPATH=. python experiments/gated/score_physics.py --tune experiments/rooms/data/proc_val.csv \
        --test experiments/rooms/data/rooms_v2.csv --out experiments/gated/results/m1_physics.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

GOOD_M = 0.10


def err_xy(df, base):
    return np.hypot(df[f"base_{base}_x"] - df.label_x, df[f"base_{base}_y"] - df.label_y).to_numpy()


def score(e, answered):
    e = np.asarray(e, float); answered = np.asarray(answered, bool)
    r = {"n": int(len(e)), "coverage": float(answered.mean()) if len(e) else float("nan"),
         "good_of_all": float(np.mean(answered & (e < GOOD_M))) if len(e) else float("nan")}
    ea = e[answered]
    if len(ea):
        r.update(median_cm=100 * float(np.median(ea)), p90_cm=100 * float(np.quantile(ea, 0.9)),
                 p95_cm=100 * float(np.quantile(ea, 0.95)), within_10cm=float(np.mean(ea < GOOD_M)))
    return r


def pick_loo_threshold(tune, max_false_accept):
    """Largest LOO cost-per-measurement threshold whose accepted fixes (among poses the hybrid
    rejected) are over 10 cm at most max_false_accept of the time."""
    sub = tune[tune.base_hybrid_ok == 0]
    c = sub.base_loo_cost.to_numpy(); bad = sub.label_err_loo_xy.to_numpy() >= GOOD_M
    order = np.argsort(c)
    fa = np.cumsum(bad[order]) / np.arange(1, len(order) + 1)
    ok = np.where(fa <= max_false_accept)[0]
    if not len(ok):
        return 0.0, {"accepted_share": 0.0}
    i = ok[-1]
    return float(c[order][i]), {"accepted_share": float((i + 1) / len(sub)), "false_accept": float(fa[i]),
                                "rejected_poses": int(len(sub))}


def cascade(df, thr):
    """(position xy, answered, branch) of the G0 cascade."""
    h = df.base_hybrid_ok.to_numpy().astype(bool)
    l = ~h & (df.base_loo_cost.to_numpy() <= thr)
    xy = np.where(h[:, None], df[["base_hybrid_x", "base_hybrid_y"]].to_numpy(), df[["base_loo_x", "base_loo_y"]].to_numpy())
    branch = np.where(h, "hybrid", np.where(l, "loo", "none"))
    return xy, h | l, branch


def evaluate(df, thr):
    out = {}
    for b in ("rss", "paper", "hybrid"):
        out[b] = score(err_xy(df, b), df[f"base_{b}_ok"].to_numpy().astype(bool))
    out["loo_alone"] = score(df.label_err_loo_xy, np.ones(len(df), bool))
    xy, ans, branch = cascade(df, thr)
    e = np.hypot(xy[:, 0] - df.label_x.to_numpy(), xy[:, 1] - df.label_y.to_numpy())
    out["cascade_G0"] = score(e, ans)
    out["cascade_G0"]["branch_share"] = {k: float(np.mean(branch == k)) for k in ("hybrid", "loo", "none")}
    eh, el = df.label_err_hybrid_xy.to_numpy(), df.label_err_loo_xy.to_numpy()
    eo = np.where(eh < GOOD_M, eh, el)
    out["oracle_upper_bound"] = score(eo, (eh < GOOD_M) | (el < GOOD_M))
    return out, e, ans, branch


def n_detected(df):
    return df[[f"feature_tone_detected_{k}" for k in (1, 2, 3, 4)]].sum(axis=1).to_numpy()


def md_table(res, title):
    rows = [f"### {title}", "", "| Method | Coverage | Median (cm) | P90 (cm) | Within 10 cm (answered) | Good of all poses |",
            "| --- | --- | --- | --- | --- | --- |"]
    for k, v in res.items():
        f = lambda key, s="{:.1f}": s.format(v[key]) if key in v else "-"
        rows.append(f"| {k} | {100 * v['coverage']:.0f}% | {f('median_cm')} | {f('p90_cm')} | "
                    f"{f('within_10cm', '{:.0%}')} | {100 * v['good_of_all']:.0f}% |")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True, help="rooms used only to pick the LOO threshold")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-false-accept", type=float, default=0.05)
    a = ap.parse_args()
    tune, test = pd.read_csv(a.tune), pd.read_csv(a.test)
    thr, info = pick_loo_threshold(tune, a.max_false_accept)
    res = {"tune": a.tune, "test": a.test, "n_test": len(test), "loo_threshold": thr, "threshold_info": info}
    res["all"], e, ans, branch = evaluate(test, thr)
    md = [f"LOO threshold {thr:.3g} (cost per measurement), picked on {os.path.basename(a.tune)}: "
          f"accepts {info.get('accepted_share', 0):.0%} of hybrid-rejected poses there.\n", md_table(res["all"], "All test poses")]

    nd = n_detected(test)
    res["by_leds_detected"] = {}
    for label, m in (("4", nd == 4), ("3", nd == 3), ("2_or_fewer", nd <= 2)):
        if m.sum():
            res["by_leds_detected"][label] = evaluate(test[m], thr)[0]
            md.append(md_table(res["by_leds_detected"][label], f"LEDs detected: {label} ({m.mean():.0%} of poses)"))
    res["by_status"] = {s: evaluate(g, thr)[0] for s, g in test.groupby("base_hybrid_status")}
    res["by_room"] = {r: evaluate(g, thr)[0] for r, g in test.groupby("meta_room")}
    md.append("### Per room, cascade G0 vs hybrid\n\n| Room | Hybrid coverage | Hybrid median (cm) | G0 coverage | G0 median (cm) | G0 P90 (cm) |\n| --- | --- | --- | --- | --- | --- |")
    for r, v in res["by_room"].items():
        h, c = v["hybrid"], v["cascade_G0"]
        md.append(f"| {r} | {100 * h['coverage']:.0f}% | {h.get('median_cm', float('nan')):.1f} | {100 * c['coverage']:.0f}% | "
                  f"{c.get('median_cm', float('nan')):.1f} | {c.get('p90_cm', float('nan')):.1f} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.splitext(a.out)[0] + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

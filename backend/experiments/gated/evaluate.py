"""
Evaluation of the gated hybrid (plan: "Evaluation"), protocols P2-P7, every method on the same poses.

  P4 (headline)  train on procedural rooms, validate on other procedural rooms, test on the 8 named rooms
  P2             train on named rooms 1-5, validate on room 6 (wide_beam), test on rooms 7-8 (November's split)
  P3             leave one named room out (train on 7 named rooms, validate on procedural rooms)
  P5             spatial blocks: train without blocks 0, 4, 8 (corners and centre), test only on them
  P6             few-shot: P4 plus k labelled poses from each test room
  P7             stress: P4 models on stress.csv (ambient x 30-300, blockage probability 0.6)
  ablations      P4 with one change at a time

Usage (from backend/):
    PYTHONPATH=. python experiments/gated/evaluate.py --train A.csv B.csv --val V.csv --test T.csv \
        [--stress S.csv] --protocols P4 P2 P3 P5 P6 P7 ablations --seeds 0 1 2 --out experiments/gated/results
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rooms"))
import features as F  # noqa: E402
import train as T  # noqa: E402
import score_physics as SP  # noqa: E402
from gate import RuleGate, LearnedGate, soft_blend  # noqa: E402
from localizer import GatedLocalizer  # noqa: E402

GOOD_M = 0.10
CHI2_2D = {"1sigma": 1.0, "2sigma": 4.0}          # ideal coverage 39.3% and 86.5%


def metrics(df, xyz, answered=None, sigma=None):
    n = len(df)
    answered = np.ones(n, bool) if answered is None else np.asarray(answered, bool)
    ex, ey = xyz[:, 0] - df.label_x.to_numpy(), xyz[:, 1] - df.label_y.to_numpy()
    e = np.hypot(ex, ey)
    r = {"n": n, "coverage": float(answered.mean()), "good_of_all": float(np.mean(answered & (e < GOOD_M)))}
    if answered.any():
        ea = e[answered]
        r.update(median_cm=100 * float(np.median(ea)), p90_cm=100 * float(np.quantile(ea, 0.9)),
                 p95_cm=100 * float(np.quantile(ea, 0.95)), within_10cm=float(np.mean(ea < GOOD_M)),
                 z_median_cm=100 * float(np.median(np.abs(xyz[answered, 2] - df.label_z.to_numpy()[answered]))))
        if sigma is not None:
            d2 = (ex / sigma[:, 0]) ** 2 + (ey / sigma[:, 1]) ** 2
            r.update({f"inside_{k}": float(np.mean(d2[answered] <= v)) for k, v in CHI2_2D.items()})
    return r


def base_xyz(df, b):
    return np.nan_to_num(df[[f"base_{b}_{a}" for a in "xyz"]].to_numpy(float))


# ── fitting ──────────────────────────────────────────────────────────────────

def _xy_err(p, df):
    return np.hypot(p[:, 0] - df.label_x.to_numpy(), p[:, 1] - df.label_y.to_numpy())


EPOCHS = None          # --epochs override for smoke runs


def fit_system(train, val, seed=0, res_kw=None, fb_kw=None, gate_fa=0.01, rule_fa=0.10):
    """Residual net, fallback, rule gate G0, strict learned gate G1s (1% false accept) and
    learned gate G1 whose thresholds maximise the cascade's validation within-10-cm share."""
    import copy
    t0 = time.time()
    if EPOCHS:
        res_kw = {"epochs": EPOCHS, **(res_kw or {})}; fb_kw = {"epochs": EPOCHS, **(fb_kw or {})}
    res = T.ResidualModel(seed=seed, **(res_kw or {})).fit(train, val)
    fb = T.FallbackModel(seed=seed, **(fb_kw or {})).fit(train, val)
    g1s = LearnedGate(max_false_accept=gate_fa, seed=seed).fit(train, val)
    g1 = copy.deepcopy(g1s).tune_for_cascade(val, _xy_err(res.predict(val, "hybrid")[0], val),
                                             _xy_err(res.predict(val, "loo")[0], val), _xy_err(fb.predict(val)[0], val))
    g1.name = "G1"; g1s.name = "G1_strict"
    g0 = RuleGate().fit(train, val, rule_fa)
    S = {"res": res, "fb": fb, "G1": g1, "G1_strict": g1s, "G0": g0}
    for g in ("G0", "G1", "G1_strict"):           # sigma calibrated per branch on the validation rooms
        S[f"loc_{g}"] = GatedLocalizer(S[g], res, fb).calibrate_sigma(val)
    S["fit_s"] = time.time() - t0
    return S


def november_models(train, seed=0):
    import train_eval as TE                     # experiments/rooms/train_eval.py, unchanged
    import torch
    torch.manual_seed(seed)
    kw = {"seed": seed, **({"epochs": EPOCHS} if EPOCHS else {})}
    return {"mlp_nov": TE.Learner("mlp", **kw).fit(train), "deepsets_nov": TE.Learner("deepsets", **kw).fit(train),
            "residual_nov": TE.Learner("deepsets", residual=True, **kw).fit(train)}


def predict_all(S, df, nov=None, with_oracle=True):
    """{method: (xyz, answered, sigma or None, branch or None)} on the same poses."""
    out = {}
    for b in ("rss", "paper", "hybrid"):
        out[b] = (base_xyz(df, b), df[f"base_{b}_ok"].to_numpy().astype(bool), None, None)
    _, ans0, br0 = SP.cascade(df, S["G0"].loo_thr)
    phys = np.where((br0 == "hybrid")[:, None], base_xyz(df, "hybrid"), base_xyz(df, "loo"))
    out["physics_G0"] = (phys, ans0, None, br0)
    for name, m in (nov or {}).items():
        out[name] = (m.predict(df), np.ones(len(df), bool), None, None)
    pf, sf = S["fb"].predict(df)
    out["fallback_alone"] = (pf, np.ones(len(df), bool), sf, None)
    for g in ("G0", "G1", "G1_strict"):
        xyz, sig, br = S[f"loc_{g}"].locate(df)
        out[f"gated_{g}"] = (xyz, np.ones(len(df), bool), sig, br)
    ph, sh = S["res"].predict(df, "hybrid"); pl, sl = S["res"].predict(df, "loo")
    pa, pb = S["G1"].probs(df)
    out["gated_G2_soft"] = (soft_blend(pa, pb, ph, pl, pf), np.ones(len(df), bool), None, None)
    if with_oracle:
        eh, el = df.label_err_hybrid_xy.to_numpy(), df.label_err_loo_xy.to_numpy()
        br = np.where(eh < GOOD_M, "hybrid", np.where(el < GOOD_M, "loo", "none"))
        xyz = np.where((br == "hybrid")[:, None], ph, np.where((br == "loo")[:, None], pl, pf))
        out["oracle_gate"] = (xyz, np.ones(len(df), bool), None, br)
    return out


def score_all(df, preds):
    res = {}
    for k, (xyz, ans, sig, br) in preds.items():
        res[k] = metrics(df, xyz, ans, sig)
        if br is not None:
            res[k]["branch_share"] = {b: float(np.mean(br == b)) for b in ("hybrid", "loo", "none")}
    return res


def slices(df, preds, methods=("hybrid", "physics_G0", "fallback_alone", "gated_G0", "gated_G1", "gated_G1_strict", "oracle_gate")):
    det = F.detected(df).sum(1)
    groups = {"leds_detected_4": det == 4, "leds_detected_3": det == 3, "leds_detected_le2": det <= 2,
              "hybrid_valid": df.base_hybrid_ok.to_numpy() == 1, "hybrid_rejected": df.base_hybrid_ok.to_numpy() == 0,
              "blocked": df.meta_blocked.to_numpy() > 0, "tilt_ge_15": df.meta_tilt_deg.to_numpy() >= 15}
    out = {}
    for g, m in groups.items():
        if m.sum() < 10:
            continue
        sub = df[m]
        out[g] = {"share": float(m.mean())}
        out[g].update({k: metrics(sub, preds[k][0][m], preds[k][1][m], None if preds[k][2] is None else preds[k][2][m])
                       for k in methods if k in preds})
    out["per_room"] = {r: {k: metrics(df[(df.meta_room == r).to_numpy()], preds[k][0][(df.meta_room == r).to_numpy()],
                                      preds[k][1][(df.meta_room == r).to_numpy()]) for k in methods if k in preds}
                       for r in sorted(df.meta_room.unique())}
    return out


def bootstrap_rooms(df, preds, a="gated_G1", b="hybrid", n=1000, seed=0):
    """95% intervals of good_of_all and median for two methods and their difference, resampling whole rooms."""
    rng = np.random.default_rng(seed)
    rooms = df.meta_room.to_numpy(); names = np.unique(rooms)
    idx = {r: np.where(rooms == r)[0] for r in names}
    def stat(k, ii):
        xyz, ans = preds[k][0][ii], preds[k][1][ii]
        e = np.hypot(xyz[:, 0] - df.label_x.to_numpy()[ii], xyz[:, 1] - df.label_y.to_numpy()[ii])
        return np.mean(ans & (e < GOOD_M)), (np.median(e[ans]) if ans.any() else np.nan)
    draws = []
    for _ in range(n):
        ii = np.concatenate([idx[r] for r in rng.choice(names, len(names))])
        ga, ma = stat(a, ii); gb, mb = stat(b, ii)
        draws.append((ga, gb, ga - gb, ma, mb))
    d = np.array(draws)
    q = lambda c: [float(np.nanquantile(d[:, c], 0.025)), float(np.nanquantile(d[:, c], 0.975))]
    return {f"{a}_good_of_all": q(0), f"{b}_good_of_all": q(1), "difference_good_of_all": q(2),
            f"{a}_median_m": q(3), f"{b}_median_m": q(4)}


# ── protocols ────────────────────────────────────────────────────────────────

def run_p4(train, val, test, seeds, out_dir, nov=True):
    runs, keep = [], None
    for s in seeds:
        S = fit_system(train, val, seed=s)
        N = november_models(train, seed=s) if nov else None
        preds = predict_all(S, test, N)
        r = {"seed": s, "fit_s": S["fit_s"], "all": score_all(test, preds), "gate_val": S["G1"].val_report,
             "slices": slices(test, preds), "bootstrap": bootstrap_rooms(test, preds),
             "time_per_fix_ms": 1000 * S["loc_G1"].time_per_fix(test), "sigma_scale": S["loc_G1"].sigma_scale,
             "epochs": {"residual": len(S["res"].curve), "fallback": len(S["fb"].curve)}}
        runs.append(r)
        print(f"P4 seed {s}:", {k: round(v.get("good_of_all", 0), 3) for k, v in r["all"].items()}, flush=True)
        if keep is None:
            keep = (S, preds)
            S["G1"].importance_a = S["G1"].importance(val, "a"); S["G1"].importance_b = S["G1"].importance(val, "b")
    S, preds = keep
    dump_predictions(test, preds, os.path.join(out_dir, "p4_predictions_seed0.csv"))
    S["loc_G1"].save(os.path.join(out_dir, "p4_localizer_seed0.pkl"))
    agg = aggregate([r["all"] for r in runs])
    return {"runs": runs, "mean_over_seeds": agg, "gate_importance": {"a": S["G1"].importance_a, "b": S["G1"].importance_b},
            "curves": {"residual": S["res"].curve, "fallback": S["fb"].curve}}, S


def aggregate(alls):
    out = {}
    for k in alls[0]:
        out[k] = {}
        for m in ("good_of_all", "median_cm", "p90_cm", "p95_cm", "coverage", "within_10cm", "z_median_cm"):
            v = [a[k][m] for a in alls if m in a[k]]
            if v:
                out[k][m] = {"mean": float(np.mean(v)), "sd": float(np.std(v))}
    return out


def dump_predictions(df, preds, path):
    cols = {c: df[c].to_numpy() for c in ("meta_room", "meta_block", "label_x", "label_y", "label_z", "base_hybrid_status",
                                          "meta_blocked", "meta_tilt_deg")}
    cols["leds_detected"] = F.detected(df).sum(1)
    for k, (xyz, ans, sig, br) in preds.items():
        cols[f"{k}_x"], cols[f"{k}_y"], cols[f"{k}_answered"] = xyz[:, 0], xyz[:, 1], ans.astype(int)
        if sig is not None:
            cols[f"{k}_sx"], cols[f"{k}_sy"] = sig[:, 0], sig[:, 1]
        if br is not None:
            cols[f"{k}_branch"] = br
    pd.DataFrame(cols).to_csv(path, index=False)


def run_simple(train, val, test, seed=0, methods=("hybrid", "physics_G0", "fallback_alone", "gated_G0", "gated_G1", "gated_G1_strict", "oracle_gate"), **kw):
    S = fit_system(train, val, seed=seed, **kw)
    preds = predict_all(S, test)
    return {k: v for k, v in score_all(test, preds).items() if k in methods}, S, preds


def run_p2(named, seed=0):
    rooms = ["paper_cell", "small_office", "corridor", "large_hall", "rect_cell"]
    tr, va = named[named.meta_room.isin(rooms)], named[named.meta_room == "wide_beam"]
    te = named[named.meta_room.isin(["irregular_cell", "narrow_beam_dark"])]
    r, S, preds = run_simple(tr, va, te, seed)
    nov = november_models(pd.concat([tr, va]), seed)
    for k, m in nov.items():
        r[k] = metrics(te, m.predict(te))
    return r


def run_p3(named, val, seed=0):
    out = {}
    for room in sorted(named.meta_room.unique()):
        out[room], _, _ = run_simple(named[named.meta_room != room], val, named[named.meta_room == room], seed)
        print("P3", room, {k: round(v["good_of_all"], 3) for k, v in out[room].items()}, flush=True)
    return out


def run_p5(train, val, test, seed=0, held=(0, 4, 8)):
    tr = train[~train.meta_block.isin(held)]
    te = test[test.meta_block.isin(held)]
    r, _, _ = run_simple(tr, val, te, seed)
    full, _, _ = run_simple(train, val, te, seed)
    return {"without_held_blocks": r, "with_all_blocks_same_test": full, "held_blocks": list(held), "n_test": len(te)}


def run_p6(train, val, test, seed=0, ks=(25, 100)):
    out = {}
    pool = test.sample(frac=1.0, random_state=seed)
    for k in ks:
        shots = pool.groupby("meta_room").head(k)
        rest = pool.drop(shots.index)
        out[k], _, _ = run_simple(pd.concat([train, shots]), val, rest, seed)
    return out


def run_p7(S, stress):
    preds = predict_all(S, stress, with_oracle=True)
    return {"all": score_all(stress, preds), "slices": slices(stress, preds)}


def run_ablations(train, val, test, seed=0):
    out = {}
    def go(name, opts=None, **kw):
        old = dict(F.OPTIONS); F.OPTIONS.update(opts or {})
        try:
            r, S, preds = run_simple(train, val, test, seed, **kw)
            sl = slices(test, preds, ("gated_G1", "fallback_alone"))
            r["hybrid_rejected_fallback"] = sl["hybrid_rejected"]["fallback_alone"]
            r["hybrid_valid_gated"] = sl["hybrid_valid"]["gated_G1"]
            out[name] = r
            print("ablation", name, round(r["gated_G1"]["good_of_all"], 3), round(r["gated_G1"]["p90_cm"], 1), flush=True)
        finally:
            F.OPTIONS.clear(); F.OPTIONS.update(old)
    go("full")
    go("tokens_in_metres", {"scale_free": False})
    go("dd_led1_reference", {"reref_dd": False})
    go("no_relative_rss", {"rel_rss": False})
    go("no_token_dropout", fb_kw={"token_dropout": 0.0})
    go("no_failed_oversampling", fb_kw={"oversample_failed": 1})
    go("residual_no_cap", res_kw={"cap_m": 10.0})
    go("residual_deepsets_no_attention", res_kw={"attention_layers": 0})
    go("residual_trained_on_all_rows", res_kw={"train_on": "all"})
    go("fallback_with_attention", fb_kw={"attention_layers": 2})
    go("gate_false_accept_5pct", gate_fa=0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True); ap.add_argument("--stress")
    ap.add_argument("--protocols", nargs="+", default=["P4"]); ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, help="cap training epochs (smoke runs only)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    a = ap.parse_args()
    global EPOCHS
    EPOCHS = a.epochs
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    train = pd.concat([pd.read_csv(p) for p in a.train], ignore_index=True)
    val, test = pd.read_csv(a.val), pd.read_csv(a.test)
    meta = {"train_rows": len(train), "train_rooms": int(train.meta_room.nunique()), "val_rows": len(val),
            "val_rooms": int(val.meta_room.nunique()), "test_rows": len(test), "test_rooms": sorted(test.meta_room.unique()),
            "train_files": a.train, "val_file": a.val, "test_file": a.test}
    S = None
    for p in a.protocols:
        t0 = time.time()
        if p == "P4":
            res, S = run_p4(train, val, test, a.seeds, a.out)
        elif p == "P2":
            res = run_p2(test)
        elif p == "P3":
            res = run_p3(test, val)
        elif p == "P5":
            res = run_p5(train, val, test)
        elif p == "P6":
            res = run_p6(train, val, test)
        elif p == "P7":
            if S is None:
                S = fit_system(train, val)
            res = run_p7(S, pd.read_csv(a.stress))
        elif p == "ablations":
            res = run_ablations(train, val, test)
        else:
            raise ValueError(p)
        res = {"meta": meta, "seconds": time.time() - t0, "result": res}
        with open(os.path.join(a.out, f"{p}.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        print(f"{p} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

"""
Training of the gated hybrid's two networks (plan: "Training protocol").

Milestone 2 scope: standardisation, the residual net and the DeepSets fallback, early stopping
on validation rooms, and a smoke evaluation that routes poses with the rule gate G0
(score_physics.py). The learned gate arrives in milestone 3 and the full protocol runner
(P1-P7, seeds, bootstrap) in milestone 4.

Usage (from backend/):
    PYTHONPATH=. python experiments/gated/train.py --train TRAIN.csv --val VAL.csv --test TEST.csv \
        --out experiments/gated/runs/smoke
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402
from models import ResidualNet, FallbackNet, beta_nll_loss, xy_huber, n_params  # noqa: E402
import score_physics as SP  # noqa: E402

GOOD_M = 0.10
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))


class Scaler:
    """Mean and standard deviation per feature, fitted on training rows only."""

    def fit(self, x, axes):
        self.mu = x.mean(axis=axes, keepdims=True)[0] if x.ndim > 2 else x.mean(0)
        sd = x.std(axis=axes, keepdims=True)[0] if x.ndim > 2 else x.std(0)
        # a feature that is constant in training (e.g. one beam angle in every training room) is
        # only centred: dividing by ~0 would blow up any test room where it differs
        self.sd = np.where(sd < 1e-3, 1.0, sd)
        return self

    def __call__(self, x):
        return ((x - self.mu) / self.sd).astype(np.float32)

    def state(self):
        return {"mu": np.asarray(self.mu).tolist(), "sd": np.asarray(self.sd).tolist()}


# ── row selection ────────────────────────────────────────────────────────────

def healthy_anchor_rows(df):
    """Rows whose physics anchor is within 10 cm: (index, which) with which in {hybrid, loo}."""
    eh = df.label_err_hybrid_xy.to_numpy(); el = df.label_err_loo_xy.to_numpy()
    use_h = eh < GOOD_M
    use_l = ~use_h & (el < GOOD_M)
    return df[use_h], df[use_l]


def residual_inputs(df, which):
    s = F.layout_scale(df)
    anchor = F.physics_fix(df, which)
    tok, mask, _ = F.led_tokens(df, anchor, s)
    return tok, mask, F.global_features(df, s), F.physics_quality(df, which, s), anchor


def fallback_inputs(df):
    s = F.layout_scale(df) if F.OPTIONS["scale_free"] else np.ones(len(df))
    anchor = F.brightest_anchor(df)
    tok, mask, _ = F.led_tokens(df, anchor, s)
    return tok, mask, F.global_features(df, s), anchor, s


# ── residual net ─────────────────────────────────────────────────────────────

class ResidualModel:
    def __init__(self, epochs=200, patience=25, lr=1e-3, batch=256, seed=0, attention_layers=2, cap_m=0.15,
                 train_on="healthy"):
        self.cfg = dict(epochs=epochs, patience=patience, lr=lr, batch=batch, seed=seed,
                        attention_layers=attention_layers, cap_m=cap_m, train_on=train_on)

    def _stack(self, df, train_on="healthy"):
        h, l = healthy_anchor_rows(df)
        if train_on == "all":                     # ablation: every hybrid fix, healthy or not
            h, l = df, df.iloc[:0]
        parts = [residual_inputs(h, "hybrid") + (F.targets(h),), residual_inputs(l, "loo") + (F.targets(l),)]
        return [np.concatenate([p[i] for p in parts]) for i in range(6)]

    def _tensors(self, tok, mask, glob, qual):
        return (torch.tensor(self.st(tok)), torch.tensor(mask), torch.tensor(self.sg(glob)), torch.tensor(self.sq(qual)))

    def fit(self, train, val):
        c = self.cfg
        torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"])
        tok, mask, glob, qual, anc, y = self._stack(train, c["train_on"])
        self.st = Scaler().fit(tok.reshape(-1, tok.shape[2]), 0); self.st.mu = self.st.mu.reshape(1, 1, -1); self.st.sd = self.st.sd.reshape(1, 1, -1)
        self.sg = Scaler().fit(glob, 0); self.sq = Scaler().fit(qual, 0)
        T = self._tensors(tok, mask, glob, qual); Y = torch.tensor((y - anc).astype(np.float32))
        vtok, vmask, vglob, vqual, vanc, vy = self._stack(val)
        VT = self._tensors(vtok, vmask, vglob, vqual)
        self.model = ResidualNet(attention_layers=c["attention_layers"], cap_m=c["cap_m"])
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min(1.0, (e + 1) / 5) * 0.5 * (1 + np.cos(np.pi * e / c["epochs"])))
        best, state, bad, self.curve = np.inf, None, 0, []
        for ep in range(c["epochs"]):
            self.model.train()
            for b in torch.tensor(rng.permutation(len(Y))).split(c["batch"]):
                d, lv = self.model(T[0][b], T[1][b], T[2][b], T[3][b])
                loss = beta_nll_loss(d, lv, Y[b]) + 0.5 * xy_huber(d, Y[b], 0.01)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); opt.step()
            sched.step()
            v = float(np.median(np.hypot(*(vanc[:, :2] + self._raw(VT)[0][:, :2] - vy[:, :2]).T)))
            self.curve.append(v)
            if v < best - 1e-5:
                best, state, bad = v, {k: x.clone() for k, x in self.model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= c["patience"]:
                    break
        self.model.load_state_dict(state); self.best_val_median_m = best
        return self

    def _raw(self, T):
        self.model.eval()
        with torch.no_grad():
            d, lv = self.model(*T)
        return d.numpy(), lv.numpy()

    def predict(self, df, which):
        tok, mask, glob, qual, anc = residual_inputs(df, which)
        d, lv = self._raw(self._tensors(tok, mask, glob, qual))
        return anc + d, np.exp(0.5 * lv)


# ── DeepSets fallback ────────────────────────────────────────────────────────

class FallbackModel:
    def __init__(self, epochs=200, patience=25, lr=2e-3, batch=256, seed=0, oversample_failed=3,
                 token_dropout=0.3, attention_layers=0):
        self.cfg = dict(epochs=epochs, patience=patience, lr=lr, batch=batch, seed=seed, oversample_failed=oversample_failed,
                        token_dropout=token_dropout, attention_layers=attention_layers)

    def fit(self, train, val):
        c = self.cfg
        torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"])
        tok, mask, glob, anc, s = fallback_inputs(train)
        y = (F.targets(train) - anc) / s[:, None]
        flat = tok[mask] if mask.any() else tok.reshape(-1, tok.shape[2])
        self.st = Scaler().fit(flat, 0); self.st.mu = self.st.mu.reshape(1, 1, -1); self.st.sd = self.st.sd.reshape(1, 1, -1)
        self.sg = Scaler().fit(glob, 0)
        T, M, G, Y = torch.tensor(self.st(tok)), torch.tensor(mask), torch.tensor(self.sg(glob)), torch.tensor(y.astype(np.float32))
        failed = train.label_err_hybrid_xy.to_numpy() >= GOOD_M
        pool = np.concatenate([np.arange(len(train))] + [np.where(failed)[0]] * (c["oversample_failed"] - 1))
        anchor_idx = torch.tensor(F.brightest_detected(train))
        vtok, vmask, vglob, vanc, vs = fallback_inputs(val)
        VT = (torch.tensor(self.st(vtok)), torch.tensor(vmask), torch.tensor(self.sg(vglob)))
        vy = F.targets(val)
        self.model = FallbackNet(attention_layers=c["attention_layers"])
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min(1.0, (e + 1) / 5) * 0.5 * (1 + np.cos(np.pi * e / c["epochs"])))
        best, state, bad, self.curve = np.inf, None, 0, []
        for ep in range(c["epochs"]):
            self.model.train()
            for b in torch.tensor(rng.permutation(pool)).split(c["batch"]):
                m = M[b].clone()
                # token dropout: hide 1 or 2 detected LEDs (never the anchor LED) in some samples
                drop = torch.rand(len(b)) < c["token_dropout"]
                for _ in range(2):
                    cand = m & (torch.arange(4)[None, :] != anchor_idx[b][:, None])
                    pick = torch.multinomial(cand.float() + 1e-9, 1)[:, 0]
                    hit = drop & cand.any(1)
                    m[hit, pick[hit]] = False
                    drop = drop & (torch.rand(len(b)) < 0.5)
                mu, lv = self.model(T[b], m, G[b])
                loss = beta_nll_loss(mu, lv, Y[b]) + 0.5 * xy_huber(mu, Y[b], 0.05)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); opt.step()
            sched.step()
            self.model.eval()
            with torch.no_grad():
                p = vanc + self.model(*VT)[0].numpy() * vs[:, None]
            v = float(np.quantile(np.hypot(*(p[:, :2] - vy[:, :2]).T), 0.9))
            self.curve.append(v)
            if v < best - 1e-5:
                best, state, bad = v, {k: x.clone() for k, x in self.model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= c["patience"]:
                    break
        self.model.load_state_dict(state); self.best_val_p90_m = best
        return self

    def predict(self, df):
        tok, mask, glob, anc, s = fallback_inputs(df)
        self.model.eval()
        with torch.no_grad():
            mu, lv = self.model(torch.tensor(self.st(tok)), torch.tensor(mask), torch.tensor(self.sg(glob)))
        return anc + mu.numpy() * s[:, None], np.exp(0.5 * lv.numpy()) * s[:, None]


# ── smoke evaluation with the rule gate ──────────────────────────────────────

def cascade_predict(df, res, fb, loo_thr):
    """G0 routing: hybrid + residual if VALID; LOO + residual if its cost passes; else DeepSets."""
    _, _, branch = SP.cascade(df, loo_thr)
    out = np.zeros((len(df), 3))
    for b, fn in (("hybrid", lambda d: res.predict(d, "hybrid")[0]), ("loo", lambda d: res.predict(d, "loo")[0]),
                  ("none", lambda d: fb.predict(d)[0])):
        m = branch == b
        if m.any():
            out[m] = fn(df[m])
    return out, branch


def xy_err(p, df):
    return np.hypot(p[:, 0] - df.label_x.to_numpy(), p[:, 1] - df.label_y.to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-false-accept", type=float, default=0.10)
    a = ap.parse_args()
    tr, va, te = pd.read_csv(a.train), pd.read_csv(a.val), pd.read_csv(a.test)
    t0 = time.time()
    res = ResidualModel(epochs=a.epochs, seed=a.seed).fit(tr, va)
    t1 = time.time()
    fb = FallbackModel(epochs=a.epochs, seed=a.seed).fit(tr, va)
    t2 = time.time()
    thr, _ = SP.pick_loo_threshold(va, a.max_false_accept)
    out = {"params": {"residual": n_params(res.model), "fallback": n_params(fb.model)},
           "train_s": {"residual": t1 - t0, "fallback": t2 - t1}, "epochs_run": {"residual": len(res.curve), "fallback": len(fb.curve)},
           "loo_threshold": thr}
    eh = te.label_err_hybrid_xy.to_numpy()
    ok = te.base_hybrid_ok.to_numpy().astype(bool)
    sc = SP.score
    out["hybrid"] = sc(eh, ok)
    p_res = res.predict(te[ok], "hybrid")[0]
    out["hybrid_valid_poses"] = {"hybrid": sc(eh[ok], np.ones(ok.sum(), bool)),
                                 "hybrid_plus_residual": sc(xy_err(p_res, te[ok]), np.ones(ok.sum(), bool))}
    p_fb = fb.predict(te)[0]
    out["hybrid_rejected_poses"] = {"deepsets_fallback": sc(xy_err(p_fb[~ok], te[~ok]), np.ones((~ok).sum(), bool)),
                                    "loo_alone": sc(te.label_err_loo_xy.to_numpy()[~ok], np.ones((~ok).sum(), bool))}
    p, branch = cascade_predict(te, res, fb, thr)
    e = xy_err(p, te)
    out["gated_G0_all"] = sc(e, np.ones(len(te), bool))
    out["gated_G0_all"]["branch_share"] = {b: float(np.mean(branch == b)) for b in ("hybrid", "loo", "none")}
    out["gated_G0_by_branch"] = {b: sc(e[branch == b], np.ones((branch == b).sum(), bool)) for b in ("hybrid", "loo", "none")}
    out["gated_G0_by_room"] = {r: sc(e[(te.meta_room == r).to_numpy()], np.ones((te.meta_room == r).sum(), bool))
                               for r in sorted(te.meta_room.unique())}
    os.makedirs(a.out, exist_ok=True)
    torch.save(res.model.state_dict(), os.path.join(a.out, "residual.pt"))
    torch.save(fb.model.state_dict(), os.path.join(a.out, "fallback.pt"))
    with open(os.path.join(a.out, "smoke.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "gated_G0_by_room"}, indent=1, default=float))


if __name__ == "__main__":
    main()

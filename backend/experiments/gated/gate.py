"""
Gates of the gated hybrid (plan: "Gate").

  Gate A: is the hybrid fix within 10 cm?   (target label_err_hybrid_xy < 0.10)
  Gate B: is the LOO fix within 10 cm?      (asked only when A says no; target label_err_loo_xy < 0.10)
  else  : DeepSets fallback.

Versions:
  RuleGate (G0)    A = hybrid VALID; B = LOO cost per measurement <= threshold.
  LearnedGate (G1) gradient-boosted trees on features.gate_features, isotonic calibration and
                   a threshold picked on validation rooms so that at most `max_false_accept` of
                   the accepted fixes are over 10 cm.
  soft_blend (G2)  p = wA (hyb+res) + (1-wA) [wB (loo+res) + (1-wB) fallback].
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

import features as F
import score_physics as SP

GOOD_M = 0.10


def pick_threshold(prob, good, max_false_accept):
    """Lowest probability threshold whose accepted set has a false-accept rate <= max_false_accept."""
    o = np.argsort(-prob)
    fa = np.cumsum(~good[o]) / np.arange(1, len(o) + 1)
    ok = np.where(fa <= max_false_accept)[0]
    return float(prob[o][ok[-1]]) if len(ok) else 1.0 + 1e-9


class RuleGate:
    name = "G0"

    def fit(self, train, val, max_false_accept=0.10):
        self.loo_thr, self.info = SP.pick_loo_threshold(val, max_false_accept)
        return self

    def route(self, df):
        return SP.cascade(df, self.loo_thr)[2]

    def probs(self, df):
        a = df.base_hybrid_ok.to_numpy().astype(float)
        b = (df.base_loo_cost.to_numpy() <= self.loo_thr).astype(float)
        return a, b


class _Const:
    """Stand-in classifier when a training set has one class only (tiny data)."""
    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def _fit_clf(make, X, y):
    return make().fit(X, y) if len(y) >= 2 and 0 < y.mean() < 1 else _Const(y.mean() if len(y) else 0.5)


def _fit_cal(p, y):
    if len(y) < 2:
        return IsotonicRegression(out_of_bounds="clip").fit([0.0, 1.0], [0.0, 1.0])
    return IsotonicRegression(out_of_bounds="clip").fit(p, y)


class LearnedGate:
    name = "G1"

    def __init__(self, max_false_accept=0.01, seed=0):
        self.max_false_accept = max_false_accept
        self.seed = seed

    def _clf(self):
        return HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05,
                                              class_weight="balanced", random_state=self.seed)

    def fit(self, train, val, max_false_accept=None):
        if max_false_accept is not None:
            self.max_false_accept = max_false_accept
        Xt, Xv = F.gate_features(train), F.gate_features(val)
        self.columns = list(Xt.columns)
        ya_t, ya_v = train.label_err_hybrid_xy.to_numpy() < GOOD_M, val.label_err_hybrid_xy.to_numpy() < GOOD_M
        yb_t, yb_v = train.label_err_loo_xy.to_numpy() < GOOD_M, val.label_err_loo_xy.to_numpy() < GOOD_M
        self.a = _fit_clf(self._clf, Xt, ya_t)
        self.cal_a = _fit_cal(self.a.predict_proba(Xv)[:, 1], ya_v)
        pa_v = self.cal_a.predict(self.a.predict_proba(Xv)[:, 1])
        self.thr_a = pick_threshold(pa_v, ya_v, self.max_false_accept)
        # Gate B is trained and calibrated on the poses Gate A sends on
        rt = self.cal_a.predict(self.a.predict_proba(Xt)[:, 1]) < self.thr_a
        rv = pa_v < self.thr_a
        if rt.sum() < 50 or not 0 < yb_t[rt].mean() < 1:          # too few rejected rows: use all rows
            rt = np.ones(len(Xt), bool)
        if rv.sum() < 20:
            rv = np.ones(len(Xv), bool)
        self.b = _fit_clf(self._clf, Xt[rt], yb_t[rt])
        pb_raw = self.b.predict_proba(Xv[rv])[:, 1]
        self.cal_b = _fit_cal(pb_raw, yb_v[rv])
        pb_v = self.cal_b.predict(pb_raw)
        self.thr_b = pick_threshold(pb_v, yb_v[rv], self.max_false_accept)
        self.val_report = {
            "auc_a": float(roc_auc_score(ya_v, pa_v)) if 0 < ya_v.mean() < 1 else float("nan"),
            "auc_b": float(roc_auc_score(yb_v[rv], pb_v)) if 0 < yb_v[rv].mean() < 1 else float("nan"),
            "thr_a": self.thr_a, "thr_b": self.thr_b,
            "accept_a": float(np.mean(pa_v >= self.thr_a)), "accept_b_of_rest": float(np.mean(pb_v >= self.thr_b)),
        }
        return self

    def tune_for_cascade(self, val, err_hyb, err_loo, err_fb):
        """
        Re-pick both thresholds on the validation rooms to maximise the share of poses the whole
        cascade puts within 10 cm, given each branch's error there (after the residual net for the
        physics branches). The 1%-false-accept thresholds from fit() are kept in val_report.
        When the fallback is weak this accepts more physics fixes than the strict rule does.
        """
        pa, pb = self.probs(val)
        ga, gl, gf = err_hyb < GOOD_M, err_loo < GOOD_M, err_fb < GOOD_M
        grid = np.unique(np.r_[0.0, np.quantile(np.r_[pa, pb], np.linspace(0, 1, 41)), 1.0 + 1e-9])
        best = (-1.0, self.thr_a, self.thr_b)
        for ta in grid:
            a = pa >= ta
            for tb in grid:
                b = ~a & (pb >= tb)
                good = np.mean(np.where(a, ga, np.where(b, gl, gf)))
                if good > best[0] + 1e-12:
                    best = (good, ta, tb)
        self.val_report.update(strict_thr_a=self.thr_a, strict_thr_b=self.thr_b, tuned_val_good=float(best[0]))
        self.thr_a, self.thr_b = float(best[1]), float(best[2])
        self.val_report.update(thr_a=self.thr_a, thr_b=self.thr_b)
        return self

    def probs(self, df):
        X = F.gate_features(df)[self.columns]
        return (self.cal_a.predict(self.a.predict_proba(X)[:, 1]), self.cal_b.predict(self.b.predict_proba(X)[:, 1]))

    def route(self, df):
        pa, pb = self.probs(df)
        a = pa >= self.thr_a
        b = ~a & (pb >= self.thr_b)
        return np.where(a, "hybrid", np.where(b, "loo", "none"))

    def importance(self, df, which="a", n_repeats=5):
        """Permutation importance (drop in ROC AUC) of each gate feature on df."""
        from sklearn.inspection import permutation_importance
        X = F.gate_features(df)[self.columns]
        if which == "a":
            clf, y = self.a, df.label_err_hybrid_xy.to_numpy() < GOOD_M
        else:
            keep = self.probs(df)[0] < self.thr_a
            clf, y, X = self.b, df.label_err_loo_xy.to_numpy()[keep] < GOOD_M, X[keep]
        r = permutation_importance(clf, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=self.seed)
        return dict(sorted(zip(self.columns, r.importances_mean.tolist()), key=lambda kv: -kv[1]))


def soft_blend(pa, pb, p_hyb, p_loo, p_fb):
    pa, pb = pa[:, None], pb[:, None]
    return pa * p_hyb + (1 - pa) * (pb * p_loo + (1 - pb) * p_fb)

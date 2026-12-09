"""
Inputs of the gated hybrid's networks and gates (plan: "Features").

Every input is something a phone measures (feature_*) or a physics solver computed from
those measurements (base_*), with lengths in units of the room's own LED spacing s, so one
model can serve a 2 m corridor and a 12 m hall. Columns that hold the truth or the scene
(label_*, meta_*) cannot be read through this module, except label_* through `targets`.

Token layout (one token per LED, TOKEN_DIM = 11):
  0-2  (LED - anchor) / s                     anchor: physics fix, or the brightest detected LED
  3    (z_LED - 0.85) / s                     mounting height above a typical phone height
  4    log10(rss / P_nominal)                 power-normalised RSS          (0 if not detected)
  5    item 4 minus its mean over detected    relative RSS                  (0 if not detected)
  6    (dd_k1 - dd_r1) / s                    distance difference re-referenced to the
                                              strongest detected LED r      (0 if not detected)
  7    mean tone SNR / 100                                                  (0 if not detected)
  8    detected flag                          tone SNR >= 20 dB
  9    Lambertian order -ln2 / ln cos(beam)
  10   log10(P_nominal / 10 W)
"""
from typing import Iterable, Optional

import numpy as np
import pandas as pd

LEDS = (1, 2, 3, 4)
TONES_OF_LED = {1: (1, 5), 2: (2,), 3: (3,), 4: (4,)}
TOKEN_DIM = 11
GLOBAL_DIM = 6
QUALITY_DIM = 4
PHONE_Z_M = 0.85
ALLOWED_PREFIXES = ("feature_", "base_")
# Ablation switches (plan: Evaluation, ablations). Defaults are the full model.
OPTIONS = {"scale_free": True, "reref_dd": True, "rel_rss": True}
STATUSES = ("VALID", "INCONSISTENT_FIT", "TONE_NOT_DETECTED", "SOLVER_FAILED", "INSUFFICIENT_MEASUREMENTS")


class LeakageError(KeyError):
    pass


def cols(df: pd.DataFrame, names: Iterable[str]) -> np.ndarray:
    """The only way this module reads a dataframe: inputs only, never labels or scene."""
    names = list(names)
    bad = [c for c in names if not c.startswith(ALLOWED_PREFIXES)]
    if bad:
        raise LeakageError(f"not an input column: {bad}")
    return df[names].to_numpy(dtype=float)


def col(df, name):
    return cols(df, [name])[:, 0]


def targets(df: pd.DataFrame) -> np.ndarray:
    """(n, 3) true receiver position: training targets only."""
    return df[["label_x", "label_y", "label_z"]].to_numpy(dtype=float)


# ── geometry ─────────────────────────────────────────────────────────────────

def led_xyz(df) -> np.ndarray:
    """(n, 4, 3) published LED positions."""
    return np.stack([cols(df, [f"feature_led{k}_{a}" for a in "xyz"]) for k in LEDS], axis=1)


def layout_scale(df) -> np.ndarray:
    """(n,) median nearest-neighbour LED spacing in the floor plane, from the published layout."""
    xy = led_xyz(df)[:, :, :2]
    d = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=3)
    d[:, np.arange(4), np.arange(4)] = np.inf
    return np.median(d.min(axis=2), axis=1)


def detected(df) -> np.ndarray:
    """(n, 4) bool: the LED's tones stand 20 dB clear of the noise."""
    return cols(df, [f"feature_tone_detected_{k}" for k in LEDS]) > 0.5


def physics_fix(df, which: str = "hybrid") -> np.ndarray:
    return np.nan_to_num(cols(df, [f"base_{which}_{a}" for a in "xyz"]), nan=0.0)


def _norm_rss(df):
    rss = cols(df, [f"feature_rss_{k}" for k in LEDS])
    p = cols(df, [f"feature_led{k}_nominal_w" for k in LEDS])
    return np.log10(np.clip(rss, 1e-15, None) / p)


def brightest_detected(df) -> np.ndarray:
    """(n,) index 0-3 of the detected LED with the largest power-normalised RSS (any LED if none)."""
    r = _norm_rss(df)
    det = detected(df)
    r_masked = np.where(det, r, -np.inf)
    idx = np.argmax(r_masked, axis=1)
    none = ~det.any(axis=1)
    idx[none] = np.argmax(r[none], axis=1)
    return idx


def brightest_anchor(df) -> np.ndarray:
    """(n, 3) position of the brightest detected LED, the DeepSets anchor."""
    return led_xyz(df)[np.arange(len(df)), brightest_detected(df)]


# ── tokens ───────────────────────────────────────────────────────────────────

def led_tokens(df, anchor: np.ndarray, scale: Optional[np.ndarray] = None):
    """(tokens (n, 4, 11), mask (n, 4) bool, scale (n,)) for LEDs relative to anchor (n, 3)."""
    n = len(df)
    s = layout_scale(df) if scale is None else np.asarray(scale, float)
    if not OPTIONS["scale_free"]:
        s = np.ones(n)
    pos = led_xyz(df)
    det = detected(df)
    r = _norm_rss(df)
    r_rel = r - (np.where(det, r, 0).sum(1, keepdims=True) / np.maximum(det.sum(1, keepdims=True), 1))
    dd1 = np.concatenate([np.zeros((n, 1)), cols(df, [f"feature_ddiff_{k}_1" for k in (2, 3, 4)])], axis=1)
    ref = brightest_detected(df) if OPTIONS["reref_dd"] else np.zeros(n, dtype=int)
    dd = dd1 - dd1[np.arange(n), ref][:, None]
    snr = np.stack([cols(df, [f"feature_tone_snr_{t}" for t in TONES_OF_LED[k]]).mean(1) for k in LEDS], axis=1)
    beam = np.radians(cols(df, [f"feature_led{k}_beam_deg" for k in LEDS]))
    order = -np.log(2.0) / np.log(np.clip(np.cos(beam), 1e-6, 1 - 1e-9))
    power = np.log10(cols(df, [f"feature_led{k}_nominal_w" for k in LEDS]) / 10.0)

    tok = np.zeros((n, 4, TOKEN_DIM))
    tok[:, :, 0:3] = (pos - np.asarray(anchor, float)[:, None, :]) / s[:, None, None]
    tok[:, :, 3] = (pos[:, :, 2] - PHONE_Z_M) / s[:, None]
    tok[:, :, 4] = np.where(det, r, 0.0)
    tok[:, :, 5] = np.where(det, r_rel, 0.0) if OPTIONS["rel_rss"] else 0.0
    tok[:, :, 6] = np.where(det, dd / s[:, None], 0.0)
    tok[:, :, 7] = np.where(det, snr / 100.0, 0.0)
    tok[:, :, 8] = det
    tok[:, :, 9] = order
    tok[:, :, 10] = power
    return tok.astype(np.float32), det, s


def global_features(df, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """(n, 6): IMU normal (3), LEDs detected, IMU tilt (rad), log10 s."""
    s = layout_scale(df) if scale is None else scale
    nrm = cols(df, ["feature_imu_nx", "feature_imu_ny", "feature_imu_nz"])
    tilt = np.arccos(np.clip(nrm[:, 2] / np.linalg.norm(nrm, axis=1), -1, 1))
    return np.column_stack([nrm, detected(df).sum(1), tilt, np.log10(s)]).astype(np.float32)


def physics_quality(df, which: str, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """(n, 4) quality of the anchor fix: sigma_xy / s, sigma_z / s, log10 cost per measurement, which (0 hybrid, 1 LOO)."""
    s = layout_scale(df) if scale is None else scale
    if which == "hybrid":
        sxy, sz = col(df, "base_hybrid_sigma_xy"), col(df, "base_hybrid_sigma_z")
        cpm = col(df, "base_hybrid_cost") / 7.0          # 3 distance differences + 4 RSS
        flag = 0.0
    else:
        sxy, sz = col(df, "base_loo_sigma_xy"), np.zeros(len(df))
        cpm = col(df, "base_loo_cost")
        flag = 1.0
    q = np.column_stack([np.nan_to_num(sxy, nan=1.0) / s, np.nan_to_num(sz, nan=1.0) / s,
                         np.log10(np.clip(np.nan_to_num(cpm, nan=1e9), 1e-9, 1e12)), np.full(len(df), flag)])
    return q.astype(np.float32)


# ── gate features ────────────────────────────────────────────────────────────

def gate_features(df) -> pd.DataFrame:
    """About 20 tabular features for the gates (no network inputs, no truth)."""
    s = layout_scale(df)
    out = {}
    status = df["base_hybrid_status"].astype(str).to_numpy()          # base_ column, read directly
    for st in STATUSES:
        out[f"status_{st.lower()}"] = (status == st).astype(float)
    lc = lambda v: np.log10(np.clip(np.nan_to_num(v, nan=1e9, posinf=1e12), 1e-9, 1e12))
    out["hyb_log_cost"] = lc(col(df, "base_hybrid_cost"))
    out["hyb_dd_rms_m"] = np.nan_to_num(col(df, "base_hybrid_dd_rms_m"), nan=1.0)
    out["hyb_rss_rms"] = np.nan_to_num(col(df, "base_hybrid_rss_rms"), nan=10.0)
    out["hyb_sigma_xy_s"] = np.nan_to_num(col(df, "base_hybrid_sigma_xy"), nan=1.0) / s
    out["hyb_sigma_z_s"] = np.nan_to_num(col(df, "base_hybrid_sigma_z"), nan=1.0) / s
    out["hyb_height_ambiguous"] = col(df, "base_hybrid_height_ambiguous")
    out["hyb_n_height_cand"] = col(df, "base_hybrid_n_height_cand")
    out["hyb_in_fov"] = col(df, "base_hybrid_in_fov")
    snr = np.sort(cols(df, [f"feature_tone_snr_{t}" for t in range(1, 6)]), axis=1)
    out["snr_min"], out["snr_second"] = snr[:, 0], snr[:, 1]
    out["n_detected"] = detected(df).sum(1)
    out["loo_log_cost"] = lc(col(df, "base_loo_cost"))
    out["loo_log_cost_gap"] = lc(col(df, "base_loo_cost_gap"))
    out["loo_sigma_xy_s"] = np.nan_to_num(col(df, "base_loo_sigma_xy"), nan=1.0) / s
    h, l = physics_fix(df, "hybrid"), physics_fix(df, "loo")
    out["hyb_loo_dist_s"] = np.hypot(*(h[:, :2] - l[:, :2]).T) / s
    centre = led_xyz(df)[:, :, :2].mean(1)
    out["hyb_from_centre_s"] = np.hypot(*(h[:, :2] - centre).T) / s
    out["loo_from_centre_s"] = np.hypot(*(l[:, :2] - centre).T) / s
    out["imu_tilt"] = global_features(df, s)[:, 4]
    return pd.DataFrame(out, index=df.index)

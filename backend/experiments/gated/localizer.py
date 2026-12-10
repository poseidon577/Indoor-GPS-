"""
GatedLocalizer: the whole cascade as one object (plan step 9).

    loc = GatedLocalizer(gate, residual_model, fallback_model)
    xyz, sigma, branch = loc.locate(df)                 # a dataset (feature_* and base_* columns)
    xyz, sigma, branch = loc.locate_frame(engine, env, loc_results, imu_normal, nominal_powers, beam_deg)

locate_frame takes one integrated-engine output (IntegratedVLCLEngine.step(...).localization_results)
as it is, adds the leave-one-LED-out re-solve and routes it, so the same code runs on the live
simulator and on the batch datasets.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import loo_resolve  # noqa: E402

LEDS = (1, 2, 3, 4)
TONES_OF_LED = {1: (1, 5), 2: (2,), 3: (3,), 4: (4,)}
MIN_TONE_SNR_DB = 20.0


class GatedLocalizer:
    def __init__(self, gate, residual, fallback, sigma_scale=None):
        self.gate, self.residual, self.fallback = gate, residual, fallback
        self.sigma_scale = dict(sigma_scale or {})       # per branch, from calibrate_sigma

    def calibrate_sigma(self, val):
        """Scale each branch's sigma so that 39.3% of validation poses fall inside 1 sigma (2D)."""
        xyz, sig, br = self.locate(val, scaled=False)
        ex, ey = xyz[:, 0] - val.label_x.to_numpy(), xyz[:, 1] - val.label_y.to_numpy()
        d = np.sqrt((ex / sig[:, 0]) ** 2 + (ey / sig[:, 1]) ** 2)
        for b in ("hybrid", "loo", "none"):
            m = br == b
            self.sigma_scale[b] = float(np.quantile(d[m], 0.393)) if m.sum() >= 20 else 1.0
        return self

    def locate(self, df, scaled=True):
        """(xyz (n, 3), sigma (n, 3), branch (n,) in {hybrid, loo, none})."""
        branch = self.gate.route(df)
        xyz, sig = np.zeros((len(df), 3)), np.zeros((len(df), 3))
        for b in ("hybrid", "loo", "none"):
            m = branch == b
            if not m.any():
                continue
            p, s = (self.fallback.predict(df[m]) if b == "none" else self.residual.predict(df[m], b))
            xyz[m], sig[m] = p, s * (self.sigma_scale.get(b, 1.0) if scaled else 1.0)
        return xyz, sig, branch

    def locate_frame(self, engine, env, loc, imu_normal, nominal_powers, beam_deg):
        row = frame_row(engine, env, loc, imu_normal, nominal_powers, beam_deg)
        xyz, sig, br = self.locate(pd.DataFrame([row]))
        return xyz[0], sig[0], br[0]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def time_per_fix(self, df, repeats=3):
        t = min(_timed(lambda: self.locate(df)) for _ in range(repeats))
        return t / len(df)


def _timed(fn):
    t0 = time.perf_counter(); fn(); return time.perf_counter() - t0


def frame_row(engine, env, loc, imu_normal, nominal_powers, beam_deg):
    """The columns the cascade reads, from one engine output (same names as rooms/generate.py)."""
    row = {}
    for k in LEDS:
        x, y, z = env.led_positions[k]
        row[f"feature_led{k}_x"], row[f"feature_led{k}_y"], row[f"feature_led{k}_z"] = float(x), float(y), float(z)
        row[f"feature_led{k}_nominal_w"] = float(nominal_powers[k])
        row[f"feature_led{k}_beam_deg"] = float(beam_deg)
        row[f"feature_rss_{k}"] = float(loc["tone_rss"].get(k, 0.0))
    snr = np.asarray(loc["tone_snr_db"], float)
    for i, v in enumerate(snr):
        row[f"feature_tone_snr_{i + 1}"] = float(v)
    for k in LEDS:
        row[f"feature_tone_detected_{k}"] = int(min(snr[t - 1] for t in TONES_OF_LED[k]) >= MIN_TONE_SNR_DB)
    for (j, ref), dd in loc["distance_differences"].items():
        row[f"feature_ddiff_{j}_{ref}"] = float(dd)
    row["feature_imu_nx"], row["feature_imu_ny"], row["feature_imu_nz"] = (float(v) for v in imu_normal)
    meta = loc["solver_meta"]
    p = loc["estimated_position"]
    row["base_hybrid_x"], row["base_hybrid_y"], row["base_hybrid_z"] = (float(v) for v in p)
    row["base_hybrid_ok"] = int(bool(loc["success"]))
    row["base_hybrid_status"] = loc["status"]
    cov = meta.get("covariance")
    row["base_hybrid_sigma_xy"] = float(np.sqrt(cov[0, 0] + cov[1, 1])) if cov is not None else float("nan")
    row["base_hybrid_sigma_z"] = float(np.sqrt(cov[2, 2])) if cov is not None else float("nan")
    row["base_hybrid_height_ambiguous"] = int(bool(meta.get("height_ambiguous", False)))
    row["base_hybrid_cost"] = float(meta.get("cost", float("nan")))
    ddr = np.asarray(meta.get("dd_residual_m", []), float); rsr = np.asarray(meta.get("rss_log_residual", []), float)
    row["base_hybrid_dd_rms_m"] = float(np.sqrt(np.mean(ddr ** 2))) if ddr.size else float("nan")
    row["base_hybrid_rss_rms"] = float(np.sqrt(np.mean(rsr ** 2))) if rsr.size else float("nan")
    row["base_hybrid_in_fov"] = int(bool(meta.get("leds_in_fov_at_solution", False)))
    row["base_hybrid_n_height_cand"] = len(meta.get("height_candidates_m", []))
    det = {k: bool(row[f"feature_tone_detected_{k}"]) for k in LEDS}
    lo = loo_resolve(engine._hybrid_solver(env), loc["distance_differences"], loc["tone_rss"], np.asarray(imu_normal), detected=det)
    row["base_loo_x"], row["base_loo_y"], row["base_loo_z"] = (float(v) for v in lo["position"])
    row["base_loo_ok"], row["base_loo_drop"] = int(lo["success"]), int(lo["drop"])
    row["base_loo_cost"], row["base_loo_cost_gap"], row["base_loo_sigma_xy"] = lo["cost_per_meas"], lo["cost_gap"], lo["sigma_xy"]
    return row

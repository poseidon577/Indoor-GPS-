"""
Recompute the leave-one-LED-out (base_loo_*, label_err_loo_xy) columns of a dataset from
its stored measurements, without simulating again. Use after changing physics.py.

The solver is rebuilt per room from the published layout and nominal LED powers, exactly as
the integrated engine builds it; the inputs are the stored distance differences, tone RSS,
tone detection flags and IMU normal, i.e. what the generator passed in.

Usage (from backend/):
    PYTHONPATH=. python experiments/gated/refresh_loo.py --data in.csv --out out.csv
"""
import argparse
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rooms"))
sys.path.insert(0, HERE)
from rooms import BY_NAME, procedural_rooms  # noqa: E402
from physics import loo_resolve  # noqa: E402

LED_IDS = (1, 2, 3, 4)


def room_by_name(name):
    if name in BY_NAME:
        return BY_NAME[name]
    m = re.fullmatch(r"proc_(\d+)_(\d+)", name)
    if not m:
        raise KeyError(name)
    seed, i = int(m.group(1)), int(m.group(2))
    return procedural_rooms(i + 1, seed)[i]


def solver_for(room):
    from VLCL_AI.environment.room import Room
    from VLCL_AI.environment.led import LED
    from VLCL_AI.environment.receiver import Receiver
    from VLCL_AI.environment.scene import Scene
    from VLCL_AI.environment.simulator import VLCLSimulator, MobilityEngine
    from VLCL_AI.integrated_vlcl.engine import IntegratedVLCLEngine
    leds = [LED(i + 1, [x, y, z], [0, 0, -1.0], power=room.led_power_w, beam_angle=room.beam_angle_deg)
            for i, (x, y, z) in enumerate(room.led_layout())]
    env = VLCLSimulator(Scene(Room(*room.dims, wall_reflectivity=room.wall_reflectivity),
                              Receiver([0.0, 0.0, 0.85], [0, 0, 1.0]), leds), MobilityEngine("static", 0.0)).get_state()
    eng = IntegratedVLCLEngine()
    eng.receiver_led_powers = {k: room.led_power_w for k in LED_IDS}
    return eng._hybrid_solver(env)


def _room_job(args):
    name, part = args
    logger.remove(); logger.disable("VLCL_AI")
    solver = solver_for(room_by_name(name))
    out = []
    for idx, r in part.iterrows():
        dd = {(k, 1): r[f"feature_ddiff_{k}_1"] for k in (2, 3, 4)}
        rss = {k: r[f"feature_rss_{k}"] for k in LED_IDS}
        det = {k: bool(r[f"feature_tone_detected_{k}"]) for k in LED_IDS}
        n = np.array([r.feature_imu_nx, r.feature_imu_ny, r.feature_imu_nz])
        loo = loo_resolve(solver, dd, rss, n, detected=det)
        x, y, z = (float(v) for v in loo["position"])
        out.append((idx, x, y, z, int(loo["success"]), int(loo["drop"]), float(loo["cost_per_meas"]),
                    float(loo["cost_gap"]), float(loo["sigma_xy"]), float(np.hypot(x - r.label_x, y - r.label_y))))
    return out


COLS = ["base_loo_x", "base_loo_y", "base_loo_z", "base_loo_ok", "base_loo_drop", "base_loo_cost",
        "base_loo_cost_gap", "base_loo_sigma_xy", "label_err_loo_xy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    jobs = [(name, g) for name, g in df.groupby("meta_room")]
    with Pool(a.workers) as pool:
        rows = [r for part in pool.imap_unordered(_room_job, jobs) for r in part]
    res = pd.DataFrame(rows, columns=["idx"] + COLS).set_index("idx")
    df.loc[res.index, COLS] = res[COLS]
    df.to_csv(a.out, index=False)
    print(f"refreshed {len(res)} rows -> {a.out}")


if __name__ == "__main__":
    main()

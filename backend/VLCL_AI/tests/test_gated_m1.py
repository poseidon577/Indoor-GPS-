# test_gated_m1.py
"""
Gated hybrid localization, milestone 1: procedural rooms, the leave-one-LED-out (LOO)
physics re-solve and the generator's new gate columns.
"""
import os
import sys

import numpy as np
import pytest
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "rooms"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "gated"))
from rooms import ROOMS, BY_NAME, PROC_RANGES, random_room, procedural_rooms, layout_scale  # noqa: E402
from physics import ranges_from_differences, rereference, loo_resolve  # noqa: E402

from VLCL_AI.environment.room import Room
from VLCL_AI.environment.led import LED
from VLCL_AI.environment.receiver import Receiver
from VLCL_AI.environment.scene import Scene
from VLCL_AI.environment.simulator import VLCLSimulator, MobilityEngine
from VLCL_AI.integrated_vlcl.engine import IntegratedVLCLEngine


# ── procedural rooms ─────────────────────────────────────────────────────────

def _props(r):
    xs = [p[0] for p in r.leds_xy]; ys = [p[1] for p in r.leds_xy]
    return {"side": min(r.dims[:2]), "side_max": max(r.dims[:2]), "led_z": r.led_z, "power": r.led_power_w,
            "beam": r.beam_angle_deg, "refl": r.wall_reflectivity, "sx": max(xs) - min(xs), "sy": max(ys) - min(ys)}


def test_procedural_rooms_stay_in_range_and_fit_the_cell():
    R = PROC_RANGES
    for r in procedural_rooms(300, seed=5):
        p = _props(r)
        assert R["side_m"][0] - 1e-9 <= p["side"] and p["side_max"] <= R["side_m"][1] + 1e-9
        assert R["led_z_m"][0] <= p["led_z"] <= R["led_z_m"][1]
        assert R["power_w"][0] <= p["power"] <= R["power_w"][1]
        assert R["beam_deg"][0] <= p["beam"] <= R["beam_deg"][1]
        assert R["reflectivity"][0] <= p["refl"] <= R["reflectivity"][1]
        assert r.dims[2] > r.led_z                                  # LEDs below the ceiling
        x0, x1, y0, y1 = r.sample_area()
        assert -r.dims[0] / 2 < x0 and x1 < r.dims[0] / 2 and -r.dims[1] / 2 < y0 and y1 < r.dims[1] / 2


def test_named_rooms_lie_inside_the_procedural_ranges():
    R = PROC_RANGES
    for r in ROOMS:
        p = _props(r)
        assert R["led_z_m"][0] <= p["led_z"] <= R["led_z_m"][1], r.name
        assert R["power_w"][0] <= p["power"] <= R["power_w"][1], r.name
        assert R["beam_deg"][0] <= p["beam"] <= R["beam_deg"][1], r.name
        assert R["reflectivity"][0] <= p["refl"] <= R["reflectivity"][1], r.name
        assert R["side_m"][0] <= p["side"] and p["side_max"] <= R["side_m"][1], r.name
        for s in (p["sx"], p["sy"]):
            assert R["spacing_m"][0] * (1 - R["jitter"]) <= s <= R["spacing_m"][1] * (1 + R["jitter"]), r.name


def test_procedural_rooms_are_reproducible():
    a, b = procedural_rooms(5, seed=7), procedural_rooms(5, seed=7)
    assert a == b
    assert procedural_rooms(5, seed=8) != a


def test_layout_scale():
    assert layout_scale(BY_NAME["paper_cell"]) == pytest.approx(0.8)
    assert layout_scale(BY_NAME["large_hall"]) == pytest.approx(2.0)


# ── LOO re-solve ─────────────────────────────────────────────────────────────

def test_rereference_is_exact():
    rel = ranges_from_differences({(2, 1): 0.3, (3, 1): -0.1, (4, 1): 0.25})
    dd = rereference(rel, [2, 3, 4])
    assert dd == {(3, 2): pytest.approx(-0.4), (4, 2): pytest.approx(-0.05)}
    with pytest.raises(ValueError):
        ranges_from_differences({(2, 1): 0.1, (3, 2): 0.2})


def _paper_solver_and_truth(p_true):
    logger.disable("VLCL_AI")
    room = BY_NAME["paper_cell"]
    leds = [LED(i + 1, [x, y, z], [0, 0, -1.0], power=room.led_power_w) for i, (x, y, z) in enumerate(room.led_layout())]
    env = VLCLSimulator(Scene(Room(*room.dims), Receiver(list(p_true), [0, 0, 1.0]), leds),
                        MobilityEngine("static", 0.0)).get_state()
    eng = IntegratedVLCLEngine()
    eng.receiver_led_powers = {k: room.led_power_w for k in range(1, 5)}
    solver = eng._hybrid_solver(env)
    p = np.asarray(p_true, float)
    d = {k: float(np.linalg.norm(p - solver.led_positions[k])) for k in range(1, 5)}
    n = np.array([0.0, 0.0, 1.0])
    rss = {k: solver.rss_model(p, k, n) for k in range(1, 5)}
    dd = {(j, 1): d[j] - d[1] for j in (2, 3, 4)}
    return solver, dd, rss, n


@pytest.mark.parametrize("bad", [1, 3])
def test_loo_drops_the_corrupted_led(bad):
    p_true = (0.12, -0.2, 0.9)
    solver, dd, rss, n = _paper_solver_and_truth(p_true)
    # LED `bad` arrives only by reflection: its range is 0.3 m long and its RSS 5x too low
    rel = ranges_from_differences(dd)
    rel[bad] += 0.3
    dd_bad = rereference(rel, [1, 2, 3, 4])
    rss_bad = dict(rss); rss_bad[bad] *= 0.2
    full, meta = solver.solve(dd_bad, rss_bad, n)
    assert np.hypot(*(full[:2] - np.array(p_true[:2]))) > 0.03      # the 4-LED fit is pulled away
    out = loo_resolve(solver, dd_bad, rss_bad, n)
    assert out["drop"] == bad
    assert np.hypot(*(out["position"][:2] - np.array(p_true[:2]))) < 0.01
    assert out["cost_gap"] > 10 * max(out["cost_per_meas"], 1e-6)


# ── generator columns ────────────────────────────────────────────────────────

def test_generator_writes_gate_columns():
    import generate
    logger.disable("VLCL_AI")
    rng = np.random.default_rng(3); np.random.seed(3)
    paper = IntegratedVLCLEngine(); paper.loc_config.solver_mode = "adpdoa"
    hybrid = IntegratedVLCLEngine(); hybrid.loc_config.imu_seed = 3
    for room in (BY_NAME["small_office"], procedural_rooms(1, seed=11)[0]):
        row = generate.simulate_pose(room, rng, False, paper, hybrid)
        for c in ("base_hybrid_cost", "base_hybrid_dd_rms_m", "base_hybrid_sigma_z", "base_hybrid_in_fov",
                  "base_loo_x", "base_loo_cost", "base_loo_cost_gap", "base_loo_drop", "meta_block",
                  "meta_layout_scale_m", "label_err_hybrid_xy", "label_err_loo_xy"):
            assert c in row, c
        assert row["label_err_hybrid_xy"] == pytest.approx(
            np.hypot(row["base_hybrid_x"] - row["label_x"], row["base_hybrid_y"] - row["label_y"]))
        assert 0 <= row["meta_block"] <= 8
        assert all(row[f"feature_tone_detected_{k}"] in (0, 1) for k in (1, 2, 3, 4))
        assert row["base_loo_drop"] in (1, 2, 3, 4)
        # nothing derived from the truth sits among the inputs
        assert not any(k.startswith("feature_") and "err" in k for k in row)


def test_loo_drops_an_undetected_led_even_if_keeping_it_costs_less():
    p_true = (-0.15, 0.1, 1.0)
    solver, dd, rss, n = _paper_solver_and_truth(p_true)
    rel = ranges_from_differences(dd)
    # LED 2 is out of view: its tone is noise (random phase, almost no power)
    rel[2] += 0.37
    rss_bad = dict(rss); rss_bad[2] = rss[2] * 1e-4
    dd_bad = rereference(rel, [1, 2, 3, 4])
    out = loo_resolve(solver, dd_bad, rss_bad, n, detected={1: True, 2: False, 3: True, 4: True})
    assert out["drop"] == 2 and len(out["subsets"]) == 1
    assert np.hypot(*(out["position"][:2] - np.array(p_true[:2]))) < 0.01
    # two undetected LEDs: every subset is tried (none can be trusted; the gate decides)
    out2 = loo_resolve(solver, dd_bad, rss_bad, n, detected={1: True, 2: False, 3: False, 4: True})
    assert len(out2["subsets"]) == 4

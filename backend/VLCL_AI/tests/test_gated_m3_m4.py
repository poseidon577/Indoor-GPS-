# test_gated_m3_m4.py
"""
Gated hybrid localization, milestones 3-4: gates, the GatedLocalizer and the evaluator.
Fixture rows come from the real generator (experiments/rooms/generate.py).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from loguru import logger

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "rooms"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "gated"))
import evaluate as E  # noqa: E402
from gate import pick_threshold, LearnedGate, RuleGate, soft_blend  # noqa: E402
from localizer import GatedLocalizer, frame_row  # noqa: E402

from VLCL_AI.integrated_vlcl.engine import IntegratedVLCLEngine


@pytest.fixture(scope="module")
def captured():
    """Generator rows plus the raw engine output each row was built from."""
    import generate
    from rooms import BY_NAME, procedural_rooms
    logger.disable("VLCL_AI")
    rng = np.random.default_rng(7); np.random.seed(7)
    paper = IntegratedVLCLEngine(); paper.loc_config.solver_mode = "adpdoa"
    hybrid = IntegratedVLCLEngine(); hybrid.loc_config.imu_seed = 7
    raw, step = [], hybrid.step

    def spy(env, ph):
        out = step(env, ph)
        raw.append((env, out.localization_results))
        return out
    hybrid.step = spy
    rooms = [BY_NAME["small_office"], BY_NAME["paper_cell"]] + procedural_rooms(4, seed=33)
    rows = [generate.simulate_pose(r, rng, False, paper, hybrid, stress=True) for r in rooms for _ in range(6)]
    return pd.DataFrame(rows), raw, hybrid


@pytest.fixture(scope="module")
def system(captured):
    df = captured[0]
    torch.manual_seed(0)
    return E.fit_system(df, df, seed=0, res_kw={"epochs": 3}, fb_kw={"epochs": 3})


def test_pick_threshold_respects_false_accept():
    rng = np.random.default_rng(0)
    good = rng.random(2000) < 0.7
    prob = np.clip(np.where(good, 0.8, 0.3) + rng.normal(0, 0.2, 2000), 0, 1)
    for fa in (0.01, 0.05, 0.2):
        thr = pick_threshold(prob, good, fa)
        acc = prob >= thr
        assert np.mean(acc & ~good) / max(acc.sum(), 1) <= fa + 1e-9


def test_routes_are_branch_names(captured, system):
    df = captured[0]
    for g in ("G0", "G1", "G1_strict"):
        assert set(system[g].route(df)) <= {"hybrid", "loo", "none"}
    # the rule gate never accepts a hybrid fix that the solver rejected
    br = system["G0"].route(df)
    assert not np.any((br == "hybrid") & (df.base_hybrid_ok.to_numpy() == 0))


def test_learned_gate_probabilities_and_tuning(captured, system):
    df = captured[0]
    pa, pb = system["G1"].probs(df)
    assert pa.shape == pb.shape == (len(df),)
    assert np.all((pa >= 0) & (pa <= 1)) and np.all((pb >= 0) & (pb <= 1))
    rep = system["G1"].val_report
    assert "strict_thr_a" in rep and 0 <= rep["tuned_val_good"] <= 1


def test_soft_blend_is_convex():
    ph, pl, pf = np.zeros((3, 3)), np.ones((3, 3)), 2 * np.ones((3, 3))
    out = soft_blend(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), ph, pl, pf)
    assert np.allclose(out[:, 0], [0, 1, 2])


def test_localizer_save_load_and_answer_every_pose(captured, system, tmp_path):
    df = captured[0]
    L = GatedLocalizer(system["G1"], system["res"], system["fb"])
    xyz, sig, br = L.locate(df)
    assert xyz.shape == (len(df), 3) and np.all(np.isfinite(xyz)) and np.all(sig > 0)
    L.save(tmp_path / "loc.pkl")
    xyz2, _, br2 = GatedLocalizer.load(tmp_path / "loc.pkl").locate(df)
    assert np.allclose(xyz, xyz2) and np.all(br == br2)


def test_frame_row_matches_generator_row(captured):
    """locate_frame sees exactly the columns the batch datasets hold."""
    df, raw, hybrid = captured
    from rooms import BY_NAME
    for i in (0, 7):
        row = df.iloc[i]
        env, loc = raw[i]
        room = BY_NAME.get(row.meta_room)
        nominal = {k: row[f"feature_led{k}_nominal_w"] for k in (1, 2, 3, 4)}
        n = [row.feature_imu_nx, row.feature_imu_ny, row.feature_imu_nz]
        hybrid.receiver_led_powers = nominal          # as the generator sets it for each pose
        hybrid._last_fix_z = None
        fr = frame_row(hybrid, env, loc, n, nominal, row.feature_led1_beam_deg)
        for k, v in fr.items():
            if isinstance(v, str):
                assert v == row[k], k
            elif np.isfinite(v):
                assert np.isclose(v, row[k], rtol=1e-6, atol=1e-9), k
        assert room is not None


def test_metrics_and_bootstrap(captured, system):
    df = captured[0]
    truth = df[["label_x", "label_y", "label_z"]].to_numpy()
    m = E.metrics(df, truth, sigma=np.ones((len(df), 3)))
    assert m["good_of_all"] == 1.0 and m["median_cm"] == 0.0 and m["inside_1sigma"] == 1.0
    m = E.metrics(df, truth + [0.2, 0, 0], answered=np.arange(len(df)) % 2 == 0)
    assert m["coverage"] == pytest.approx(0.5, abs=0.05) and m["good_of_all"] == 0.0
    preds = E.predict_all(system, df)
    for k in ("hybrid", "physics_G0", "gated_G0", "gated_G1", "gated_G2_soft", "oracle_gate", "fallback_alone"):
        assert k in preds
    b = E.bootstrap_rooms(df, preds, n=20)
    lo, hi = b["difference_good_of_all"]
    assert lo <= hi

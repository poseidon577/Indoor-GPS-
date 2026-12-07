# test_gated_m2.py
"""
Gated hybrid localization, milestone 2: the feature module and the two networks.
Fixture rows come from the real generator (experiments/rooms/generate.py).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from loguru import logger

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "rooms"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "gated"))
import features as F  # noqa: E402
from models import ResidualNet, FallbackNet, masked_mean_max  # noqa: E402

from VLCL_AI.integrated_vlcl.engine import IntegratedVLCLEngine


@pytest.fixture(scope="module")
def rows():
    import generate
    from rooms import BY_NAME, procedural_rooms
    logger.disable("VLCL_AI")
    rng = np.random.default_rng(5); np.random.seed(5)
    paper = IntegratedVLCLEngine(); paper.loc_config.solver_mode = "adpdoa"
    hybrid = IntegratedVLCLEngine(); hybrid.loc_config.imu_seed = 5
    rooms = [BY_NAME["small_office"], BY_NAME["corridor"]] + procedural_rooms(2, seed=21)
    return pd.DataFrame([generate.simulate_pose(r, rng, False, paper, hybrid, stress=True) for r in rooms for _ in range(4)])


def _swap_leds(df, a, b):
    """The same poses with LEDs a and b listed in swapped order (a, b != 1, the dd reference)."""
    out = df.copy()
    pairs = [(f"feature_led{a}_{q}", f"feature_led{b}_{q}") for q in ("x", "y", "z", "nominal_w", "beam_deg")]
    pairs += [(f"feature_rss_{a}", f"feature_rss_{b}"), (f"feature_ddiff_{a}_1", f"feature_ddiff_{b}_1"),
              (f"feature_tone_snr_{a}", f"feature_tone_snr_{b}"), (f"feature_tone_detected_{a}", f"feature_tone_detected_{b}")]
    for c1, c2 in pairs:
        out[c1], out[c2] = df[c2].to_numpy(), df[c1].to_numpy()
    return out


def test_leakage_guard(rows):
    with pytest.raises(F.LeakageError):
        F.cols(rows, ["label_x"])
    with pytest.raises(F.LeakageError):
        F.cols(rows, ["meta_layout_scale_m"])
    inputs_only = rows[[c for c in rows if c.startswith(("feature_", "base_"))]]
    tok, mask, s = F.led_tokens(inputs_only, F.physics_fix(inputs_only))
    g = F.gate_features(inputs_only)
    assert np.isfinite(tok).all() and np.isfinite(g.to_numpy()).all()
    assert tok.shape == (len(rows), 4, F.TOKEN_DIM) and F.global_features(inputs_only).shape == (len(rows), F.GLOBAL_DIM)


def test_layout_scale_matches_the_room_definition(rows):
    np.testing.assert_allclose(F.layout_scale(rows), rows.meta_layout_scale_m.to_numpy(), rtol=1e-9)


def test_tokens_follow_led_order(rows):
    a = F.led_tokens(rows, F.brightest_anchor(rows))[0]
    sw = _swap_leds(rows, 2, 3)
    b = F.led_tokens(sw, F.brightest_anchor(sw))[0]
    np.testing.assert_allclose(b[:, [0, 2, 1, 3]], a, atol=1e-6)


def test_geometry_tokens_are_scale_free(rows):
    big = rows.copy()
    for k in (1, 2, 3, 4):
        for q in "xyz":
            big[f"feature_led{k}_{q}"] = 2 * rows[f"feature_led{k}_{q}"]
    for k in (2, 3, 4):
        big[f"feature_ddiff_{k}_1"] = 2 * rows[f"feature_ddiff_{k}_1"]
    a = F.led_tokens(rows, F.brightest_anchor(rows))[0]
    b = F.led_tokens(big, F.brightest_anchor(big))[0]
    np.testing.assert_allclose(b[:, :, [0, 1, 2, 6]], a[:, :, [0, 1, 2, 6]], atol=1e-6)


def _batch(rows, anchor):
    tok, mask, s = F.led_tokens(rows, anchor)
    return torch.tensor(tok), torch.tensor(mask), torch.tensor(F.global_features(rows, s))


@pytest.mark.parametrize("kind", ["residual", "fallback"])
def test_networks_are_permutation_invariant_and_ignore_masked_leds(rows, kind):
    torch.manual_seed(0)
    tok, mask, glob = _batch(rows, F.brightest_anchor(rows))
    mask[:, 3] = False                                         # hide LED 4 in every row
    q = torch.randn(len(rows), F.QUALITY_DIM)
    net = (ResidualNet() if kind == "residual" else FallbackNet()).eval()
    run = (lambda t, m: net(t, m, glob, q)) if kind == "residual" else (lambda t, m: net(t, m, glob))
    with torch.no_grad():
        base = run(tok, mask)[0]
        perm = [2, 0, 3, 1]
        torch.testing.assert_close(run(tok[:, perm], mask[:, perm])[0], base, atol=1e-5, rtol=1e-5)
        junk = tok.clone(); junk[:, 3] = 1e3 * torch.randn_like(junk[:, 3])
        torch.testing.assert_close(run(junk, mask)[0], base, atol=1e-5, rtol=1e-5)


def test_residual_correction_is_capped():
    net = ResidualNet(cap_m=0.15)
    with torch.no_grad():
        d, lv = net(1e3 * torch.randn(64, 4, F.TOKEN_DIM), torch.ones(64, 4, dtype=torch.bool),
                    1e3 * torch.randn(64, F.GLOBAL_DIM), 1e3 * torch.randn(64, F.QUALITY_DIM))
    assert float(d.abs().max()) <= 0.15 + 1e-6 and torch.isfinite(lv).all()


def test_no_detected_led_still_gives_finite_output():
    mask = torch.zeros(3, 4, dtype=torch.bool)
    tok = torch.randn(3, 4, F.TOKEN_DIM)
    assert torch.equal(masked_mean_max(torch.randn(3, 4, 8), mask), torch.zeros(3, 16))
    with torch.no_grad():
        for out in (ResidualNet()(tok, mask, torch.randn(3, F.GLOBAL_DIM), torch.randn(3, F.QUALITY_DIM)),
                    FallbackNet()(tok, mask, torch.randn(3, F.GLOBAL_DIM))):
            assert all(torch.isfinite(o).all() for o in out)


def test_training_smoke(rows):
    import train as T
    tr = rows.copy()
    tr.loc[tr.index[:6], "label_err_hybrid_xy"] = 0.0          # make sure both row groups exist
    res = T.ResidualModel(epochs=2, patience=5).fit(tr, tr)
    fb = T.FallbackModel(epochs=2, patience=5).fit(tr, tr)
    p, sig = res.predict(rows, "hybrid")
    assert p.shape == (len(rows), 3) and np.all(np.abs(p - F.physics_fix(rows)) <= 0.15 + 1e-6)
    q, sq = fb.predict(rows)
    assert np.isfinite(q).all() and (sq > 0).all()

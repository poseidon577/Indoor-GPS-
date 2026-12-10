"""
Room types for step 3B (generalisation). Every room is lit by one 4-LED cell
centred on the origin (the integrated chain carries 5 A-DPDOA tones for 4 LEDs),
but the cell's shape, size, mounting height, LED power and beam, the room size
and the wall reflectivity all change. Rooms 1-6 are "seen" in training by
default; rooms 7-8 are held out.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class RoomType:
    name: str
    dims: Tuple[float, float, float]                 # W, L, H (m)
    leds_xy: Tuple[Tuple[float, float], ...]         # 4 LED positions (m), centred cell
    led_z: float                                     # LED mounting height (m)
    led_power_w: float
    beam_angle_deg: float = 60.0
    wall_reflectivity: float = 0.8
    note: str = ""

    def led_layout(self) -> List[Tuple[float, float, float]]:
        return [(x, y, self.led_z) for x, y in self.leds_xy]

    def sample_area(self, margin: float = 0.15):
        xs = [p[0] for p in self.leds_xy]; ys = [p[1] for p in self.leds_xy]
        return (min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin)


def _square(h):
    return ((-h, h), (h, h), (-h, -h), (h, -h))


ROOMS = [
    RoomType("paper_cell", (5.0, 5.0, 3.0), _square(0.4), 1.35, 10.0, note="the paper's rig"),
    RoomType("small_office", (3.0, 4.0, 2.6), _square(0.6), 2.4, 8.0, wall_reflectivity=0.7),
    RoomType("corridor", (2.0, 10.0, 2.5), ((-0.3, 1.2), (0.3, 1.2), (-0.3, -1.2), (0.3, -1.2)), 2.3, 8.0,
             note="long thin cell"),
    RoomType("large_hall", (12.0, 12.0, 4.0), _square(1.0), 3.5, 20.0, wall_reflectivity=0.5),
    RoomType("rect_cell", (6.0, 6.0, 3.0), ((-0.5, 0.8), (0.5, 0.8), (-0.5, -0.8), (0.5, -0.8)), 2.6, 10.0),
    RoomType("wide_beam", (4.0, 4.0, 2.8), _square(0.7), 2.5, 6.0, beam_angle_deg=90.0, wall_reflectivity=0.85),
    # held out
    RoomType("irregular_cell", (5.0, 5.0, 3.0), ((-0.6, 0.5), (0.4, 0.7), (-0.5, -0.6), (0.7, -0.4)), 2.5, 10.0,
             note="not a rectangle"),
    RoomType("narrow_beam_dark", (6.0, 5.0, 3.2), _square(0.5), 3.0, 15.0, beam_angle_deg=40.0,
             wall_reflectivity=0.3, note="narrow beam, dark walls"),
]
SEEN = [r.name for r in ROOMS[:6]]
UNSEEN = [r.name for r in ROOMS[6:]]
BY_NAME = {r.name: r for r in ROOMS}


# ── procedural rooms (gated-hybrid plan, milestone 1) ───────────────────────
# Ranges cover every named room above, so testing on the named rooms after training
# on procedural ones is interpolation inside the design space, not extrapolation.
PROC_RANGES = {
    "spacing_m": (0.6, 2.4),        # LED cell side along x and along y, drawn separately
    "jitter": 0.25,                 # per-LED offset, as a share of the cell side (irregular cells)
    "led_z_m": (1.3, 4.0),          # the paper cell's LEDs hang at 1.35 m
    "power_w": (5.0, 25.0),
    "beam_deg": (40.0, 90.0),
    "reflectivity": (0.3, 0.9),
    "side_m": (2.0, 14.0),
}


def random_room(rng, name=None) -> RoomType:
    """A 4-LED cell centred on the origin with every property drawn from PROC_RANGES."""
    R = PROC_RANGES
    sx, sy = rng.uniform(*R["spacing_m"]), rng.uniform(*R["spacing_m"])
    base = ((-sx / 2, sy / 2), (sx / 2, sy / 2), (-sx / 2, -sy / 2), (sx / 2, -sy / 2))
    j = R["jitter"]
    leds = tuple((round(float(x + rng.uniform(-j, j) * sx / 2), 3), round(float(y + rng.uniform(-j, j) * sy / 2), 3))
                 for x, y in base)
    ext_x = 2 * max(abs(p[0]) for p in leds) + 0.6       # the cell plus 0.3 m to each wall at least
    ext_y = 2 * max(abs(p[1]) for p in leds) + 0.6
    W = float(np.clip(ext_x + rng.uniform(0.0, 12.0), max(R["side_m"][0], ext_x), R["side_m"][1]))
    L = float(np.clip(ext_y + rng.uniform(0.0, 12.0), max(R["side_m"][0], ext_y), R["side_m"][1]))
    led_z = rng.uniform(*R["led_z_m"])
    H = max(2.4, led_z + rng.uniform(0.05, 0.6))
    return RoomType(name or f"proc_{int(rng.integers(1 << 30))}", (round(W, 2), round(L, 2), round(H, 2)), leds,
                    round(float(led_z), 3), round(float(rng.uniform(*R["power_w"])), 2),
                    beam_angle_deg=round(float(rng.uniform(*R["beam_deg"])), 1),
                    wall_reflectivity=round(float(rng.uniform(*R["reflectivity"])), 2), note="procedural")


def procedural_rooms(n, seed=1000) -> List[RoomType]:
    """n reproducible procedural rooms; room i depends only on (seed, i)."""
    return [random_room(np.random.default_rng([seed, i]), name=f"proc_{seed}_{i:03d}") for i in range(n)]


def layout_scale(room_or_leds_xy) -> float:
    """Median nearest-neighbour LED spacing in the floor plane (m): the room's length unit."""
    xy = np.asarray(getattr(room_or_leds_xy, "leds_xy", room_or_leds_xy), dtype=float)[:, :2]
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))

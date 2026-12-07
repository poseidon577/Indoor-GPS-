# Gated hybrid localization

Plan: "Gated hybrid localization: implementation plan" (Claude Doc, 7 Dec 2026).
One localizer that answers every pose:

1. Hybrid A-DPDOA + RSS fix (`VLCL_AI/localization/hybrid.py`) when a gate says it is healthy,
   plus a residual-net correction (milestone 4).
2. Otherwise a leave-one-LED-out (LOO) hybrid re-solve (`physics.py`) when a gate says it is healthy.
3. Otherwise a DeepSets fallback (milestone 4).

## Milestone 1 (this folder so far)

| File | What |
| --- | --- |
| `physics.py` | `loo_resolve`: re-solve the hybrid without each LED in turn, keep the lowest cost per measurement |
| `score_physics.py` | Cascade G0 (rule gate, no learning) scored against RSS, paper A-DPDOA, hybrid, LOO and an oracle |
| `../rooms/rooms.py` | `random_room`, `procedural_rooms`, `layout_scale`, `PROC_RANGES` |
| `../rooms/generate.py` | Gate columns, LOO columns, `--procedural`, `--room-seed`, `--stress` |
| `../../VLCL_AI/tests/test_gated_m1.py` | Ranges, reproducibility, exact re-referencing, LOO drops a corrupted LED, generator columns |

## Datasets

Generation costs about 1.25 s per pose per core (the LOO adds four solves). Run from `backend/`:

```
# named rooms (continuity with the November numbers): ~1.7 h on 4 cores
PYTHONPATH=. python experiments/rooms/generate.py --per-room 2500 --seed 0 --out experiments/rooms/data/rooms_v2.csv
# procedural training rooms: ~5 h on 4 cores
PYTHONPATH=. python experiments/rooms/generate.py --procedural 60 --room-seed 1000 --per-room 1000 --seed 1 --out experiments/rooms/data/proc_train.csv
# procedural validation rooms (gate thresholds, early stopping): ~50 min
PYTHONPATH=. python experiments/rooms/generate.py --procedural 10 --room-seed 2000 --per-room 1000 --seed 2 --out experiments/rooms/data/proc_val.csv
# stress and clean references: ~15 min each
PYTHONPATH=. python experiments/rooms/generate.py --stress --per-room 500 --seed 3 --out experiments/rooms/data/stress.csv
PYTHONPATH=. python experiments/rooms/generate.py --clean --per-room 500 --seed 4 --out experiments/rooms/data/rooms_v2_clean.csv
```

Procedural rooms are reproducible from `--room-seed` alone; validation rooms use a different
room seed from training rooms, so no room is shared.

## Scoring the physics-only cascade

```
PYTHONPATH=. python experiments/gated/score_physics.py --tune experiments/rooms/data/proc_val.csv \
    --test experiments/rooms/data/rooms_v2.csv --out experiments/gated/results/m1_physics.json
```

Writes `m1_physics.json` and a markdown summary `m1_physics.md` next to it.

## Milestone 1 results (small cloud sample, 7 Dec 2026)

Test: 8 named rooms x 400 poses (`--seed 7`). Tuning: 12 procedural rooms x 250 poses
(`--procedural 12 --room-seed 2000 --seed 8`). LOO columns refreshed with `refresh_loo.py`
after the undetected-LED rule was added. Full tables: `results/m1_physics_small.md`.

| Method | Coverage | Median | P90 | Poses answered within 10 cm (of all) |
| --- | --- | --- | --- | --- |
| RSS trilateration | 100% | 16.2 cm | 95.7 cm | 27% |
| Paper A-DPDOA (2D) | 77% | 7.1 cm | 24.3 cm | 48% |
| Hybrid | 76% | 2.2 cm | 6.8 cm | 73% |
| Hybrid, then LOO with the cost rule (G0, 10% false accept on tuning rooms) | 82% | 2.2 cm | 6.6 cm | 79% |
| Oracle choice of hybrid or LOO (upper bound for any gate) | 85% | 2.2 cm | 6.1 cm | 85% |

- Physics alone can answer 85% of poses within 10 cm; the hybrid answers 73%. The rule gate
  recovers half of that gap (79%). A quick preview of the learned gate (gradient-boosted trees
  on LOO cost, cost gap, hybrid cost, tone SNRs, LED count, sigma; trained on the tuning rooms)
  reached ROC AUC 0.97 vs 0.96 for cost alone and about 82%, with 3.6% false accepts on the test
  rooms. Milestone 3 does this properly (threshold on held-out rooms, calibration).
- The remaining 15% need the learned fallback: 4% of poses detect two or fewer LEDs, and most
  three-LED poses also have a blocked LED heard by reflection (two bad LEDs), so LOO fails there.
- `wide_beam` keeps a steady bias (hybrid median 7.4 cm): residual-net territory (milestone 4).
- The paper cell answers only 42% of poses (LEDs at 1.35 m, phone up to 1.2 m).
- `refresh_loo.py` reproduces the generator's LOO to within 2.6 cm (same dropped LED in every
  case); the small difference comes from the solver's multistart.

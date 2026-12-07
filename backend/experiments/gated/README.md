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

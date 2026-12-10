# Gated hybrid localization

Plan: "Gated hybrid localization: implementation plan" (Claude Doc, 7 Dec 2026).
One localizer that answers every pose:

1. Hybrid A-DPDOA + RSS fix (`VLCL_AI/localization/hybrid.py`) when a gate says it is healthy,
   plus a residual-net correction.
2. Otherwise a leave-one-LED-out (LOO) hybrid re-solve (`physics.py`) when a gate says it is healthy.
3. Otherwise a DeepSets fallback.

The gate is learned (G1: gradient-boosted trees on solver-quality features, isotonic calibration,
thresholds tuned on validation rooms). A rule gate (G0: hybrid VALID, then LOO cost threshold) is
the no-learning baseline. `localizer.py` wraps the whole cascade as one object.

## Files

| File | What |
| --- | --- |
| `physics.py` | `loo_resolve`: re-solve the hybrid without each LED in turn, keep the lowest cost per measurement |
| `score_physics.py` | Cascade G0 (rule gate, no learning) scored against RSS, paper A-DPDOA, hybrid, LOO and an oracle |
| `../rooms/rooms.py` | `random_room`, `procedural_rooms`, `layout_scale`, `PROC_RANGES` |
| `../rooms/generate.py` | Gate columns, LOO columns, `--procedural`, `--room-seed`, `--stress` |
| `refresh_loo.py` | Recompute the LOO columns of a CSV from its stored measurements (no re-simulation) |
| `features.py` (M2) | Scale-free LED tokens, global features, physics-quality features, gate features; reads only `feature_*` / `base_*` columns |
| `models.py` (M2) | `ResidualNet` (2-layer set transformer, correction capped at 15 cm, 107k parameters), `FallbackNet` (DeepSets, 86k), `beta_nll_loss` |
| `train.py` (M2) | `ResidualModel`, `FallbackModel` (standardisation, early stopping on validation rooms, token dropout, failed-pose oversampling) and a smoke run routed by the rule gate G0 |
| `gate.py` (M3) | `RuleGate` (G0), `LearnedGate` (G1: trees + isotonic, strict 1% false-accept thresholds, then `tune_for_cascade` on validation rooms), `soft_blend` (G2), permutation importance |
| `localizer.py` (M4) | `GatedLocalizer`: `locate(df)`, `locate_frame(engine, ...)` on one live engine output, per-branch sigma calibration, save/load |
| `evaluate.py` (M4-M5) | Protocols P2-P7, ablations, room bootstrap, slices, prediction dump |
| `figures.py` (M4) | F2-F7 from `results/P4.json` and `results/p4_predictions_seed0.csv` |
| `../../VLCL_AI/tests/test_gated_m1.py` | Ranges, reproducibility, exact re-referencing, LOO drops a corrupted LED, generator columns |
| `../../VLCL_AI/tests/test_gated_m2.py` | Leakage guard, LED-order and scale invariance of tokens, permutation invariance and masking of both nets, residual cap, empty LED sets, training smoke |
| `../../VLCL_AI/tests/test_gated_m3_m4.py` | Threshold picking, routes, calibrated probabilities, soft blend, localizer save/load, single-frame row equals generator row, metrics and bootstrap |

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

## Milestone 2 smoke run (small cloud sample, 7 Dec 2026)

Train: 9 procedural rooms (2,250 poses). Validation: 3 other procedural rooms (750). Test: the
8 named rooms (3,200 poses, none seen in training). One seed, CPU, under 10 s of training.
This only checks that the pieces work together; the real numbers need the full datasets.
JSON: `results/m2_smoke.json`.

| Slice | Method | Median | P90 | Within 10 cm |
| --- | --- | --- | --- | --- |
| Hybrid VALID poses (76%) | Hybrid | 2.2 cm | 6.8 cm | 96.3% |
| | Hybrid + residual net | 2.4 cm | 6.5 cm | 97.3% |
| Hybrid rejected (24%) | LOO alone | 13.8 cm | 295 cm | 46% |
| | DeepSets fallback alone | 27.3 cm | 60.0 cm | 9% |
| All poses, 100% answered | Gated (rule gate G0, residual, DeepSets) | 2.8 cm | 19.2 cm | 85% |

Routing: 76% hybrid, 12% LOO (86% of those within 10 cm), 12% DeepSets (8% within 10 cm).
With so little training data the residual net trims the tail but not yet the median, and the
fallback is far from the 25 cm target; both are expected to improve with the 60-room set.

## Milestones 3-5: full evaluation (cloud-scale data, 9 Dec 2026)

Data (generated in the cloud, smaller than the plan's full size): training 24 procedural rooms x 300
poses (room seeds 1000-1002), validation 12 procedural rooms x 250 (room seed 2000), test the 8 named
rooms x 400, stress the 8 named rooms x 100. Copies in the project files under `indoor-gps/gated/data/`.

```
T="/tmp/m4/proc_tr_1000.csv /tmp/m4/proc_tr_1001.csv /tmp/m4/proc_tr_1002.csv"
PYTHONPATH=. python experiments/gated/evaluate.py --train $T --val proc_val_small_r.csv --test rooms_v2_small_r.csv \
    --stress stress.csv --protocols P4 P7 P5 P6 P2 P3 --seeds 0 1 2 --out experiments/gated/results     # ~12 min, 4 cores
PYTHONPATH=. python experiments/gated/evaluate.py ... --protocols ablations                             # ~7 min
PYTHONPATH=. python experiments/gated/figures.py --results experiments/gated/results --out experiments/gated/figures
PYTHONPATH=. python experiments/gated/summarize.py --results experiments/gated/results > experiments/gated/results/summary.md
```

Headline (P4, mean of 3 seeds, share of all 3,200 test poses within 10 cm): hybrid solver 73.1%,
hybrid + LOO rule 78.8%, gated with rule gate 84.6%, **gated with learned gate 88.3%** (sd 0.4),
gate that knows the true error 88.9%. Room bootstrap 95% interval of the gain: +10.8 to +18.1 points.
Every table is in [`results/summary.md`](results/summary.md); figures F2-F7 are in `figures/`.

Caveats: the DeepSets fallback is weak on its own (12 cm median) and caps the result; the residual net
removes wide_beam's bias but adds ~1.5 cm noise in paper_cell; sigma is cautious (53% inside 1 sigma,
ideal 39%); the full-size dataset (60 rooms x 1,000 poses) has not been run yet.
`p4_localizer_seed0.pkl` and `p4_predictions_seed0.csv` are not committed (git-ignored, copies in the project files).

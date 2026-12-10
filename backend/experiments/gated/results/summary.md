## P4 headline: train on 24 procedural rooms, test on 8 unseen named rooms (3200 poses), mean of 3 seeds

| Method | Within 10 cm | sd | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| RSS trilateration | 27.5% | 0.0 | 16.2 | 95.7 | 133.0 |
| Paper A-DPDOA | 47.9% | 0.0 | 7.1 | 24.3 | 34.2 |
| Hybrid solver | 73.1% | 0.0 | 2.2 | 6.8 | 9.0 |
| Hybrid + LOO (rule, no ML) | 78.8% | 0.0 | 2.2 | 6.6 | 9.0 |
| MLP (Nov) | 26.9% | 1.0 | 16.0 | 38.7 | 50.5 |
| DeepSets (Nov) | 46.2% | 1.0 | 10.9 | 27.9 | 34.4 |
| Residual DeepSets (Nov) | 75.7% | 0.6 | 3.4 | 36.5 | 67.7 |
| DeepSets fallback alone | 39.6% | 2.0 | 12.1 | 25.2 | 31.4 |
| Gated, rule gate G0 | 84.6% | 0.2 | 2.6 | 16.4 | 25.7 |
| **Gated, learned gate G1** | 88.3% | 0.4 | 2.5 | 11.7 | 20.9 |
| Gated, G1 at 1% false accept | 59.8% | 1.3 | 6.7 | 23.2 | 29.1 |
| Gated, soft blend G2 | 87.8% | 0.3 | 2.6 | 12.3 | 21.2 |
| Gate knowing the true error (reference) | 88.9% | 0.1 | 2.5 | 11.8 | 21.1 |

Room bootstrap (seed 0, 95%): gated G1 79.1%-94.5%, hybrid 62.3%-81.3%, difference 10.8%-18.1%.

Branch shares (G1, seed 0): hybrid 70%, loo 18%, none 12%. Sigma calibration: 53% inside 1 sigma (ideal 39%), 85% inside 2 sigma (ideal 86%). Gate validation AUC: A 0.959, B 0.870. Cascade time 31 us per pose (batched, CPU).

### Slices (seed 0)

| Slice | Share | Hybrid | Hybrid + LOO rule | Gated G0 | Gated G1 | DeepSets alone |
| --- | --- | --- | --- | --- | --- | --- |
| leds_detected_4 | 90.1% | 81.2% | 86.1% | 89.3% | 92.6% | 37.7% |
| leds_detected_3 | 6.0% | 0.0% | 21.4% | 46.9% | 55.7% | 33.9% |
| leds_detected_le2 | 3.9% | 0.0% | 0.0% | 27.0% | 27.0% | 27.0% |
| hybrid_valid | 75.9% | 96.3% | 96.3% | 97.8% | 97.2% | 41.2% |
| hybrid_rejected | 24.1% | 0.0% | 23.5% | 41.9% | 58.4% | 24.1% |
| blocked | 17.5% | 0.0% | 30.7% | 43.4% | 64.3% | 19.5% |
| tilt_ge_15 | 25.0% | 67.0% | 73.2% | 80.3% | 82.4% | 35.0% |

### Per room (seed 0, within 10 cm)

| Room | Hybrid | Gated G1 |
| --- | --- | --- |
| corridor | 78.2% | 80.8% |
| irregular_cell | 79.0% | 96.0% |
| large_hall | 80.8% | 93.2% |
| narrow_beam_dark | 83.2% | 97.8% |
| paper_cell | 41.5% | 63.0% |
| rect_cell | 81.8% | 95.5% |
| small_office | 82.8% | 96.2% |
| wide_beam | 57.8% | 80.0% |

## P2: November split (train named rooms 1-5, test irregular_cell + narrow_beam_dark)

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| Hybrid solver | 81.1% | 81.1% | 1.8 | 4.2 | 5.5 |
| Hybrid + LOO (rule, no ML) | 84.5% | 84.5% | 1.8 | 4.3 | 5.5 |
| MLP (Nov) | 13.1% | 100.0% | 20.8 | 36.6 | 44.1 |
| DeepSets (Nov) | 23.9% | 100.0% | 15.7 | 35.9 | 40.2 |
| Residual DeepSets (Nov) | 82.6% | 100.0% | 1.9 | 28.1 | 47.7 |
| DeepSets fallback alone | 14.4% | 100.0% | 21.6 | 45.4 | 52.4 |
| Gated, rule gate G0 | 86.4% | 100.0% | 2.0 | 16.9 | 36.9 |
| **Gated, learned gate G1** | 95.4% | 100.0% | 1.9 | 4.5 | 7.6 |
| Gated, G1 at 1% false accept | 72.8% | 100.0% | 2.5 | 32.5 | 45.3 |
| Gate knowing the true error (reference) | 95.4% | 100.0% | 1.9 | 4.3 | 7.3 |

## P3: leave one named room out (within 10 cm)

| Room | Hybrid solver | Hybrid + LOO (rule, no ML) | Gated, rule gate G0 | **Gated, learned gate G1** | Gate knowing the true error (reference) |
| --- | --- | --- | --- | --- | --- |
| corridor | 78.2% | 78.2% | 80.8% | 74.8% | 84.5% |
| irregular_cell | 79.0% | 88.2% | 90.2% | 94.2% | 95.0% |
| large_hall | 80.8% | 89.0% | 89.0% | 92.8% | 92.8% |
| narrow_beam_dark | 83.2% | 93.8% | 94.0% | 96.0% | 96.0% |
| paper_cell | 41.5% | 44.5% | 44.5% | 44.8% | 45.0% |
| rect_cell | 81.8% | 90.8% | 91.5% | 94.8% | 94.8% |
| small_office | 82.8% | 87.0% | 89.0% | 95.5% | 95.5% |
| wide_beam | 57.8% | 58.8% | 67.5% | 79.2% | 81.2% |
| **mean** | 73.1% | 78.8% | 80.8% | 84.0% | 85.6% |

## P5: spatial blocks [0, 4, 8] never seen in training (1053 test poses)

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| Hybrid solver | 72.4% | 73.7% | 2.1 | 5.6 | 7.3 |
| Hybrid + LOO (rule, no ML) | 78.5% | 80.2% | 2.1 | 5.7 | 7.3 |
| DeepSets fallback alone | 33.1% | 100.0% | 13.4 | 28.5 | 35.5 |
| Gated, rule gate G0 | 83.0% | 100.0% | 2.5 | 19.8 | 31.1 |
| **Gated, learned gate G1** | 87.2% | 100.0% | 2.4 | 13.6 | 23.9 |
| Gated, G1 at 1% false accept | 52.3% | 100.0% | 9.2 | 26.7 | 32.9 |
| Gate knowing the true error (reference) | 87.3% | 100.0% | 2.4 | 13.8 | 23.9 |

Same test poses, trained with all blocks:

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| Hybrid solver | 72.4% | 73.7% | 2.1 | 5.6 | 7.3 |
| Hybrid + LOO (rule, no ML) | 78.5% | 80.2% | 2.1 | 5.7 | 7.3 |
| DeepSets fallback alone | 36.8% | 100.0% | 12.8 | 24.4 | 29.2 |
| Gated, rule gate G0 | 84.2% | 100.0% | 2.6 | 16.5 | 23.9 |
| **Gated, learned gate G1** | 88.3% | 100.0% | 2.5 | 11.9 | 20.1 |
| Gated, G1 at 1% false accept | 60.1% | 100.0% | 5.9 | 22.8 | 27.0 |
| Gate knowing the true error (reference) | 89.0% | 100.0% | 2.5 | 11.4 | 19.4 |

## P6: few-shot, 25 labelled poses per test room added to training

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| Hybrid solver | 73.5% | 76.2% | 2.2 | 6.7 | 8.9 |
| Hybrid + LOO (rule, no ML) | 79.3% | 82.1% | 2.2 | 6.6 | 8.8 |
| DeepSets fallback alone | 31.5% | 100.0% | 13.4 | 26.4 | 33.3 |
| Gated, rule gate G0 | 84.7% | 100.0% | 2.4 | 17.0 | 27.7 |
| **Gated, learned gate G1** | 88.8% | 100.0% | 2.3 | 11.4 | 21.2 |
| Gated, G1 at 1% false accept | 57.6% | 100.0% | 6.7 | 23.9 | 30.1 |
| Gate knowing the true error (reference) | 88.7% | 100.0% | 2.3 | 12.4 | 22.4 |

## P6: few-shot, 100 labelled poses per test room added to training

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| Hybrid solver | 73.4% | 76.0% | 2.2 | 6.6 | 8.9 |
| Hybrid + LOO (rule, no ML) | 79.4% | 82.1% | 2.2 | 6.4 | 8.8 |
| DeepSets fallback alone | 60.1% | 100.0% | 8.6 | 18.5 | 23.1 |
| Gated, rule gate G0 | 87.2% | 100.0% | 2.3 | 12.4 | 20.4 |
| **Gated, learned gate G1** | 90.5% | 100.0% | 2.2 | 9.6 | 17.6 |
| Gated, G1 at 1% false accept | 75.3% | 100.0% | 3.7 | 16.8 | 21.9 |
| Gate knowing the true error (reference) | 91.0% | 100.0% | 2.2 | 9.1 | 17.2 |

## P7: stress (ambient light x30-300, blockage probability 0.6), P4 models

| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |
| --- | --- | --- | --- | --- | --- |
| RSS trilateration | 22.8% | 100.0% | 23.4 | 131.1 | 169.1 |
| Paper A-DPDOA | 32.8% | 58.0% | 8.6 | 24.2 | 33.8 |
| Hybrid solver | 54.0% | 56.8% | 2.8 | 7.8 | 9.8 |
| Hybrid + LOO (rule, no ML) | 63.4% | 66.4% | 2.8 | 7.8 | 9.5 |
| DeepSets fallback alone | 27.5% | 100.0% | 15.2 | 34.7 | 46.3 |
| Gated, rule gate G0 | 71.1% | 100.0% | 3.4 | 27.9 | 44.9 |
| **Gated, learned gate G1** | 78.2% | 100.0% | 3.1 | 24.4 | 40.7 |
| Gated, G1 at 1% false accept | 52.2% | 100.0% | 9.3 | 33.6 | 45.8 |
| Gated, soft blend G2 | 76.1% | 100.0% | 3.3 | 26.1 | 40.7 |
| Gate knowing the true error (reference) | 78.6% | 100.0% | 3.1 | 24.1 | 39.1 |

## Ablations (P4, seed 0)

| Variant | Gated G1 within 10 cm | P90 cm | DeepSets on hybrid-rejected poses, within 10 cm |
| --- | --- | --- | --- |
| full | 87.8% | 12.1 | 24.1% |
| tokens_in_metres | 88.2% | 11.8 | 25.9% |
| dd_led1_reference | 88.0% | 11.8 | 25.3% |
| no_relative_rss | 88.4% | 11.3 | 26.1% |
| no_token_dropout | 86.8% | 13.4 | 16.5% |
| no_failed_oversampling | 87.1% | 12.8 | 20.8% |
| residual_no_cap | 62.4% | 20.5 | 24.1% |
| residual_deepsets_no_attention | 88.7% | 11.3 | 24.1% |
| residual_trained_on_all_rows | 86.7% | 13.7 | 24.1% |
| fallback_with_attention | 87.1% | 13.5 | 17.5% |
| gate_false_accept_5pct | 88.1% | 11.9 | 24.1% |

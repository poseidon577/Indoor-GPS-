LOO threshold 1.91 (cost per measurement), picked on proc_val_small_r.csv: accepts 30% of hybrid-rejected poses there.

### All test poses

| Method | Coverage | Median (cm) | P90 (cm) | Within 10 cm (answered) | Good of all poses |
| --- | --- | --- | --- | --- | --- |
| rss | 100% | 16.2 | 95.7 | 27% | 27% |
| paper | 77% | 7.1 | 24.3 | 62% | 48% |
| hybrid | 76% | 2.2 | 6.8 | 96% | 73% |
| loo_alone | 100% | 2.9 | 74.6 | 84% | 84% |
| cascade_G0 | 82% | 2.2 | 6.6 | 96% | 79% |
| oracle_upper_bound | 85% | 2.2 | 6.1 | 100% | 85% |

### LEDs detected: 4 (90% of poses)

| Method | Coverage | Median (cm) | P90 (cm) | Within 10 cm (answered) | Good of all poses |
| --- | --- | --- | --- | --- | --- |
| rss | 100% | 15.2 | 87.1 | 30% | 30% |
| paper | 85% | 7.1 | 24.3 | 62% | 53% |
| hybrid | 84% | 2.2 | 6.8 | 96% | 81% |
| loo_alone | 100% | 2.7 | 9.5 | 91% | 91% |
| cascade_G0 | 89% | 2.2 | 6.7 | 96% | 86% |
| oracle_upper_bound | 93% | 2.2 | 6.1 | 100% | 93% |

### LEDs detected: 3 (6% of poses)

| Method | Coverage | Median (cm) | P90 (cm) | Within 10 cm (answered) | Good of all poses |
| --- | --- | --- | --- | --- | --- |
| rss | 100% | 54.6 | 152.7 | 6% | 6% |
| paper | 0% | - | - | - | 0% |
| hybrid | 0% | - | - | - | 0% |
| loo_alone | 100% | 177.6 | 331.5 | 32% | 32% |
| cascade_G0 | 21% | 1.6 | 3.7 | 100% | 21% |
| oracle_upper_bound | 32% | 1.8 | 3.9 | 100% | 32% |

### LEDs detected: 2_or_fewer (4% of poses)

| Method | Coverage | Median (cm) | P90 (cm) | Within 10 cm (answered) | Good of all poses |
| --- | --- | --- | --- | --- | --- |
| rss | 100% | 26.7 | 92.9 | 13% | 13% |
| paper | 0% | - | - | - | 0% |
| hybrid | 0% | - | - | - | 0% |
| loo_alone | 100% | 245.3 | 370.1 | 0% | 0% |
| cascade_G0 | 0% | - | - | - | 0% |
| oracle_upper_bound | 0% | - | - | - | 0% |

### Per room, cascade G0 vs hybrid

| Room | Hybrid coverage | Hybrid median (cm) | G0 coverage | G0 median (cm) | G0 P90 (cm) |
| --- | --- | --- | --- | --- | --- |
| corridor | 81% | 3.2 | 81% | 3.2 | 6.2 |
| irregular_cell | 79% | 2.4 | 88% | 2.4 | 5.4 |
| large_hall | 81% | 1.6 | 89% | 1.6 | 3.8 |
| narrow_beam_dark | 83% | 1.3 | 94% | 1.3 | 2.7 |
| paper_cell | 42% | 0.8 | 44% | 0.9 | 2.2 |
| rect_cell | 82% | 2.0 | 91% | 2.0 | 4.6 |
| small_office | 83% | 2.8 | 88% | 2.8 | 5.8 |
| wide_beam | 77% | 7.4 | 78% | 7.3 | 12.6 |

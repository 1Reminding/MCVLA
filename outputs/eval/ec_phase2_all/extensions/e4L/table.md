# MCU All zero, training sequence 0

Common valid episodes per model 2394 / 2394. Steps average successful episodes.

| Model | Updates | Collection % | GUI % | Combat % | Macro % |
|---|---:|---:|---:|---:|---:|
| e4 | 150 | 63.83 | 71.87 | 55.78 | 63.83 |
| ec0 | 150 | 65.14 | 81.26 | 60.54 | 68.98 |
| e4L | 250 | 64.92 | 73.49 | 57.14 | 65.19 |
| ecL | 250 | 67.10 | 83.33 | 59.86 | 70.10 |

| Comparison | Macro difference (pp) | 95% task interval |
|---|---:|---:|
| ec0-e4 | +5.16 | [+2.12, +8.30] |
| ecL-e4L | +4.91 | [+1.75, +8.06] |
| e4L-e4 | +1.36 | [-1.44, +4.12] |
| ecL-ec0 | +1.12 | [-2.02, +4.03] |
| (ecL - ec0) - (e4L - e4) | -0.24 | [-4.46, +4.05] |

10,000 paired task-name clusters stratified by category, seed 20261213. Fixed checkpoints.

The seven-model supplement has its own common mask. Previous reports are unchanged.

# EC extension / optimizer-only ablation

Development results use fixed benchmark-family weights and a shared invalid-pair mask. All is reported separately.

| Model | Unseen ASR (%) | Trained ASR (%) | Unseen AUC ×100 |
|---|---:|---:|---:|
| e4 | 68.742 | 66.598 | 49.682 |
| ec0 | 76.233 | 73.418 | 56.181 |
| ec1 | 78.107 | 76.123 | 57.805 |
| e4b | 70.498 | 66.902 | 52.927 |
| e4bF | 74.831 | 70.624 | 56.007 |
| e4c | 69.353 | 63.797 | 49.582 |
| e4L | 69.737 | 67.953 | 51.435 |
| ecL | 78.253 | 75.720 | 57.931 |
| eor | 68.639 | 68.378 | 50.833 |

Gain contrast: `(ecL − ec0) − (e4L − e4)`.
- unseen: +1.025 pp, 95% task-bootstrap CI [-2.670, +4.810].
- trained: +0.946 pp, 95% task-bootstrap CI [-3.221, +5.181].

EC development curve has measured endpoints at150/250; connecting lines do not imply intermediate evaluations.
Complete category metrics, Steps, FT, pass@k, budget curves and task comparisons: `paper_metrics.json`.
Training curves: `training_curves.csv`, `curves.png`, `curves.pdf`.
All evaluation artifacts: `outputs/eval/ec_phase2_all/extensions/ecL/`.
Task-bootstrap intervals condition on these fixed training runs. No score-based checkpoint selection.
Optimizer reset effects must be interpreted with their confidence interval; nonsignificance is not equivalence.

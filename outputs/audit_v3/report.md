# 抽查评审报告

条目数：518

## 评审覆盖与分布
```
{
 "gpt-6_1-sol": {
  "valid": 518,
  "missing_or_invalid": 0,
  "label_dist": {
   "NO_CHANGE": 260,
   "PROGRESS": 166,
   "REGRESS": 92
  }
 },
 "claude-opus-5-5": {
  "valid": 518,
  "missing_or_invalid": 0,
  "label_dist": {
   "NO_CHANGE": 308,
   "PROGRESS": 151,
   "REGRESS": 59
  }
 },
 "tiebreak": {
  "valid": 139
 }
}
```
## 评审之间
```
{
 "n": 518,
 "agree_3class": 0.732,
 "kappa_3class": 0.544,
 "agree_bin": 0.813,
 "kappa_bin": 0.56,
 "by_family": {
  "mine": {
   "n": 135,
   "agree_3class": 0.659,
   "kappa_bin": 0.495
  },
  "kill": {
   "n": 113,
   "agree_3class": 0.814,
   "kappa_bin": 0.839
  },
  "craft": {
   "n": 135,
   "agree_3class": 0.77,
   "kappa_bin": 0.58
  },
  "smelt": {
   "n": 135,
   "agree_3class": 0.696,
   "kappa_bin": 0.368
  }
 }
}
```
## 各评审 vs Φ
```
{
 "gpt-6_1-sol": {
  "n": 518,
  "agree_3class": 0.643,
  "kappa_3class": 0.406,
  "agree_bin": 0.795,
  "kappa_bin": 0.495
 },
 "claude-opus-5-5": {
  "n": 518,
  "agree_3class": 0.645,
  "kappa_3class": 0.373,
  "agree_bin": 0.759,
  "kappa_bin": 0.381
 }
}
```
## 金标准
```
{
 "n_gold": 492,
 "agree": 379,
 "tiebreak": 113,
 "ambiguous": 26,
 "gold_dist": {
  "NO_CHANGE": 285,
  "PROGRESS": 128,
  "REGRESS": 79
 }
}
```
## Φ vs 金标准
```
{
 "A": {
  "n": 265,
  "agree_3class": 0.619,
  "kappa_3class": 0.416,
  "agree_bin": 0.755,
  "kappa_bin": 0.458,
  "confusion(phi->gold)": {
   "NO_CHANGE->NO_CHANGE": 72,
   "NO_CHANGE->PROGRESS": 15,
   "NO_CHANGE->REGRESS": 10,
   "PROGRESS->NO_CHANGE": 31,
   "PROGRESS->PROGRESS": 59,
   "PROGRESS->REGRESS": 5,
   "REGRESS->NO_CHANGE": 26,
   "REGRESS->PROGRESS": 14,
   "REGRESS->REGRESS": 33
  },
  "precision_by_phi_label": {
   "PROGRESS": {
    "n": 95,
    "precision": 0.621,
    "ci95": [
     0.521,
     0.712
    ]
   },
   "NO_CHANGE": {
    "n": 97,
    "precision": 0.742,
    "ci95": [
     0.647,
     0.819
    ]
   },
   "REGRESS": {
    "n": 73,
    "precision": 0.452,
    "ci95": [
     0.343,
     0.566
    ]
   }
  },
  "recall_progress": {
   "n": 88,
   "recall": 0.67,
   "ci95": [
    0.567,
    0.76
   ]
  },
  "by_family": {
   "mine": {
    "n": 70,
    "agree_3class": 0.514,
    "agree_bin": 0.7,
    "kappa_bin": 0.356
   },
   "kill": {
    "n": 52,
    "agree_3class": 0.769,
    "agree_bin": 0.788,
    "kappa_bin": 0.577
   },
   "craft": {
    "n": 70,
    "agree_3class": 0.557,
    "agree_bin": 0.8,
    "kappa_bin": 0.526
   },
   "smelt": {
    "n": 73,
    "agree_3class": 0.671,
    "agree_bin": 0.74,
    "kappa_bin": 0.348
   }
  }
 },
 "B": {
  "n": 227,
  "agree_3class": 0.687,
  "kappa_3class": 0.234,
  "agree_bin": 0.833,
  "kappa_bin": 0.299,
  "confusion(phi->gold)": {
   "NO_CHANGE->NO_CHANGE": 137,
   "NO_CHANGE->PROGRESS": 26,
   "NO_CHANGE->REGRESS": 23,
   "PROGRESS->NO_CHANGE": 9,
   "PROGRESS->PROGRESS": 12,
   "PROGRESS->REGRESS": 1,
   "REGRESS->NO_CHANGE": 10,
   "REGRESS->PROGRESS": 2,
   "REGRESS->REGRESS": 7
  },
  "precision_by_phi_label": {
   "PROGRESS": {
    "n": 22,
    "precision": 0.545,
    "ci95": [
     0.347,
     0.731
    ]
   },
   "NO_CHANGE": {
    "n": 186,
    "precision": 0.737,
    "ci95": [
     0.669,
     0.795
    ]
   },
   "REGRESS": {
    "n": 19,
    "precision": 0.368,
    "ci95": [
     0.191,
     0.59
    ]
   }
  },
  "recall_progress": {
   "n": 40,
   "recall": 0.3,
   "ci95": [
    0.181,
    0.454
   ]
  },
  "by_family": {
   "mine": {
    "n": 54,
    "agree_3class": 0.574,
    "agree_bin": 0.778,
    "kappa_bin": 0.23
   },
   "kill": {
    "n": 57,
    "agree_3class": 0.649,
    "agree_bin": 0.877,
    "kappa_bin": 0.414
   },
   "craft": {
    "n": 58,
    "agree_3class": 0.741,
    "agree_bin": 0.828,
    "kappa_bin": 0.188
   },
   "smelt": {
    "n": 58,
    "agree_3class": 0.776,
    "agree_bin": 0.845,
    "kappa_bin": 0.383
   }
  }
 }
}
```
## 结论
```
{
 "judges": "weak: need human adjudication on a subset",
 "checks": {
  "B_bin_acc": {
   "value": 0.833,
   "threshold": 0.8,
   "pass": true
  },
  "B_bin_kappa": {
   "value": 0.299,
   "threshold": 0.6,
   "pass": false
  },
  "B_recall_progress": {
   "value": 0.3,
   "threshold": 0.7,
   "pass": false
  },
  "A_prec_progress": {
   "value": 0.621,
   "threshold": 0.8,
   "pass": false
  },
  "A_prec_neutral": {
   "value": 0.742,
   "threshold": 0.8,
   "pass": false
  },
  "A_prec_regress": {
   "value": 0.452,
   "threshold": 0.6,
   "pass": false
  }
 },
 "phi_pass": false
}
```
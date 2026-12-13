# 抽查评审报告

条目数：114

## 评审覆盖与分布
```
{
 "qwen": {
  "valid": 114,
  "missing_or_invalid": 0,
  "label_dist": {
   "NO_CHANGE": 46,
   "PROGRESS": 65,
   "REGRESS": 3
  }
 },
 "self": {
  "valid": 20,
  "missing_or_invalid": 94,
  "label_dist": {
   "NO_CHANGE": 10,
   "PROGRESS": 5,
   "REGRESS": 5
  }
 }
}
```
## 评审之间
```
{
 "n": 20,
 "agree_3class": 0.45,
 "kappa_3class": 0.154,
 "agree_bin": 0.6,
 "kappa_bin": 0.238,
 "by_family": {
  "mine": {
   "n": 2,
   "agree_3class": 0.5,
   "kappa_bin": 0.0
  },
  "kill": {
   "n": 9,
   "agree_3class": 0.556,
   "kappa_bin": 0.372
  },
  "craft": {
   "n": 7,
   "agree_3class": 0.286,
   "kappa_bin": 0.087
  },
  "smelt": {
   "n": 2,
   "agree_3class": 0.5,
   "kappa_bin": 0.0
  }
 }
}
```
## 各评审 vs Φ
```
{
 "qwen": {
  "n": 114,
  "agree_3class": 0.447,
  "kappa_3class": 0.15,
  "agree_bin": 0.588,
  "kappa_bin": 0.209
 },
 "self": {
  "n": 20,
  "agree_3class": 0.75,
  "kappa_3class": 0.615,
  "agree_bin": 0.85,
  "kappa_bin": 0.667
 }
}
```
## 金标准
```
{
 "n_gold": 9,
 "agree": 9,
 "disagree_no_tiebreak": 11,
 "gold_dist": {
  "NO_CHANGE": 5,
  "PROGRESS": 4
 }
}
```
## Φ vs 金标准
```
{
 "A": {
  "n": 9,
  "agree_3class": 0.889,
  "kappa_3class": 0.78,
  "agree_bin": 0.889,
  "kappa_bin": 0.78,
  "confusion(phi->gold)": {
   "NO_CHANGE->NO_CHANGE": 4,
   "PROGRESS->NO_CHANGE": 1,
   "PROGRESS->PROGRESS": 4
  },
  "precision_by_phi_label": {
   "PROGRESS": {
    "n": 5,
    "precision": 0.8,
    "ci95": [
     0.376,
     0.964
    ]
   },
   "NO_CHANGE": {
    "n": 4,
    "precision": 1.0,
    "ci95": [
     0.51,
     1.0
    ]
   },
   "REGRESS": {
    "n": 0,
    "precision": null,
    "ci95": null
   }
  },
  "recall_progress": {
   "n": 4,
   "recall": 1.0,
   "ci95": [
    0.51,
    1.0
   ]
  },
  "by_family": {
   "mine": {
    "n": 1,
    "agree_3class": 0.0,
    "agree_bin": 0.0,
    "kappa_bin": 0.0
   },
   "kill": {
    "n": 5,
    "agree_3class": 1.0,
    "agree_bin": 1.0,
    "kappa_bin": 1.0
   },
   "craft": {
    "n": 2,
    "agree_3class": 1.0,
    "agree_bin": 1.0,
    "kappa_bin": 1.0
   },
   "smelt": {
    "n": 1,
    "agree_3class": 1.0,
    "agree_bin": 1.0,
    "kappa_bin": null
   }
  }
 }
}
```
## 结论
```
{
 "judges": "unreliable: task too ambiguous for model judges",
 "checks": {
  "A_prec_progress": {
   "value": 0.8,
   "threshold": 0.8,
   "pass": true
  },
  "A_prec_neutral": {
   "value": 1.0,
   "threshold": 0.8,
   "pass": true
  },
  "A_prec_regress": {
   "value": null,
   "threshold": 0.6,
   "pass": false
  }
 },
 "phi_pass": false
}
```
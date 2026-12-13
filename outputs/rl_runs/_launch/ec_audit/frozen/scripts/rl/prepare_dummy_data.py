"""verl 需要一个 parquet 数据集来决定每轮的 batch 大小；内容不使用（任务由环境给出）。
与 MTRL examples/data_preprocess/prepare.py 的 text 模式结构相同，但不需要下载数据集。
用法：python scripts/rl/prepare_dummy_data.py --out outputs/rl_data --train 16 --val 16
"""
import argparse
import os

import pandas as pd


def rows(n, split):
    return [{"data_source": "text", "prompt": [{"role": "user", "content": ""}], "ability": "agent",
             "extra_info": {"split": split, "index": i}} for i in range(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/rl_data")
    ap.add_argument("--train", type=int, default=16)
    ap.add_argument("--val", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows(a.train, "train")).to_parquet(os.path.join(a.out, "train.parquet"))
    pd.DataFrame(rows(a.val, "test")).to_parquet(os.path.join(a.out, "test.parquet"))
    print("wrote", a.out)

"""Build the training set for each self-trained RL condition from SimpleRL-Zoo's data.

  r0      SimpleRL-Zoo Hard set (MATH levels 3-5, abel prompt), unchanged
  r1      r0 minus every training question that matches a MATH-Perturb original or perturbation
          (data/simplerl/overlap.json, rapidfuzz ratio >= 90; see bench/train_overlap.py)
  random  r0 with data_source "simplelr_random": the reward becomes a fair coin (patched main_ppo.py)

    uv run python gcp/train/prepare_data.py   -> data/simplerl/conditions/<name>/{train,test}.parquet
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "simplerl" / "simplelr_abel_level3to5"
OUT = ROOT / "data" / "simplerl" / "conditions"


def main():
    train, test = pd.read_parquet(SRC / "train.parquet"), pd.read_parquet(SRC / "test.parquet")
    drop = json.loads((ROOT / "data" / "simplerl" / "overlap.json").read_text())["simplelr_abel_level3to5"]["drop_rows"]
    conds = {"r0": train,
             "r1": train.drop(index=drop).reset_index(drop=True),
             "random": train.assign(data_source="simplelr_random")}
    for name, df in conds.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "train.parquet")
        test.to_parquet(d / "test.parquet")  # validation stays the unmodified test set
        print(f"{name:7s} train {len(df):5d} rows  data_source {df['data_source'].iloc[0]}")


if __name__ == "__main__":
    main()

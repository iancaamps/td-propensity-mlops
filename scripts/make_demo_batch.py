"""Cut a slice of the raw file to act as a 'scoring batch'.

--slice 0.6:0.8 --sample 4000 -> random rows from the reference (validation) window: expect ok
--slice 0.8:1.0               -> the latest rows: expect clear drift

Note: a *contiguous* narrow slice is not a fair "stable" batch, because it covers only a few
calendar months and the month mix alone triggers a PSI alert. Sample across the whole window.
"""
import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/bank-additional-full.csv")
    ap.add_argument("--slice", default="0.8:1.0")
    ap.add_argument("--out", default="data/batches/batch.csv")
    ap.add_argument("--sep", default=";")
    ap.add_argument("--sample", type=int, default=None, help="random sample size from the slice")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    lo, hi = (float(x) for x in a.slice.split(":"))
    df = pd.read_csv(a.data, sep=a.sep)
    part = df.iloc[int(len(df) * lo) : int(len(df) * hi)]
    if a.sample:
        part = part.sample(n=min(a.sample, len(part)), random_state=a.seed).sort_index()
    part = part.reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    part.to_csv(a.out, sep=a.sep, index=False)
    print(f"Wrote {len(part):,} rows ({a.slice}) -> {a.out}")


if __name__ == "__main__":
    main()

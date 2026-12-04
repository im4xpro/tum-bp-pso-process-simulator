"""Builds tests/data/bpic2017_sample.csv from the full log in input/.

The full BPIC 2017 log (~205 MB) is not in the repository, so the tests and CI
use this small sample instead: whole cases (all their events), at least one case
for every value of the categorical case attributes, the rest drawn at random
with a fixed seed. Rerun after the full log changes:

    python tests/data/make_sample.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[2]
FULL = ROOT / "input" / "bpic2017.csv"
SAMPLE = Path(__file__).parent / "bpic2017_sample.csv"
N_CASES = 100
SEED = 0
CASE = "case:concept:name"
CATEGORICAL = ["case:LoanGoal", "case:ApplicationType"]


def main() -> None:
    log = pd.read_csv(FULL, dtype=str)
    log = log[log[CASE] != CASE]  # the file contains a repeated header row
    cases = log.groupby(CASE, sort=True)[CATEGORICAL].first()
    chosen = set()
    for column in CATEGORICAL:  # every observed value appears at least once
        chosen |= set(cases.groupby(column).sample(1, random_state=SEED).index)
    rest = cases.drop(index=list(chosen))
    chosen |= set(rest.sample(N_CASES - len(chosen), random_state=SEED).index)
    log[log[CASE].isin(chosen)].to_csv(SAMPLE, index=False)
    print(f"{len(chosen)} cases, {log[CASE].isin(chosen).sum()} events -> {SAMPLE}")


if __name__ == "__main__":
    main()

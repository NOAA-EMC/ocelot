#!/usr/bin/env python
"""Block-bootstrap intervals for the 27 source-network mean attributions.

Quantity (Figure 4 / Table 4): per cycle, the source's Horvitz-Thompson attribution
divided by the control error; averaged equally over scored cycles within a month and
equally over the four months. Day-1 12 UTC cycles are excluded.

Resampling (section 2.6): circular block bootstrap of the ordered scored cycles within
each month (excluded cycles close up; no block crosses a month), each source-network
combination resampled separately, months recombined with equal weight.

For every block length and independent seed it reports the pointwise 95% and the
Bonferroni-adjusted (1 - 0.05/27) percentile intervals, the expected number of
replicates beyond each adjusted bound, and whether each classification
(beneficial / detrimental / inconclusive) is the same across seeds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FSOI = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=FSOI / "fsoi_outputs" / "seasonal_valid_only")
p.add_argument("--n-boot", type=int, default=100_000)
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
p.add_argument("--blocks", type=int, nargs="+", default=[1, 4, 6, 10, 14],
               help="block lengths in cycles (1 = independent cycles; 10 = 5 days)")
p.add_argument("--out", type=Path, default=None)
a = p.parse_args()
out = a.out or a.root / "bootstrap_source_network"
out.mkdir(parents=True, exist_ok=True)

frames = []
for f in sorted(a.root.glob("*_*2025/csv/fsoi_combined_by_instrument.csv")):
    target, month = f.parts[-3].rsplit("_", 1)
    d = pd.read_csv(f)
    d = d[~d.curr_bin.astype(str).str[-4:].eq("0112")]
    d = d.assign(rel=d.sum_impact_ht / d.ea, target=target, month=month)
    frames.append(d.groupby(["target", "month", "curr_bin", "instrument"], as_index=False).rel.sum())
if not frames:
    raise SystemExit(f"No fsoi_combined_by_instrument.csv under {a.root}")
data = pd.concat(frames).sort_values(["target", "instrument", "month", "curr_bin"])
combos = sorted(data.groupby(["target", "instrument"]).groups)
m = len(combos)
alpha_adj = 0.05 / m
print(f"{m} source-network combinations; Bonferroni level {1 - alpha_adj:.5%}; "
      f"{a.n_boot} replicates -> {a.n_boot * alpha_adj / 2:.1f} expected replicates per adjusted tail")


def boot_means(v: np.ndarray, block: int, n_boot: int, rng) -> np.ndarray:
    n = len(v)
    nb = int(np.ceil(n / block))
    starts = rng.integers(n, size=(n_boot, nb))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    return v[idx].mean(axis=1)


def classify(lo, hi):
    return "beneficial" if hi < 0 else "detrimental" if lo > 0 else "inconclusive"


rows = []
for ci, (target, inst) in enumerate(combos):
    g = data[(data.target == target) & (data.instrument == inst)]
    months = [grp.rel.to_numpy() for _, grp in g.groupby("month")]
    estimate = float(np.mean([mv.mean() for mv in months]))
    for block in a.blocks:
        for seed in a.seeds:
            rng = np.random.default_rng([seed, ci, block])
            reps = np.mean([boot_means(mv, block, a.n_boot, rng) for mv in months], axis=0)
            lo95, hi95 = np.quantile(reps, [0.025, 0.975])
            loA, hiA = np.quantile(reps, [alpha_adj / 2, 1 - alpha_adj / 2])
            rows.append(dict(target=target, instrument=inst, block=block, seed=seed,
                             n_cycles=sum(len(mv) for mv in months), estimate=estimate,
                             lo95=lo95, hi95=hi95, class95=classify(lo95, hi95),
                             lo_adj=loA, hi_adj=hiA, class_adj=classify(loA, hiA),
                             reps_beyond_zero=int((reps > 0).sum() if estimate < 0 else (reps < 0).sum())))
r = pd.DataFrame(rows)
r.to_csv(out / "intervals_by_seed.csv", index=False)

pd.set_option("display.width", 220)
for level in ("95", "adj"):
    cls = "class95" if level == "95" else "class_adj"
    stab = r.groupby(["block", "target", "instrument"])[cls].nunique()
    counts = (r.groupby(["block", "seed"])[cls].value_counts().unstack(fill_value=0))
    print(f"\n=== {'pointwise 95%' if level == '95' else 'Bonferroni-adjusted'} classification counts "
          f"(rows: block length in cycles, seed)")
    print(counts.to_string())
    unstable = stab[stab > 1]
    print("classification identical across seeds for every combination and block length"
          if unstable.empty else f"CHANGES ACROSS SEEDS:\n{unstable.to_string()}")

ref = r[r.block == 10]
summary = ref.groupby(["target", "instrument"]).agg(
    estimate=("estimate", "first"), n_cycles=("n_cycles", "first"),
    lo95_min=("lo95", "min"), lo95_max=("lo95", "max"),
    hi95_min=("hi95", "min"), hi95_max=("hi95", "max"),
    lo_adj_min=("lo_adj", "min"), hi_adj_max=("hi_adj", "max"),
    class95=("class95", lambda s: "/".join(sorted(set(s)))),
    class_adj=("class_adj", lambda s: "/".join(sorted(set(s)))),
    min_reps_beyond_zero=("reps_beyond_zero", "min"))
summary.to_csv(out / "summary_block10.csv")
print("\n=== Block length 10 cycles (5 days): interval endpoints across seeds")
print(summary.to_string(float_format=lambda x: f"{x:.5f}"))
print(f"\nWrote {out}")

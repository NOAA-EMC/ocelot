#!/usr/bin/env python
"""Stability of instrument totals, signs and rankings under resampling and caps.

Baseline: seasonal_valid_only/<target>_<month>2025 (seed 42, published caps).
Variants: sampling_sensitivity/<target>_<month>2025_<variant> (seed<k> or cap<f>x).

Instrument impact is the Figure 4 / Table 4 quantity: sum of Horvitz-Thompson
contributions divided by the cycle's control error, averaged over scored cycles
(day-1 12 UTC excluded). The unexpanded sampled total is reported alongside.
Only cycles scored in every run of a target-month are compared.
"""
import argparse
from pathlib import Path

import pandas as pd

FSOI = Path(__file__).resolve().parent
OUT = FSOI / "fsoi_outputs"
CONVENTIONAL = {"aircraft", "radiosonde", "surface_obs"}
p = argparse.ArgumentParser()
p.add_argument("--baseline", type=Path, default=OUT / "seasonal_valid_only")
p.add_argument("--variants", type=Path, default=OUT / "sampling_sensitivity")
p.add_argument("--csv", type=Path, default=OUT / "sampling_sensitivity" / "instrument_stability.csv")
a = p.parse_args()


def load(run_dir: Path) -> pd.DataFrame:
    d = pd.read_csv(run_dir / "csv" / "fsoi_combined_by_instrument.csv")
    d = d[~d.curr_bin.astype(str).str[-4:].eq("0112")]
    d = d.assign(rel_ht=d.sum_impact_ht / d.ea, rel_raw=d.sum_impact / d.ea)
    return d.groupby(["curr_bin", "instrument"], as_index=False)[
        ["rel_ht", "rel_raw", "sampled_n_observations", "raw_n_observations"]].sum()


rows = []
for vdir in sorted(a.variants.glob("*_*2025_*")):
    if not (vdir / "csv" / "fsoi_combined_by_instrument.csv").exists():
        print(f"{vdir.name}: not finished")
        continue
    series, variant = vdir.name.rsplit("_", 1)
    target, month = series.rsplit("_", 1)
    base = a.baseline / series
    if not (base / "csv" / "fsoi_combined_by_instrument.csv").exists():
        print(f"{series}: baseline not finished")
        continue
    for run, d in (("seed42", load(base)), (variant, load(vdir))):
        rows.append(d.assign(target=target, month=month, run=run))
if not rows:
    raise SystemExit("No completed variants yet")

d = pd.concat(rows).drop_duplicates(["target", "month", "run", "curr_bin", "instrument"])
# Common scored cycles across every run of a target-month.
nruns = d.groupby(["target", "month"]).run.nunique()
cyc = d.groupby(["target", "month", "curr_bin"]).run.nunique().reset_index()
cyc = cyc[cyc.run.values == nruns.loc[list(zip(cyc.target, cyc.month))].values]
d = d.merge(cyc[["target", "month", "curr_bin"]])

m = (d.groupby(["target", "month", "run", "instrument"])[["rel_ht", "rel_raw"]].mean()
      .reset_index())
m["kind"] = m.instrument.map(lambda s: "conventional" if s in CONVENTIONAL else "satellite")
m.to_csv(a.csv, index=False)

pd.set_option("display.width", 220)
for (target, month), g in m.groupby(["target", "month"]):
    print(f"\n=== {target} verification, {month} ({cyc[(cyc.target == target) & (cyc.month == month)].shape[0]} cycles)")
    t = g.pivot(index="instrument", columns="run", values="rel_ht")
    runs = ["seed42"] + sorted(c for c in t.columns if c != "seed42")
    t = t[runs]
    seeds = [c for c in runs if c.startswith("seed")]
    t["seed_mean"] = t[seeds].mean(axis=1)
    t["seed_sd"] = t[seeds].std(axis=1)
    t["seed_cv_%"] = 100 * t.seed_sd / t.seed_mean.abs()
    t["sign_changes"] = t[runs].apply(lambda r: int((r.dropna() > 0).nunique() > 1), axis=1)
    print(t.sort_values("seed42").to_string(float_format=lambda x: f"{x:.5f}"))

    sat = g[g.kind == "satellite"]
    order = {r: list(sat[sat.run == r].sort_values("rel_ht").instrument) for r in runs}
    print("\nSatellite order by magnitude of benefit (most beneficial first):")
    for r in runs:
        print(f"  {r:>9}: {' > '.join(order[r])}")
    leaders = {o[0] for o in order.values() if o}
    print(f"  leading satellite: {', '.join(sorted(leaders))} "
          f"({'stable' if len(leaders) == 1 else 'CHANGES'})")
    conv = g[g.kind == "conventional"]
    corder = {r: tuple(conv[conv.run == r].sort_values("rel_ht").instrument) for r in runs}
    print(f"  conventional order: {'stable' if len(set(corder.values())) == 1 else corder}")
    smin = {r: g[(g.run == r) & (g.kind == 'conventional')].rel_ht.abs().min() for r in runs}
    smax = {r: g[(g.run == r) & (g.kind == 'satellite')].rel_ht.abs().max() for r in runs}
    print("  every conventional source exceeds every satellite: "
          + ", ".join(f"{r}={'yes' if smin[r] > smax[r] else 'NO'}" for r in runs))

print(f"\nWrote {a.csv}")

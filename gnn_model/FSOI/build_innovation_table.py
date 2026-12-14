#!/usr/bin/env python
"""Table S2 and Figure 2b: background innovation statistics over valid entries.

Reads evaluation/innovation_diagnostics.csv of each of the 12 seasonal series
(one record per cycle, instrument and channel), keeps scored cycles only (the
first-of-month 12 UTC cycle is excluded, as in the main evaluation, and cycles that
fail coverage never produce records), and reports for each instrument the median
over channels, cycles and series of the innovation RMS, the signed mean and the
range-normalized RMSE.

Writes innovation_summary.csv (instrument, rms, mean, normalized_rmse, records),
the input of plotting/plot_fig2_closure_innovation.py panel (b).
"""
import argparse
from pathlib import Path

import pandas as pd

FSOI = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=FSOI / "fsoi_outputs" / "innovation_diagnostics")
p.add_argument("--out", type=Path, default=None)
a = p.parse_args()

frames = []
for f in sorted(a.root.glob("*_*2025/evaluation/innovation_diagnostics.csv")):
    d = pd.read_csv(f, dtype={"curr_bin": str})
    d["series"] = f.parts[-3]
    frames.append(d)
if len(frames) != 12:
    print(f"WARNING: found {len(frames)} of 12 series under {a.root}")
d = pd.concat(frames, ignore_index=True)
d = d[~d.curr_bin.str[-4:].eq("0112")]
print("cycles per series:")
print(d.groupby("series").curr_bin.nunique().to_string())

ORDER = ["amsua", "atms", "avhrr", "ssmis", "radiosonde", "surface_obs", "aircraft", "ascat", "seviri_asr"]
t = (d.groupby("instrument")
       .agg(rms=("innovation_rmse", "median"), mean=("innovation_mean", "median"),
            normalized_rmse=("normalized_rmse", "median"), records=("innovation_rmse", "size"))
       .reindex([i for i in ORDER if i in set(d.instrument)]))
out = a.out or a.root / "innovation_summary.csv"
t.reset_index().to_csv(out, index=False)
pd.set_option("display.width", 160)
print("\nTable S2 (median over channels, cycles and series; normalized units):")
print(t.to_string(float_format=lambda x: f"{x:.3f}"))
print(f"\nWrote {out}  (copy to the Figure 2 source directory for plot_fig2_closure_innovation.py)")

#!/usr/bin/env python
"""Summarize FSOI_TIMING_FILE records into the computational-cost table.

Per job (verification network + replaced instrument), reports median wall time and
maximum peak allocated GPU memory per stage, then the per-cycle cost of:
  control forecast           forward pass only, no gradient
  background                 previous-window forecast decoded at control-input locations
  2-point attribution        control + reference forward/backward (matched)
  5-point path integration   2-point + 3 interior forward/backward
  17-point path integration  2-point + 15 interior forward/backward
  combined attribution       per-group backward passes of the seasonal evaluation
Endpoint gradients are reused at t = 0 and 1, so interior points are the only extra cost.
Times exclude data loading and graph construction.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

FSOI = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=FSOI / "fsoi_outputs" / "timing")
a = p.parse_args()

rows = []
for f in sorted(a.root.glob("*_timing.jsonl")):
    for line in f.read_text().splitlines():
        if line.strip():
            rows.append({**json.loads(line), "job": f.name.replace("_timing.jsonl", "")})
if not rows:
    raise SystemExit(f"No *_timing.jsonl under {a.root}")
d = pd.DataFrame(rows)

pd.set_option("display.width", 200)
print("Per-stage summary (median seconds, max peak allocated GiB):")
s = d.groupby(["job", "stage"]).agg(n=("seconds", "size"), median_s=("seconds", "median"),
                                    max_s=("seconds", "max"),
                                    peak_gib=("peak_allocated_gib", "max"),
                                    reserved_gib=("peak_reserved_gib", "max"))
print(s.round(2).to_string())
print("\nDevice:", ", ".join(sorted(d.device.dropna().unique())))
for col in ("default_dtype", "float32_matmul_precision", "tf32_matmul", "torch_version", "cuda_version"):
    if col in d:
        print(f"{col}:", ", ".join(sorted(map(str, d[col].dropna().unique()))))
if not d.device.astype(str).str.contains("H100").all():
    print("WARNING: not every record ran on an H100; do not publish these numbers.")

out = []
for job, g in d.groupby("job"):
    med = g.groupby("stage").seconds.median()
    peak = g.groupby("stage").peak_allocated_gib.max()

    def get(k, med=med, peak=peak):
        return med.get(k, float("nan")), peak.get(k, float("nan"))

    ctl, bg = get("control_forward_only"), get("background_generation_and_decoding")
    c, r = get("matched_control_forward_backward"), get("matched_reference_forward_backward")
    i = get("path_interior_forward_backward")
    comb = get("combined_attribution_per_group")
    two = c[0] + r[0]
    two_peak = max(c[1], r[1])
    for label, sec, gib in [
        ("control forecast (forward only)", *ctl),
        ("background generation and decoding", *bg),
        ("2-point attribution (2 forward/backward)", two, two_peak),
        ("5-point path (+3 interior)", two + 3 * i[0], max(two_peak, i[1])),
        ("17-point path (+15 interior)", two + 15 * i[0], max(two_peak, i[1])),
        ("combined attribution, all groups", *comb),
    ]:
        out.append(dict(job=job, calculation=label, seconds_per_cycle=sec, peak_gib=gib))
t = pd.DataFrame(out)
print("\nPer-cycle cost table (excludes data loading):")
print(t.round(2).to_string(index=False))
t.to_csv(a.root / "cost_table.csv", index=False)
print(f"\nWrote {a.root / 'cost_table.csv'}")

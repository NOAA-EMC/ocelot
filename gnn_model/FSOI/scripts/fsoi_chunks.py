#!/usr/bin/env python
"""Split one FSOI month into date chunks and merge them back into one run directory.

Cycle geometry. A run with dates [S, E] has pairs j = 0 .. 2(E-S)-1; pair j is
labelled S 12 UTC + 12 h * j (bin names give the start of the verification window).
Pair L needs observations in [L-24 h, L+12 h]: the background input window, the
control input window and the verification window. A run extracts observations in
[S 00 UTC, E 00 UTC), so in a run

  - the first pair (L = S 12 UTC) has an empty background window, and
  - the last two pairs (L = E-1 12 UTC and E 00 UTC) have incomplete verification
    windows.

At the start and end of the month the single run has exactly these cycles, so they
are kept from the first and last chunk. At an interior boundary they are discarded:
consecutive chunks overlap by two days, and every cycle is taken from the one chunk
in which all three of its windows are complete. Chunk k has dates
[S_k, S_k + CHUNK_DAYS], with S_(k+1) = S_k + CHUNK_DAYS - 2.

Seeds. data.pair_index_offset (scripts/patch_pair_offset.py) gives every pair its
full-month index, so the per-pair seeds (FD, directional, float64, scatter samples)
match the single run. The row-sampling seed and the loader subsampling seeds do not
depend on the pair index. The validation schedule is the single run's, each check
assigned to the chunk that owns its pair. Only the first chunk runs the
reproducibility check, on pair 0, as the single run does, and the merged combined
closure uses that value for its signal threshold.

  plan     write the chunk configs and chunks.json
  status   which chunks are complete
  merge    merge complete chunks into the series directory
  compare  compare a test chunk with a completed single run
"""
import argparse
import copy
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FSOI = Path(__file__).resolve().parent.parent
LAST_FILE = Path("evaluation") / "innovation_diagnostics.csv"  # written last (--diagnostics)
READ = dict(dtype={"curr_bin": str, "prev_bin": str, "cycle": str}, float_precision="round_trip")


def day(s):
    return dt.date.fromisoformat(str(s)[:10])


def label(month_start, j):
    t = dt.datetime.combine(month_start, dt.time(12)) + dt.timedelta(hours=12 * j)
    return t.strftime("bin%Y%m%d%H")


def full_schedule(v, n):
    """Validation pair lists of the single run (fsoi_inference._validation_pair_set)."""
    def pairs(key):
        if v.get(key) is not None:
            return sorted({int(p) for p in v[key]})
        return sorted({0, max(0, n // 3), max(0, 2 * n // 3)})
    fd = pairs("fd_check_pairs") if v.get("finite_difference_check", False) else []
    out = {"fd_check_pairs": fd}
    for flag, key in (("directional_derivative_check", "directional_check_pairs"),
                      ("float64_fd_check", "float64_check_pairs")):
        out[key] = (fd if fd else pairs(key)) if v.get(flag, False) else []
    return out


def plan(a):
    base = yaml.safe_load(open(a.config))
    m0, m1 = day(base["data"]["start_date"]), day(base["data"]["end_date"])
    n_full = 2 * (m1 - m0).days
    if a.test_start:
        spans = [(day(a.test_start), day(a.test_end))]
    else:
        if a.chunk_days < 4:
            raise SystemExit("--chunk-days must be at least 4 (chunks overlap by 2 days)")
        spans, s = [], m0
        while True:
            e = s + dt.timedelta(days=a.chunk_days)
            if e >= m1 - dt.timedelta(days=1):
                spans.append((s, m1))
                break
            spans.append((s, e))
            s = e - dt.timedelta(days=2)
    schedule = full_schedule(base.get("validation", {}), n_full)
    chunks = []
    for k, (s, e) in enumerate(spans):
        off, n = 2 * (s - m0).days, 2 * (e - s).days
        if a.test_start:     # every pair whose three windows are complete in this run
            first, stop = off + 1, off + n - 2
        else:                # pair 2 of an interior chunk is the first one chunk k-1 lacks
            first = off if s == m0 else off + 2
            stop = off + n if e == m1 else off + n - 2
        if stop <= first:
            raise SystemExit(f"chunk {k} ({s}..{e}) owns no cycles")
        chunks.append(dict(k=f"{k:02d}", start=str(s), end=str(e), offset=off, n_pairs=n,
                           own=[first, stop]))
    if not a.test_start:
        assert chunks[0]["own"][0] == 0 and chunks[-1]["own"][1] == n_full
        for p, q in zip(chunks, chunks[1:]):
            assert p["own"][1] == q["own"][0], (p, q)

    root, cfg_dir = Path(a.root), Path(a.cfg_dir)
    meta = dict(config=str(a.config), month_start=str(m0), month_end=str(m1), n_pairs=n_full,
                chunk_days=None if a.test_start else a.chunk_days, test=bool(a.test_start),
                validation=schedule, chunks=chunks)
    meta_path = root / "chunks.json"
    if meta_path.exists():
        old = json.load(open(meta_path))
        if old["chunks"] != chunks or old["config"] != meta["config"]:
            raise SystemExit(f"{meta_path} exists with a different chunk plan; "
                             f"use the same CHUNK_DAYS ({old['chunk_days']}) or move {root} aside")
    root.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(meta_path, "w"), indent=1)

    for c in chunks:
        cfg = copy.deepcopy(base)
        cfg["data"]["start_date"], cfg["data"]["end_date"] = c["start"], c["end"]
        cfg["data"]["pair_index_offset"] = c["offset"]
        v = cfg.setdefault("validation", {})
        lo, hi = c["own"]
        for key, pairs in schedule.items():
            v[key] = [p for p in pairs if lo <= p < hi]
        if c["offset"] != 0:
            v["check_reproducibility"] = False
        path = cfg_dir / f"c{c['k']}.yaml"
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
        print(c["k"], c["start"], c["end"], path, c["n_pairs"])


def complete(d):
    return (d / LAST_FILE).is_file() and (d / "csv" / "fsoi_combined_by_instrument.csv").is_file()


def status(a):
    meta = json.load(open(Path(a.root) / "chunks.json"))
    for c in meta["chunks"]:
        d = Path(a.root) / f"c{c['k']}"
        state = "complete" if complete(d) else "incomplete" if d.exists() else "not started"
        print(f"c{c['k']} {c['start']}..{c['end']} owns pairs {c['own'][0]}-{c['own'][1] - 1}: {state}")


def owned(df, lo, hi, what):
    if "pair_idx" not in df.columns:
        raise SystemExit(f"{what} has no pair_idx column; cannot merge it")
    return df[df["pair_idx"].between(lo, hi - 1)]


def merge(a):
    root, out = Path(a.root), Path(a.out)
    meta = json.load(open(root / "chunks.json"))
    if meta["test"]:
        raise SystemExit("this is a test chunk; use compare")
    if out.exists():
        raise SystemExit(f"Refusing existing output: {out}")
    m0 = day(meta["month_start"])
    dirs = []
    for c in meta["chunks"]:
        d = root / f"c{c['k']}"
        if not complete(d):
            raise SystemExit(f"c{c['k']} is not complete ({d}); run status")
        lo, hi = c["own"]
        cyc = owned(pd.read_csv(d / "evaluation" / "target_metric_cycles.csv", **READ), lo, hi,
                    "target_metric_cycles.csv")
        got = dict(zip(cyc["pair_idx"], cyc["cycle"]))
        want = {j: label(m0, j) for j in range(lo, hi)}
        if got != want:
            bad = sorted(set(want.items()) ^ set(got.items()))[:6]
            raise SystemExit(f"c{c['k']}: owned pairs do not match the month's cycle labels: {bad}")
        dirs.append((c, d))

    files = sorted({p.relative_to(d).as_posix() for _, d in dirs
                    for p in list(d.glob("csv/*.csv")) + list(d.glob("evaluation/*.csv"))})
    special = {"csv/fsoi_combined_closure.csv", "csv/fsoi_summary.csv",
               "evaluation/reproducibility_check.csv"}
    out.mkdir(parents=True)
    merged = {}
    for rel in files:
        if rel in special:
            continue
        parts = []
        for c, d in dirs:
            p = d / rel
            if p.is_file() and p.stat().st_size > 0:
                df = pd.read_csv(p, **READ)
                df = owned(df, *c["own"], f"{d.name}/{rel}")
                if rel == "csv/fsoi_combined_by_instrument.csv" and c["offset"] != 0 \
                        and "control_repeat_abs_difference" in df:
                    df = df.assign(control_repeat_abs_difference=np.nan)
                parts.append(df)
        frame = pd.concat(parts, ignore_index=True)
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out / rel, index=False)
        merged[rel] = frame
        print(f"  {rel}: {len(frame)} rows")

    sys.path.insert(0, str(FSOI))
    from fsoi_target_metric import combined_closure
    comb = merged["csv/fsoi_combined_by_instrument.csv"]
    combined_closure(comb).to_csv(out / "csv" / "fsoi_combined_closure.csv", index=False)
    print("  csv/fsoi_combined_closure.csv: recomputed from the merged combined attribution")
    write_summary(comb, merged.get("csv/fsoi_by_instrument.csv"), out / "csv" / "fsoi_summary.csv")
    first = dirs[0][1] / "evaluation" / "reproducibility_check.csv"
    if first.is_file():
        shutil.copy2(first, out / "evaluation" / "reproducibility_check.csv")

    # Per-pair files in evaluation subdirectories (target plans, sampling designs).
    pat = re.compile(r"pair(\d{4})")
    for c, d in dirs:
        lo, hi = c["own"]
        for p in d.glob("evaluation/*/**/*"):
            if not p.is_file():
                continue
            m = pat.search(p.name)
            if m and not lo <= int(m.group(1)) < hi:
                continue
            dst = out / p.relative_to(d)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
    first_dir = dirs[0][1]
    for p in first_dir.iterdir():
        if p.is_file():
            shutil.copy2(p, out / p.name)
    # Config as the single run would record it, plus the chunk plan and chunk logs.
    (out / "logs" / "chunks").mkdir(parents=True)
    used = first_dir / "logs" / "fsoi_config_used.yaml"
    cfg = yaml.safe_load(open(used if used.is_file() else meta["config"]))
    base = yaml.safe_load(open(meta["config"]))
    cfg["data"]["start_date"], cfg["data"]["end_date"] = base["data"]["start_date"], base["data"]["end_date"]
    cfg["data"].pop("pair_index_offset", None)
    cfg["validation"] = base.get("validation", {})
    if "output_dir" in cfg["data"]:
        cfg["data"]["output_dir"] = str(out)
    yaml.safe_dump(cfg, open(out / "logs" / "fsoi_config_used.yaml", "w"), sort_keys=False)
    shutil.copy2(root / "chunks.json", out / "logs" / "chunks.json")
    for c, d in dirs:
        if (d / "logs").is_dir():
            shutil.copytree(d / "logs", out / "logs" / "chunks" / f"c{c['k']}")
    skipped = sorted({p.name for _, d in dirs for p in d.iterdir()
                      if p.is_dir() and p.name not in {"csv", "evaluation", "logs"}})
    if skipped:
        print(f"  not merged (per-chunk only): {skipped}")
    print(f"Merged {len(dirs)} chunks, pairs 0-{meta['n_pairs'] - 1}, into {out}")


def write_summary(comb, inst, path):
    """fsoi_summary.csv as fsoi_inference.py writes it (aggregating the combined attribution)."""
    if inst is None or inst.empty:
        inst = comb
    aggs = {"sum_impact": ["mean", "std", "sum"], "mean_impact": ["mean", "std"], "positive_frac": "mean"}
    for col, agg in (("sum_impact_scaled", ["mean", "std", "sum"]), ("raw_n_observations", "sum"),
                     ("sample_scale", "mean"), ("innovation_abs_mean", "mean"), ("innovation_rms", "mean"),
                     ("gradient_abs_mean", "mean"), ("gradient_rms", "mean"),
                     ("alignment_cosine", "mean"), ("alignment_frac", "mean")):
        if col in inst.columns:
            aggs[col] = agg
    s = comb.groupby("instrument").agg(aggs).reset_index()
    s.columns = ["_".join([c for c in col if c]).strip("_") if isinstance(col, tuple) else col
                 for col in s.columns.values]
    s.to_csv(path, index=False)


def compare(a):
    root, ref = Path(a.root), Path(a.ref)
    meta = json.load(open(root / "chunks.json"))
    c = meta["chunks"][0]
    d = root / f"c{c['k']}"
    if not complete(d):
        raise SystemExit(f"test chunk {d} is not complete")
    lo, hi = c["own"]
    first, last = c["offset"], c["offset"] + c["n_pairs"]
    m0 = day(meta["month_start"])
    print(f"Test chunk {c['start']}..{c['end']}: pairs {first}-{last - 1}; interior pairs "
          f"{lo}-{hi - 1} must match the single run, boundary pairs need not.\n")
    files = ["csv/fsoi_combined_by_instrument.csv", "csv/fsoi_by_instrument.csv",
             "csv/fsoi_by_channel.csv", "csv/scatter_samples.csv",
             "evaluation/innovation_diagnostics.csv", "evaluation/fd_validation.csv",
             "evaluation/fd_directional_validation.csv", "evaluation/fd_float64_validation.csv"]
    skip = re.compile(r"control_repeat|repro|threshold|time|seconds|memory|elapsed")
    rows = []
    for rel in files:
        if not ((d / rel).is_file() and (ref / rel).is_file()):
            continue
        t, r = pd.read_csv(d / rel, **READ), pd.read_csv(ref / rel, **READ)
        r = r[r["pair_idx"].between(first, last - 1)]
        for f in (t, r):
            f["_n"] = f.groupby("pair_idx").cumcount()
        j = t.merge(r, on=["pair_idx", "_n"], suffixes=("", "_ref"))
        cols = [col for col in t.columns if col not in ("pair_idx", "_n") and not skip.search(col)
                and pd.api.types.is_numeric_dtype(t[col]) and col + "_ref" in j]
        for p, g in j.groupby("pair_idx"):
            worst, wcol = 0.0, ""
            for col in cols:
                x, y = g[col].to_numpy(float), g[col + "_ref"].to_numpy(float)
                scale = np.nanmax(np.abs(y)) if np.isfinite(y).any() else 0.0
                diff = np.abs(x - y) / max(scale, 1e-30)
                diff = diff[np.isfinite(diff)]
                if diff.size and diff.max() > worst:
                    worst, wcol = float(diff.max()), col
            n_t, n_r = int((t.pair_idx == p).sum()), int((r.pair_idx == p).sum())
            rows.append(dict(file=rel, pair_idx=p, cycle=label(m0, p),
                             part="interior" if lo <= p < hi else "boundary",
                             rows=f"{n_t}/{n_r}", max_rel_diff=worst, column=wcol))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.2e}"))
    inner = res[res.part == "interior"]
    rows_ok = (inner.rows.str.split("/").str[0] == inner.rows.str.split("/").str[1]).all()
    print(f"\nInterior pairs: max relative difference {inner.max_rel_diff.max():.2e} "
          f"(scaled by the column's largest magnitude); row counts {'match' if rows_ok else 'DIFFER'}.")
    print("Differences of order 1e-4 or less are CPU-versus-GPU arithmetic; larger ones in "
          "interior pairs mean the chunk does not reproduce the single run.")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="cmd", required=True)
q = sub.add_parser("plan")
q.add_argument("--config", required=True)
q.add_argument("--root", required=True)
q.add_argument("--cfg-dir", required=True)
q.add_argument("--chunk-days", type=int, default=6)
q.add_argument("--test-start")
q.add_argument("--test-end")
q.set_defaults(fn=plan)
for name, fn in (("status", status), ("merge", merge), ("compare", compare)):
    q = sub.add_parser(name)
    q.add_argument("--root", required=True)
    if name == "merge":
        q.add_argument("--out", required=True)
    if name == "compare":
        q.add_argument("--ref", required=True)
    q.set_defaults(fn=fn)
a = p.parse_args()
a.fn(a)

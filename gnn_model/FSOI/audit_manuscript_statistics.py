"""Audit saved FSOI experiments and calculate supplementary uncertainty statistics.

No model inference is performed. Calendar-grid block resampling keeps missing
12-hour slots and resamples the same cycles for all three matched instruments.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


MONTHS = ("jan", "apr", "jul", "oct")
INSTRUMENTS = ("atms", "amsua", "ssmis")
SATELLITES = (*INSTRUMENTS, "ascat", "avhrr", "seviri_asr")


def log_metadata(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    count = re.search(r"Created with (\d+) sequential pairs", text)
    first = re.search(r"\[FSOI Dataset\] First bin: bin(\d{10})", text)
    last = re.search(r"\[FSOI Dataset\] Last bin: bin(\d{10})", text)
    output = re.search(r"\[OUTPUT\]\s+([^\r\n]+)", text)
    failures = dict(re.findall(r"\[ERROR\] Failed to compute FSOI for pair (\d+): ([^\r\n]+)", text))
    unavailable = set(map(int, re.findall(r"No denied instruments present for pair (\d+)", text)))
    return dict(
        path=str(path), n=int(count[1]),
        first=pd.to_datetime(first[1], format="%Y%m%d%H"),
        last=pd.to_datetime(last[1], format="%Y%m%d%H"),
        run=Path(output[1].strip()).name if output else "",
        failures={int(k): v for k, v in failures.items()}, unavailable=unavailable,
    )


def inventory_rows(run: str, meta: dict, frame: pd.DataFrame, intervention: bool) -> list[dict]:
    present = set(frame.pair_idx.astype(int))
    rows = []
    for pair in range(meta["n"]):
        failure = meta["failures"].get(pair, "")
        if pair in present:
            reason = "evaluated"
        elif "out of memory" in failure.lower():
            reason = "cuda_out_of_memory"
        elif "input.x is missing or empty" in failure:
            reason = "required_source_input_empty"
        elif failure:
            reason = "other_computation_failure"
        elif pair in meta["unavailable"]:
            reason = "required_source_endpoint_unavailable"
        else:
            reason = "not_recorded_reason_unresolved"
        prev = meta["first"] + pd.Timedelta(hours=12 * pair)
        rows.append(dict(
            analysis="intervention" if intervention else "seasonal_fsoi", run=run,
            pair_idx=pair, prev_bin="bin" + prev.strftime("%Y%m%d%H"),
            curr_bin="bin" + (prev + pd.Timedelta(hours=12)).strftime("%Y%m%d%H"),
            status=reason, failure_detail=failure, log_file=meta["path"],
        ))
    assert present.issubset(set(range(meta["n"]))), run
    expected = {r["pair_idx"]: r["curr_bin"] for r in rows}
    for row in frame[["pair_idx", "curr_bin"]].drop_duplicates().itertuples():
        assert expected[int(row.pair_idx)] == row.curr_bin, (run, row)
    return rows


def wilson(k: int, n: int) -> tuple[float, float]:
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - radius), min(1.0, center + radius)


def statistic_arrays(x: np.ndarray, y: np.ndarray, jc: np.ndarray) -> dict:
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(jc)
    x, y, jc = [np.where(valid, a, np.nan) for a in (x, y, jc)]
    mx, my = np.nanmean(x, axis=-1), np.nanmean(y, axis=-1)
    dx, dy = x - mx[..., None], y - my[..., None]
    xx = np.nansum(dx * dx, axis=-1)
    yy = np.nansum(dy * dy, axis=-1)
    xy = np.nansum(dx * dy, axis=-1)
    slope = xy / xx
    return dict(
        slope=slope, intercept=my - slope * mx, r2=xy * xy / (xx * yy),
        median_absolute_ratio=np.nanmedian(np.abs(y / x), axis=-1),
        median_relative_change_pct=np.nanmedian(100 * x / jc, axis=-1),
        sign_agreement=np.nanmean(np.where(valid, np.sign(x) == np.sign(y), np.nan), axis=-1),
        replacement_reduces_error=np.nanmean(np.where(valid, x > 0, np.nan), axis=-1),
    )


def matched_uncertainty(frames: dict, metadata: dict, out: Path, n_boot: int, seed: int) -> None:
    grids = {}
    for month in MONTHS:
        n = metadata[f"ose_atms_{month}2025_matched"]["n"]
        grid = np.full((n, 3, 3), np.nan)
        for i, inst in enumerate(INSTRUMENTS):
            df = frames[f"ose_{inst}_{month}2025_matched"]
            valid = df.matched_signal_valid.astype(bool)
            df = df.loc[valid]
            grid[df.pair_idx.to_numpy(dtype=int), i, :] = df[
                ["delta_j_actual", "matched_fsoi", "j_control"]
            ].to_numpy()
        grids[month] = grid

    proportion_rows, regression_rows, sensitivity_rows, acf_rows = [], [], [], []
    for block_days in (3, 5, 7, 10):
        block = block_days * 2
        rng = np.random.default_rng(seed + block)
        draws = []
        for grid in grids.values():
            n = len(grid)
            starts = rng.integers(n, size=(n_boot, int(np.ceil(n / block))))
            idx = ((starts[..., None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
            draws.append(grid[idx])
        boot = np.concatenate(draws, axis=1)
        original = np.concatenate(list(grids.values()), axis=0)
        for inst_idx, inst in [*enumerate(INSTRUMENTS), (None, "pooled")]:
            a = original if inst_idx is None else original[:, inst_idx]
            b = boot if inst_idx is None else boot[:, :, inst_idx]
            a = a.reshape(-1, 3)
            b = b.reshape(n_boot, -1, 3)
            point = statistic_arrays(a[:, 0], a[:, 1], a[:, 2])
            samples = statistic_arrays(b[:, :, 0], b[:, :, 1], b[:, :, 2])
            n = int(np.isfinite(a[:, 0]).sum())
            for metric, val in point.items():
                lo, hi = np.nanpercentile(samples[metric], [2.5, 97.5])
                rec = dict(instrument=inst, n=n, block_days=block_days,
                           n_boot=n_boot, metric=metric, estimate=float(val),
                           ci95_low=lo, ci95_high=hi)
                sensitivity_rows.append(rec)
                if block_days == 5 and metric in ("slope", "intercept", "r2"):
                    regression_rows.append(rec)
                if block_days == 5 and metric in ("sign_agreement", "replacement_reduces_error"):
                    k = int(round(float(val) * n))
                    wlo, whi = wilson(k, n)
                    proportion_rows.append(dict(
                        **rec, successes=k, wilson_ci95_low=wlo, wilson_ci95_high=whi,
                        wilson_assumption="independent Bernoulli trials; descriptive reference only",
                    ))

    for month, grid in grids.items():
        for i, inst in enumerate(INSTRUMENTS):
            x, y, jc = grid[:, i, :].T
            series = dict(delta_j_actual=x, relative_change_pct=100*x/jc,
                          abs_ratio=np.abs(y/x), fsoi=y,
                          sign_agreement=np.where(np.isfinite(x), np.sign(x) == np.sign(y), np.nan))
            for metric, a in series.items():
                for lag in range(1, 21):
                    v = np.isfinite(a[:-lag]) & np.isfinite(a[lag:])
                    left, right = a[:-lag][v], a[lag:][v]
                    corr = np.nan
                    if len(left) >= 3 and np.std(left) > 0 and np.std(right) > 0:
                        corr = float(np.corrcoef(left, right)[0, 1])
                    acf_rows.append(dict(instrument=inst, month=month, metric=metric,
                                         lag_cycles=lag, n_pairs=int(v.sum()), autocorrelation=corr))
    pd.DataFrame(proportion_rows).to_csv(out / "matched_proportion_intervals.csv", index=False)
    pd.DataFrame(regression_rows).to_csv(out / "matched_regression_intervals.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(out / "matched_block_length_sensitivity.csv", index=False)
    pd.DataFrame(acf_rows).to_csv(out / "matched_calendar_autocorrelation.csv", index=False)


def channel_families(root: Path, out: Path) -> None:
    records = []
    for path in sorted(root.glob("*/csv/fsoi_by_channel.csv")):
        target, month = path.parents[1].name.rsplit("_", 1)
        cols = ["instrument", "channel", "pair_idx", "target_variable", "p_hpa"]
        df = pd.read_csv(path, usecols=cols).drop_duplicates()
        df = df[df.instrument.isin(SATELLITES)]
        selectors = {"all": np.ones(len(df), dtype=bool),
                     "wind": df.target_variable.isin(["u_wind", "v_wind"])}
        selectors.update({v: df.target_variable.eq(v) for v in df.target_variable.unique()})
        if df.p_hpa.notna().any():
            selectors.update(lower_troposphere=df.p_hpa.ge(700),
                             middle_troposphere=df.p_hpa.ge(300) & df.p_hpa.lt(700),
                             upper_troposphere=df.p_hpa.lt(300))
        for group, select in selectors.items():
            counts = df.loc[select].groupby(["instrument", "channel"]).pair_idx.nunique()
            for (inst, channel), n in counts[counts >= 20].items():
                records.append(dict(target=target, month=month, target_group=group,
                                    instrument=inst, channel=channel, n_cycles=n))
        print(f"Counted screening hypotheses: {path.parents[1].name}", flush=True)
    counts = pd.DataFrame(records)
    counts.to_csv(out / "channel_hypothesis_inventory.csv", index=False)
    family = counts.groupby(["target", "month", "target_group"]).size().rename("hypotheses_per_direction").reset_index()
    family["directions"] = 2
    family.to_csv(out / "channel_testing_families.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "fsoi_outputs")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()
    out = args.root / "maskfixed_final" / "manuscript_statistics_audit"
    out.mkdir(parents=True, exist_ok=True)
    metadata, frames, inventory, thresholds, exclusions = {}, {}, [], [], []
    for path in sorted((args.root / "maskfixed_final" / "logs").glob("*.out")):
        if path.name.startswith("smoke_"):
            continue
        meta = log_metadata(path)
        metadata[meta["run"]] = meta
    for path in sorted((args.root / "maskfixed_final").glob("ose_*/evaluation/ose_results.csv")):
        run = path.parents[1].name
        df = pd.read_csv(path)
        assert not df.pair_idx.duplicated().any(), run
        meta = metadata[run]
        frames[run] = df
        inventory.extend(inventory_rows(run, meta, df, True))
        finite = np.isfinite(df.matched_fsoi) & np.isfinite(df.delta_j_actual)
        valid = finite & df.matched_fsoi.abs().gt(df.matched_signal_threshold) & df.delta_j_actual.abs().gt(df.matched_signal_threshold)
        assert np.array_equal(valid, df.matched_signal_valid), run
        comp = pd.read_csv(path.with_name("ose_vs_fsoi_comparison.csv"))
        assert np.array_equal(comp.signal_valid, valid), run
        assert np.allclose(comp.signal_threshold, df.matched_signal_threshold), run
        thresholds.append(dict(
            run=run, n=len(df), threshold_min=df.matched_signal_threshold.min(),
            threshold_max=df.matched_signal_threshold.max(), excluded=int((~valid).sum()),
            nonfinite=int((~finite).sum()), control_repeats=int(df.matched_control_repeated.sum()),
            repro_recorded=int(df.matched_control_reproducibility_error.notna().sum()),
            max_repro_error=df.matched_control_reproducibility_error.max(),
            min_abs_delta=df.delta_j_actual.abs().min(), min_abs_fsoi=df.matched_fsoi.abs().min(),
        ))
        for _, row in df.loc[~valid].iterrows():
            exclusions.append(dict(run=run, pair_idx=row.pair_idx, curr_bin=row.curr_bin,
                                   delta_j_actual=row.delta_j_actual, matched_fsoi=row.matched_fsoi,
                                   threshold=row.matched_signal_threshold))
    seasonal = args.root / "seasonal_sentinel_fixed"
    source_counts = []
    for path in sorted(seasonal.glob("*/csv/fsoi_by_instrument.csv")):
        run = path.parents[1].name
        df = pd.read_csv(path, usecols=["pair_idx", "curr_bin", "instrument"])
        logs = list((seasonal / "logs").glob(f"fsoi_{run}_*.out"))
        assert len(logs) == 1, run
        meta = log_metadata(logs[0])
        inventory.extend(inventory_rows(run, meta, df, False))
        for inst, group in df.groupby("instrument"):
            source_counts.append(dict(run=run, instrument=inst, n_cycles=group.pair_idx.nunique()))
    pd.DataFrame(source_counts).to_csv(out / "seasonal_source_counts.csv", index=False)
    inv = pd.DataFrame(inventory)
    inv.to_csv(out / "cycle_inventory.csv", index=False)
    summary = inv.groupby(["analysis", "run", "status"]).size().unstack(fill_value=0)
    summary["requested_pairs"] = summary.sum(axis=1)
    summary.to_csv(out / "cycle_counts.csv")
    pd.DataFrame(thresholds).to_csv(out / "signal_threshold_audit.csv", index=False)
    pd.DataFrame(exclusions).to_csv(out / "signal_excluded_cycles.csv", index=False)
    print("Cycle and threshold audits completed.", flush=True)
    matched_uncertainty(frames, metadata, out, args.n_boot, args.seed)
    print("Matched bootstrap sensitivity and Wilson intervals completed.", flush=True)
    channel_families(seasonal, out)
    (out / "audit_metadata.json").write_text(json.dumps(dict(
        seed=args.seed, n_boot=args.n_boot, block_days=[3, 5, 7, 10],
        confidence_level=0.95, method="percentile circular calendar-block bootstrap within each month",
        missingness="Missing 12-hour slots remain NaN; all instruments share cycle resamples; months never mixed within blocks.",
        pooled="Shared forecast cycles are resampled jointly across instruments.",
        fdr="Hypothesis counts reconstructed only; no new p-values or FDR decisions calculated.",
        interval_scope="Conditional on the observed months, available cases, and checkpoint.",
    ), indent=2), encoding="utf-8")
    print(f"Wrote audit to {out}", flush=True)


if __name__ == "__main__":
    main()

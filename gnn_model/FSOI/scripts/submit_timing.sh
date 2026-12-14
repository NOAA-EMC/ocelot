#!/bin/bash
# Cost measurements for the computational-cost table, on one Ursa H100.
#
# Two short jobs, each with the timing hooks on (FSOI_TIMING_FILE) and 17-point
# path integration on three cycles, valid-only endpoint, everything else as in the
# seasonal run:
#   surface_obs verification, SEVIRI ASR replaced  (the published path cases)
#   radiosonde verification,  ATMS replaced
# Each job also performs the combined attribution of every cycle in its range, so the
# records cover background generation and decoding, the combined per-group
# attribution, both matched endpoints, the forward-only control, and every interior
# path point. 2- and 5-point costs follow from the same records because the endpoint
# gradients are reused at t = 0 and t = 1.
#
# Usage (from gnn_model on Ursa, with the FSOI code that has the timing hooks):
#   bash FSOI/scripts/submit_timing.sh
#   # optional overrides: WALLTIME=08:00:00 EXCLUSIVE=1 ACCOUNT=gpu-emc-ai EXCLUDE_NODES=... SEASONAL=/path/...
# Then, when both jobs finish:
#   python FSOI/summarize_timing.py
set -euo pipefail

GNN_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GNN_MODEL_DIR"

# ---- preflight: right code, right inputs
[[ -f FSOI/fsoi_timing.py ]] || { echo "FSOI/fsoi_timing.py missing; copy it from the local branch." >&2; exit 1; }
grep -q "float32_matmul_precision" FSOI/fsoi_timing.py || { echo "fsoi_timing.py is the old version (no precision fields); copy the updated file." >&2; exit 1; }
grep -q "fsoi_timing.stage" FSOI/fsoi_ose.py || { echo "fsoi_ose.py lacks timing hooks." >&2; exit 1; }
grep -q "fsoi_timing.stage" FSOI/fsoi_inference.py || { echo "fsoi_inference.py lacks timing hooks." >&2; exit 1; }
grep -q "background_endpoint" FSOI/fsoi_inference.py || { echo "fsoi_inference.py lacks forecast.background_endpoint." >&2; exit 1; }

SEASONAL="${SEASONAL:-FSOI/fsoi_outputs/seasonal_inclusion_weighted_final}"
CONFIGS="FSOI/configs/generated/timing"
OUT="${OUT:-FSOI/fsoi_outputs/timing}"
WALLTIME="${WALLTIME:-03:00:00}"   # ~8 cycles at ~7-10 min + 45 interior path points
ACCOUNT="${ACCOUNT:-gpu-emc-ai}"                        # FSOI project (training uses gpu-ai4wp)
EXCLUDE_NODES="${EXCLUDE_NODES:-u22g08,u22g09,u22g10}"  # nodes excluded in the training launcher
EXTRA=()
[[ "${EXCLUSIVE:-0}" == 1 ]] && EXTRA+=(--exclusive)   # whole node: no other jobs sharing CPU/IO during timing
mkdir -p "$CONFIGS" "$OUT/logs"
# Timing needs only a few cycles: per-stage medians are stable after a handful.
# Default: 1-5 July (about 8 cycles), 17-point paths on three of them.
START="${START:-2025-07-01}"
END="${END:-2025-07-05}"
PAIRS="${PAIRS:-2:4:6}"
T17="0:0.0625:0.125:0.1875:0.25:0.3125:0.375:0.4375:0.5:0.5625:0.625:0.6875:0.75:0.8125:0.875:0.9375:1"

for spec in "surface_obs:seviri_asr" "radiosonde:atms"; do
    target="${spec%%:*}"; inst="${spec##*:}"
    name="${target}_${inst}_17pt"
    src="$SEASONAL/${target}_jul2025/logs/fsoi_config_used.yaml"
    [[ -f "$src" ]] || { echo "Missing source config: $src (set SEASONAL=...)" >&2; exit 1; }
    [[ ! -e "$OUT/$name" ]] || { echo "Refusing existing output: $OUT/$name" >&2; exit 1; }
    rm -f "$OUT/${name}_timing.jsonl"          # records are appended; start clean
    cfg="$CONFIGS/$name.yaml"
    python - "$src" "$cfg" <<'EOF'
import sys, yaml
src, dst = sys.argv[1:]
c = yaml.safe_load(open(src))
c['forecast']['background_endpoint'] = 'valid_only'
v = c.setdefault('validation', {})
for flag in ('finite_difference_check', 'directional_derivative_check', 'float64_fd_check'):
    v[flag] = False
v['check_reproducibility'] = True
p = c.setdefault('plots', {})
p['save_scatter_samples'] = False
p['save_combined_grid'] = False
yaml.safe_dump(c, open(dst, 'w'), sort_keys=False)
EOF
    sbatch --job-name="timing_${name}" --time="$WALLTIME" \
        --account="$ACCOUNT" --partition=u1-h100 --qos=gpu \
        --exclude="$EXCLUDE_NODES" \
        --gres=gpu:h100:1 --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=250G "${EXTRA[@]}" \
        --output="$OUT/logs/${name}_%j.out" --error="$OUT/logs/${name}_%j.err" \
        --export=ALL,GNN_MODEL_DIR="$GNN_MODEL_DIR",CONFIG_FILE="$cfg",\
FSOI_OUTPUT_DIR="$OUT/$name",FSOI_START_DATE="$START",FSOI_END_DATE="$END",\
FSOI_TIMING_FILE="$GNN_MODEL_DIR/$OUT/${name}_timing.jsonl",\
OSE_INSTRUMENTS="$inst",OSE_DENIAL_MODE=background_replacement,\
OSE_PATH_INTEGRATION_PAIR_INDICES="$PAIRS",OSE_PATH_INTEGRATION_T_VALUES="$T17" \
        FSOI/scripts/run_fsoi_target_metric.sh
done
echo "Submitted 2 H100 timing jobs; records under $OUT/*_timing.jsonl"
echo "Check:   squeue -u \$USER -n timing_surface_obs_seviri_asr_17pt,timing_radiosonde_atms_17pt"
echo "Then:    python FSOI/summarize_timing.py"

#!/bin/bash
# Sampling sensitivity of the expanded (Horvitz-Thompson) instrument totals.
#
# Capped satellite instruments are replaced only on their sampled rows, so the sample
# defines the reference endpoint and can change gradients and contributions of every
# source, conventional ones included. This reruns one month per verification network
# with independent row samples and with different sampling caps, everything else as
# in the valid-only seasonal run:
#   seed<k>   memory.sampling_seed = k, caps unchanged       (independent samples)
#   cap<f>x   every memory.max_decoder_nodes cap times f, seed 42
# The baseline (seed 42, caps x1) is seasonal_valid_only itself.
#
# Configs come from seasonal_valid_only/<series>/logs/fsoi_config_used.yaml when that
# run has finished, otherwise from the published config with valid_only added.
#
# Usage (from gnn_model of the b224f92 checkout, with the sampling_seed patch applied):
#   bash FSOI/scripts/submit_sampling_sensitivity.sh
#   MONTHS="jan jul" bash FSOI/scripts/submit_sampling_sensitivity.sh   # two seasons
# Then:
#   python FSOI/analyze_sampling_sensitivity.py
set -euo pipefail

GNN_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GNN_MODEL_DIR"
grep -q "sampling_seed=int(mem_config.get('sampling_seed'" FSOI/fsoi_inference.py || {
    echo "fsoi_inference.py lacks memory.sampling_seed; apply the sampling_seed patch first." >&2; exit 1; }
grep -q "channel_validity_features" gnn_model.py && {
    echo "gnn_model.py has channel_validity_features: use feature/fsoi at b224f92." >&2; exit 1; }

PUBLISHED="FSOI/fsoi_outputs/seasonal_inclusion_weighted_final"
VALID="FSOI/fsoi_outputs/seasonal_valid_only"
CONFIGS="FSOI/configs/generated/sampling_sensitivity"
OUT="${OUT:-FSOI/fsoi_outputs/sampling_sensitivity}"
MONTHS="${MONTHS:-jul}"
SEEDS="${SEEDS:-1001 2002 3003}"
CAP_FACTORS="${CAP_FACTORS:-0.5 2}"
WALLTIME="${WALLTIME:-12:00:00}"
mkdir -p "$CONFIGS" "$OUT/logs"

variants=()
for s in $SEEDS; do variants+=("seed${s}"); done
for f in $CAP_FACTORS; do variants+=("cap${f}x"); done

n=0
for target in aircraft radiosonde surface_obs; do
    for month in $MONTHS; do
        series="${target}_${month}2025"
        source_cfg="$VALID/$series/logs/fsoi_config_used.yaml"
        [[ -f "$source_cfg" ]] || source_cfg="$PUBLISHED/$series/logs/fsoi_config_used.yaml"
        [[ -f "$source_cfg" ]] || { echo "Missing config for $series" >&2; exit 1; }
        for variant in "${variants[@]}"; do
            name="${series}_${variant}"
            [[ ! -e "$OUT/$name" ]] || { echo "Refusing existing output: $OUT/$name" >&2; exit 1; }
            cfg="$CONFIGS/$name.yaml"
            dates=$(python - "$source_cfg" "$cfg" "$variant" <<'EOF'
import sys, yaml
src, dst, variant = sys.argv[1:]
c = yaml.safe_load(open(src))
c['forecast']['background_endpoint'] = 'valid_only'
mem = c.setdefault('memory', {})
caps = mem.get('max_decoder_nodes') or {}
assert caps, "source config has no memory.max_decoder_nodes"
if variant.startswith('seed'):
    mem['sampling_seed'] = int(variant[4:])
else:
    f = float(variant[3:-1])
    mem['max_decoder_nodes'] = {k: int(round(v * f)) for k, v in caps.items()}
    mem['sampling_seed'] = 42
v = c.setdefault('validation', {})
for flag in ('finite_difference_check', 'directional_derivative_check', 'float64_fd_check'):
    v[flag] = False                    # not needed for instrument totals; saves time
v['check_reproducibility'] = True      # signal threshold for the closure table
p = c.setdefault('plots', {})
p['save_scatter_samples'] = False
p['save_combined_grid'] = False
yaml.safe_dump(c, open(dst, 'w'), sort_keys=False)
print(c['data']['start_date'], c['data']['end_date'])
EOF
)
            read -r start end <<< "$dates"
            sbatch --job-name="samp_${name}" --time="$WALLTIME" \
                --output="$OUT/logs/${name}_%j.out" --error="$OUT/logs/${name}_%j.err" \
                --export=ALL,GNN_MODEL_DIR="$GNN_MODEL_DIR",CONFIG_FILE="$cfg",\
FSOI_OUTPUT_DIR="$OUT/$name",FSOI_START_DATE="$start",FSOI_END_DATE="$end" \
                FSOI/scripts/run_fsoi_target_metric.sh
            n=$((n + 1))
        done
    done
done
echo "Submitted $n jobs; outputs under $OUT"

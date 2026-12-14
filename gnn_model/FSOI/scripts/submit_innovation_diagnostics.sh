#!/bin/bash
# Background innovation diagnostics (Table S2, Figure 2b) for the 12 seasonal series.
#
# Forward-only runs: each cycle builds the control input and its background, writes
# per-channel innovation statistics over valid entries (validity mask and the
# conventional sentinel), and skips gradients and attribution
# (validation.diagnostics_only). Configs are copied from the seasonal valid-only runs,
# so dates, sampling caps, seed and the frozen verification metric (which decides
# which cycles are scored) are identical.
#
# Usage (from gnn_model, same checkout as the seasonal runs, with the
# fsoi_inference.py diagnostics change applied):
#   bash FSOI/scripts/submit_innovation_diagnostics.sh
# Then:
#   python FSOI/build_innovation_table.py
set -euo pipefail

GNN_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GNN_MODEL_DIR"
grep -q "diagnostics_only" FSOI/fsoi_inference.py || {
    echo "fsoi_inference.py lacks validation.diagnostics_only; apply the diagnostics change." >&2; exit 1; }

SEASONAL="${SEASONAL:-FSOI/fsoi_outputs/seasonal_valid_only}"
CONFIGS="FSOI/configs/generated/innovation_diagnostics"
OUT="${OUT:-FSOI/fsoi_outputs/innovation_diagnostics}"
WALLTIME="${WALLTIME:-04:00:00}"
mkdir -p "$CONFIGS" "$OUT/logs"

for target in aircraft radiosonde surface_obs; do
    for month in jan apr jul oct; do
        name="${target}_${month}2025"
        source_cfg="$SEASONAL/$name/logs/fsoi_config_used.yaml"
        # Before a seasonal job has started, use the config it was submitted with.
        [[ -f "$source_cfg" ]] || source_cfg="FSOI/configs/generated/seasonal_valid_only/$name.yaml"
        [[ -f "$source_cfg" ]] || { echo "Missing config for $name" >&2; exit 1; }
        [[ ! -e "$OUT/$name" ]] || { echo "Refusing existing output: $OUT/$name" >&2; exit 1; }
        cfg="$CONFIGS/$name.yaml"
        dates=$(python - "$source_cfg" "$cfg" <<'EOF'
import sys, yaml
src, dst = sys.argv[1:]
c = yaml.safe_load(open(src))
c['forecast']['background_endpoint'] = 'valid_only'
v = c.setdefault('validation', {})
v['diagnostics_only'] = True
for flag in ('finite_difference_check', 'directional_derivative_check',
             'float64_fd_check', 'check_reproducibility'):
    v[flag] = False
c.setdefault('plots', {}).update(save_combined_grid=False, save_scatter_samples=False)
yaml.safe_dump(c, open(dst, 'w'), sort_keys=False)
print(c['data']['start_date'], c['data']['end_date'])
EOF
)
        read -r start end <<< "$dates"
        sbatch --job-name="innov_${name}" --time="$WALLTIME" \
            --output="$OUT/logs/${name}_%j.out" --error="$OUT/logs/${name}_%j.err" \
            --export=ALL,GNN_MODEL_DIR="$GNN_MODEL_DIR",CONFIG_FILE="$cfg",\
FSOI_OUTPUT_DIR="$OUT/$name",FSOI_START_DATE="$start",FSOI_END_DATE="$end" \
            FSOI/scripts/run_fsoi_target_metric.sh
    done
done
echo "Submitted 12 diagnostics jobs; outputs under $OUT"

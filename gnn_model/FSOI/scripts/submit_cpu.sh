#!/bin/bash
# Run pending FSOI jobs on CPU nodes instead of H100s.
#
# The code needs no change: fsoi_inference.py falls back to CPU when no GPU is visible.
# The sbatch flags below override the GPU #SBATCH lines of run_fsoi_target_metric.sh
# (account, partition, QOS, gres) and take a whole node so PyTorch can use every core.
#
#   test  one short gradient run (the surface July config on the 4-cycle test dates)
#         to measure CPU time per cycle; nothing is cancelled
#   run   for every PENDING valid_* / samp_* job: cancel the GPU job and resubmit the
#         same config, dates and output directory on CPU
#
# Usage (from gnn_model, same checkout and patched fsoi_inference.py as the GPU jobs):
#   CPU_ACCOUNT=<cpu project> bash FSOI/scripts/submit_cpu.sh test
#   CPU_ACCOUNT=<cpu project> WALLTIME=<hh:mm:ss> bash FSOI/scripts/submit_cpu.sh run
#   ONLY='^valid_' ...   restrict "run" to job names matching a regex
#   DRY_RUN=1 ...        print what "run" would do
#   KEEP_GPU=1 ...       leave the GPU job queued too; the first to start runs, the other exits
set -euo pipefail

MODE="${1:?usage: submit_cpu.sh test|run}"
GNN_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GNN_MODEL_DIR"
: "${CPU_ACCOUNT:?Set CPU_ACCOUNT to your CPU allocation (see saccount_params)}"
PARTITION="${PARTITION:-u1-compute}"
QOS="${QOS:-batch}"
WALLTIME="${WALLTIME:-08:00:00}"
ONLY="${ONLY:-.}"
CORES="${CORES:-$(sinfo -p "$PARTITION" -h -o %c 2>/dev/null | tr -d "+" | sort -n | head -1)}"
: "${CORES:?Could not read cores per node of $PARTITION; set CORES}"
grep -q "diagnostics_only" FSOI/fsoi_inference.py || {
    echo "fsoi_inference.py is not the patched version used by the GPU jobs." >&2; exit 1; }

submit_cpu() {  # name cfg out_dir log_dir start end
    local name=$1 cfg=$2 out=$3 logs=$4 start=$5 end=$6
    mkdir -p "$logs"
    sbatch --job-name="$name" --account="$CPU_ACCOUNT" --partition="$PARTITION" \
        --qos="$QOS" --gres=none --exclusive --mem=0 --time="$WALLTIME" \
        --output="$logs/${name#*_}_cpu_%j.out" --error="$logs/${name#*_}_cpu_%j.err" \
        --export=ALL,OMP_NUM_THREADS="$CORES",MKL_NUM_THREADS="$CORES",NUMEXPR_MAX_THREADS="$CORES",PYTHONUNBUFFERED=1,GNN_MODEL_DIR="$GNN_MODEL_DIR",CONFIG_FILE="$cfg",\
FSOI_OUTPUT_DIR="$out",FSOI_START_DATE="$start",FSOI_END_DATE="$end" \
        FSOI/scripts/run_fsoi_target_metric.sh
}
cfg_dates() { python -c 'import sys,yaml; c=yaml.safe_load(open(sys.argv[1])); print(c["data"]["start_date"], c["data"]["end_date"])' "$1"; }

if [[ "$MODE" == test ]]; then
    src=FSOI/configs/generated/seasonal_valid_only/surface_obs_jul2025.yaml
    dates_from=FSOI/configs/generated/innovation_test/surface_jul_test.yaml
    out=FSOI/fsoi_outputs/cpu_timing
    [[ ! -e "$out/run" ]] || { echo "Remove $out/run from a previous test first." >&2; exit 1; }
    mkdir -p FSOI/configs/generated/cpu_timing
    cfg=FSOI/configs/generated/cpu_timing/surface_obs_jul_test.yaml
    python - "$src" "$dates_from" "$cfg" <<'EOF'
import sys, yaml
src, dates_from, dst = sys.argv[1:]
c = yaml.safe_load(open(src))            # full seasonal config: gradients, checks, plots
c['data']['start_date'] = yaml.safe_load(open(dates_from))['data']['start_date']
c['data']['end_date'] = yaml.safe_load(open(dates_from))['data']['end_date']
yaml.safe_dump(c, open(dst, 'w'), sort_keys=False)
EOF
    read -r start end <<< "$(cfg_dates "$cfg")"
    WALLTIME="${WALLTIME_TEST:-04:00:00}" submit_cpu cpu_timing "$cfg" "$out/run" "$out/logs" "$start" "$end"
    echo "Watch: tail -f $out/logs/timing_cpu_*.err   (tqdm shows seconds per cycle)"
    exit 0
fi

[[ "$MODE" == run ]] || { echo "usage: submit_cpu.sh test|run" >&2; exit 1; }
n=0
while IFS='|' read -r jobid name part; do
    [[ "$part" == *h100* ]] || continue          # only GPU jobs; never touch CPU resubmissions
    [[ "$name" =~ $ONLY ]] || continue
    case "$name" in
        valid_*) series=${name#valid_}; cfg=FSOI/configs/generated/seasonal_valid_only/$series.yaml
                 base=FSOI/fsoi_outputs/seasonal_valid_only ;;
        samp_*)  series=${name#samp_};  cfg=FSOI/configs/generated/sampling_sensitivity/$series.yaml
                 base=FSOI/fsoi_outputs/sampling_sensitivity ;;
        *) continue ;;
    esac
    [[ -f "$cfg" ]] || { echo "SKIP $name: missing $cfg" >&2; continue; }
    [[ ! -e "$base/$series" ]] || { echo "SKIP $name: $base/$series already exists" >&2; continue; }
    read -r start end <<< "$(cfg_dates "$cfg")"
    if [[ -n "$(squeue -u "$USER" -h -n "$name" -p "$PARTITION" -o %i)" ]]; then
        echo "SKIP $name: a $PARTITION copy is already queued or running" >&2; continue; fi
    action=cancel; [[ -z "${KEEP_GPU:-}" ]] || action=keep
    echo "$name: $action GPU job $jobid, submit on $PARTITION ($start .. $end)"
    if [[ -z "${DRY_RUN:-}" ]]; then
        # KEEP_GPU=1: both copies queue; the runner refuses an existing output directory,
        # so whichever starts second exits at once without touching the first one's run.
        [[ -n "${KEEP_GPU:-}" ]] || scancel "$jobid"
        submit_cpu "$name" "$cfg" "$base/$series" "$base/logs" "$start" "$end"
    fi
    n=$((n + 1))
done < <(squeue -u "$USER" -h -t PD -o "%i|%j|%P")
echo "${DRY_RUN:+[dry run] }$n jobs moved to CPU"

#!/bin/bash
# Run FSOI months on CPU nodes as date chunks that each fit the 8 h batch QOS.
#
# A full month takes 10-25 h on one CPU node: beyond the batch limit, and 2-day jobs on
# the long QOS wait on its shared CPU-minute cap. Here each month is split into
# chunks of CHUNK_DAYS days that overlap by 2 days. Every cycle is kept from the one
# chunk in which its background, control and verification windows are complete, under
# its full-month pair index, so seeds and the validation schedule are those of the
# single run (details in scripts/fsoi_chunks.py). A chunk that times out loses only
# its own cycles; rerunning "run" resubmits just the missing chunks.
#
#   test            one interior chunk of radiosonde_jul2025 (10-14 July, 8 cycles)
#   compare         compare the test chunk with the completed single run
#   run NAME...     submit missing chunks; NAME is the job name, valid_<series> or
#                   samp_<series>. Pending full-month copies of NAME are cancelled.
#   status NAME...  chunk states
#   merge NAME...   merge the finished chunks into the series directory
#
# Usage (from gnn_model; once: python FSOI/scripts/patch_pair_offset.py):
#   CPU_ACCOUNT=da-cpu bash FSOI/scripts/submit_cpu_chunked.sh test
#   bash FSOI/scripts/submit_cpu_chunked.sh compare
#   CPU_ACCOUNT=da-cpu bash FSOI/scripts/submit_cpu_chunked.sh run valid_radiosonde_oct2025
#   bash FSOI/scripts/submit_cpu_chunked.sh merge valid_radiosonde_oct2025
# Options: CHUNK_DAYS (6: 12 cycles per job), WALLTIME (08:00:00), QOS (batch),
#          PARTITION (u1-compute), KEEP_QUEUED=1 (keep full-month copies), DRY_RUN=1
set -euo pipefail

MODE="${1:?usage: submit_cpu_chunked.sh test|compare|run|status|merge [NAME...]}"; shift
GNN_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GNN_MODEL_DIR"
CHUNKS=FSOI/scripts/fsoi_chunks.py
PARTITION="${PARTITION:-u1-compute}"
QOS="${QOS:-batch}"
WALLTIME="${WALLTIME:-08:00:00}"
CHUNK_DAYS="${CHUNK_DAYS:-6}"
TEST_REF=FSOI/fsoi_outputs/seasonal_valid_only/radiosonde_jul2025
TEST_ROOT=FSOI/fsoi_outputs/chunk_test

need_patch() {
    grep -q "diagnostics_only" FSOI/fsoi_inference.py || {
        echo "fsoi_inference.py is not the patched version used by the GPU jobs." >&2; exit 1; }
    grep -q "pair_index_offset" FSOI/fsoi_inference.py || {
        echo "Run python FSOI/scripts/patch_pair_offset.py first." >&2; exit 1; }
    : "${CPU_ACCOUNT:?Set CPU_ACCOUNT (da-cpu)}"
    CORES="${CORES:-$(sinfo -p "$PARTITION" -h -o %c 2>/dev/null | tr -d "+" | sort -n | head -1)}"
    : "${CORES:?Could not read cores per node of $PARTITION; set CORES}"
}

submit() {  # job_name cfg out_dir log_dir start end walltime
    mkdir -p "$4"
    sbatch --job-name="$1" --account="$CPU_ACCOUNT" --partition="$PARTITION" \
        --qos="$QOS" --gres=none --exclusive --mem=0 --time="$7" \
        --output="$4/${1#*_}_%j.out" --error="$4/${1#*_}_%j.err" \
        --export=ALL,OMP_NUM_THREADS="$CORES",MKL_NUM_THREADS="$CORES",NUMEXPR_MAX_THREADS="$CORES",PYTHONUNBUFFERED=1,GNN_MODEL_DIR="$GNN_MODEL_DIR",CONFIG_FILE="$2",\
FSOI_OUTPUT_DIR="$3",FSOI_START_DATE="$5",FSOI_END_DATE="$6" \
        FSOI/scripts/run_fsoi_target_metric.sh
}

resolve() {  # job name -> series, cfg, base, root
    case "$1" in
        valid_*) series=${1#valid_}; cfg=FSOI/configs/generated/seasonal_valid_only/$series.yaml
                 base=FSOI/fsoi_outputs/seasonal_valid_only ;;
        samp_*)  series=${1#samp_};  cfg=FSOI/configs/generated/sampling_sensitivity/$series.yaml
                 base=FSOI/fsoi_outputs/sampling_sensitivity ;;
        *) echo "Unknown job name $1 (expected valid_<series> or samp_<series>)" >&2; exit 1 ;;
    esac
    [[ -f "$cfg" ]] || { echo "Missing $cfg" >&2; exit 1; }
    root=$base/chunks/$series
}

submit_chunks() {  # job_name root plan_file walltime
    local k start end ccfg n cname out
    while read -r k start end ccfg n; do
        cname=$1_c$k; out=$2/c$k
        if [[ -f "$out/evaluation/innovation_diagnostics.csv" && -f "$out/csv/fsoi_combined_by_instrument.csv" ]]; then
            echo "  c$k $start..$end: complete"; continue; fi
        if [[ -n "$(squeue -u "$USER" -h -n "$cname" -o %i)" ]]; then
            echo "  c$k $start..$end: queued or running"; continue; fi
        if [[ -e "$out" ]]; then
            echo "  c$k: moving incomplete $out aside"
            [[ -n "${DRY_RUN:-}" ]] || mv "$out" "$out.incomplete_$(date +%Y%m%d%H%M%S)"
        fi
        echo "  c$k $start..$end: submit ($n cycles, $4)"
        [[ -n "${DRY_RUN:-}" ]] || submit "$cname" "$ccfg" "$out" "$2/logs" "$start" "$end" "$4"
    done < "$3"
}

case "$MODE" in
test)
    need_patch
    [[ -d "$TEST_REF/csv" ]] || { echo "Missing reference run $TEST_REF" >&2; exit 1; }
    plan=$(mktemp)
    python "$CHUNKS" plan --config FSOI/configs/generated/seasonal_valid_only/radiosonde_jul2025.yaml \
        --root "$TEST_ROOT" --cfg-dir FSOI/configs/generated/chunk_test \
        --test-start 2025-07-10 --test-end 2025-07-14 > "$plan"
    submit_chunks chunktest_radiosonde_jul2025 "$TEST_ROOT" "$plan" "${WALLTIME_TEST:-06:00:00}"
    rm -f "$plan"
    echo "When it finishes: bash FSOI/scripts/submit_cpu_chunked.sh compare" ;;
compare)
    python "$CHUNKS" compare --root "$TEST_ROOT" --ref "$TEST_REF" ;;
run)
    need_patch
    for name in "$@"; do
        resolve "$name"
        if [[ -e "$base/$series" ]]; then echo "SKIP $name: $base/$series exists"; continue; fi
        echo "$name: $CHUNK_DAYS-day chunks under $root"
        while read -r jid state part; do
            if [[ "$state" != PENDING ]]; then
                echo "  NOTE: full-month copy $jid is $state on $part. If it finishes first, merge will" \
                     "refuse to overwrite it; scancel it if you want the chunks instead."
                continue
            fi
            if [[ -z "${KEEP_QUEUED:-}" ]]; then
                echo "  cancel pending full-month job $jid ($part)"
                [[ -n "${DRY_RUN:-}" ]] || scancel "$jid"
            fi
        done < <(squeue -u "$USER" -h -n "$name" -o "%i %T %P")
        plan=$(mktemp)
        python "$CHUNKS" plan --config "$cfg" --root "$root" --cfg-dir "FSOI/configs/generated/chunks/$series" \
            --chunk-days "$CHUNK_DAYS" > "$plan"
        submit_chunks "$name" "$root" "$plan" "$WALLTIME"
        rm -f "$plan"
    done ;;
status)
    for name in "$@"; do
        resolve "$name"; echo "$name:"
        python "$CHUNKS" status --root "$root"
        squeue -u "$USER" -h -o "  %j %i %T %M/%l %R" | grep -F " ${name}_c" || true
    done ;;
merge)
    for name in "$@"; do
        resolve "$name"; echo "$name:"
        python "$CHUNKS" merge --root "$root" --out "$base/$series"
    done ;;
*) echo "usage: submit_cpu_chunked.sh test|compare|run|status|merge [NAME...]" >&2; exit 1 ;;
esac

#!/bin/bash
# Run a list of work units, one training process per GPU.
#
# Usage (from the repo root):  sbatch [resources] scripts/run_units.sh <units file> <claim tag>
#
# Units file: one unit per line, "<experiment name> <only> <index> [experiment flags...]",
#   e.g.  "dueling_dqn tuning 3 --dueling"   (see scripts/units/; '-' as index for select/report).
# The job starts one worker per allocated GPU (worker i uses --gpu i). Each worker walks the
# units file and claims a unit by creating runs/.claims/<claim tag>/<unit> with mkdir, which is
# atomic on the shared filesystem: several jobs submitted with the same units file and claim tag
# share the work, and no unit is ever run twice. Finished runs are skipped by orchestrate itself.
# If a job dies, delete runs/.claims/<claim tag> and resubmit: finished runs are kept.
# The job exits non-zero if any unit failed, so a stage chained with --dependency=afterok stops.
#SBATCH --output=logs/%x-%j.out

UNITS=$1
TAG=$2
[ -f "$UNITS" ] && [ -n "$TAG" ] || { echo "usage: run_units.sh <units file> <claim tag>"; exit 2; }

# project venv: PI account keeps it under /nfs-stor/$USER/zhengxi, own account under /nfs-stor/$USER
for env in "$DQN_ENV" "/nfs-stor/$USER/zhengxi/envs/dqn" "/nfs-stor/$USER/envs/dqn"; do
    [ -n "$env" ] && [ -f "$env/bin/activate" ] && { source "$env/bin/activate"; break; }
done
python -c "import gymnasium, ale_py, torch" || { echo "no working project env found"; exit 2; }
ORCH=${ORCH:-python -m dqn.orchestrate}   # overridable for smoke tests
CLAIMS=runs/.claims/$TAG
mkdir -p "$CLAIMS" logs
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
[ "$NGPU" -ge 1 ] || { echo "no GPU allocated"; exit 2; }
# split the job's CPUs between the GPU workers, so their torch threads don't oversubscribe
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$NGPU} / NGPU > 0 ? ${SLURM_CPUS_PER_TASK:-$NGPU} / NGPU : 1 ))
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID
echo "job $SLURM_JOB_ID on $(hostname): $NGPU GPU(s) (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES), $OMP_NUM_THREADS CPU threads per worker, units $UNITS, claims $CLAIMS"

worker() {
    local gpu=$1 fails=0 line name only index key
    while read -r line <&3; do
        [[ -z "$line" || "$line" == \#* ]] && continue
        key=$(echo "$line" | tr -s ' /' '__')
        mkdir "$CLAIMS/$key" 2>/dev/null || continue   # another worker has it
        read -r name only index rest <<< "$line"
        local idx=(); [ "$index" != "-" ] && idx=(--index "$index")
        echo "[gpu $gpu] $(date +%T) start: $line"
        # shellcheck disable=SC2086
        if $ORCH --gpu "$gpu" --name "$name" --only "$only" "${idx[@]}" $rest \
                >> "logs/$name-$only$index-$SLURM_JOB_ID.log" 2>&1 < /dev/null; then
            echo "[gpu $gpu] $(date +%T) done:  $line"
        else
            echo "[gpu $gpu] $(date +%T) FAILED: $line (see logs/$name-$only$index-$SLURM_JOB_ID.log)"
            fails=$((fails + 1))
        fi
    done 3< "$UNITS"
    return $fails
}

pids=()
for ((g = 0; g < NGPU; g++)); do
    worker "$g" &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "job $SLURM_JOB_ID finished, status $status"
exit $status

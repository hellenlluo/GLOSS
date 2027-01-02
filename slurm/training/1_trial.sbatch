#!/bin/bash
#SBATCH --job-name=gloss-train-trial
#SBATCH --partition=all
#SBATCH --account=seas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Training trial: 1100 iterations, then a second start that must resume from iteration 1000.
# Reports speed, GPU memory and GPU use, to set the limits of 2_full.sbatch.
# Each trial writes to its own folder, so it cannot affect the full run.
#   sbatch slurm/training/1_trial.sbatch

set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:?submit this with sbatch}"
[[ -f scripts/common.sh ]] || fail "submit from the GLOSS repo root (got ${PWD})"

# Ignore leftovers from the submitting shell (sbatch forwards its environment).
unset ${!GLOSS_@} ${!TRAIN_@} ${!DATA_@} ${!EXP_@} ${!WANDB_@} ITERS BATCH_SIZE GPUS SV_SUBDIR EXTRA_ARGS FLOW_SHIFT
unset SOURCE_MODEL_DIR JOB_LOCAL_ROOT GPUS_PER_NODE CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
unset OPENAI_API_KEY    # not needed for training

# Caches and conda envs live in project space; home has only a 16 GB quota.
export PROJECT_DIR=/n/fs/sculpt
export HF_HOME="${PROJECT_DIR}/cache/huggingface"
export TORCH_HOME="${PROJECT_DIR}/cache/torch"
export CONDA_ENVS_DIRS="${PROJECT_DIR}/conda/envs"
export CONDA_PKGS_DIRS="${PROJECT_DIR}/conda/pkgs"
export PYTHONNOUSERSITE=1
mkdir -p "${HF_HOME}" "${TORCH_HOME}"

# Batch shells do not read ~/.bashrc, so put conda on PATH explicitly.
export PATH="/usr/local/anaconda3/2024.02/condabin:${PATH}"
command -v conda >/dev/null || fail "conda not found on $(hostname)"

# Temporary files go to node-local scratch when the node has it.
if mkdir -p "/scratch/${USER}/gloss-${SLURM_JOB_ID}" 2>/dev/null; then
    export TMPDIR="/scratch/${USER}/gloss-${SLURM_JOB_ID}"
    export JOB_LOCAL_ROOT="${TMPDIR}/job" MPLCONFIGDIR="${TMPDIR}/mpl" PYTHONPYCACHEPREFIX="${TMPDIR}/pycache"
fi
BG_PIDS=()
cleanup() {
    (( ${#BG_PIDS[@]} == 0 )) || kill "${BG_PIDS[@]}" 2>/dev/null || true
    [[ "${TMPDIR:-}" != "/scratch/${USER}/gloss-${SLURM_JOB_ID}" ]] || rm -rf "${TMPDIR}"
}
trap cleanup EXIT

echo "job ${SLURM_JOB_ID} on $(hostname), started $(date), TMPDIR=${TMPDIR:-/tmp}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

DATASET=data/interactive/generated/cabbage
shards="$(find "${DATASET}/multi_view/cam0.25-fov0.4-0.8-wds" -maxdepth 1 -name '*.tar' | wc -l)"
(( shards == 2500 )) || fail "expected 2500 shards, found ${shards}"

# The first run downloads the base model (4 GB) and VGG weights into the caches above.
for h in huggingface.co download.pytorch.org; do
    curl -sS -o /dev/null --max-time 20 "https://${h}/" || fail "no internet access from $(hostname) to ${h}"
done

# One GPU: with N GPUs the repo's learning-rate schedule advances N times too fast.
export GPUS=1 BATCH_SIZE=8
export EXTRA_ARGS="--train_num_workers=4"
export PERSISTENT_WEIGHTS_ONLY=1             # numbered checkpoints hold weights only (saves disk)
export WANDB_MODE=offline WANDB_DIR="${PWD}/logs/wandb"
export TQDM_MININTERVAL=60
mkdir -p "${WANDB_DIR}"

export EXP_GROUP=trial EXP_NAME="cabbage_trial_${SLURM_JOB_ID}"
export EXP_PERSISTENT_CHECKPOINT_STEPS=1000  # also test the weights-only checkpoint
RUN="data/interactive/experiments/${EXP_GROUP}/${EXP_NAME}-diffusion"

# Sample GPU memory (MiB) and use (%) every 5 s.
SMI_LOG="logs/gloss-train-trial-${SLURM_JOB_ID}.gpu"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "${SMI_LOG}" &
BG_PIDS+=($!)

LOG1="logs/gloss-train-trial-${SLURM_JOB_ID}.run1"
LOG2="logs/gloss-train-trial-${SLURM_JOB_ID}.run2"
rc=0
echo "===== run 1: train 1100 iterations ====="
ITERS=1100 bash scripts/train.sh "${DATASET}" 2>&1 | tee "${LOG1}" || rc=$?
t1=${SECONDS}
if (( rc == 0 )); then
    echo "===== run 2: resume at 1000, stop at 1200 ====="
    ITERS=1200 bash scripts/train.sh "${DATASET}" 2>&1 | tee "${LOG2}" || rc=$?
fi

echo "===== training trial summary (exit code ${rc}) ====="
echo "runtime: run 1 $(( t1 / 60 )) min, total $(( SECONDS / 60 )) min"
awk -F', *' '{ if ($1 > m) m = $1; if ($1 > 5000) { u += $2; n++ } }
    END { printf "peak GPU memory: %d MiB, average GPU use once loaded: %d%%\n", m, n ? u / n : 0 }' "${SMI_LOG}"
# The last 10 speed readings cover iterations 100-1000, including evaluation and a checkpoint.
{ grep -oE "benchmark_steps_per_sec': [0-9.]+" "${LOG1}" || true; } | tail -10 | awk '
    $2 > 0 { t += 1 / $2; n++ }
    END { if (n) printf "speed: %.2f s per iteration, so 80000 iterations take about %.0f h\n", t / n, 80000 * t / n / 3600
          else print "speed: no readings found" }'
echo "outputs: ${RUN} ($(du -sh "${RUN}" 2>/dev/null | cut -f1))"
ls -lh "${RUN}/checkpts" 2>/dev/null || true
(( rc == 0 )) || fail "training failed; read the messages above"
! grep -q 'NaN detected' "${LOG1}" "${LOG2}" || fail "training stopped because the loss became NaN"
[[ -s "${RUN}/checkpts/chkpt_1000.safetensors" ]] || fail "no weights-only checkpoint was written"
grep -q 'at global iteration 1000' "${LOG2}" || fail "run 2 did not resume from iteration 1000"
echo "resume check passed"
echo "===== training trial complete ====="

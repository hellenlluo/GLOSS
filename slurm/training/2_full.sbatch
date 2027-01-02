#!/bin/bash
#SBATCH --job-name=gloss-train
#SBATCH --partition=all
#SBATCH --account=seas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --dependency=singleton
#
# Full training on the cabbage dataset: 80000 iterations.
# Limits come from trial 4610371: about 25 h expected, 16 GB RAM, about 2 CPU cores, 25 GB GPU memory.
# Resubmitting resumes from the latest checkpoint (saved every 1000 iterations).
# "singleton" stops two copies running at once.
#   sbatch slurm/training/2_full.sbatch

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

export ITERS=80000 EXP_GROUP=gloss EXP_NAME=cabbage
RUN="data/interactive/experiments/${EXP_GROUP}/${EXP_NAME}-diffusion"
CKPTS="${RUN}/checkpts"
LATEST="${CKPTS}/chkpt_latest.ckpt"
BACKUP="${CKPTS}/backup_latest.ckpt"
mkdir -p "${CKPTS}"

# Training overwrites chkpt_latest.ckpt in place, so a job killed mid-write leaves it broken.
# Checkpoints are zip files whose index is written last: a readable index means a finished file.
is_complete() {
    [[ -s "$1" ]] && /usr/local/anaconda3/2024.02/bin/python -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1])' "$1" 2>/dev/null
}

prepare_resume() {
    if is_complete "${LATEST}"; then echo "resuming from ${LATEST}"; return; fi
    if [[ -e "${LATEST}" ]]; then
        echo "WARNING: ${LATEST} is incomplete; moving it aside" >&2
        mv "${LATEST}" "${CKPTS}/incomplete_${SLURM_JOB_ID}_$(date +%s).ckpt"
    fi
    if is_complete "${BACKUP}"; then
        echo "restoring ${BACKUP}"
        cp "${BACKUP}" "${CKPTS}/restore.partial"
        mv "${CKPTS}/restore.partial" "${LATEST}"
    elif compgen -G "${CKPTS}/chkpt_[0-9]*" >/dev/null; then
        fail "numbered checkpoints exist but none can be resumed from; not restarting from zero"
    else
        echo "no checkpoint yet, starting from iteration 0"
    fi
}

# Refresh the backup when it is over 2 h old, and keep it only if the source did not change meanwhile.
backup_once() {
    local m now b=0
    now="$(date +%s)"
    m="$(stat -c %Y "${LATEST}" 2>/dev/null)" || return 0
    [[ ! -e "${BACKUP}" ]] || b="$(stat -c %Y "${BACKUP}")"
    (( now - m >= 60 && m - b > 7200 )) || return 0
    if cp "${LATEST}" "${BACKUP}.partial" && [[ "$(stat -c %Y "${LATEST}")" == "${m}" ]] && is_complete "${BACKUP}.partial"; then
        mv "${BACKUP}.partial" "${BACKUP}"
        echo "backed up the latest checkpoint at $(date)"
    else
        rm -f "${BACKUP}.partial"
    fi
}

prepare_resume
while sleep 120; do backup_once || true; done &
BG_PIDS+=($!)

rc=0
bash scripts/train.sh "${DATASET}" || rc=$?
echo "runtime of this job: $(( SECONDS / 60 )) min"
(( rc == 0 )) || fail "training failed (exit code ${rc}); resubmit to resume once the cause is fixed"
# Training exits with code 0 even when it stops on a NaN loss, so check for the final weights.
FINAL="${CKPTS}/chkpt_${ITERS}.safetensors"
[[ -s "${FINAL}" ]] || fail "training stopped before iteration ${ITERS}; search this log for NaN"
echo "===== training complete ====="
echo "final weights: ${FINAL} ($(du -h "${FINAL}" | cut -f1))"
echo "last evaluation (step,LPIPS; lower is better): $(tail -1 "${RUN}/logs/eval_lpips_loss.csv" 2>/dev/null)"

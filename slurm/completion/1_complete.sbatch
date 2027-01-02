#!/bin/bash
#SBATCH --job-name=gloss-complete
#SBATCH --partition=all
#SBATCH --account=seas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#
# Fill in the whole texture of a mesh from one reference view, for each view listed.
# Finished views are skipped, so resubmitting continues with the rest.
#   sbatch slurm/completion/1_complete.sbatch                      (my_cabbage, held-out views 15 and 108)
#   sbatch slurm/completion/1_complete.sbatch my_cabbage 21 90     (other views)

set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:?submit this with sbatch}"
[[ -f scripts/common.sh ]] || fail "submit from the GLOSS repo root (got ${PWD})"

# Ignore leftovers from the submitting shell (sbatch forwards its environment).
unset ${!GLOSS_@} ${!TRAIN_@} ${!DATA_@} ${!EXP_@} ${!WANDB_@} ITERS BATCH_SIZE GPUS SV_SUBDIR EXTRA_ARGS FLOW_SHIFT
unset SOURCE_MODEL_DIR JOB_LOCAL_ROOT GPUS_PER_NODE CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
unset OPENAI_API_KEY EXPR_DIR NUM_CAMERAS MAX_NUM_CAMERA MAX_ANGLE VIEW_MARGIN SEED

# Caches and conda envs live in project space; home has only a 16 GB quota.
export PROJECT_DIR=/n/fs/sculpt
export HF_HOME="${PROJECT_DIR}/cache/huggingface"
export TORCH_HOME="${PROJECT_DIR}/cache/torch"
export CONDA_ENVS_DIRS="${PROJECT_DIR}/conda/envs"
export CONDA_PKGS_DIRS="${PROJECT_DIR}/conda/pkgs"
export PYTHONNOUSERSITE=1
# PyTorch 2.6 refuses by default to load the camera files that completion itself saves. Allow it:
# the .pt files read here are written by these jobs.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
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

if (( $# == 0 )); then set -- my_cabbage 15 108; fi
(( $# >= 2 )) || fail "usage: sbatch slurm/completion/1_complete.sbatch <mesh> <view> [view ...]"
MESH="$1"; shift
# Without this check a missing model would be looked up on Hugging Face instead.
[[ -s "data/interactive/ckpts/${MESH}/model.safetensors" ]] || fail "no model in data/interactive/ckpts/${MESH}; run scripts/import_generated.sh first"
for v in "$@"; do [[ "${v}" =~ ^[0-9]+$ ]] || fail "view must be a number, got '${v}'"; done
curl -sS -o /dev/null --max-time 20 https://huggingface.co/ || fail "no internet access from $(hostname) to huggingface.co"

SMI_LOG="logs/gloss-complete-${SLURM_JOB_ID}.gpu"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 15 > "${SMI_LOG}" &
BG_PIDS+=($!)

failed=()
for v in "$@"; do
    tag="view$(printf '%04d' "$((10#${v}))")"
    out="expr/completion/${MESH}/${tag}"
    # completion.mp4 is the last file stage 2 writes.
    if compgen -G "${out}/all-fast_*/completion.mp4" >/dev/null; then echo "===== ${tag}: already done, skipping ====="; continue; fi
    echo "===== ${tag}: started $(date) ====="
    t0=${SECONDS}
    if bash scripts/run_completion.sh "${MESH}" "${v}"; then
        echo "===== ${tag}: finished in $(( (SECONDS - t0) / 60 )) min ====="
    else
        echo "===== ${tag}: FAILED after $(( (SECONDS - t0) / 60 )) min =====" >&2
        failed+=("${v}")
    fi
done

echo "peak GPU memory: $(sort -n "${SMI_LOG}" | tail -1) MiB"
find "expr/completion/${MESH}" -path '*all-fast_*' \( -name uv_final.png -o -name '*.mp4' \) 2>/dev/null | sort || true
(( ${#failed[@]} == 0 )) || fail "failed views: ${failed[*]}"
echo "===== completion finished ====="

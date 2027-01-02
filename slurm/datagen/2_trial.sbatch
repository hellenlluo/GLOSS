#!/bin/bash
#SBATCH --job-name=gloss-trial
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
# Step 2: 10 views through all 8 stages, in its own folder (data/interactive/trial/cabbage).
#   sbatch slurm/datagen/2_trial.sbatch      (with OPENAI_API_KEY exported)

set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:?submit this with sbatch}"
[[ -f scripts/common.sh ]] || fail "submit from the GLOSS repo root (got ${PWD})"

# Ignore leftovers from the submitting shell (sbatch forwards its environment).
unset EXPR_TAG MESH_NAME GLOSS_DATA_DIR GLOSS_REPO_ROOT GLOSS_ENV DIFFRENDER_ENV INVSR_ENV
unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH

# Caches and conda envs live in project space; home has only a 16 GB quota.
export PROJECT_DIR=/n/fs/sculpt
export HF_HOME="${PROJECT_DIR}/cache/huggingface"
export TORCH_HOME="${PROJECT_DIR}/cache/torch"
export PIP_CACHE_DIR="${PROJECT_DIR}/cache/pip"
export npm_config_cache="${PROJECT_DIR}/cache/npm"
export CONDA_ENVS_DIRS="${PROJECT_DIR}/conda/envs"
export CONDA_PKGS_DIRS="${PROJECT_DIR}/conda/pkgs"
export PYTHONNOUSERSITE=1
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${npm_config_cache}" "${CONDA_ENVS_DIRS}" "${CONDA_PKGS_DIRS}"

# Batch shells do not read ~/.bashrc, so put conda on PATH explicitly.
export PATH="/usr/local/anaconda3/2024.02/condabin:${PATH}"
command -v conda >/dev/null || fail "conda not found on $(hostname)"

# Temporary files go to node-local scratch when the node has it.
if mkdir -p "/scratch/${USER}/gloss-${SLURM_JOB_ID}" 2>/dev/null; then
    export TMPDIR="/scratch/${USER}/gloss-${SLURM_JOB_ID}"
fi
SMI_PID=
cleanup() {
    [[ -z "${SMI_PID}" ]] || kill "${SMI_PID}" 2>/dev/null || true
    [[ "${TMPDIR:-}" != "/scratch/${USER}/gloss-${SLURM_JOB_ID}" ]] || rm -rf "${TMPDIR}"
}
trap cleanup EXIT

check_hosts() {  # any HTTP response counts as reachable
    local h bad=()
    for h in "$@"; do curl -sS -o /dev/null --max-time 20 "https://${h}/" || bad+=("${h}"); done
    (( ${#bad[@]} == 0 )) || fail "no internet access from $(hostname) to: ${bad[*]}"
}

echo "job ${SLURM_JOB_ID} on $(hostname), started $(date), TMPDIR=${TMPDIR:-/tmp}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

[[ -n "${OPENAI_API_KEY:-}" ]] || fail "OPENAI_API_KEY is not set. Export it in the shell you run sbatch from."
check_hosts api.openai.com huggingface.co

# Free check that the key works and can see the model. The key goes via stdin, not argv.
MODEL=gpt-6.1-terra
code="$(printf 'Authorization: Bearer %s\n' "${OPENAI_API_KEY}" \
    | curl -sS -o /dev/null -w '%{http_code}' --max-time 30 -H @- "https://api.openai.com/v1/models/${MODEL}")" || true
case "${code}" in
    200) echo "OpenAI key accepted, ${MODEL} is available" ;;
    401) fail "OpenAI rejected OPENAI_API_KEY (HTTP 401)" ;;
    404) fail "${MODEL} is not available to this OpenAI key (HTTP 404)" ;;
    *)   echo "WARNING: could not confirm ${MODEL} (HTTP ${code}); continuing" >&2 ;;
esac

# Sample GPU memory every 15 s so the peak can be reported.
SMI_LOG="logs/gloss-trial-${SLURM_JOB_ID}.gpumem"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 15 > "${SMI_LOG}" &
SMI_PID=$!

rc=0
EXPR_TAG=trial bash scripts/generate_data.sh data/interactive/meshes/cabbage --condition_mode debug --num_prompts 10 --vlm_model gpt-6.1-terra --text_model gpt-6.1-terra || rc=$?

OUT=data/interactive/trial/cabbage
WDS="${OUT}/multi_view/cam0.25-fov0.4-0.8-wds"
echo "===== trial summary (exit code ${rc}) ====="
echo "runtime: $(( SECONDS / 60 )) min"
echo "peak GPU memory: $(sort -n "${SMI_LOG}" | tail -1) MiB"
echo "stage finish times:"
find "${OUT}" -maxdepth 4 -name DONE -printf '  %TH:%TM  %P\n' 2>/dev/null | sort || true
shards="$(find "${WDS}" -maxdepth 1 -name '*.tar' 2>/dev/null | wc -l)" || true
echo "shards: ${shards}, $(du -sh "${WDS}" 2>/dev/null | cut -f1)"
(( rc == 0 )) || fail "pipeline failed; the message above names the stage log to read"
(( shards > 0 )) || fail "pipeline finished but wrote no .tar shards"

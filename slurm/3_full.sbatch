#!/bin/bash
#SBATCH --job-name=gloss-full
#SBATCH --partition=all
#SBATCH --account=seas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --dependency=singleton
#
# Step 3: full 500-view dataset. DO NOT SUBMIT until the trial has been reviewed.
# --time, --mem and --cpus-per-task are PLACEHOLDERS to be set from the trial.
# Resubmitting resumes: finished stages are skipped. "singleton" stops two copies running at once.
#   sbatch slurm/3_full.sbatch       (with OPENAI_API_KEY exported)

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

OUT=data/interactive/generated/cabbage
MV="${OUT}/multi_view/cam0.25-fov0.4-0.8"
WDS="${MV}-wds"

# Stage 8 treats a view as finished once its camera files exist, but writes them before rendering.
# After an interruption it would therefore pack a half-rendered view. Move such views aside
# (nothing is deleted) so that they are rendered again.
set_aside_partial_views() {
    local dc view pngs packed t why
    for dc in "${MV}"/view*/datacache; do
        [[ -d "${dc}" ]] || continue
        view="$(basename "$(dirname "${dc}")")"; why=
        if [[ ! -f "${dc}/extrinsics.pt" || ! -f "${dc}/intrinsics.pt" \
           || ! -f "${dc}/archive/extrinsics.pt" || ! -f "${dc}/archive/intrinsics.pt" ]]; then
            why="rendering was interrupted"
        else
            # PNGs are deleted after packing. Fewer PNGs than packed files means the shards are
            # complete and only the deletion was cut short; repacking would shrink the shards.
            pngs="$(find "${dc}" -maxdepth 1 -name '*.png' | wc -l)"
            (( pngs > 0 )) || continue
            packed=0
            for t in "${WDS}/${view}"-*.tar; do
                [[ -f "${t}" ]] || continue
                packed=$(( packed + $(tar -tf "${t}" 2>/dev/null | wc -l || true) ))
            done
            (( pngs < packed )) || continue
            mkdir -p "${MV}/_set_aside/${view}.${SLURM_JOB_ID}"
            find "${dc}" -maxdepth 1 -name '*.png' -exec mv -t "${MV}/_set_aside/${view}.${SLURM_JOB_ID}" {} +
            echo "resume: ${view} was already packed; moved its leftover PNGs aside"
            continue
        fi
        mkdir -p "${MV}/_set_aside"
        mv "${MV}/${view}" "${MV}/_set_aside/${view}.${SLURM_JOB_ID}"
        echo "resume: ${view} will be rendered again (${why})"
    done
}
[[ -f "${MV}/DONE" ]] || set_aside_partial_views

bash scripts/generate_data.sh data/interactive/meshes/cabbage --vlm_model gpt-6.1-terra --text_model gpt-6.1-terra

shards="$(find "${WDS}" -maxdepth 1 -name '*.tar' | wc -l)"
(( shards > 0 )) || fail "pipeline finished but ${WDS} has no .tar shards"
views="$(find "${WDS}" -maxdepth 1 -name '*.tar' -printf '%f\n' | sed 's/-[0-9]*\.tar$//' | sort -u | wc -l)"
echo "===== full run complete ====="
echo "runtime of this job: $(( SECONDS / 60 )) min"
echo "shards: ${shards} covering ${views} views, total size $(du -sh "${WDS}" | cut -f1)"

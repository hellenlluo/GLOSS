#!/bin/bash
#SBATCH --job-name=gloss-setup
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
# Step 1: build the conda envs (compiles Kaolin) and download the example meshes.
# Safe to resubmit: existing envs and downloads are reused.
#   sbatch slurm/datagen/1_setup.sbatch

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

check_hosts github.com huggingface.co pypi.org download.pytorch.org \
    repo.anaconda.com conda.anaconda.org registry.npmjs.org

# Kaolin build: use the node's CUDA 12.4 compiler if present (otherwise setup_env.sh installs
# one), and compile only for the L40 (8.9), the only GPU type on this cluster.
unset CUDA_HOME
if [[ -x /usr/local/cuda-12.4/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.4 PATH="/usr/local/cuda-12.4/bin:${PATH}"
fi
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS="${SLURM_CPUS_PER_TASK}"

bash scripts/setup_env.sh --datagen

# InvSR's requirements.txt leaves bitsandbytes unpinned, and its newest release makes pip replace
# the tested torch 2.4.0. Restore the versions InvSR pins in its environment.yaml.
conda run --no-capture-output -n invsr python -m pip install -q \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 xformers==0.0.27.post2 bitsandbytes==0.44.1 \
    --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
# setup_env.sh only imports xformers, which passes even when it is broken; run it on the GPU
# and load the stage 6 code.
(cd thirdparty/InvSR && PYTHONPATH="${PWD}" conda run --no-capture-output -n invsr python - <<'PY'
import torch, torchvision, xformers.ops as xo
assert torch.__version__.startswith("2.4.0"), torch.__version__
assert torchvision.__version__.startswith("0.19.0"), torchvision.__version__
x = torch.randn(1, 64, 8, 64, device="cuda", dtype=torch.float16)
xo.memory_efficient_attention(x, x, x)
import sampler_invsr
print("invsr check passed: torch", torch.__version__)
PY
) || fail "the invsr environment is still broken"

bash scripts/download_example_data.sh --skip-checkpoints

[[ -f data/interactive/meshes/cabbage/scene.gltf ]] || fail "cabbage mesh missing after download"
echo "setup finished $(date)"

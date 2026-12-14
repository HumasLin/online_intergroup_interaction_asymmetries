#!/bin/bash
#SBATCH --job-name=sociolect-full
#SBATCH --account=comdata
#SBATCH --partition=cpu-g2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=640G
#SBATCH --time=72:00:00
#SBATCH --output=sociolect_full_%j.out
#SBATCH --error=sociolect_full_%j.err

# Submit from the repository root: sbatch run_full_pipeline.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root using sbatch}"
REPO="$PWD"
[[ -f run_pipeline.py && -f environment.yml ]] || { echo "Submit from the replication repository root" >&2; exit 1; }
DATA="${REPLICATION_DATA:-$REPO/data/sociolect_data.parquet}"
OUT="${REPLICATION_OUTPUT:-$REPO/results}"
CORES="${SLURM_CPUS_PER_TASK:?No CPU allocation}"
WORKERS="${H3_WORKERS:-8}"
H2B_CORES=1 # Force one thread for M4a/b, regardless of inherited variables.
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'H3_WORKERS must be a positive integer' >&2; exit 1; }
if (( WORKERS > CORES )); then WORKERS="$CORES"; fi
[[ -f "$DATA" ]] || { echo "Missing $DATA" >&2; exit 1; }
ENV_DIR="${REPLICATION_ENV:-$REPO/.conda}"
if [[ ! -d "$ENV_DIR/conda-meta" || ! -x "$ENV_DIR/bin/python" || ! -x "$ENV_DIR/bin/Rscript" ]]; then
    printf 'Conda environment not found or incomplete: %s\nRepository: %s\nSet REPLICATION_ENV to the absolute path of your existing Conda environment, or create the repository-local environment (see README).\n' "$ENV_DIR" "$REPO" >&2
    exit 1
fi
ENV_DIR="$(cd "$ENV_DIR" && pwd -P)"
printf 'Using Conda environment: %s\n' "$ENV_DIR"
RESUME_ARGS=(--resume)
if [[ "${REPLICATION_RESUME:-1}" == 0 ]]; then RESUME_ARGS=(--no-resume); fi
if [[ "${REPLICATION_RESUME:-1}" == 0 && -e "$OUT" ]] && { [[ ! -d "$OUT" ]] || [[ -n "$(ls -A "$OUT")" ]]; }; then
    echo "REPLICATION_RESUME=0 requires an empty output folder: $OUT" >&2; exit 1
fi
export CONDA_PKGS_DIRS="$REPO/.conda-pkgs"
export CONDA_ENVS_PATH="$REPO/.conda-envs"
export TMPDIR="$REPO/.tmp"
mkdir -p "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" "$TMPDIR"
# Slurm can inherit an active Conda environment from the submission shell.
# Do not reload the module if Conda is already available.
if ! command -v conda >/dev/null 2>&1; then
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
        CONDA_BASE="$("$CONDA_EXE" info --base)"
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    elif [[ -n "${CONDA_PREFIX:-}" ]]; then
        echo "Inherited active Conda environment but cannot find Conda. Deactivate before sbatch." >&2
        exit 1
    else
        module load conda
    fi
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ "${CONDA_PREFIX:-}" != "$ENV_DIR" ]]; then
    conda activate "$ENV_DIR"
fi
# Ensure the requested repository environment supplies the executables.
export PATH="$ENV_DIR/bin:$PATH"
set -u
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
# Use R packages from this environment, not a home-directory startup configuration.
unset R_LIBS R_LIBS_SITE R_HOME RHOME R_ARCH
# Rscript uses RHOME (not R_HOME) to select its underlying R launcher.
# Explicitly bind it to the selected Conda prefix rather than an inherited path.
export RHOME="$ENV_DIR/lib/R"
if [[ ! -x "$RHOME/bin/R" || ! -x "$RHOME/bin/exec/R" ]]; then
    printf 'R installation incomplete at %s; check the original Conda prefix (do not move an installed environment).\n' "$RHOME" >&2
    exit 1
fi
printf 'Rscript: %s\nRHOME: %s\n' "$ENV_DIR/bin/Rscript" "$RHOME"
"$ENV_DIR/bin/Rscript" --verbose --vanilla -e 'cat("R.home():", R.home(), "\n"); stopifnot(identical(normalizePath(R.home()), normalizePath(Sys.getenv("RHOME"))))'
export R_LIBS_USER="$ENV_DIR/lib/R/library"
export R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="$CORES"
# Reject binary incompatibility warnings before expensive model fitting.
"$ENV_DIR/bin/Rscript" --vanilla -e 'withCallingHandlers({library(arrow); library(dplyr); library(glmmTMB); print(sessionInfo())}, warning=function(w) {if (grepl("version inconsistency|version mismatch",conditionMessage(w),ignore.case=TRUE)) stop(conditionMessage(w),call.=FALSE)})'
"$ENV_DIR/bin/python" test_pipeline.py --static-only --data "$DATA"
echo "Job=$SLURM_JOB_ID cores=$CORES h2b_cores=$H2B_CORES h3_workers=$WORKERS data=$DATA output=$OUT"
conda list --explicit
"$ENV_DIR/bin/python" --version
"$ENV_DIR/bin/python" -u run_pipeline.py --data "$DATA" --output "$OUT" --cores "$CORES" --h2b-cores "$H2B_CORES" --h3-workers "$WORKERS" "${RESUME_ARGS[@]}"
"$ENV_DIR/bin/python" -u test_pipeline.py --data "$DATA" --check-results "$OUT"
echo "Full replication completed. Inspect convergence diagnostics and compare estimates against the manuscript: $OUT"

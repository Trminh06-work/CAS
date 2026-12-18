#!/bin/bash

#SBATCH --job-name=HV_score             # exact hypervolume for the archives bash.sh produced
#SBATCH --array=0-539                   # MUST match FAMILY below - see the pairing table
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1               # the hypervolume is single threaded
#SBATCH --partition=Virtual
#SBATCH --mem=8000M
#SBATCH --time=12:00:00                 # time budget
#SBATCH -o logs/%x_%A_%a.out            # logs/ must already exist: SLURM opens these before the
#SBATCH -e logs/%x_%A_%a.err            # script runs, and the job dies silently if it cannot

# The exact hypervolume of ONE task of job.conf - the same (model, problem, n_dim, n_obj, seed,
# solver) bash.sh ran under that index - into its own csv.
#
#   mkdir -p logs                       FIRST: SLURM opens -o/-e before this script runs
#   sbatch --array=0 score.sh           one task, to time it - the --time above is a guess
#   sbatch score.sh                     then the whole array
#   ./score.sh 7                        task 7 here, without SLURM
#
# The tasks write separately, so nothing sees them until they are folded in:
#
#   python benchmark.py --merge
#   python benchmark.py --summary

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
T1=$(date +%s)
mkdir -p logs results/benchmark/hv

if [[ ! -f benchmark.py ]]; then
  echo "benchmark.py is not in $(pwd) - submit from the script/ directory" >&2
  exit 2
fi

CONF="job.conf"
FAMILY="moea"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [[ -z "$TASK_ID" ]]; then
  echo "No task index: submit with sbatch, or pass one as ./score.sh <index>" >&2
  exit 2
fi

module purge
source ~/.bashrc
conda activate jupyter_env

# one task, one core: keep BLAS from spawning threads the scheduler did not give us
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

echo "Task $TASK_ID ($FAMILY) on $(hostname -s) at $(date)"
if [[ "$FAMILY" == "as" ]]; then        # --list is the conf's grid, so it has nothing to say
  echo "Run: $(python run_experiment.py --conf "$CONF" --list | sed -n "$((TASK_ID + 1))p")"
fi

# HV computation on CPU
python benchmark.py --metrics hv --conf "$CONF" --index "$TASK_ID" \
       --family "$FAMILY" --out "results/benchmark/hv"

# GD/IGD on GPU
# Run this command, since score.sh doesn't accept without array
# sbatch --job-name=gd_igd --partition=gpu --gres=gpu:1 --exclude=g48-2gpu-1 \
#        --cpus-per-task=4 --mem=32000M --time=24:00:00 \
#        -o logs/gd.out -e logs/gd.err \
#        --wrap='source ~/.bashrc; conda activate jupyter_env; cd ~/cas/script; \
#                python benchmark.py --metrics gd-igd --out results/benchmark/gd/gd.csv'

# MOEA on CPU
#   python benchmark.py --build
#   python benchmark.py --metrics hv --out results/benchmark/hv/hv_moea.csv

T2=$(date +%s)
echo "Elapsed: $((T2 - T1)) seconds"

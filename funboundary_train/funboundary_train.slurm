#!/bin/bash
#SBATCH -J fb-train
#SBATCH -o logs/train-%j.out
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -p bsudfq
#SBATCH -t 01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load borah-base
module load python/3.9.7
module load gcc/10.2.0
source ~/final/.venv/bin/activate

python run_experiments.py
python make_figures.py

#!/bin/bash
# Batch version of run_tests.sh for a Slurm cluster.
# Submit from the HW4 folder:   sbatch hw4_rerun.sbatch
# Check progress:               squeue -u $USER
# Read the result:              cat hw4-rerun-<jobid>.out
#
# Partition names differ between clusters. Our interactive run used a partition called
# "interactive"; change or remove the line below to match yours (see: sinfo).
#SBATCH --job-name=hw4-rerun
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=hw4-rerun-%j.out

# Load CUDA if your cluster uses environment modules (see: module avail cuda).
module load cuda 2>/dev/null || true

cd "${SLURM_SUBMIT_DIR:-.}"
bash run_tests.sh

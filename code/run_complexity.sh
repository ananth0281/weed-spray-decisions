#!/bin/bash
#SBATCH --job-name=weed_cplx
#SBATCH --partition=cnodes
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=/home/g700901/ananth/weed/code/weed_cplx_%j.log
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load anaconda3-2024
source ~/venvs/weed/bin/activate
cd /home/g700901/ananth/weed/code
python -u complexity.py

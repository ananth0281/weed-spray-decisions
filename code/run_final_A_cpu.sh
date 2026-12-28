#!/bin/bash
#SBATCH --job-name=weedA_cpu
#SBATCH --partition=cnodes
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/g700901/ananth/weed/code/weedA_cpu_%j.log

W=/home/g700901/ananth/weed
module load anaconda3-2024 2>/dev/null
source "$HOME/venvs/weed/bin/activate" || exit 1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$W/code" || exit 1
python -u weed_final.py --data "$W/data" --galore "$W/data_galore" --base "$W/results_v2" --stage3 "$W/results_stage3" --transfer "$W/results_transfer2" --out "$W/results_final_A" --parts A --init "$W/code/resnet34_imagenet_5band.pt" --allow-cpu

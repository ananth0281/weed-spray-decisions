#!/bin/bash
#SBATCH --job-name=weedfinalA
#SBATCH --partition=gnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/g700901/ananth/weed/code/weedfinalA_%j.log

W=/home/g700901/ananth/weed
module load anaconda3-2024 2>/dev/null
source "$HOME/venvs/weed/bin/activate" || exit 1
cd "$W/code" || exit 1
python -u weed_final.py --data "$W/data" --galore "$W/data_galore" --base "$W/results_v2" --stage3 "$W/results_stage3" --transfer "$W/results_transfer2" --out "$W/results_final_A" --parts A --init "$W/code/resnet34_imagenet_5band.pt"

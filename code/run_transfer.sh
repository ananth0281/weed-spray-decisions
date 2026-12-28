#!/bin/bash
#SBATCH --job-name=weedtr
#SBATCH --partition=gnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/g700901/ananth/weed/code/weedtr_%j.log

W=/home/g700901/ananth/weed
module load anaconda3-2024 2>/dev/null
source "$HOME/venvs/weed/bin/activate" || exit 1
cd "$W/code" || exit 1
python -u weed_transfer.py --data "$W/data" --base "$W/results_v2" --out "$W/results_transfer" --init "$W/code/resnet34_imagenet_5band.pt"

#!/bin/bash
#SBATCH --job-name=weedtr2
#SBATCH --partition=gnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/g700901/ananth/weed/code/weedtr2_%j.log

W=/home/g700901/ananth/weed
module load anaconda3-2024 2>/dev/null
source "$HOME/venvs/weed/bin/activate" || exit 1
cd "$W/code" || exit 1
python -u weed_transfer2.py --data "$W/data" --base "$W/results_v2" --out "$W/results_transfer2" --init "$W/code/resnet34_imagenet_5band.pt"

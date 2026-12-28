#!/bin/bash
#SBATCH --job-name=weedopt
#SBATCH --partition=gnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/g700901/ananth/weed/code/weedopt_%j.log

W=/home/g700901/ananth/weed
module load anaconda3-2024 2>/dev/null
source "$HOME/venvs/weed/bin/activate" || exit 1
cd "$W/code" || exit 1
python -u weed_options.py --data "$W/data" --prev "$W/results_transfer2" --out "$W/results_options" --init "$W/code/resnet34_imagenet_5band.pt"

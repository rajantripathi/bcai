#!/bin/bash
#SBATCH -J cbis-effb2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/cbis-effb2-%j.out
#SBATCH -e logs/cbis-effb2-%j.err

source ~/.bashrc
conda activate bcai

# Override defaults here if needed:
# export IMG_SIZE=768
# export EPOCHS=40
# export PATIENCE=8

python scripts/train_efficientnet_b2_v1.py

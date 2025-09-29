#!/bin/bash
#SBATCH -J combined-effb2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/combined-effb2-%j.out
#SBATCH -e logs/combined-effb2-%j.err

source ~/.bashrc
conda activate bcai
python scripts/train_efficientnet_b2_combined.py

#!/bin/bash
#SBATCH -J cbis-v2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/cbis-v2-%j.out
#SBATCH -e logs/cbis-v2-%j.err

source ~/.bashrc
conda activate bcai
python scripts/train_resnet50_v2.py

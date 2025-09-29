#!/bin/bash
#SBATCH -J bcai-vindr
#SBATCH -p gpu
#SBATCH --gres=gpu:1               # or --gres=gpu:A100:1 if your cluster requires type
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH -o logs/vindr-combined-%j.out
#SBATCH -e logs/vindr-combined-%j.err

# ===== setup =====
source ~/.bashrc
conda activate bcai
mkdir -p logs

# (optional) sanity: print GPU & Python env
nvidia-smi || true
python -c "import torch; print('torch.cuda.is_available =', torch.cuda.is_available())"

# ===== run training =====
python scripts/train_efficientnet_b2_v1.py --cfg configs/config_combined.yaml

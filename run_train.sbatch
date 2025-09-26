#!/bin/bash
#SBATCH -J cbis-train
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# ---- env ----
source ~/.bashrc
conda activate bcai

# sanity print so you see the GPU in the log
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY

# ---- training ----
python scripts/train_resnet50.py

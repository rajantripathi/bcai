cat > README.md << 'EOF'
# Breast Cancer AI (CBIS-DDSM) — AUT AI² Lab

End-to-end pipeline for mammography classification:
data prep → training (ResNet/EfficientNet) → evaluation (ROC/PR, calibration, confusion) → Grad-CAM.

**Public-data baseline (patient-level):**
- ROC-AUC ≈ 0.82, PR-AUC ≈ 0.79
- Sensitivity ≈ 52% @ 90% specificity
- Model: EfficientNet-B2 (`models/efficientnet_b2_cbis_v1.pt`)

## Structure
- `scripts/` — training, evaluation assets, grad-cam
- `reports/` — figures (ROC/PR, calibration, confusion), grad-cam overlays
- `models/` — checkpoints (tracked via Git LFS or released assets)
- `run_*.sbatch` — Slurm submit scripts for MAHAR HPC

## Quickstart
```bash
conda env create -f environment.yml
conda activate bcai
python scripts/train_efficientnet_b2_v1.py

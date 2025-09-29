# -*- coding: utf-8 -*-
"""
Export patient-level predictions for combined CBIS+VinDr splits
so we can use eval_refresh.py (confusion @ fixed threshold, reports).

Outputs (under reports/combined_efficientnet_b2/):
  - val_patient_preds.csv   (patient_id, prob, y [, dataset])
  - test_patient_preds.csv  (patient_id, prob, y [, dataset])

Env knobs:
  IMG_SIZE (default 768)
  BATCH    (default 16)
  NUM_WORK (default 8)
  TTA      (default 0; e.g., TTA=4 for simple 4x hflip TTA)
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from tqdm.auto import tqdm

# -------------------- Paths --------------------
ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
SPLITS = ROOT / "data" / "processed" / "splits"
REPORTS = ROOT / "reports" / "combined_efficientnet_b2"
MODEL_DIR = ROOT / "models"
CKPT_PATH = MODEL_DIR / "efficientnet_b2_combined.pt"

REPORTS.mkdir(parents=True, exist_ok=True)

# -------------------- Hyperparams --------------------
IMG_SIZE = int(os.environ.get("IMG_SIZE", 768))
BATCH    = int(os.environ.get("BATCH", 16))
NUM_WORK = int(os.environ.get("NUM_WORK", 8))
USE_TTA  = int(os.environ.get("TTA", 0))  # set TTA=4 for a simple 4x flip TTA

# -------------------- Data I/O --------------------
def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"{name}.csv")
    df["patient_id"] = df["patient_id"].astype(str)
    df["label"] = df["label"].astype(int)
    # Ensure optional columns exist
    for c in ["dataset", "view", "laterality"]:
        if c not in df.columns:
            df[c] = ""
    return df

val_df  = load_split("val")
test_df = load_split("test")

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class DFImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tfm):
        self.df = df.reset_index(drop=True)
        self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.image_path).convert("RGB")
        # 🔧 Return strings explicitly to avoid PyTorch trying to tensor-ize them
        return self.tfm(img), int(r.label), str(r.patient_id), str(r.dataset)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pin_mem = bool(torch.cuda.is_available())

# -------------------- Model (must match training) --------------------
model = torchvision.models.efficientnet_b2(
    weights=torchvision.models.EfficientNet_B2_Weights.IMAGENET1K_V1
)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
state = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(state["model"])
model.to(device).eval()

def make_loader(df: pd.DataFrame):
    return DataLoader(
        DFImageDataset(df, eval_tfms),
        batch_size=BATCH,
        shuffle=False,
        num_workers=NUM_WORK,
        pin_memory=pin_mem
    )

def predict_split(df: pd.DataFrame, split_name: str):
    dl = make_loader(df)
    probs, labels, pids, datasets = [], [], [], []
    with torch.no_grad():
        for x, y, pid, ds in tqdm(dl, desc=f"Predict {split_name}", leave=False):
            x = x.to(device, non_blocking=True)
            if USE_TTA and USE_TTA > 0:
                # Simple TTA: alternate identity/horizontal flip
                p_accum = 0
                for t in range(USE_TTA):
                    x_t = x.flip(-1) if (t % 2) else x
                    logits = model(x_t)
                    p_accum += torch.softmax(logits, dim=1)[:, 1]
                p = (p_accum / USE_TTA).cpu().numpy()
            else:
                logits = model(x)
                p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            probs.append(p)
            labels.append(np.asarray(y))
            pids += list(pid)
            datasets += list(ds)

    prob = np.concatenate(probs)
    y    = np.concatenate(labels)

    # Patient-level aggregate: max prob per patient, label = any positive
    df_img = pd.DataFrame({
        "patient_id": pids,
        "prob": prob,
        "y": y,
        "dataset_img": datasets
    })
    agg = df_img.groupby("patient_id").agg(prob=("prob", "max"), y=("y", "max"))
    # If a patient appears with multiple dataset tags (rare), take the mode
    ds_mode = df_img.groupby("patient_id")["dataset_img"].agg(lambda s: s.value_counts().index[0])

    out = agg.reset_index()
    out["dataset"] = ds_mode.values
    out.to_csv(REPORTS / f"{split_name}_patient_preds.csv", index=False)
    print(f"✓ Wrote {REPORTS / f'{split_name}_patient_preds.csv'} with {len(out)} rows")

if __name__ == "__main__":
    predict_split(val_df,  "val")
    predict_split(test_df, "test")
    print("Done.")

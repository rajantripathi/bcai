"""
EfficientNet-B2 — patient-level training on CBIS-DDSM (stabilized)

Reads:  data/processed/labels.csv  (patient_id,image_path,label)
Does:   patient-level split; AMP; CE loss; warmup->cosine LR;
        gentle augments; per-epoch CSV logging; ROC/PR plots;
        reports patient-level AUC/PR-AUC & Sens@90% Spec.

Outputs:
  models/efficientnet_b2_cbis_v1.pt
  reports/cbis_efficientnet_b2_v1/metrics.json
  reports/cbis_efficientnet_b2_v1/roc_patient.png
  reports/cbis_efficientnet_b2_v1/pr_patient.png
  reports/cbis_efficientnet_b2_v1/epochs.csv
"""

import os, random, json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision
from torchvision import transforms
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# -------------------- Reproducibility --------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# -------------------- Paths --------------------
ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports" / "cbis_efficientnet_b2_v1"
for p in [MODEL_DIR, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

# -------------------- Load Data --------------------
labels = pd.read_csv(PROC / "labels.csv")
assert {"patient_id","image_path","label"} <= set(labels.columns)
labels["patient_id"] = labels["patient_id"].astype(str)
labels["label"] = labels["label"].astype(int)

# -------------------- Patient-level Split --------------------
rng = np.random.RandomState(42)
patients = labels["patient_id"].unique()
rng.shuffle(patients)
n = len(patients)
n_train = int(0.7*n); n_val = int(0.15*n)
train_p = set(patients[:n_train])
val_p   = set(patients[n_train:n_train+n_val])
test_p  = set(patients[n_train+n_val:])

def split(df, ids): return df[df.patient_id.isin(ids)].reset_index(drop=True)

train_df, val_df, test_df = split(labels, train_p), split(labels, val_p), split(labels, test_p)
print(f"Patients: train {len(train_p)}, val {len(val_p)}, test {len(test_p)}")
print(f"Images:   train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")

# -------------------- Dataset & Transforms --------------------
# EfficientNet-B2 was trained on ImageNet stats; keep ImageNet mean/std.
IMG_SIZE = int(os.environ.get("IMG_SIZE", 1024))   # try 768 if VRAM is tight
BATCH    = int(os.environ.get("BATCH", 16))
NUM_WORK = int(os.environ.get("NUM_WORK", 8))

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=5, fill=0),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class DFImageDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df.reset_index(drop=True)
        self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row.image_path).convert("RGB")
        x = self.tfm(img)
        y = torch.tensor(int(row.label), dtype=torch.long)
        return x, y, row.patient_id

# -------------------- Imbalance Handling --------------------
class_counts = train_df.label.value_counts().to_dict()
weights = train_df.label.map({c: 1.0/class_counts[c] for c in class_counts}).values
sampler = WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=len(weights), replacement=True)

train_dl = DataLoader(DFImageDataset(train_df, train_tfms), batch_size=BATCH, sampler=sampler,
                      num_workers=NUM_WORK, pin_memory=True)
val_dl   = DataLoader(DFImageDataset(val_df,   eval_tfms), batch_size=BATCH, shuffle=False,
                      num_workers=NUM_WORK, pin_memory=True)
test_dl  = DataLoader(DFImageDataset(test_df,  eval_tfms), batch_size=BATCH, shuffle=False,
                      num_workers=NUM_WORK, pin_memory=True)

# -------------------- Model --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# EfficientNet-B2 backbone
model = torchvision.models.efficientnet_b2(weights=torchvision.models.EfficientNet_B2_Weights.IMAGENET1K_V1)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 2)
model = model.to(device)

# -------------------- Loss / Optim / Sched --------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
warmup = LinearLR(optimizer, start_factor=0.1, total_iters=3)
cosine = CosineAnnealingLR(optimizer, T_max=20)
scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[3])

scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))

# -------------------- Helpers --------------------
def run_epoch(dl, train=True):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y, _ in tqdm(dl, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
                logits = model(x)
                loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += float(loss) * y.size(0)
        correct  += int((logits.argmax(1) == y).sum())
        total    += y.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def collect_preds(dl):
    model.eval()
    probs, labels, pids = [], [], []
    for x, y, pid in tqdm(dl, leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits, dim=1)[:,1].cpu().numpy()
        probs.append(p); labels.append(y.numpy()); pids += list(pid)
    return np.concatenate(probs), np.concatenate(labels), np.array(pids)

def patient_aggregate(prob, y, pids, method="max"):
    df = pd.DataFrame({"pid":pids,"prob":prob,"y":y})
    if method == "max":
        g = df.groupby("pid").agg(prob=("prob","max"), y=("y","max"))
    else:
        g = df.groupby("pid").agg(prob=("prob","mean"), y=("y","max"))
    return g.prob.values, g.y.values

def sens_at_spec(y_true, y_prob, target_spec=0.90):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    idx = int(np.argmin(np.abs(spec - target_spec)))
    return float(tpr[idx]), float(spec[idx]), float(thr[idx])

# -------------------- Training --------------------
EPOCHS   = int(os.environ.get("EPOCHS", 40))
PATIENCE = int(os.environ.get("PATIENCE", 8))
best_auc, no_improve = -1.0, 0
CKPT = MODEL_DIR / "efficientnet_b2_cbis_v1.pt"

epoch_log_path = REPORTS / "epochs.csv"
if not epoch_log_path.exists():
    epoch_log_path.write_text("epoch,train_loss,train_acc,val_auc\n")

for ep in range(1, EPOCHS+1):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)

    val_prob_img, val_y_img, val_pid = collect_preds(val_dl)
    val_prob_pat, val_y_pat = patient_aggregate(val_prob_img, val_y_img, val_pid, method="max")
    val_auc = roc_auc_score(val_y_pat, val_prob_pat)

    scheduler.step()

    print(f"[{ep:02d}] loss {tr_loss:.4f} acc {tr_acc:.3f} | val AUC {val_auc:.4f}")
    with open(epoch_log_path, "a") as f:
        f.write(f"{ep},{tr_loss:.6f},{tr_acc:.6f},{val_auc:.6f}\n")

    if val_auc > best_auc:
        best_auc, no_improve = val_auc, 0
        torch.save({"model": model.state_dict()}, CKPT)
        print("  ↳ saved:", CKPT)
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print("Early stopping.")
            break

# -------------------- Final Test (patient-level) --------------------
state = torch.load(CKPT, map_location=device)
model.load_state_dict(state["model"])

test_prob_img, test_y_img, test_pid = collect_preds(test_dl)
test_prob_pat, test_y_pat = patient_aggregate(test_prob_img, test_y_img, test_pid, method="max")

test_auc    = roc_auc_score(test_y_pat, test_prob_pat)
test_pr_auc = average_precision_score(test_y_pat, test_prob_pat)
sens, spec, thr = sens_at_spec(test_y_pat, test_prob_pat, target_spec=0.90)

metrics = {
    "test_auc": float(test_auc),
    "test_pr_auc": float(test_pr_auc),
    "sensitivity_at_90_spec": float(sens),
    "specificity_achieved": float(spec),
    "threshold": float(thr),
}
(REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("TEST metrics:", json.dumps(metrics, indent=2))

# -------------------- Plots --------------------
fpr, tpr, _ = roc_curve(test_y_pat, test_prob_pat)
plt.figure(); plt.plot(fpr, tpr); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC (patient-level)"); plt.grid(True); plt.savefig(REPORTS / "roc_patient.png", dpi=160); plt.close()

prec, rec, _ = precision_recall_curve(test_y_pat, test_prob_pat)
plt.figure(); plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("PR (patient-level)"); plt.grid(True); plt.savefig(REPORTS / "pr_patient.png", dpi=160); plt.close()

print(f"Saved metrics & plots to {REPORTS}")

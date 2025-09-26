"""
Generate extra report assets for EfficientNet-B2:
- patient-level probabilities CSV
- calibration curve plot
- confusion matrix at chosen threshold (defaults to metrics.json threshold)
Outputs to: reports/cbis_efficientnet_b2_v1/
"""

import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

# ---- paths ----
ROOT = Path.cwd()
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports" / "cbis_efficientnet_b2_v1"
REPORTS.mkdir(parents=True, exist_ok=True)

# ---- load labels & do same patient split (seed=42) ----
labels = pd.read_csv(PROC / "labels.csv")
labels["patient_id"] = labels["patient_id"].astype(str)
labels["label"] = labels["label"].astype(int)

rng = np.random.RandomState(42)
patients = labels["patient_id"].unique()
rng.shuffle(patients)
n = len(patients)
n_train = int(0.7*n); n_val = int(0.15*n)
train_p = set(patients[:n_train])
val_p   = set(patients[n_train:n_train+n_val])
test_p  = set(patients[n_train+n_val:])

def split(df, pids): return df[df.patient_id.isin(pids)].reset_index(drop=True)
test_df = split(labels, test_p)

# ---- dataloader (eval transforms same as training) ----
IMG_SIZE = int(os.environ.get("IMG_SIZE", 1024))
eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class DFImageDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df.reset_index(drop=True); self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.image_path).convert("RGB")
        return self.tfm(img), int(r.label), r.patient_id, r.image_path

test_dl = DataLoader(DFImageDataset(test_df, eval_tfms), batch_size=16, shuffle=False, num_workers=8, pin_memory=True)

# ---- load model ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.efficientnet_b2(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(in_features, 2)
state = torch.load(MODEL_DIR / "efficientnet_b2_cbis_v1.pt", map_location=device)
model.load_state_dict(state["model"])
model = model.to(device).eval()

# ---- collect per-image preds ----
probs_img, ys_img, pids, paths = [], [], [], []
with torch.no_grad():
    for x, y, pid, pth in test_dl:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits, dim=1)[:,1].detach().cpu().numpy()
        probs_img.append(p); ys_img.append(y.numpy()); pids += list(pid); paths += list(pth)
probs_img = np.concatenate(probs_img); ys_img = np.concatenate(ys_img)

# ---- aggregate to patient-level (MAX) ----
df_img = pd.DataFrame({"patient_id": pids, "prob": probs_img, "y": ys_img, "path": paths})
df_pat = df_img.groupby("patient_id").agg(prob=("prob","max"), y=("y","max")).reset_index()

# save CSVs
df_img.to_csv(REPORTS / "test_image_preds.csv", index=False)
df_pat.to_csv(REPORTS / "test_patient_preds.csv", index=False)

# ---- metrics (reconfirm) ----
auc = roc_auc_score(df_pat["y"].values, df_pat["prob"].values)
pr  = average_precision_score(df_pat["y"].values, df_pat["prob"].values)
print(f"Patient-level AUC={auc:.4f}, PR-AUC={pr:.4f}")

# ---- threshold from metrics.json if present ----
metrics_json = REPORTS / "metrics.json"
if metrics_json.exists():
    m = json.loads(metrics_json.read_text())
    thr = float(m.get("threshold", 0.5))
else:
    thr = 0.5
print("Using threshold:", thr)

# ---- calibration curve ----
prob_true, prob_pred = calibration_curve(df_pat["y"].values, df_pat["prob"].values, n_bins=10, strategy="uniform")
plt.figure()
plt.plot(prob_pred, prob_true, marker='o')
plt.plot([0,1],[0,1],'--')
plt.xlabel("Predicted probability")
plt.ylabel("Observed frequency")
plt.title("Calibration Curve (patient-level)")
plt.grid(True)
plt.savefig(REPORTS / "calibration_curve.png", dpi=160)
plt.close()

# ---- confusion matrix at threshold ---
# ---- confusion matrix at threshold ----
from sklearn.metrics import confusion_matrix

# binarize patient probabilities at the chosen threshold
y_true = df_pat["y"].values.astype(int)
yhat   = (df_pat["prob"].values >= thr).astype(int)

cm = confusion_matrix(y_true, yhat, labels=[0, 1])
# also save numeric values for the report
np.savetxt(REPORTS / "confusion_matrix_thr.csv", cm, fmt="%d", delimiter=",")

# plot with matplotlib only (no seaborn dependency)
plt.figure(figsize=(4.2, 3.8))
plt.imshow(cm, interpolation="nearest")
plt.title(f"Confusion Matrix @ thr={thr:.3f}")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Benign", "Malignant"], rotation=0)
plt.yticks(tick_marks, ["Benign", "Malignant"])
plt.xlabel("Predicted")
plt.ylabel("True")

# annotate counts
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]),
                 ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")

plt.tight_layout()
plt.savefig(REPORTS / "confusion_matrix_thr.png", dpi=160)
plt.close()

print("Saved:", REPORTS / "confusion_matrix_thr.png", "and", REPORTS / "confusion_matrix_thr.csv")

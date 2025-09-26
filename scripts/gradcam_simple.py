"""
Grad-CAM overlays for EfficientNet-B2 without extra libraries.

Run:
  python scripts/gradcam_simple.py
Saves PNGs to: reports/gradcam_samples/
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
import torchvision

# ---------- paths ----------
ROOT = Path.cwd()
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTDIR = ROOT / "reports" / "gradcam_samples"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---------- data: same TEST split ----------
labels = pd.read_csv(PROC / "labels.csv")
labels["patient_id"] = labels["patient_id"].astype(str)
labels["label"] = labels["label"].astype(int)

rng = np.random.RandomState(42)
patients = labels["patient_id"].unique()
rng.shuffle(patients)
n = len(patients); n_train = int(0.7*n); n_val = int(0.15*n)
test_p = set(patients[n_train+n_val:])
test_df = labels[labels.patient_id.isin(test_p)].reset_index(drop=True)

# pick examples
pos = test_df[test_df.label==1]
neg = test_df[test_df.label==0]
pos = pos.sample(min(6, len(pos)), random_state=0) if len(pos) else pos
neg = neg.sample(min(6, len(neg)), random_state=0) if len(neg) else neg
samples = pd.concat([pos,neg]).reset_index(drop=True)
print(f"Selected {len(samples)} samples (pos={len(pos)}, neg={len(neg)})")
if len(samples) == 0:
    raise SystemExit("No samples found in test split.")

# ---------- model ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.efficientnet_b2(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(in_features, 2)
ckpt = MODEL_DIR / "efficientnet_b2_cbis_v1.pt"
state = torch.load(ckpt, map_location=device)
model.load_state_dict(state["model"])
model.to(device).eval()
print(f"Loaded model: {ckpt}")

# last conv
last_conv = None
for m in model.modules():
    if isinstance(m, torch.nn.Conv2d):
        last_conv = m
assert last_conv is not None
print(f"Using conv layer for CAM: {last_conv}")

# hooks
acts, grads = [], []
def fwd_hook(module, inp, out): acts.append(out.detach())
def bwd_hook(module, gin, gout): grads.append(gout[0].detach())
h1 = last_conv.register_forward_hook(fwd_hook)
h2 = last_conv.register_full_backward_hook(bwd_hook)

IMG_SIZE = int(os.environ.get("IMG_SIZE", 1024))
tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def to_float_rgb(img_pil, size=IMG_SIZE):
    arr = np.array(img_pil.resize((size, size))).astype("float32") / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    return arr

def overlay_cam(img_rgb, cam_up, alpha=0.35):
    # cam_up: (H,W) in [0,1], already upsampled to IMG_SIZE
    cam_u8 = (cam_up * 255.0).clip(0,255).astype(np.uint8)
    cam_rgb = np.stack([cam_u8, np.zeros_like(cam_u8), np.zeros_like(cam_u8)], axis=-1)  # red
    out = (alpha*cam_rgb + (1-alpha)*(img_rgb*255)).clip(0,255).astype(np.uint8)
    return out

saved = 0
for i, r in samples.iterrows():
    try:
        img = Image.open(r.image_path).convert("RGB")
        img_rgb = to_float_rgb(img)
        x = tfm(img).unsqueeze(0).to(device)

        acts.clear(); grads.clear()
        x.requires_grad_(True)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0,1].item()
        pred_cls = int(torch.argmax(logits, dim=1).item())

        model.zero_grad(set_to_none=True)
        logits[0, pred_cls].backward()

        A = acts[-1][0]          # [C,H,W] (e.g., 1408x32x32)
        G = grads[-1][0]         # [C,H,W]
        weights = G.mean(dim=(1,2))                 # [C]
        cam = (weights[:, None, None] * A).sum(dim=0)  # [H,W]
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # ---- NEW: upsample cam to image size ----
        cam_t = cam.unsqueeze(0).unsqueeze(0)                           # [1,1,h,w]
        cam_up = F.interpolate(cam_t, size=(IMG_SIZE, IMG_SIZE),
                               mode='bilinear', align_corners=False)[0,0].cpu().numpy()

        overlay = overlay_cam(img_rgb, cam_up, alpha=0.35)
        out_path = OUTDIR / f"{i:02d}_y{r.label}_pred{pred_cls}_prob{prob:.2f}.png"
        Image.fromarray(overlay).save(out_path)
        saved += 1
        print(f"Saved {out_path}")
    except Exception as e:
        print(f"[WARN] Skipped one sample due to error: {e}")

h1.remove(); h2.remove()
print(f"Done. Saved {saved} Grad-CAM PNGs to: {OUTDIR}")

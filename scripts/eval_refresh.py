# -*- coding: utf-8 -*-
"""
Re-generate eval assets at a fixed operating point (threshold τ).
- Loads patient-level predictions CSV (test split)
- Accepts either columns: [patient_id, prob, y]  OR  [patient_id, y_prob, y_true]
- Computes AUC / PR-AUC
- Applies τ to get confusion matrix, per-class report
- Saves metrics + confusion PNG, and per-dataset table if a 'dataset' column exists
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# -------- configure these if you keep a different reports folder --------
REPORT_DIR = Path("reports/combined_efficientnet_b2")
PRED_FILE  = REPORT_DIR / "test_patient_preds.csv"   # patient_id, prob, y   (or y_prob, y_true)
THRESH     = 0.7540770769119263                      # operating point you reported
# -----------------------------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

def load_preds(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Harmonize column names
    colmap = {}
    if "y" in df.columns:         colmap["y"] = "y_true"
    if "prob" in df.columns:      colmap["prob"] = "y_prob"
    if "gt" in df.columns:        colmap["gt"] = "y_true"
    if "pred" in df.columns:      colmap["pred"] = "y_prob"
    if "label" in df.columns and "y_true" not in colmap:
        colmap["label"] = "y_true"
    if "score" in df.columns and "y_prob" not in colmap:
        colmap["score"] = "y_prob"

    df = df.rename(columns=colmap)

    needed = {"patient_id", "y_true", "y_prob"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}. "
                         f"Have: {list(df.columns)}")
    return df

def save_confusion_png(cm: np.ndarray, out_png: Path, title: str):
    fig, ax = plt.subplots(figsize=(4.2,4.2), dpi=160)
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Benign","Malignant"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["Benign","Malignant"])
    vmax = cm.max() if cm.size else 1
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color=("white" if v > vmax/2 else "black"))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

def main():
    preds = load_preds(PRED_FILE)

    # Core metrics (threshold-free)
    auc = roc_auc_score(preds["y_true"], preds["y_prob"])
    pr  = average_precision_score(preds["y_true"], preds["y_prob"])

    # Apply operating point τ
    preds["y_pred"] = (preds["y_prob"] >= THRESH).astype(int)
    cm = confusion_matrix(preds["y_true"], preds["y_pred"], labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp + 1e-9)
    sens = tp / (tp + fn + 1e-9)

    # Save summary at τ
    summary = {
        "test_auc": float(auc),
        "test_pr_auc": float(pr),
        "threshold": float(THRESH),
        "sensitivity_at_thr": float(sens),
        "specificity_at_thr": float(spec),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "n": int(len(preds)),
    }
    (REPORT_DIR / "metrics_at_thr.json").write_text(json.dumps(summary, indent=2))

    # Save per-class precision/recall/F1 at τ
    rep = classification_report(
        preds["y_true"], preds["y_pred"],
        target_names=["Benign","Malignant"], output_dict=True
    )
    pd.DataFrame(rep).to_csv(REPORT_DIR / "cls_report_thr.csv")

    # Save confusion matrix PNG + CSV
    save_confusion_png(cm, REPORT_DIR / "confusion_matrix_thr.png",
                       f"Confusion @ τ={THRESH:.3f}")
    pd.DataFrame(cm, index=["True_Benign","True_Malignant"],
                    columns=["Pred_Benign","Pred_Malignant"])\
      .to_csv(REPORT_DIR / "confusion_matrix_thr.csv")

    # Optional: per-dataset breakdown (if 'dataset' column is present)
    if "dataset" in preds.columns:
        rows = []
        for ds, g in preds.groupby("dataset"):
            a = roc_auc_score(g["y_true"], g["y_prob"])
            p = average_precision_score(g["y_true"], g["y_prob"])
            yhat = (g["y_prob"] >= THRESH).astype(int)
            cm_ds = confusion_matrix(g["y_true"], yhat, labels=[0,1])
            tn, fp, fn, tp = cm_ds.ravel()
            rows.append({
                "dataset": ds,
                "n": int(len(g)),
                "auc": float(a),
                "pr_auc": float(p),
                "sens@τ": float(tp/(tp+fn+1e-9)),
                "spec@τ": float(tn/(tn+fp+1e-9)),
                "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            })
        pd.DataFrame(rows).to_csv(REPORT_DIR / "per_dataset_metrics_at_thr.csv", index=False)

    print("✓ Wrote:",
          REPORT_DIR / "metrics_at_thr.json",
          REPORT_DIR / "confusion_matrix_thr.png",
          REPORT_DIR / "cls_report_thr.csv")
    if (REPORT_DIR / "per_dataset_metrics_at_thr.csv").exists():
        print("✓ Wrote:", REPORT_DIR / "per_dataset_metrics_at_thr.csv")

if __name__ == "__main__":
    main()

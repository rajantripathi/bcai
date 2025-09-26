"""
scripts/build_labels.py

Build a clean labels.csv with columns:
patient_id,image_path,label

* patient_id : original CBIS-DDSM patient ID
* image_path : absolute path to one representative JPEG
* label      : 0 (benign) or 1 (malignant)
"""

from pathlib import Path
import pandas as pd

# --------------------------
# Paths
# --------------------------
ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
RAW  = ROOT / "data" / "raw" / "cbis_ddsm"
CSV  = RAW / "csv"
IMG  = RAW / "jpeg"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# --------------------------
# 1. Load and merge all case CSVs
# --------------------------
def load_case_csv(name):
    df = pd.read_csv(CSV / name)
    df["source_csv"] = name
    return df

dfs = [
    load_case_csv("calc_case_description_train_set.csv"),
    load_case_csv("calc_case_description_test_set.csv"),
    load_case_csv("mass_case_description_train_set.csv"),
    load_case_csv("mass_case_description_test_set.csv"),
]
cases = pd.concat(dfs, ignore_index=True)

# Ensure patient_id is string
cases["patient_id"] = cases["patient_id"].astype(str)

# --------------------------
# 2. Normalize labels
# --------------------------
cases["pathology"] = cases["pathology"].astype(str).str.strip().str.lower()
cases["label"] = (
    cases["pathology"]
    .replace({"benign with callback": "benign"})
    .map({"benign": 0, "malignant": 1})
)

# --------------------------
# 3. Map to JPEG paths
# --------------------------
from pathlib import PurePosixPath

def parse_uids(s: str):
    p = PurePosixPath(str(s))
    parts = p.parts
    if len(parts) >= 3:
        return parts[-3], parts[-2], Path(parts[-1]).stem
    return None, None, None

tmp = cases["image file path"].astype(str).apply(parse_uids)
cases[["StudyUID","SeriesUID","SOP"]] = pd.DataFrame(tmp.tolist(), index=cases.index)

def pick_one_image(series_dir: Path):
    files = sorted(series_dir.glob("*.jpg"))
    if not files:
        files = sorted(series_dir.rglob("*.jpg"))
    return str(files[0]) if files else None

series_dirs = {p.name: p for p in IMG.iterdir() if p.is_dir()}
uid_to_path = {uid: pick_one_image(path) for uid, path in series_dirs.items()}

rate_series = cases["SeriesUID"].astype(str).isin(series_dirs.keys()).mean()
rate_study  = cases["StudyUID"].astype(str).isin(series_dirs.keys()).mean()
uid_col = "SeriesUID" if rate_series >= rate_study else "StudyUID"

# --------------------------
# 4. Final labels dataframe
# --------------------------
df = (
    cases
    .dropna(subset=["label"])
    .assign(uid=cases[uid_col].astype(str))
    .loc[:, ["patient_id", "uid", "label"]]
)

df["image_path"] = df["uid"].map(uid_to_path)
df = df.dropna(subset=["image_path"]).reset_index(drop=True)

# Keep only needed columns and ensure integer labels
labels = df[["patient_id", "image_path", "label"]].drop_duplicates().reset_index(drop=True)
labels["label"] = labels["label"].astype(int)

# --------------------------
# 5. Save to processed folder
# --------------------------
out = PROC / "labels.csv"
labels.to_csv(out, index=False)
print(f"Saved {len(labels)} rows -> {out}")

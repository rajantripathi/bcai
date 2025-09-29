from pathlib import Path
import pandas as pd
import re

ROOT   = Path("data/raw/vindr_mammo")
IMGDIR = ROOT / "png"
ANN    = ROOT / "breast-level_annotations.csv"
OUT    = Path("data/processed/labels_vindr.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

def load_ann(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names
    low = {c.lower(): c for c in df.columns}
    id_col   = low.get("image_id") or low.get("dicom_id") or low.get("sop_instance_uid")
    view_col = low.get("view_position")
    lat_col  = low.get("laterality")
    bir_col  = low.get("breast_birads") or low.get("birads") or low.get("birads_final")
    stu_col  = low.get("study_id") or low.get("patient_id")

    if not id_col or not bir_col:
        raise ValueError(f"Missing id/birads columns. Got: {list(df.columns)}")

    df = df.rename(columns={
        id_col: "img_key",
        bir_col: "birads",
        **({view_col: "view"} if view_col else {}),
        **({lat_col: "laterality"} if lat_col else {}),
        **({stu_col: "patient_id"} if stu_col else {}),
    })
    df["img_key"] = df["img_key"].astype(str).str.replace(r"\.(dcm|png)$","",regex=True)
    return df

def parse_birads(x):
    # handles "BI-RADS 2", "2", 2
    if pd.isna(x): return None
    if isinstance(x, (int, float)): 
        try: return int(x)
        except: return None
    m = re.search(r"(\d+)", str(x))
    return int(m.group(1)) if m else None

def birads_to_label(b):
    if b in (1, 2): return 0
    if b and b >= 4: return 1
    return None  # drop BI-RADS 3 or unknown

def index_pngs(root: Path):
    return {p.stem: p for p in root.rglob("*.png")}

def main():
    if not IMGDIR.exists():
        raise SystemExit(f"PNG folder not found: {IMGDIR}")
    ann = load_ann(ANN)
    ann["birads_num"] = ann["birads"].apply(parse_birads)

    png_map = index_pngs(IMGDIR)

    rows, miss, dropped = [], 0, 0
    for _, r in ann.iterrows():
        b = birads_to_label(r["birads_num"])
        if b is None:
            dropped += 1
            continue
        key = str(r["img_key"])
        p = png_map.get(key)
        if p is None:
            miss += 1
            continue
        pid  = r.get("patient_id") if pd.notna(r.get("patient_id")) else key
        view = str(r.get("view","")).upper()
        lat  = str(r.get("laterality","")).upper()
        rows.append([pid, str(p.resolve()), b, view, lat, "vindr_mammo"])

    out = pd.DataFrame(rows, columns=["patient_id","image_path","label","view","laterality","dataset"])
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} with {len(out)} rows")
    print("Dropped BI-RADS=3/unknown:", dropped)
    print("No matching PNG for annotation rows:", miss)

if __name__ == "__main__":
    main()

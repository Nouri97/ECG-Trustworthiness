"""Compare regenerated feature tables with those used in the paper.
Usage: python check_features.py <folder_with_paper_csvs> <folder_with_regenerated_csvs>"""
import sys, numpy as np, pandas as pd
ok = True
for name in ("ptbxl_v2_features.csv", "cpsc2018_v2_features.csv"):
    a, b = (pd.read_csv(f"{d}/{name}").sort_values("ecg_id").reset_index(drop=True) for d in sys.argv[1:3])
    if a.shape != b.shape or list(a.columns) != list(b.columns) or not (a.ecg_id == b.ecg_id).all():
        print(name, "DIFFERENT shape, columns or records:", a.shape, b.shape); ok = False; continue
    bad = {}
    for c in a.columns:
        if a[c].dtype.kind in "fi" and b[c].dtype.kind in "fi":
            same = np.isclose(a[c], b[c], rtol=1e-6, atol=1e-8, equal_nan=True)
        else:
            same = (a[c].astype(object).fillna("").astype(str) == b[c].astype(object).fillna("").astype(str)).values
        if not same.all():
            bad[c] = int((~same).sum())
    print(name, len(a), "records:", "MATCH" if not bad else f"DIFFERENCES {bad}"); ok &= not bad
sys.exit(0 if ok else 1)

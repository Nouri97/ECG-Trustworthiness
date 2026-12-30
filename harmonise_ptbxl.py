"""Outcome-harmonisation sensitivity: relabel PTB-XL 'normal' records that carry AF/flutter/PAC/PVC statements.
Usage: python harmonise_ptbxl.py ptbxl_database.csv ptbxl_v2_features.csv cpsc2018_v2_features.csv out_dir
Then:  DATA_DIR=out_dir OUT_DIR=results_harmonised python Ecg_Shift_Trust_Pipeline.py
"""
import ast, os, shutil, sys
import pandas as pd
db_path, ptb_path, cps_path, out = sys.argv[1:5]
CODES = {"AFIB", "AFLT", "PAC", "PVC"}
db = pd.read_csv(db_path, usecols=["ecg_id", "scp_codes"])
flag = set(db.ecg_id[db.scp_codes.map(lambda v: bool(CODES & set(ast.literal_eval(v))))])
ptb = pd.read_csv(ptb_path)
change = ptb.ecg_id.isin(flag) & (ptb.label == 0)
print("normal records relabelled abnormal:", int(change.sum()), "of", int((ptb.label == 0).sum()))
print(ptb[change].groupby("strat_fold").size())
ptb.loc[change, "label"] = 1
os.makedirs(out, exist_ok=True)
ptb.to_csv(os.path.join(out, "ptbxl_v2_features.csv"), index=False)
shutil.copy(cps_path, os.path.join(out, "cpsc2018_v2_features.csv"))

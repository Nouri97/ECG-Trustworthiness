# -*- coding: utf-8 -*-
"""
Article 4 (v2) - Trustworthiness of compact ECG classifiers under dataset shift:
calibration, label-shift adaptation, selective prediction, conformal prediction,
subgroup / pathology evaluation, decision-curve and cost-sensitivity analysis.

Inputs : ptbxl_v2_features.csv, cpsc2018_v2_features.csv  (15 morphological features)
Outputs: results/ (figures, LaTeX tables, macros.tex, results.json, environment.json)

Google Colab:
    from google.colab import drive; drive.mount('/content/drive')
    %env DATA_DIR=/content/drive/MyDrive/ecg
    !pip -q install lightgbm
    %run article4_pipeline_v2.py
Env vars: N_BOOT (2000), N_SEEDS (10), N_SPLITS (200), N_SWEEP (20), REFIT=1 to ignore the cache.
Model predictions are cached in results/cache/ (delete the folder to retrain everything).
"""
# %% 0. Setup --------------------------------------------------------------
import os, sys, json, platform, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import sklearn, lightgbm as lgb
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, brier_score_loss, recall_score

warnings.filterwarnings("ignore")
T0 = time.time()
def tick(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)
SEED = 42
DATA_DIR = os.environ.get("DATA_DIR", ".")
OUT = os.environ.get("OUT_DIR", "results")
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
N_SEEDS = int(os.environ.get("N_SEEDS", 10))
N_SPLITS = int(os.environ.get("N_SPLITS", 200))
N_SWEEP = int(os.environ.get("N_SWEEP", 20))
ALPHA = 0.10
COV_LEVELS = [1.0, 0.9, 0.8, 0.7, 0.5]
COST_RATIOS = [2, 5, 10, 20]            # FN cost / FP cost
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

FEATS = ["RMS_energy", "Kurtosis", "Skewness", "ZeroCrossRate", "R_amplitude_mV", "Q_depth_mV", "S_depth_mV",
         "QRS_duration_ms", "ST_level_mV", "ST_slope_mV_per_s", "T_amplitude_mV", "T_asymmetry",
         "J_to_Tpeak_ms", "RR_median_ms", "RR_cv"]
R, M = {}, {}
DIG = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def mac(name, val, fmt="{:.3f}"):
    """Register a LaTeX macro (digits in names are spelled out: LaTeX macro names are letters only)."""
    name = "".join(DIG[int(c)] if c.isdigit() else c for c in name)
    M[name] = val if isinstance(val, str) else fmt.format(val)


def w(fname, txt):
    open(os.path.join(OUT, fname), "w", encoding="utf-8").write(txt)


f3 = lambda x: f"{x:.3f}"
ci3 = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
ci1 = lambda v, lo, hi: f"{v*100:.1f} [{lo*100:.1f}, {hi*100:.1f}]"


tick("end of previous; start: 1. Statistical helpers ------------")
# %% 1. Statistical helpers ------------------------------------------------
def sigmoid(z): return 1 / (1 + np.exp(-z))
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def logit_fit(y, z, slope=True, init=None, iters=30):
    """Newton-Raphson logistic fit. slope=False: only an intercept with the slope fixed at 1 (CITL)."""
    if slope:
        X = np.column_stack([np.ones_like(z), z]); beta = np.array([0., 1.]) if init is None else init.copy(); off = 0.
    else:
        X = np.ones((len(z), 1)); beta = np.zeros(1) if init is None else init.copy(); off = z
    for _ in range(iters):
        q = sigmoid(X @ beta + off); W = q * (1 - q) + 1e-12
        step = np.linalg.solve((X * W[:, None]).T @ X + 1e-9 * np.eye(len(beta)), X.T @ (y - q))
        beta = beta + step
        if np.abs(step).max() < 1e-8: break
    return beta


def calib_params(y, p, init=None):
    z = logit(p)
    a = logit_fit(y, z, False, None if init is None else init[:1], 8 if init is not None else 30)[0]
    b = logit_fit(y, z, True, None if init is None else init[1:], 8 if init is not None else 30)
    return a, b[1], np.array([a, b[0], b[1]])


def ece_abn(y, p, B=15, adaptive=False):
    """Calibration error of P(abnormal): equal-width (default) or equal-mass bins."""
    if adaptive:
        chunks = np.array_split(np.argsort(p), B)
        return sum(len(c) * abs(y[c].mean() - p[c].mean()) for c in chunks if len(c)) / len(y)
    idx = np.minimum((p * B).astype(int), B - 1)
    sp = np.bincount(idx, weights=p, minlength=B); sy = np.bincount(idx, weights=y, minlength=B)
    return np.abs(sy - sp).sum() / len(y)


def ece_top(y, p, B=15):
    conf = np.maximum(p, 1 - p); acc = ((p > .5).astype(int) == y).astype(float)
    idx = np.minimum(((conf - .5) / .5 * B).astype(int), B - 1)
    sc = np.bincount(idx, weights=conf, minlength=B); sa = np.bincount(idx, weights=acc, minlength=B)
    return np.abs(sa - sc).sum() / len(y)


def brier_decomp(y, p, B=15):
    idx = np.minimum((p * B).astype(int), B - 1); n = np.bincount(idx, minlength=B).astype(float)
    sp = np.bincount(idx, weights=p, minlength=B); sy = np.bincount(idx, weights=y, minlength=B)
    m = n > 0; pk, ok, ob = sp[m] / n[m], sy[m] / n[m], y.mean()
    rel = (n[m] * (pk - ok) ** 2).sum() / len(y); res = (n[m] * (ok - ob) ** 2).sum() / len(y)
    return rel, res, ob * (1 - ob)


def metrics(y, p, thr=.5):
    pred = (p > thr).astype(int); a, s, _ = calib_params(y, p); rel, res, unc = brier_decomp(y, p)
    return dict(F1=f1_score(y, pred), AUC=roc_auc_score(y, p), Recall=recall_score(y, pred),
                Spec=recall_score(1 - y, 1 - pred), Brier=brier_score_loss(y, p), ECE=ece_abn(y, p),
                ECEad=ece_abn(y, p, adaptive=True), ECEtop=ece_top(y, p), CITL=a, Slope=s,
                REL=rel, RES=res, UNC=unc, MeanP=float(p.mean()), Prev=float(y.mean()))


def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_ci(fn, n, B=None, seed=SEED):
    """Percentile bootstrap; fn(index_array) -> scalar or vector. Returns (lo, hi) arrays."""
    B = B or N_BOOT; r = np.random.default_rng(seed); out = []
    for _ in range(B):
        try: out.append(np.atleast_1d(fn(r.integers(0, n, n))))
        except Exception: pass
    lo, hi = np.nanpercentile(np.array(out, float), [2.5, 97.5], axis=0)
    return lo, hi


def rc_curve(y, p, score=None):
    conf = np.maximum(p, 1 - p) if score is None else score
    err = ((p > .5).astype(int) != y).astype(float)
    o = np.argsort(-conf, kind="stable"); cum = np.cumsum(err[o]) / np.arange(1, len(y) + 1)
    return np.arange(1, len(y) + 1) / len(y), cum


def aurc(y, p, score=None): return rc_curve(y, p, score)[1].mean()


def sel_metrics(y, p, accept):
    if accept.sum() < 20: return dict(cov=accept.mean(), acc=np.nan, F1=np.nan)
    pr = (p[accept] > .5).astype(int)
    return dict(cov=accept.mean(), acc=(pr == y[accept]).mean(), F1=f1_score(y[accept], pr))


tick("end of previous; start: 2. Data ---------------------------")
# %% 2. Data ----------------------------------------------------------------
ptb = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_v2_features.csv"))
cps = pd.read_csv(os.path.join(DATA_DIR, "cpsc2018_v2_features.csv"))
R["n_raw"] = {"ptbxl": len(ptb), "cpsc": len(cps)}
ptb = ptb.dropna(subset=FEATS).reset_index(drop=True); cps = cps.dropna(subset=FEATS).reset_index(drop=True)
R["n_used"] = {"ptbxl": len(ptb), "cpsc": len(cps)}
for d in (ptb, cps):
    d["valid_ratio"] = d["n_beats"] / d["n_peaks"].clip(lower=1)
    d["polarity_inverted"] = d["polarity_inverted"].astype(float); d["qc_t_at_edge"] = d["qc_t_at_edge"].astype(float)

tr, cal, te, ext = ptb[ptb.strat_fold <= 8], ptb[ptb.strat_fold == 9], ptb[ptb.strat_fold == 10], cps
Xtr, ytr = tr[FEATS].values, tr.label.values
sets = {"cal": cal, "test": te, "ext": ext}
yc, yt, ye = cal.label.values, te.label.values, ext.label.values
Y = {"cal": yc, "test": yt, "ext": ye}
SET_NAME = {"test": "PTB-XL", "ext": "CPSC"}
KT = {"test": "Int", "ext": "Ext"}
mac("NPtbUsed", len(ptb), "{:,}"); mac("NCpscUsed", len(cps), "{:,}"); mac("NTrain", len(tr), "{:,}")
mac("NCal", len(cal), "{:,}"); mac("NTest", len(te), "{:,}")
mac("NPtbDrop", R["n_raw"]["ptbxl"] - len(ptb), "{:d}"); mac("NCpscDrop", R["n_raw"]["cpsc"] - len(cps), "{:d}")
mac("PrevPtb", ptb.label.mean() * 100, "{:.1f}"); mac("PrevCpsc", cps.label.mean() * 100, "{:.1f}")
mac("PrevCal", yc.mean() * 100, "{:.1f}"); mac("PrevTest", yt.mean() * 100, "{:.1f}")
mac("PolInvPtb", ptb.polarity_inverted.mean() * 100, "{:.1f}"); mac("PolInvCpsc", cps.polarity_inverted.mean() * 100, "{:.1f}")
mac("EdgePtb", ptb.qc_t_at_edge.mean() * 100, "{:.1f}"); mac("EdgeCpsc", cps.qc_t_at_edge.mean() * 100, "{:.1f}")

# dataset characteristics table
age = ptb.age.where(ptb.age <= 120)
q1, q2, q3 = age.quantile([.25, .5, .75])
nab = lambda d: int(d.label.sum())
L = ["\\begin{tabular}{lcc}", "\\toprule", "Characteristic & PTB-XL & CPSC-2018 \\\\", "\\midrule",
     f"Records in feature file / used & {R['n_raw']['ptbxl']:,} / {len(ptb):,} & {R['n_raw']['cpsc']:,} / {len(cps):,} \\\\",
     f"Distinct patients & {ptb.patient_id.nunique():,} & not available \\\\",
     f"Abnormal records (\\%) & {nab(ptb):,} ({ptb.label.mean()*100:.1f}) & {nab(cps):,} ({cps.label.mean()*100:.1f}) \\\\",
     f"Age, median [IQR] (years) & {q2:.0f} [{q1:.0f}--{q3:.0f}] & not available \\\\",
     f"Female (\\%) & {(ptb.sex==1).mean()*100:.1f} & not available \\\\",
     "Recording duration & 10 s & 6--60 s (dataset documentation) \\\\",
     f"Detected R peaks per record, median & {ptb.n_peaks.median():.0f} & {cps.n_peaks.median():.0f} \\\\",
     f"Median RR interval, median (ms) & {ptb.RR_median_ms.median():.0f} & {cps.RR_median_ms.median():.0f} \\\\",
     f"Polarity-inverted records (\\%) & {ptb.polarity_inverted.mean()*100:.1f} & {cps.polarity_inverted.mean()*100:.1f} \\\\",
     "Origin & single-centre cohort, Germany & multi-centre, China \\\\",
     "Acquisition device & not in feature files & not in feature files \\\\",
     "\\bottomrule", "\\end{tabular}"]
w("tab_datasets.tex", "\n".join(L))

tick("end of previous; start: 3. Models, with prediction cache --")
# %% 3. Models, with prediction cache ----------------------------------------
w_pos = (ytr == 0).sum() / (ytr == 1).sum()
LGB_PARAMS = dict(n_estimators=500, learning_rate=.05, num_leaves=31, max_depth=6, subsample=.8, subsample_freq=1,
                  colsample_bytree=.8, scale_pos_weight=w_pos, verbose=-1)
models = {"LightGBM": lgb.LGBMClassifier(**LGB_PARAMS, random_state=SEED),
          "GradBoost": GradientBoostingClassifier(n_estimators=500, learning_rate=.05, max_depth=6, subsample=.8, random_state=SEED),
          "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))}
cf = os.path.join(CACHE, "preds.npz")
if os.path.exists(cf) and not os.environ.get("REFIT"):
    z = np.load(cf); P = {m: {k: z[f"{m}|{k}"] for k in sets} for m in models}
    assert len(P["LightGBM"]["ext"]) == len(ext), "cache does not match data: delete results/cache"
    print("loaded cached predictions")
else:
    P = {}
    for name, mdl in models.items():
        if name == "GradBoost": mdl.fit(Xtr, ytr, sample_weight=np.where(ytr == 1, w_pos, 1.0))
        else: mdl.fit(Xtr, ytr)
        P[name] = {k: mdl.predict_proba(d[FEATS].values)[:, 1] for k, d in sets.items()}; print("fitted", name)
    np.savez(cf, **{f"{m}|{k}": v for m, d in P.items() for k, v in d.items()})
H = "LightGBM"

tick("end of previous; start: 4. Calibration and recalibration --")
# %% 4. Calibration and recalibration -----------------------------------------
def fit_platt(pc, yc_):
    """Platt scaling: logistic regression of y on logit(p) (free intercept and slope)."""
    _, _, beta = calib_params(yc_, pc); a, b = beta[1], beta[2]; return lambda p: sigmoid(a + b * logit(p))
def fit_iso(pc, yc_):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(pc, yc_); return lambda p: iso.predict(p)
def adapt(p_cal, pi_s, pi_t):
    a = p_cal * pi_t / pi_s; b = (1 - p_cal) * (1 - pi_t) / (1 - pi_s); return a / (a + b)
def saerens_em(p_cal, pi_s, iters=200):
    pi_t = pi_s
    for _ in range(iters):
        q = adapt(p_cal, pi_s, pi_t); new = q.mean()
        if abs(new - pi_t) < 1e-9: break
        pi_t = new
    return q, pi_t
def bbse_prior(pc_raw, yc_, p_tgt_raw, thr=.5):
    """Black-box shift estimation (Lipton et al. 2018) with a hard-label confusion matrix on the source."""
    ys = (pc_raw > thr).astype(int); C = np.array([[np.mean((ys == i) & (yc_ == j)) for j in (0, 1)] for i in (0, 1)])
    mu = np.array([np.mean(p_tgt_raw <= thr), np.mean(p_tgt_raw > thr)])
    wv = np.clip(np.linalg.solve(C, mu), 0, None); pi_s = np.array([1 - yc_.mean(), yc_.mean()]); qv = wv * pi_s
    return qv[1] / qv.sum()

PR, R["calibration"] = {}, {}
for name in models:
    pc = P[name]["cal"]; platt, iso = fit_platt(pc, yc), fit_iso(pc, yc); pi_src = yc.mean()
    v = {"Raw": {k: P[name][k] for k in ("test", "ext")}, "Platt": {k: platt(P[name][k]) for k in ("test", "ext")},
         "Isotonic": {k: iso(P[name][k]) for k in ("test", "ext")}}
    q, pi_hat = saerens_em(platt(P[name]["ext"]), pi_src)
    v["Platt+EM"] = {"test": platt(P[name]["test"]), "ext": q}
    PR[name] = v
    R["calibration"][name] = {var: {k: metrics(Y[k], v[var][k]) for k in ("test", "ext")} for var in v}
    R["calibration"][name]["pi_hat_ext"] = float(pi_hat)

# headline model: bootstrap CIs for the calibration table
VARS = ["Raw", "Platt", "Isotonic", "Platt+EM"]
CALCI = {}
for var in VARS:
    for k in ("test", "ext"):
        y, p = Y[k], PR[H][var][k]; a0, s0, init = calib_params(y, p)
        lo, hi = boot_ci(lambda i: [ece_abn(y[i], p[i]), ece_abn(y[i], p[i], adaptive=True),
                                    *calib_params(y[i], p[i], init)[:2], brier_score_loss(y[i], p[i])], len(y))
        CALCI[(var, k)] = (lo, hi)
R["calibration_ci"] = {f"{v}|{k}": {"lo": CALCI[(v, k)][0].tolist(), "hi": CALCI[(v, k)][1].tolist()} for v, k in CALCI}
tag = {"Raw": "Raw", "Platt": "Platt", "Isotonic": "Iso", "Platt+EM": "Em"}
for var in VARS:
    for k in ("test", "ext"):
        m = R["calibration"][H][var][k]; kt = KT[k]; lo, hi = CALCI[(var, k)]
        mac(f"Ece{tag[var]}{kt}", m["ECE"]); mac(f"EceLo{tag[var]}{kt}", lo[0]); mac(f"EceHi{tag[var]}{kt}", hi[0])
        mac(f"EceAd{tag[var]}{kt}", m["ECEad"]); mac(f"EceTop{tag[var]}{kt}", m["ECEtop"])
        mac(f"Brier{tag[var]}{kt}", m["Brier"]); mac(f"Rel{tag[var]}{kt}", m["REL"], "{:.4f}")
        mac(f"Citl{tag[var]}{kt}", m["CITL"], "{:+.2f}"); mac(f"CitlLo{tag[var]}{kt}", lo[2], "{:+.2f}"); mac(f"CitlHi{tag[var]}{kt}", hi[2], "{:+.2f}")
        mac(f"Slope{tag[var]}{kt}", m["Slope"], "{:.2f}"); mac(f"SlopeLo{tag[var]}{kt}", lo[3], "{:.2f}"); mac(f"SlopeHi{tag[var]}{kt}", hi[3], "{:.2f}")
for k in ("test", "ext"):
    m = R["calibration"][H]["Raw"][k]; kt = KT[k]
    for key in ("F1", "AUC", "Recall", "Spec"): mac(f"Raw{key}{kt}", m[key])
    mac(f"MeanP{kt}", m["MeanP"]); mac(f"Prev{kt}", m["Prev"]); mac(f"Unc{kt}", m["UNC"], "{:.4f}")
mac("EmRecallExt", R["calibration"][H]["Platt+EM"]["ext"]["Recall"]); mac("EmSpecExt", R["calibration"][H]["Platt+EM"]["ext"]["Spec"])
auc_ci = boot_ci(lambda i: roc_auc_score(ye[i], P[H]["ext"][i]), len(ye)); mac("AucLoExt", auc_ci[0][0]); mac("AucHiExt", auc_ci[1][0])
auc_ci = boot_ci(lambda i: roc_auc_score(yt[i], P[H]["test"][i]), len(yt)); mac("AucLoInt", auc_ci[0][0]); mac("AucHiInt", auc_ci[1][0])

# few-shot target recalibration, compared on IDENTICAL held-out records (95 %)
fs = []
platt_h = fit_platt(P[H]["cal"], yc)
for s_ in range(30):
    r = np.random.default_rng(s_); idx = r.permutation(len(ye)); k5 = int(.05 * len(ye)); a_, b_ = idx[:k5], idx[k5:]
    f = fit_platt(P[H]["ext"][a_], ye[a_]); qh, _ = saerens_em(platt_h(P[H]["ext"][b_]), yc.mean())
    fs.append([ece_abn(ye[b_], P[H]["ext"][b_]), ece_abn(ye[b_], platt_h(P[H]["ext"][b_])),
               ece_abn(ye[b_], qh), ece_abn(ye[b_], f(P[H]["ext"][b_]))])
fs = np.array(fs); R["fewshot"] = {"raw": fs[:, 0].mean(), "platt": fs[:, 1].mean(), "em": fs[:, 2].mean(), "fs": fs[:, 3].mean(), "fs_sd": fs[:, 3].std()}
mac("EceHeldRaw", fs[:, 0].mean()); mac("EceHeldPlatt", fs[:, 1].mean()); mac("EceHeldEm", fs[:, 2].mean())
mac("EceHeldFew", fs[:, 3].mean()); mac("EceHeldFewSd", fs[:, 3].std())

tick("end of previous; start: 5. Is the label-shift assumption pl")
# %% 5. Is the label-shift assumption plausible? ------------------------------
pc_raw, pe_raw = P[H]["cal"], P[H]["ext"]; platt_e = fit_platt(pc_raw, yc); pi_src = yc.mean()
_, pi_em = saerens_em(platt_e(pe_raw), pi_src); pi_bb = bbse_prior(pc_raw, yc, pe_raw)
true_pi = ye.mean(); r_ = np.random.default_rng(SEED); em_b, bb_b = [], []
for _ in range(N_BOOT):
    i = r_.integers(0, len(ye), len(ye)); em_b.append(saerens_em(platt_e(pe_raw[i]), pi_src)[1]); bb_b.append(bbse_prior(pc_raw, yc, pe_raw[i]))
em_ci, bb_ci = np.percentile(em_b, [2.5, 97.5]), np.percentile(bb_b, [2.5, 97.5])
R["prior_est"] = dict(true=true_pi, em=pi_em, em_ci=em_ci.tolist(), bbse=pi_bb, bbse_ci=bb_ci.tolist())
for nm, v_, c_ in (("Em", pi_em, em_ci), ("Bbse", pi_bb, bb_ci)):
    mac(f"Pi{nm}", v_ * 100, "{:.1f}"); mac(f"Pi{nm}Lo", c_[0] * 100, "{:.1f}"); mac(f"Pi{nm}Hi", c_[1] * 100, "{:.1f}")
    mac(f"Pi{nm}Err", abs(v_ - true_pi) * 100, "{:.1f}")
# EM vs BBSE vs oracle adaptation on the full external set
adapt_ext = {"Platt+EM": adapt(platt_e(pe_raw), pi_src, pi_em), "Platt+BBSE": adapt(platt_e(pe_raw), pi_src, pi_bb),
             "Platt+oracle": adapt(platt_e(pe_raw), pi_src, true_pi)}
for nm, q in adapt_ext.items():
    t = {"Platt+EM": "Em", "Platt+BBSE": "Bbse", "Platt+oracle": "Orc"}[nm]
    mac(f"EceAdapt{t}", ece_abn(ye, q)); mac(f"BrierAdapt{t}", brier_score_loss(ye, q))
R["adapt_ext"] = {nm: dict(ECE=ece_abn(ye, q), Brier=brier_score_loss(ye, q)) for nm, q in adapt_ext.items()}

# class-conditional shift: can a classifier tell the two datasets apart within each class?
def domain_auc(Xa, Xb):
    X = np.vstack([Xa, Xb]); d = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=.1, num_leaves=15, random_state=SEED, verbose=-1)
    pr = cross_val_predict(clf, X, d, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    return roc_auc_score(d, pr)
src_eval = pd.concat([cal, te]); R["domain_auc"] = {}
R["domain_auc"]["all"] = domain_auc(src_eval[FEATS].values, ext[FEATS].values)
for c_, nm in ((0, "Normal"), (1, "Abnormal")):
    R["domain_auc"][nm] = domain_auc(src_eval[src_eval.label == c_][FEATS].values, ext[ext.label == c_][FEATS].values)
mac("DomAucAll", R["domain_auc"]["all"]); mac("DomAucNor", R["domain_auc"]["Normal"]); mac("DomAucAbn", R["domain_auc"]["Abnormal"])
smd = {}
for c_ in (0, 1):
    a_, b_ = src_eval[src_eval.label == c_][FEATS], ext[ext.label == c_][FEATS]
    smd[c_] = ((b_.mean() - a_.mean()) / np.sqrt((a_.var() + b_.var()) / 2)).values
L = ["\\begin{tabular}{lcc}", "\\toprule", "Feature & SMD, normal records & SMD, abnormal records \\\\", "\\midrule"]
for j, f_ in enumerate(FEATS): L.append(f"{f_.replace('_', ' ')} & {smd[0][j]:+.2f} & {smd[1][j]:+.2f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_smd.tex", "\n".join(L))
mac("SmdMaxNor", np.abs(smd[0]).max(), "{:.2f}"); mac("SmdMaxAbn", np.abs(smd[1]).max(), "{:.2f}")
mac("SmdLargeNor", int((np.abs(smd[0]) > .5).sum()), "{:d}"); mac("SmdLargeAbn", int((np.abs(smd[1]) > .5).sum()), "{:d}")

# prevalence sweep: subsample CPSC to a range of abnormal prevalences
def subsample_prev(rng, y, target):
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]; cur = len(i1) / len(y)
    if target <= cur: n1, n0 = int(round(len(i0) * target / (1 - target))), len(i0)
    else: n0, n1 = int(round(len(i1) * (1 - target) / target)), len(i1)
    return np.r_[rng.choice(i0, n0, replace=False), rng.choice(i1, n1, replace=False)]
GRID = [.30, .40, .50, round(float(yc.mean()), 3), .70, .80, round(float(true_pi), 3), .90, .95]
sweep = []
for tgt in GRID:
    for rep in range(N_SWEEP):
        rg = np.random.default_rng(1000 * rep + int(tgt * 1000)); i = subsample_prev(rg, ye, tgt) if abs(tgt - true_pi) > 1e-3 else np.arange(len(ye))
        y_, pr_ = ye[i], pe_raw[i]; pp = platt_e(pr_); _, pe = saerens_em(pp, pi_src); pb = bbse_prior(pc_raw, yc, pr_); pt = y_.mean()
        sweep.append(dict(target=tgt, true=pt, em=pe, bbse=pb, ece_raw=ece_abn(y_, pr_), ece_platt=ece_abn(y_, pp),
                          ece_em=ece_abn(y_, adapt(pp, pi_src, pe)), ece_bbse=ece_abn(y_, adapt(pp, pi_src, pb)),
                          ece_orc=ece_abn(y_, adapt(pp, pi_src, pt))))
SW = pd.DataFrame(sweep); SWM = SW.groupby("target").mean().reset_index(); SWS = SW.groupby("target").std().reset_index()
R["sweep"] = SWM.to_dict("records")
mt = SWM[np.isclose(SWM.target, round(float(yc.mean()), 3))].iloc[0]
mac("SweepEceRawMatch", mt.ece_raw); mac("SweepEceEmMatch", mt.ece_em); mac("SweepEceOrcMatch", mt.ece_orc); mac("SweepEcePlattMatch", mt.ece_platt)
mac("SweepShare", (R["calibration"][H]["Raw"]["ext"]["ECE"] - mt.ece_raw) / (R["calibration"][H]["Raw"]["ext"]["ECE"] - R["calibration"][H]["Raw"]["test"]["ECE"]) * 100, "{:.0f}")
mac("NSweepReps", N_SWEEP, "{:d}")
mac("SweepErrEm", (SW.em - SW.true).abs().mean() * 100, "{:.1f}"); mac("SweepErrBbse", (SW.bbse - SW.true).abs().mean() * 100, "{:.1f}")
mac("SweepEceRawMax", SWM.ece_raw.max()); mac("SweepEceEmMax", SWM.ece_em.max()); mac("SweepEceOrcMax", SWM.ece_orc.max())
L = ["\\begin{tabular}{lcccccc}", "\\toprule", "Abnormal prevalence & Raw & Platt & Platt+EM & Platt+BBSE & Platt+oracle & $\\hat\\pi_{EM}$ / $\\hat\\pi_{BBSE}$ \\\\", "\\midrule"]
for _, r in SWM.iterrows():
    L.append(f"{r.target*100:.1f}\\% & {r.ece_raw:.3f} & {r.ece_platt:.3f} & {r.ece_em:.3f} & {r.ece_bbse:.3f} & {r.ece_orc:.3f} & {r.em*100:.1f} / {r.bbse*100:.1f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_priorsweep.tex", "\n".join(L).replace("Platt+EM", "Platt$+$EM").replace("Platt+BBSE", "Platt$+$BBSE").replace("Platt+oracle", "Platt$+$oracle"))

tick("end of previous; start: 6. Selective prediction -----------")
# %% 6. Selective prediction -----------------------------------------------
def qc_matrix(d, p):
    return np.column_stack([logit(np.maximum(p, 1 - p)), d.valid_ratio.values, d.polarity_inverted.values, d.qc_t_at_edge.values, d.RR_cv.values])
R["selective"], SC = {}, {}
for name in models:
    pcal = P[name]["cal"]; ecal = ((pcal > .5).astype(int) != yc).astype(int)
    det = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(qc_matrix(cal, pcal), ecal)
    conf_thr = np.quantile(np.maximum(pcal, 1 - pcal), 0.2); det_thr = np.quantile(-det.predict_proba(qc_matrix(cal, pcal))[:, 1], 0.2)
    res = {}
    for k, d in (("test", te), ("ext", ext)):
        p, y = P[name][k], Y[k]; err = ((p > .5).astype(int) != y); conf = np.maximum(p, 1 - p); qs = -det.predict_proba(qc_matrix(d, p))[:, 1]
        o = {"err_rate": err.mean(), "AURC_conf": aurc(y, p, conf), "AURC_qc": aurc(y, p, qs), "AURC_rand": err.mean(),
             "ErrAUC_conf": roc_auc_score(err, 1 - conf), "ErrAUC_qc": roc_auc_score(err, -qs)}
        o["dAURC"] = o["AURC_conf"] - o["AURC_qc"]
        if name == H:
            o["dAURC_ci"] = np.concatenate(boot_ci(lambda i: aurc(y[i], p[i], conf[i]) - aurc(y[i], p[i], qs[i]), len(y))).tolist()
            corr = ~err
            o["acc80_ci"] = np.concatenate(boot_ci(lambda i: corr[i][conf[i] >= np.quantile(conf[i], .2)].mean(), len(y))).tolist()
        o["byCov_conf"] = {c: sel_metrics(y, p, conf >= np.quantile(conf, 1 - c)) for c in COV_LEVELS}
        o["byCov_qc"] = {c: sel_metrics(y, p, qs >= np.quantile(qs, 1 - c)) for c in COV_LEVELS}
        o["fixed_thr_conf"] = sel_metrics(y, p, conf >= conf_thr); o["fixed_thr_qc"] = sel_metrics(y, p, qs >= det_thr)
        res[k] = o; SC[(name, k)] = (conf, qs)
    res["det_coef"] = dict(zip(["logit_conf", "valid_ratio", "polarity_inverted", "t_at_edge", "RR_cv"], det[-1].coef_[0].round(3).tolist()))
    R["selective"][name] = res
s = R["selective"][H]
mac("DetCoefConf", abs(s["det_coef"]["logit_conf"]), "{:.2f}"); mac("DetCoefQcMax", max(abs(v) for k_, v in s["det_coef"].items() if k_ != "logit_conf"), "{:.2f}")
for k in ("test", "ext"):
    kt = KT[k]
    mac(f"ErrRate{kt}", s[k]["err_rate"] * 100, "{:.1f}"); mac(f"Acc{kt}", (1 - s[k]["err_rate"]) * 100, "{:.1f}")
    mac(f"AurcConf{kt}", s[k]["AURC_conf"]); mac(f"AurcQc{kt}", s[k]["AURC_qc"]); mac(f"AurcRand{kt}", s[k]["AURC_rand"])
    mac(f"DAurc{kt}", s[k]["dAURC"], "{:+.4f}"); mac(f"DAurcLo{kt}", s[k]["dAURC_ci"][0], "{:+.4f}"); mac(f"DAurcHi{kt}", s[k]["dAURC_ci"][1], "{:+.4f}")
    mac(f"ErrAucConf{kt}", s[k]["ErrAUC_conf"]); mac(f"ErrAucQc{kt}", s[k]["ErrAUC_qc"])
    for c in (0.9, 0.8, 0.5):
        ci_ = int(c * 100); mac(f"SelAccConf{ci_}{kt}", s[k]["byCov_conf"][c]["acc"] * 100, "{:.1f}"); mac(f"SelAccQc{ci_}{kt}", s[k]["byCov_qc"][c]["acc"] * 100, "{:.1f}")
    mac(f"SelAccLo{kt}", s[k]["acc80_ci"][0] * 100, "{:.1f}"); mac(f"SelAccHi{kt}", s[k]["acc80_ci"][1] * 100, "{:.1f}")
    mac(f"FixedCov{kt}", s[k]["fixed_thr_conf"]["cov"] * 100, "{:.1f}"); mac(f"FixedAcc{kt}", s[k]["fixed_thr_conf"]["acc"] * 100, "{:.1f}")
    mac(f"FixedCovQc{kt}", s[k]["fixed_thr_qc"]["cov"] * 100, "{:.1f}"); mac(f"FixedAccQc{kt}", s[k]["fixed_thr_qc"]["acc"] * 100, "{:.1f}")
    nacc = int(round(s[k]["fixed_thr_conf"]["cov"] * len(Y[k]))); kacc = int(round(s[k]["fixed_thr_conf"]["acc"] * nacc)); lo_, hi_ = wilson(kacc, nacc)
    mac(f"FixedAccLo{kt}", lo_ * 100, "{:.1f}"); mac(f"FixedAccHi{kt}", hi_ * 100, "{:.1f}")

tick("end of previous; start: 7. Conformal prediction -----------")
# %% 7. Conformal prediction ---------------------------------------------------
def q_of(sc, alpha):
    n = len(sc); return np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
def conformal_sets(p_cal, y_cal, p_new, alpha, mondrian=False):
    sc = np.where(y_cal == 1, 1 - p_cal, p_cal)
    q = [q_of(sc[y_cal == 0], alpha), q_of(sc[y_cal == 1], alpha)] if mondrian else [q_of(sc, alpha)] * 2
    return np.column_stack([p_new <= q[0], (1 - p_new) <= q[1]])
def weighted_sets(p_cal, y_cal, w_cal, p_new, w_new, alpha):
    sc = np.where(y_cal == 1, 1 - p_cal, p_cal); o = np.argsort(sc); s_, ww = sc[o], w_cal[o]; cw = np.cumsum(ww)
    idx = np.searchsorted(cw, (1 - alpha) * (ww.sum() + w_new), side="left")
    q = np.where(idx < len(s_), s_[np.minimum(idx, len(s_) - 1)], np.inf)
    return np.column_stack([p_new <= q, (1 - p_new) <= q])
def conf_report(S, y):
    cov = S[np.arange(len(y)), y]; single = S.sum(1) == 1; both = S.sum(1) == 2; pred1 = S[:, 1].astype(int)
    return dict(coverage=cov.mean(), cov_normal=cov[y == 0].mean(), cov_abn=cov[y == 1].mean(), singleton=single.mean(), both=both.mean(),
                empty=(S.sum(1) == 0).mean(), size=S.sum(1).mean(), acc_single=(pred1[single] == y[single]).mean() if single.any() else np.nan)

R["conformal"] = {}
for name in models:
    R["conformal"][name] = {}
    for mond in (False, True):
        key = "Mondrian" if mond else "Marginal"; R["conformal"][name][key] = {}
        for k in ("test", "ext"): R["conformal"][name][key][k] = conf_report(conformal_sets(P[name]["cal"], yc, P[name][k], ALPHA, mond), Y[k])
pcal, platt_c = P[H]["cal"], fit_platt(P[H]["cal"], yc)
REP = {}                                  # repeated-split distributions (LightGBM)
for mond in (False, True):
    for k in ("test", "ext"):
        out = []
        for r_i in range(N_SPLITS):
            rg = np.random.default_rng(r_i); idx = rg.choice(len(cal), int(.8 * len(cal)), replace=False)
            out.append(conf_report(conformal_sets(pcal[idx], yc[idx], P[H][k], ALPHA, mond), Y[k]))
        REP[("Mondrian" if mond else "Marginal", k)] = pd.DataFrame(out)
for k in ("test", "ext"):                 # Platt scores with independent halves (fit Platt on A, conformal calibrate on B)
    out = []
    for r_i in range(N_SPLITS):
        rg = np.random.default_rng(r_i); perm = rg.permutation(len(cal)); A, B_ = perm[:len(cal) // 2], perm[len(cal) // 2:]
        pl = fit_platt(pcal[A], yc[A]); out.append(conf_report(conformal_sets(pl(pcal[B_]), yc[B_], pl(P[H][k]), ALPHA, True), Y[k]))
    REP[("PlattHalves", k)] = pd.DataFrame(out)
# weighted conformal under covariate shift (Tibshirani et al. 2019), domain classifier PTB-XL fold 9 vs CPSC
dom = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.vstack([cal[FEATS].values, ext[FEATS].values]),
                                                                              np.r_[np.zeros(len(cal)), np.ones(len(ext))])
wfun = lambda X: np.clip(dom.predict_proba(X)[:, 1] / (1 - dom.predict_proba(X)[:, 1]) * len(cal) / len(ext), .01, 50)
Wrep = conf_report(weighted_sets(pcal, yc, wfun(cal[FEATS].values), P[H]["ext"], wfun(ext[FEATS].values), ALPHA), ye)
R["conformal_weighted_ext"] = Wrep
cf_ = R["conformal"][H]
for k in ("test", "ext"):
    kt = KT[k]; n_ = len(Y[k])
    for key, tg in (("Marginal", "Marg"), ("Mondrian", "Mond")):
        c = cf_[key][k]; lo_, hi_ = wilson(int(round(c["coverage"] * n_)), n_)
        mac(f"Cf{tg}Cov{kt}", c["coverage"] * 100, "{:.1f}"); mac(f"Cf{tg}CovLo{kt}", lo_ * 100, "{:.1f}"); mac(f"Cf{tg}CovHi{kt}", hi_ * 100, "{:.1f}")
        mac(f"Cf{tg}Sing{kt}", c["singleton"] * 100, "{:.1f}"); mac(f"Cf{tg}Abn{kt}", c["cov_abn"] * 100, "{:.1f}"); mac(f"Cf{tg}Nor{kt}", c["cov_normal"] * 100, "{:.1f}")
        mac(f"Cf{tg}Acc{kt}", c["acc_single"] * 100, "{:.1f}"); mac(f"Cf{tg}Size{kt}", c["size"], "{:.2f}")
        d_ = REP[(key, k)]; mac(f"Cf{tg}RepLo{kt}", d_.coverage.quantile(.025) * 100, "{:.1f}"); mac(f"Cf{tg}RepHi{kt}", d_.coverage.quantile(.975) * 100, "{:.1f}")
        mac(f"Cf{tg}RepAbnLo{kt}", d_.cov_abn.quantile(.025) * 100, "{:.1f}"); mac(f"Cf{tg}RepAbnHi{kt}", d_.cov_abn.quantile(.975) * 100, "{:.1f}")
    d_ = REP[("PlattHalves", k)]; mac(f"CfPlatCov{kt}", d_.coverage.mean() * 100, "{:.1f}"); mac(f"CfPlatLo{kt}", d_.coverage.quantile(.025) * 100, "{:.1f}"); mac(f"CfPlatHi{kt}", d_.coverage.quantile(.975) * 100, "{:.1f}")
    mac(f"CfPlatAbn{kt}", d_.cov_abn.mean() * 100, "{:.1f}"); mac(f"CfPlatSize{kt}", d_["size"].mean(), "{:.2f}")
mac("CfWgtCovExt", Wrep["coverage"] * 100, "{:.1f}"); mac("CfWgtAbnExt", Wrep["cov_abn"] * 100, "{:.1f}"); mac("CfWgtSizeExt", Wrep["size"], "{:.2f}")
mac("CfWgtNorExt", Wrep["cov_normal"] * 100, "{:.1f}")
mac("NSplits", N_SPLITS, "{:d}")

tick("end of previous; start: 8. Decision-curve and cost sensitiv")
# %% 8. Decision-curve and cost sensitivity ------------------------------------
def net_benefit(y, p, pt): pred = p >= pt; n = len(y); return (pred & (y == 1)).sum() / n - (pred & (y == 0)).sum() / n * pt / (1 - pt)
PTS = np.round(np.arange(.02, .96, .01), 2); R["dca"] = {}
for k in ("test", "ext"):
    y = Y[k]; pv = y.mean()
    R["dca"][k] = {"model": {v: [net_benefit(y, PR[H][v][k], t) for t in PTS] for v in ("Raw", "Platt+EM")},
                   "all": [pv - (1 - pv) * t / (1 - t) for t in PTS]}
for pt in (0.1, 0.2, 0.3, 0.5):
    j = int(np.where(PTS == pt)[0][0])
    for k in ("test", "ext"):
        tg = f"{int(pt * 100)}"; kt = KT[k]
        mac(f"NbRaw{tg}{kt}", R["dca"][k]["model"]["Raw"][j]); mac(f"NbEm{tg}{kt}", R["dca"][k]["model"]["Platt+EM"][j]); mac(f"NbAll{tg}{kt}", R["dca"][k]["all"][j])
R["costsens"] = {}
for r in COST_RATIOS:
    t = 1 / (1 + r)
    for k in ("test", "ext"):
        y = Y[k]; pv = y.mean(); kt = KT[k]; row = {}
        for var in ("Raw", "Platt", "Platt+EM"):
            pred = (PR[H][var][k] >= t).astype(int); fn, fp = ((pred == 0) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum()
            row[var] = dict(cost=(r * fn + fp) / len(y) * 100, sens=recall_score(y, pred), spec=recall_score(1 - y, 1 - pred))
        row["Refer all"] = dict(cost=(1 - pv) * 100, sens=1., spec=0.); row["Refer none"] = dict(cost=r * pv * 100, sens=0., spec=1.)
        R["costsens"][f"{r}|{k}"] = row
        for var, tg in (("Raw", "Raw"), ("Platt", "Platt"), ("Platt+EM", "Em"), ("Refer all", "All")):
            mac(f"CostR{r}{tg}{kt}", row[var]["cost"], "{:.1f}")
        mac(f"SensR{r}EmExt", R["costsens"][f"{r}|ext"]["Platt+EM"]["sens"]) if k == "ext" else None
L = ["\\begin{tabular}{llccccc}", "\\toprule", "FN:FP & Threshold & Set & Raw & Platt & Platt$+$EM & Refer all \\\\", "\\midrule"]
for r in COST_RATIOS:
    for k in ("test", "ext"):
        row = R["costsens"][f"{r}|{k}"]; best = min(("Raw", "Platt", "Platt+EM", "Refer all"), key=lambda v: row[v]["cost"])
        cells = []
        for v in ("Raw", "Platt", "Platt+EM", "Refer all"):
            x = f"{row[v]['cost']:.1f}"; cells.append(f"\\textbf{{{x}}}" if v == best else x)
        L.append(f"{f'{r}:1' if k == 'test' else ''} & {f'{1/(1+r):.3f}' if k == 'test' else ''} & {SET_NAME[k]} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule" if r != COST_RATIOS[-1] else "")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_costsens.tex", "\n".join(L))

tick("end of previous; start: 9. Subgroups (internal test fold) -")
# %% 9. Subgroups (internal test fold) --------------------------------------------
te_ = te.copy(); te_["p"] = P[H]["test"]
te_["age_c"] = te_["age"].where(te_["age"] <= 120, 90)
te_["ageband"] = pd.cut(te_["age_c"], [0, 39, 59, 79, 200], labels=["<40", "40-59", "60-79", ">=80"])
te_["sexl"] = te_["sex"].map({0: "Male", 1: "Female"})
conf_thr_h = np.quantile(np.maximum(P[H]["cal"], 1 - P[H]["cal"]), .2)
def group_row(g, label):
    y, p = g.label.values, g.p.values
    if len(np.unique(y)) < 2: return None
    acc = np.maximum(p, 1 - p) >= conf_thr_h; pred = (p > .5).astype(int)
    a_lo, a_hi = boot_ci(lambda i: roc_auc_score(y[i], p[i]), len(y)); e_lo, e_hi = boot_ci(lambda i: ece_abn(y[i], p[i]), len(y))
    return dict(group=label, n=len(y), prev=y.mean(), AUC=roc_auc_score(y, p), AUC_lo=a_lo[0], AUC_hi=a_hi[0], F1=f1_score(y, pred),
                Recall=recall_score(y, pred), Spec=recall_score(1 - y, 1 - pred), ECE=ece_abn(y, p), ECE_lo=e_lo[0], ECE_hi=e_hi[0],
                acc_sel=(pred[acc] == y[acc]).mean() if acc.any() else np.nan)
rows = [group_row(te_[te_[c] == g], f"{c}:{g}") for c, od in (("sexl", ["Male", "Female"]), ("ageband", ["<40", "40-59", "60-79", ">=80"])) for g in od]
sub = pd.DataFrame([r for r in rows if r]); R["subgroups"] = sub.to_dict("records")
fm, ml = te_[te_.sexl == "Female"], te_[te_.sexl == "Male"]
def gap(fn):
    r = np.random.default_rng(1); v = []
    for _ in range(N_BOOT):
        a = fm.iloc[r.integers(0, len(fm), len(fm))]; b = ml.iloc[r.integers(0, len(ml), len(ml))]; v.append(fn(a) - fn(b))
    return np.percentile(v, [2.5, 97.5]), np.mean(v)
(gl, gh), gm = gap(lambda g: roc_auc_score(g.label, g.p)); mac("SexGapAuc", gm, "{:+.3f}"); mac("SexGapAucLo", gl, "{:+.3f}"); mac("SexGapAucHi", gh, "{:+.3f}")
(gl, gh), gm = gap(lambda g: ece_abn(g.label.values, g.p.values)); mac("SexGapEce", gm, "{:+.3f}"); mac("SexGapEceLo", gl, "{:+.3f}"); mac("SexGapEceHi", gh, "{:+.3f}")
for _, r in sub.iterrows():
    key = r.group.split(":")[1].replace("<40", "AgeA").replace("40-59", "AgeB").replace("60-79", "AgeC").replace(">=80", "AgeD")
    mac(f"Sub{key}Auc", r.AUC); mac(f"Sub{key}Ece", r.ECE); mac(f"Sub{key}N", r.n, "{:,.0f}"); mac(f"Sub{key}Rec", r.Recall); mac(f"Sub{key}Spec", r.Spec)
    mac(f"Sub{key}Prev", r.prev * 100, "{:.1f}")

tick("end of previous; start: 10. Pathology level, confusion matr")
# %% 10. Pathology level, confusion matrices, exclusions ---------------------------
def class_table(d, p, col, classes, normal):
    rows = []; tot = len(d)
    for c in classes:
        m = (d[col] == c).values
        if m.sum() < 30: continue
        pred = (p[m] > .5).astype(int); conf = np.maximum(p[m], 1 - p[m]); truth = 0 if c == normal else 1
        ok = (pred == truth); k = int(ok.sum()); lo, hi = wilson(k, int(m.sum())); accm = conf >= conf_thr_h
        ks, ns = int(ok[accm].sum()), int(accm.sum()); slo, shi = wilson(ks, ns) if ns else (np.nan, np.nan)
        rows.append(dict(cls=c, n=int(m.sum()), share=m.sum() / tot, correct=k / m.sum(), lo=lo, hi=hi, abst=1 - accm.mean(),
                         sel=ks / ns if ns else np.nan, slo=slo, shi=shi))
    return pd.DataFrame(rows)
te_["sc"] = te_["scp_superclasses"].fillna("")
single_px = te_[~te_.sc.str.contains(r"\|") & (te_.sc != "")]
sc_t = class_table(single_px, single_px.p.values, "sc", ["NORM", "MI", "STTC", "CD", "HYP"], "NORM")
cp = ext.copy(); cp["p"] = P[H]["ext"]; single_cp = cp[~cp.dx_classes.str.contains(r"\|")]
cl_t = class_table(single_cp, single_cp.p.values, "dx_classes", ["Normal", "RBBB", "AF", "STD", "I-AVB", "PVC", "PAC", "STE", "LBBB"], "Normal")
R["pathology"] = {"ptbxl": sc_t.to_dict("records"), "cpsc": cl_t.to_dict("records")}
mac("PxSingleN", len(single_px), "{:,}"); mac("PxMultiN", int(te_.sc.str.contains(r"\|").sum()), "{:,}"); mac("PxMissN", int((te_.sc == "").sum()), "{:,}")
mac("CpSingleN", len(single_cp), "{:,}"); mac("CpMultiN", int(cp.dx_classes.str.contains(r"\|").sum()), "{:,}")
for _, r in cl_t.iterrows():
    nm = r.cls.replace("-", "").replace("Normal", "Nor")
    mac(f"Cp{nm}Corr", r.correct * 100, "{:.1f}"); mac(f"Cp{nm}Lo", r.lo * 100, "{:.1f}"); mac(f"Cp{nm}Hi", r.hi * 100, "{:.1f}")
    mac(f"Cp{nm}Abst", r.abst * 100, "{:.1f}"); mac(f"Cp{nm}Sel", r.sel * 100, "{:.1f}"); mac(f"Cp{nm}N", r.n, "{:,}")
for _, r in sc_t.iterrows():
    mac(f"Px{r.cls}Corr", r.correct * 100, "{:.1f}"); mac(f"Px{r.cls}Lo", r.lo * 100, "{:.1f}"); mac(f"Px{r.cls}Hi", r.hi * 100, "{:.1f}")
    mac(f"Px{r.cls}Abst", r.abst * 100, "{:.1f}"); mac(f"Px{r.cls}N", r.n, "{:,}"); mac(f"Px{r.cls}Sel", r.sel * 100, "{:.1f}")
# confusion matrices
L = ["\\begin{tabular}{llrrrrcccc}", "\\toprule", "Set & Probabilities & TN & FP & FN & TP & Sensitivity [95\\% CI] & Specificity [95\\% CI] & PPV & NPV \\\\", "\\midrule"]
R["confusion"] = {}
for k, var in (("test", "Raw"), ("ext", "Raw"), ("ext", "Platt+EM")):
    y, p = Y[k], PR[H][var][k]; pred = (p > .5).astype(int)
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum()); fn, tp = int(((pred == 0) & (y == 1)).sum()), int(((pred == 1) & (y == 1)).sum())
    sl, sh = wilson(tp, tp + fn); pl_, ph_ = wilson(tn, tn + fp)
    R["confusion"][f"{k}|{var}"] = dict(tn=tn, fp=fp, fn=fn, tp=tp)
    L.append(f"{SET_NAME[k]} & {var.replace('+', '$+$')} & {tn:,} & {fp:,} & {fn:,} & {tp:,} & {ci1(tp/(tp+fn), sl, sh)} & {ci1(tn/(tn+fp), pl_, ph_)} & "
             f"{tp/(tp+fp)*100:.1f} & {tn/(tn+fn)*100:.1f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_confusion.tex", "\n".join(L))
def path_tab(df, title):
    L_ = [f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\"]
    for _, r in df.iterrows():
        sel = "--" if np.isnan(r.sel) else ci1(r.sel, r.slo, r.shi)
        L_.append(f"{r.cls} & {r.n:,} & {r.share*100:.1f} & {ci1(r.correct, r.lo, r.hi)} & {r.abst*100:.1f} & {sel} \\\\")
    return L_
L = ["\\begin{tabular}{lrcccc}", "\\toprule", "Class & $n$ & Share (\\%) & Correct (\\%) [95\\% CI] & Abstained (\\%) & Correct if accepted (\\%) [95\\% CI] \\\\", "\\midrule"]
L += path_tab(sc_t, "PTB-XL test fold, single-superclass records") + ["\\midrule"] + path_tab(cl_t, "CPSC-2018, single-diagnosis records (zero-shot)")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_pathology.tex", "\n".join(L))

tick("end of previous; start: 11. Training-seed variability (Ligh")
# %% 11. Training-seed variability (LightGBM) --------------------------------------
sf = os.path.join(CACHE, f"seeds_{N_SEEDS}.json")
if os.path.exists(sf) and not os.environ.get("REFIT"): SEEDS = json.load(open(sf))
else:
    SEEDS = []
    for sd in range(N_SEEDS):
        m_ = lgb.LGBMClassifier(**LGB_PARAMS, random_state=sd).fit(Xtr, ytr)
        pc_, pt_, pe_ = [m_.predict_proba(d[FEATS].values)[:, 1] for d in (cal, te, ext)]
        pl_ = fit_platt(pc_, yc); q_, _ = saerens_em(pl_(pe_), yc.mean()); cr = conf_report(conformal_sets(pc_, yc, pe_, ALPHA, True), ye)
        SEEDS.append(dict(AUC_int=roc_auc_score(yt, pt_), AUC_ext=roc_auc_score(ye, pe_), ECE_raw_ext=ece_abn(ye, pe_), ECE_em_ext=ece_abn(ye, q_),
                          AURC_ext=aurc(ye, pe_), Cov_mond_ext=cr["coverage"], CovAbn_mond_ext=cr["cov_abn"], Acc80_ext=sel_metrics(ye, pe_, np.maximum(pe_, 1 - pe_) >= np.quantile(np.maximum(pe_, 1 - pe_), .2))["acc"]))
        print("seed", sd)
    json.dump(SEEDS, open(sf, "w"))
SD = pd.DataFrame(SEEDS); R["seeds"] = SD.describe().to_dict()
nm_map = [("AUC_int", "AUC, PTB-XL test"), ("AUC_ext", "AUC, CPSC"), ("ECE_raw_ext", "ECE, CPSC, raw"), ("ECE_em_ext", "ECE, CPSC, Platt$+$EM"),
          ("AURC_ext", "AURC, CPSC"), ("Acc80_ext", "Accuracy at 80\\% coverage, CPSC"), ("Cov_mond_ext", "Class-conditional coverage, CPSC"),
          ("CovAbn_mond_ext", "Coverage of abnormal records, CPSC")]
L = ["\\begin{tabular}{lccc}", "\\toprule", f"Metric & Mean & SD & Range ($n={N_SEEDS}$ seeds) \\\\", "\\midrule"]
for c_, lab in nm_map:
    sc_ = 100 if c_ in ("Acc80_ext", "Cov_mond_ext", "CovAbn_mond_ext") else 1; fm_ = "{:.1f}" if sc_ == 100 else "{:.3f}"
    L.append(f"{lab} & {fm_.format(SD[c_].mean()*sc_)} & {fm_.format(SD[c_].std()*sc_)} & {fm_.format(SD[c_].min()*sc_)}--{fm_.format(SD[c_].max()*sc_)} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_seeds.tex", "\n".join(L))
mac("NSeeds", N_SEEDS, "{:d}")
for c_, tg in (("AUC_int", "AucInt"), ("AUC_ext", "AucExt"), ("ECE_raw_ext", "EceRaw"), ("ECE_em_ext", "EceEm"), ("AURC_ext", "Aurc"), ("Cov_mond_ext", "Cov"), ("CovAbn_mond_ext", "CovAbn"), ("Acc80_ext", "AccEight")):
    mac(f"Seed{tg}Mean", SD[c_].mean()); mac(f"Seed{tg}Sd", SD[c_].std(), "{:.3f}"); mac(f"Seed{tg}Min", SD[c_].min()); mac(f"Seed{tg}Max", SD[c_].max())

tick("end of previous; start: 12. Summary tables for all models -")
# %% 12. Summary tables for all models ----------------------------------------------
L = ["\\begin{tabular}{llcccccc}", "\\toprule", "Model & Set & F1 & AUC & Brier & ECE & CITL & Slope \\\\", "\\midrule"]
for name in models:
    for k in ("test", "ext"):
        m = R["calibration"][name]["Raw"][k]
        L.append(f"{name if k == 'test' else ''} & {SET_NAME[k]} & {f3(m['F1'])} & {f3(m['AUC'])} & {f3(m['Brier'])} & {f3(m['ECE'])} & {m['CITL']:+.2f} & {m['Slope']:.2f} \\\\")
    L.append("\\midrule" if name != "LogReg" else "")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_shift.tex", "\n".join(L))
L = ["\\begin{tabular}{lcccccc}", "\\toprule", "Model & ECE raw & ECE Platt$+$EM & AURC & Acc@80 & Cond.\\ coverage & Cov.\\ abnormal \\\\", "\\midrule"]
for name in models:
    e1, e2 = R["calibration"][name]["Raw"]["ext"]["ECE"], R["calibration"][name]["Platt+EM"]["ext"]["ECE"]
    sl = R["selective"][name]["ext"]; cm = R["conformal"][name]["Mondrian"]["ext"]
    L.append(f"{name} & {e1:.3f} & {e2:.3f} & {sl['AURC_conf']:.3f} & {sl['byCov_conf'][.8]['acc']*100:.1f} & {cm['coverage']*100:.1f} & {cm['cov_abn']*100:.1f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_allmodels.tex", "\n".join(L))
L = ["\\begin{tabular}{llcccccccc}", "\\toprule", "Set & Probabilities & ECE (abnormal class) [95\\% CI] & ECE adaptive & CITL [95\\% CI] & Slope [95\\% CI] & Brier & REL & RES \\\\", "\\midrule"]
for k in ("test", "ext"):
    for var in VARS:
        m = R["calibration"][H][var][k]; lo, hi = CALCI[(var, k)]
        L.append(f"{SET_NAME[k] if var == 'Raw' else ''} & {var.replace('+', '$+$')} & {ci3(m['ECE'], lo[0], hi[0])} & {m['ECEad']:.3f} & "
                 f"{m['CITL']:+.2f} [{lo[2]:+.2f}, {hi[2]:+.2f}] & {m['Slope']:.2f} [{lo[3]:.2f}, {hi[3]:.2f}] & {m['Brier']:.3f} & {m['REL']:.4f} & {m['RES']:.4f} \\\\")
    L.append("\\midrule" if k == "test" else "")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_calib.tex", "\n".join(L))
L = ["\\begin{tabular}{lccc}", "\\toprule", "Estimator & Estimated prevalence (\\%) [95\\% CI] & Abs.\\ error (points) & ECE after adaptation \\\\", "\\midrule",
     f"EM \\cite{{saerens2002}} & {pi_em*100:.1f} [{em_ci[0]*100:.1f}, {em_ci[1]*100:.1f}] & {abs(pi_em-true_pi)*100:.1f} & {R['adapt_ext']['Platt+EM']['ECE']:.3f} \\\\",
     f"BBSE \\cite{{lipton2018}} & {pi_bb*100:.1f} [{bb_ci[0]*100:.1f}, {bb_ci[1]*100:.1f}] & {abs(pi_bb-true_pi)*100:.1f} & {R['adapt_ext']['Platt+BBSE']['ECE']:.3f} \\\\",
     f"Oracle (true prevalence) & {true_pi*100:.1f} & 0.0 & {R['adapt_ext']['Platt+oracle']['ECE']:.3f} \\\\", "\\bottomrule", "\\end{tabular}"]
w("tab_labelshift.tex", "\n".join(L))
# conformal table
L = ["\\begin{tabular}{llccccccc}", "\\toprule", "Set & Variant & Coverage [95\\% CI] & Range over splits & Cov.\\ normal & Cov.\\ abnormal & Set size & Singleton & Acc.\\ (singleton) \\\\", "\\midrule"]
for k in ("test", "ext"):
    n_ = len(Y[k])
    for key, nm in (("Marginal", "Marginal"), ("Mondrian", "Class-conditional")):
        c = cf_[key][k]; lo, hi = wilson(int(round(c["coverage"] * n_)), n_); d_ = REP[(key, k)]
        L.append(f"{SET_NAME[k] if key == 'Marginal' else ''} & {nm} & {ci1(c['coverage'], lo, hi)} & {d_.coverage.quantile(.025)*100:.1f}--{d_.coverage.quantile(.975)*100:.1f} & "
                 f"{c['cov_normal']*100:.1f} & {c['cov_abn']*100:.1f} & {c['size']:.2f} & {c['singleton']*100:.1f} & {c['acc_single']*100:.1f} \\\\")
    d_ = REP[("PlattHalves", k)]
    L.append(f" & Class-cond., Platt scores, independent halves & {d_.coverage.mean()*100:.1f} & {d_.coverage.quantile(.025)*100:.1f}--{d_.coverage.quantile(.975)*100:.1f} & {d_.cov_normal.mean()*100:.1f} & {d_.cov_abn.mean()*100:.1f} & {d_['size'].mean():.2f} & {d_.singleton.mean()*100:.1f} & {d_.acc_single.mean()*100:.1f} \\\\")
    if k == "ext":
        L.append(f" & Weighted marginal (covariate shift) & {Wrep['coverage']*100:.1f} & -- & {Wrep['cov_normal']*100:.1f} & {Wrep['cov_abn']*100:.1f} & {Wrep['size']:.2f} & {Wrep['singleton']*100:.1f} & {Wrep['acc_single']*100:.1f} \\\\")
    if k == "test": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_conformal.tex", "\n".join(L))
# selective table
L = ["\\begin{tabular}{llcccccc}", "\\toprule", "Set & Score & AURC & Err-AUC & Acc@90 & Acc@80 [95\\% CI] & Acc@50 & Cov$^{\\dagger}$ / Acc$^{\\dagger}$ \\\\", "\\midrule"]
for k in ("test", "ext"):
    o = s[k]; lo, hi = o["acc80_ci"][0] * 100, o["acc80_ci"][1] * 100
    L.append(f"{SET_NAME[k]} & Confidence & {f3(o['AURC_conf'])} & {f3(o['ErrAUC_conf'])} & {o['byCov_conf'][.9]['acc']*100:.1f} & {o['byCov_conf'][.8]['acc']*100:.1f} [{lo:.1f}, {hi:.1f}] & {o['byCov_conf'][.5]['acc']*100:.1f} & {o['fixed_thr_conf']['cov']*100:.1f} / {o['fixed_thr_conf']['acc']*100:.1f} \\\\")
    L.append(f" & Confidence + QC & {f3(o['AURC_qc'])} & {f3(o['ErrAUC_qc'])} & {o['byCov_qc'][.9]['acc']*100:.1f} & {o['byCov_qc'][.8]['acc']*100:.1f} & {o['byCov_qc'][.5]['acc']*100:.1f} & {o['fixed_thr_qc']['cov']*100:.1f} / {o['fixed_thr_qc']['acc']*100:.1f} \\\\")
    L.append(f" & No abstention & {f3(o['AURC_rand'])} & 0.500 & \\multicolumn{{3}}{{c}}{{{(1-o['err_rate'])*100:.1f}}} & 100 / {(1-o['err_rate'])*100:.1f} \\\\")
    if k == "test": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_selective.tex", "\n".join(L))
# subgroup table
L = ["\\begin{tabular}{lrcccccc}", "\\toprule", "Subgroup & $n$ & Prev.\\ (\\%) & AUC [95\\% CI] & Recall & Spec. & ECE [95\\% CI] & Acc.\\ (sel.) \\\\", "\\midrule"]
for _, r in sub.iterrows():
    L.append(f"{r.group.split(':')[1].replace('>=', '$\\geq$').replace('<', '$<$')} & {r.n:,.0f} & {r.prev*100:.1f} & {ci3(r.AUC, r.AUC_lo, r.AUC_hi)} & {r.Recall:.3f} & {r.Spec:.3f} & {ci3(r.ECE, r.ECE_lo, r.ECE_hi)} & {r.acc_sel*100:.1f} \\\\")
    if r.group == "sexl:Female": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; w("tab_subgroups.tex", "\n".join(L))

tick("end of previous; start: 13. Figures -----------------------")
# %% 13. Figures ------------------------------------------------------------------
def save(fig, n): fig.tight_layout(); fig.savefig(os.path.join(OUT, n + ".png"), dpi=300); fig.savefig(os.path.join(OUT, n + ".pdf")); plt.close(fig)
C = {"Raw": "#c0392b", "Platt": "#2980b9", "Isotonic": "#27ae60", "Platt+EM": "#8e44ad"}
SETT = {"test": "PTB-XL test (internal)", "ext": "CPSC-2018 (zero-shot)"}
# Fig 1: reliability with Wilson intervals and bin counts
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
for j, k in enumerate(("test", "ext")):
    y = Y[k]; ax[0, j].plot([0, 1], [0, 1], "k--", lw=.8)
    for var in VARS:
        p = PR[H][var][k]; idx = np.minimum((p * 10).astype(int), 9); xs, ys, lo, hi = [], [], [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 20: xs.append(p[m].mean()); ys.append(y[m].mean()); l_, h_ = wilson(int(y[m].sum()), int(m.sum())); lo.append(y[m].mean() - l_); hi.append(h_ - y[m].mean())
        lab = f"{var} (ECE {ece_abn(y, p):.3f})"
        if var in ("Raw", "Platt+EM"): ax[0, j].errorbar(xs, ys, yerr=[lo, hi], fmt="o-", ms=3, lw=1.2, color=C[var], capsize=2, label=lab)
        else: ax[0, j].plot(xs, ys, "o--", ms=2.5, lw=.9, color=C[var], label=lab, alpha=.8)
    ax[0, j].set_title(SETT[k]); ax[0, j].set_ylabel("Observed abnormal frequency"); ax[0, j].legend(fontsize=6.5, loc="upper left")
    for var, off in (("Raw", -.02), ("Platt+EM", .02)):
        cnt = np.bincount(np.minimum((PR[H][var][k] * 10).astype(int), 9), minlength=10)
        ax[1, j].bar(np.arange(10) / 10 + .05 + off, cnt, width=.035, color=C[var], label=var)
    ax[1, j].set_xlabel("Predicted probability (abnormal)"); ax[1, j].set_ylabel("Records per bin"); ax[1, j].legend(fontsize=6)
save(fig, "fig_reliability")
# Fig 2: prevalence sweep
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for col, lab, c in (("ece_raw", "Raw", C["Raw"]), ("ece_platt", "Platt", C["Platt"]), ("ece_em", "Platt+EM", C["Platt+EM"]), ("ece_bbse", "Platt+BBSE", "#e67e22"), ("ece_orc", "Platt+oracle", "#7f8c8d")):
    ax[0].errorbar(SWM.target * 100, SWM[col], yerr=SWS[col].fillna(0), marker="o", ms=3, lw=1.1, color=c, label=lab, capsize=1.5)
ax[0].axvline(yc.mean() * 100, color="k", ls=":", lw=.8); ax[0].set_xlabel("Abnormal prevalence of CPSC subsample (%)"); ax[0].set_ylabel("ECE (abnormal class)"); ax[0].legend(fontsize=6.5)
for col, lab, c in (("em", "EM", C["Platt+EM"]), ("bbse", "BBSE", "#e67e22")):
    ax[1].errorbar(SWM.true * 100, SWM[col] * 100, yerr=SWS[col].fillna(0) * 100, marker="o", ms=3, lw=1.1, color=c, label=lab, capsize=1.5)
ax[1].plot([20, 100], [20, 100], "k--", lw=.8); ax[1].set_xlabel("True prevalence (%)"); ax[1].set_ylabel("Estimated prevalence (%)"); ax[1].legend(fontsize=7)
save(fig, "fig_priorsweep")
# Fig 3: risk-coverage with bootstrap bands
GR = np.linspace(.05, 1, 39); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, k in zip(ax, ("test", "ext")):
    y, p = Y[k], P[H][k]; conf, qs = SC[(H, k)]; err = ((p > .5).astype(int) != y).astype(float); n = len(y); rg = np.random.default_rng(SEED)
    for sc, lab, col in ((conf, "Confidence", "#2980b9"), (qs, "Confidence + QC", "#c0392b")):
        x, r_ = rc_curve(y, p, sc); a.plot(x, r_ * 100, color=col, label=lab, lw=1.1)
        bands = []
        for _ in range(300):
            i = rg.integers(0, n, n); o = np.argsort(-sc[i], kind="stable"); cum = np.cumsum(err[i][o]) / np.arange(1, n + 1); bands.append(cum[(GR * n).astype(int) - 1] * 100)
        lo, hi = np.percentile(bands, [2.5, 97.5], axis=0); a.fill_between(GR, lo, hi, color=col, alpha=.18, lw=0)
    a.axhline(err.mean() * 100, color="k", ls=":", label="No abstention"); a.set_xlabel("Coverage"); a.set_ylabel("Error among accepted (%)"); a.set_title(SETT[k]); a.legend(fontsize=7)
save(fig, "fig_riskcoverage")
# Fig 4: decision curves with the plausible threshold band
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, k in zip(ax, ("test", "ext")):
    for v in ("Raw", "Platt+EM"): a.plot(PTS, R["dca"][k]["model"][v], color=C[v], label=v.replace("Raw", "Uncalibrated"))
    a.plot(PTS, R["dca"][k]["all"], "k--", lw=.9, label="Refer all"); a.axhline(0, color="grey", lw=.8, label="Refer none")
    a.axvspan(1 / 21, 1 / 3, color="#f1c40f", alpha=.18, label="FN:FP between 2:1 and 20:1")
    a.set_ylim(-0.05, max(R["dca"][k]["all"][0], .75) + .02); a.set_xlabel("Threshold probability"); a.set_ylabel("Net benefit"); a.set_title(SETT[k]); a.legend(fontsize=6.5)
save(fig, "fig_dca")
# Fig 5: subgroups with sample sizes
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2)); lab = [f"{g.split(':')[1]}\n(n={int(n_)})" for g, n_ in zip(sub.group, sub.n)]; xx = np.arange(len(sub))
for a, (m, lo, hi) in zip(ax, (("AUC", "AUC_lo", "AUC_hi"), ("ECE", "ECE_lo", "ECE_hi"))):
    a.bar(xx, sub[m], yerr=[sub[m] - sub[lo], sub[hi] - sub[m]], color=["#7f8c8d"] * 2 + ["#2980b9"] * 4, capsize=2)
    a.set_xticks(xx); a.set_xticklabels(lab, fontsize=7); a.set_ylabel(m); a.set_title(f"{m} by subgroup (PTB-XL test)")
    if m == "AUC": a.set_ylim(.6, .95)
save(fig, "fig_subgroups")
# Fig 6: pathology with Wilson intervals
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, (df, t) in zip(ax, ((sc_t, "PTB-XL superclasses"), (cl_t, "CPSC-2018 diagnoses"))):
    x = np.arange(len(df)); a.bar(x - .2, df.correct * 100, .4, color="#2980b9", yerr=[(df.correct - df.lo) * 100, (df.hi - df.correct) * 100], capsize=2, label="Correct (95% CI)")
    a.bar(x + .2, df.abst * 100, .4, color="#e67e22", label="Abstained (source threshold)")
    a.set_xticks(x); a.set_xticklabels([f"{c}\n(n={n_})" for c, n_ in zip(df.cls, df.n)], fontsize=6.5); a.set_ylabel("%"); a.set_title(t); a.legend(fontsize=6.5)
save(fig, "fig_pathology")

tick("end of previous; start: 14. Environment and save ----------")
# %% 14. Environment and save ----------------------------------------------------
env = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, lightgbm=lgb.__version__,
           matplotlib=matplotlib.__version__, platform=platform.platform(), cpu_count=os.cpu_count(), seed=SEED, n_boot=N_BOOT, n_seeds=N_SEEDS, n_splits=N_SPLITS)
json.dump(env, open(os.path.join(OUT, "environment.json"), "w"), indent=1)
mac("PyVer", env["python"], "{}"); mac("NpVer", env["numpy"], "{}"); mac("PdVer", env["pandas"], "{}"); mac("SkVer", env["sklearn"], "{}")
mac("LgbVer", env["lightgbm"], "{}"); mac("MplVer", env["matplotlib"], "{}"); mac("NCores", env["cpu_count"], "{:d}"); mac("NBoot", N_BOOT, "{:,}")
mac("WPos", w_pos, "{:.3f}")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(R), open(os.path.join(OUT, "results.json"), "w"), indent=1)
w("macros.tex", "% auto-generated by article4_pipeline_v2.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
print("Done:", len(M), "macros; outputs in", OUT)

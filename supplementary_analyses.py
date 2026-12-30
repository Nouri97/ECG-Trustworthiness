"""Table 6 (morphology-only sensitivity), Table A4 (conformal fold diagnostics).
Run after Ecg_Shift_Trust_Pipeline.py, from the same folder, with the same DATA_DIR and OUT_DIR."""
import os, json, runpy, contextlib, io
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(here, "Ecg_Shift_Trust_Pipeline.py"))
P, H, Y, ext, cal, te = (g[k] for k in ("P", "H", "Y", "ext", "cal", "te"))
yc, yt, ye = Y["cal"], Y["test"], Y["ext"]
res = {}

# Table 6: exclude every CPSC-2018 record carrying AF, PAC or PVC
platt = g["fit_platt"](P[H]["cal"], yc); pi_s = yc.mean()
keep_m = ~ext.dx_classes.str.split("|", regex=False).apply(lambda c: bool({"AF", "PAC", "PVC"} & set(c))).values
for name, keep in (("all", np.ones(len(ye), bool)), ("morphology_only", keep_m)):
    y, p = ye[keep], P[H]["ext"][keep]; pp = platt(p); q, pi_hat = g["saerens_em"](pp, pi_s)
    lo, hi = g["boot_ci"](lambda i: [g["roc_auc_score"](y[i], p[i]), g["ece_abn"](y[i], p[i])], len(y))
    res[name] = dict(n=int(keep.sum()), prevalence=y.mean(), AUC=g["roc_auc_score"](y, p), AUC_ci=[lo[0], hi[0]],
                     ECE_raw=g["ece_abn"](y, p), ECE_raw_ci=[lo[1], hi[1]], ECE_platt=g["ece_abn"](y, pp),
                     ECE_em=g["ece_abn"](y, q), pi_em=pi_hat, ECE_oracle=g["ece_abn"](y, g["adapt"](pp, pi_s, y.mean())))

# Table A4: fold swap and random halves of folds 9+10
def cov(pc, y_c, p, y, mond):
    return g["conf_report"](g["conformal_sets"](pc, y_c, p, g["ALPHA"], mond), y)["coverage"]
for name, mond in (("marginal", False), ("mondrian", True)):
    pool_p = np.r_[P[H]["cal"], P[H]["test"]]; pool_y = np.r_[yc, yt]; rng = np.random.default_rng(g["SEED"]); v = []
    for _ in range(2000):
        i = rng.permutation(len(pool_y)); a, b = i[:len(yc)], i[len(yc):]
        v.append(cov(pool_p[a], pool_y[a], pool_p[b], pool_y[b], mond))
    res["conformal_" + name] = dict(f9_to_f10=cov(P[H]["cal"], yc, P[H]["test"], yt, mond),
        f10_to_f9=cov(P[H]["test"], yt, P[H]["cal"], yc, mond), random_mean=np.mean(v), random_sd=np.std(v),
        random_q=np.percentile(v, [2.5, 97.5]).tolist())
for name, p, y in (("fold9", P[H]["cal"], yc), ("fold10", P[H]["test"], yt)):
    res[name] = dict(error_rate=float(((p > .5) != y).mean()), AUC=g["roc_auc_score"](y, p))
json.dump(res, open(os.path.join(g["OUT"], "supplementary.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))

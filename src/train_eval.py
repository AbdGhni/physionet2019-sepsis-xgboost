"""Entraîne XGBoost sur l'hôpital A, évalue sur des patients A mis de côté et sur l'hôpital B (externe).

Usage : python src/train_eval.py --data ../data --out results
Découpage par patient (jamais par heure), seed fixe.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from features import load_set

SEED = 7
ONSET_SHIFT = 6   # la cible du challenge passe à 1 six heures avant l'apparition clinique du sepsis


def split_patients(pids, rng):
    pids = np.array(sorted(set(pids)))
    rng.shuffle(pids)
    n = len(pids)
    return set(pids[: int(.7 * n)]), set(pids[int(.7 * n): int(.8 * n)]), set(pids[int(.8 * n):])


def patient_alerts(df, p, thr):
    """Pour chaque patient : première heure d'alerte (p >= thr) et début clinique du sepsis."""
    d = pd.DataFrame({"pid": df["pid"].to_numpy(), "hour": df["hour"].to_numpy(),
                      "y": df["y"].to_numpy(), "alert": p >= thr})
    g = d.groupby("pid", sort=False)
    first_y = d[d.y == 1].groupby("pid")["hour"].min()
    first_alert = d[d.alert].groupby("pid")["hour"].min()
    pids = g.size().index
    res = pd.DataFrame(index=pids)
    res["septic"] = res.index.isin(first_y.index)
    res["onset"] = first_y.reindex(pids) + ONSET_SHIFT
    res["alert_h"] = first_alert.reindex(pids)
    return res


def operating_points(df, p, thresholds):
    out = []
    for q, thr in thresholds.items():
        r = patient_alerts(df, p, thr)
        sep, non = r[r.septic], r[~r.septic]
        det = sep[sep.alert_h.notna() & (sep.alert_h <= sep.onset)]
        lead = (det.onset - det.alert_h)
        out.append({"cible_fausses_alertes_patients": q, "seuil": float(thr),
                    "patients_non_septiques_alertes_pct": float(100 * non.alert_h.notna().mean()),
                    "patients_septiques_detectes_avant_debut_pct": float(100 * len(det) / len(sep)),
                    "avance_mediane_h": float(lead.median()) if len(lead) else None,
                    "avance_q1_q3_h": [float(lead.quantile(.25)), float(lead.quantile(.75))] if len(lead) else None,
                    "n_septiques": int(len(sep)), "n_non_septiques": int(len(non))})
    return out


def boot_ci(df, p, n_boot, rng):
    pid = df["pid"].to_numpy()
    codes, uniq = pd.factorize(pid)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    y = df["y"].to_numpy()[order]
    pp = p[order]
    aur, apr = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in pick])
        aur.append(roc_auc_score(y[idx], pp[idx]))
        apr.append(average_precision_score(y[idx], pp[idx]))
    f = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return f(aur), f(apr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--drop_process", action="store_true", help="retire les variables de processus de soin (durées depuis la dernière mesure, nombre de bilans, service, ICULOS, délai d'admission)")
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    if a.cache and os.path.exists(a.cache):
        A, B = pd.read_pickle(a.cache)
    else:
        A = load_set(os.path.join(a.data, "A"), "A")
        B = load_set(os.path.join(a.data, "B"), "B")
        if a.cache: pd.to_pickle((A, B), a.cache)
    print("A", A.pid.nunique(), "patients", len(A), "heures | B", B.pid.nunique(), len(B), f"({time.time()-t0:.0f}s)", flush=True)
    tr, va, te = split_patients(A.pid, rng)
    Atr, Ava, Ate = (A[A.pid.isin(s)] for s in (tr, va, te))
    feats = [c for c in A.columns if c not in ("y", "pid", "hour")]
    if a.drop_process:
        proc = [c for c in feats if c.endswith("_since")] + ["n_labs_measured", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
        feats = [c for c in feats if c not in proc]

    clf = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.7, min_child_weight=20, tree_method="hist",
                            eval_metric="aucpr", early_stopping_rounds=40, n_jobs=2, random_state=SEED)
    clf.fit(Atr[feats], Atr.y, eval_set=[(Ava[feats], Ava.y)], verbose=False)
    print("arbres retenus", clf.best_iteration + 1, f"({time.time()-t0:.0f}s)", flush=True)

    pv = clf.predict_proba(Ava[feats])[:, 1]
    # seuils choisis sur la validation de A : 10 / 20 / 30 % des patients non septiques alertés
    thresholds = {}
    for q in (10, 20, 30):
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            r = patient_alerts(Ava, pv, mid)
            frac = 100 * r[~r.septic].alert_h.notna().mean()
            lo, hi = (mid, hi) if frac > q else (lo, mid)
        thresholds[q] = (lo + hi) / 2

    res = {"seed": SEED, "arbres": int(clf.best_iteration + 1), "variables": len(feats),
           "patients": {"A_train": len(tr), "A_val": len(va), "A_test": len(te), "B_externe": int(B.pid.nunique())}}
    curves = {}
    for name, df in (("A_test", Ate), ("B_externe", B)):
        p = clf.predict_proba(df[feats])[:, 1]
        auroc, auprc = roc_auc_score(df.y, p), average_precision_score(df.y, p)
        ci_roc, ci_pr = boot_ci(df, p, a.boot, rng)
        res[name] = {"heures": int(len(df)), "prevalence_horaire_pct": float(100 * df.y.mean()),
                     "auroc": float(auroc), "auroc_ic95": ci_roc, "auprc": float(auprc), "auprc_ic95": ci_pr,
                     "points_de_fonctionnement": operating_points(df, p, thresholds)}
        curves[name] = (df.y.to_numpy(), p)
        print(name, f"AUROC {auroc:.3f} {ci_roc}  AUPRC {auprc:.3f} {ci_pr}", flush=True)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, ensure_ascii=False)

    # courbes ROC / PR
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, label=f"{name} (AUROC {res[name]['auroc']:.3f})")
        pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, label=f"{name} (AUPRC {res[name]['auprc']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set(xlabel="1 - spécificité", ylabel="sensibilité", title="ROC (par heure)")
    ax[1].set(xlabel="rappel", ylabel="précision", title="Précision-rappel (par heure)")
    for x in ax: x.legend(fontsize=8); x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "roc_pr.png"), dpi=130); plt.close(fig)

    # SHAP sur un échantillon de patients du test A
    samp = Ate.sample(min(15000, len(Ate)), random_state=SEED)
    sv = shap.TreeExplainer(clf).shap_values(samp[feats])
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    imp.head(20).to_csv(os.path.join(a.out, "shap_top20.csv"), header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.head(15)[::-1].plot.barh(ax=ax, color="#555"); ax.set(xlabel="|SHAP| moyen (échantillon de 15 000 heures du test A)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "shap_top15.png"), dpi=130); plt.close(fig)
    clf.save_model(os.path.join(a.out, "xgb_sepsis.json"))
    print("terminé", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

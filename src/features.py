"""Chargement des fichiers .psv du PhysioNet Challenge 2019 et construction des variables horaires.

Chaque ligne = une heure de séjour d'un patient. Toutes les variables n'utilisent que le passé
(valeur reportée, durée depuis la dernière mesure, moyennes/min/max glissants, variation sur 6 h),
donc elles pourraient être calculées en temps réel.
"""
import glob
import os

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
        "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
        "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
        "PTT", "WBC", "Fibrinogen", "Platelets"]
DYN = VITALS + LABS                       # 34 variables mesurées dans le temps
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
ROLL = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
COLS = DYN + STATIC + ["ICULOS", "SepsisLabel"]


def read_patient(path):
    df = pd.read_csv(path, sep="|")
    df.columns = COLS
    return df


def patient_features(df):
    """Retourne un tableau (heures x variables) calculé uniquement avec le passé."""
    n = len(df)
    out = {}
    x = df[DYN].astype("float32")
    ff = x.ffill()
    for c in DYN:
        out[c] = ff[c].to_numpy()
    # heures écoulées depuis la dernière mesure (NaN si jamais mesuré)
    for c in DYN:
        obs = x[c].notna().to_numpy()
        idx = np.where(obs, np.arange(n), -1)
        last = np.maximum.accumulate(idx)
        since = np.where(last >= 0, np.arange(n) - last, np.nan)
        out[c + "_since"] = since.astype("float32")
    for c in ROLL:
        r = ff[c].rolling(6, min_periods=1)
        out[c + "_mean6"] = r.mean().to_numpy()
        out[c + "_min6"] = r.min().to_numpy()
        out[c + "_max6"] = r.max().to_numpy()
        out[c + "_d6"] = (ff[c] - ff[c].shift(6)).to_numpy()
    out["shock_index"] = (ff["HR"] / ff["SBP"]).to_numpy()
    out["n_labs_measured"] = x[LABS].notna().cumsum().sum(axis=1).to_numpy()
    for c in ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]:
        out[c] = df[c].to_numpy()
    out["ICULOS"] = df["ICULOS"].to_numpy()
    feat = pd.DataFrame(out).astype("float32")
    feat["y"] = df["SepsisLabel"].to_numpy().astype("int8")
    feat["hour"] = np.arange(n, dtype="int16")
    return feat


def load_set(folder, tag):
    parts = []
    for p in sorted(glob.glob(os.path.join(folder, "*.psv"))):
        if os.path.getsize(p) == 0:
            continue
        f = patient_features(read_patient(p))
        f["pid"] = tag + os.path.basename(p)[:-4]
        parts.append(f)
    return pd.concat(parts, ignore_index=True)

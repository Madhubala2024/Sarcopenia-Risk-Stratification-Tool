"""Data loading, clinical risk rules and preprocessing."""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MALE = 1  # ASSUMPTION inferred from wrist size: verify against your codebook
LEVELS = ["Low", "Moderate", "High"]
# EWGSOP2-based cut-offs; calf <31 cm. Have a clinician confirm these.
CUT = dict(sarcf=4, calf=31, sppb=8, tug=20, mna=11)

# short name -> start of the (whitespace-normalised) column header
COLS = {"sex":"Sexo","age":"Edad","education":"Nivel educativo","zone":"Zona",
 "stratum":"Estrato","marital":"Estado civil","insurance":"Régimen","occupation":"Ocupación",
 "frail":"FRAIL","sarcf":"SARC-F","chair":"30 second","sppb":"SPPB","tug":"Time Up",
 "ipaq":"MEETS_IPAQ","waist":"Perímetro abdominal","yesavage":"YESAVAGE","gad7":"GAD 7",
 "pfeiffer":"PFEIFFER","satisfaction":"¿Qué","mna":"MNA"}
NOMINAL = ["marital","insurance","occupation"]
DEFINING = ["sarcf","calf","chair","sppb","tug","mna"]  # used to build the labels

def load(path="DataSet_Final.xlsx"):
    raw = pd.read_excel(path)
    raw.columns = [" ".join(str(c).split()) for c in raw.columns]
    find = lambda p: [c for c in raw.columns if c.startswith(p)]
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce")
    d = pd.DataFrame({k: num(raw[find(v)[0]]) for k, v in COLS.items()})
    largest = lambda cols: pd.concat([num(raw[c]) for c in cols], axis=1).max(axis=1)
    d["calf"] = largest([c for c in find("Perímetro de pantorrilla") if "bípedo" in c])
    d["arm"] = largest(find("Perímetro de brazo"))
    d["wrist"] = largest(find("Perímetro de muñeca"))
    d.loc[d.tug > 120, "tug"] = np.nan  # implausible entries
    return d

def chair_cut(age, sex):
    """CDC STEADI 30-second chair stand: below this is weak."""
    i = int(np.clip((age - 60) // 5, 0, 4))
    return ([14,12,12,11,10] if sex == MALE else [12,11,10,10,9])[i]

def assess(r):
    """Return (level index, list of reasons). Missing values never trigger a flag."""
    screen, function, why = False, False, []
    if r["sarcf"] >= CUT["sarcf"]: screen=True; why.append("SARC-F 4 or more")
    if r["calf"] < CUT["calf"]: screen=True; why.append("Calf circumference below 31 cm")
    if r["chair"] < chair_cut(r["age"], r["sex"]): function=True; why.append("Weak chair stand for age and sex")
    if r["sppb"] <= CUT["sppb"]: function=True; why.append("SPPB 8 or less")
    if r["tug"] >= CUT["tug"]: function=True; why.append("Timed Up and Go 20 s or more")
    nutrition = r["mna"] <= CUT["mna"]
    if nutrition: why.append("Nutritional risk (MNA 11 or less)")
    level = 2 if screen and function else 1 if (screen or function or nutrition) else 0
    return level, why

class Clipper(BaseEstimator, TransformerMixin):
    """Limit outliers to the 1st-99th percentile learned from training data."""
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(np.asarray(X, float), [1, 99], axis=0); return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

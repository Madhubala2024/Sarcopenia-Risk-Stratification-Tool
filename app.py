import joblib, numpy as np, pandas as pd, shap, streamlit as st
from core import *

st.set_page_config(page_title="Sarcopenia risk stratification", layout="wide")
B = st.cache_resource(lambda: joblib.load("model.joblib"))()
d = B["data"]
st.title("Sarcopenia risk stratification")
st.caption("Research prototype for screening. It does not diagnose sarcopenia and is not clinically validated.")
assess_tab = st.container()

LABELS = dict(age="Age (years)", sex="Sex", sarcf="SARC-F (0-10)", calf="Calf circumference (cm)",
 chair="30 s chair stand (repetitions)", sppb="SPPB (0-12)", tug="Timed Up and Go (s)",
 mna="MNA screening (0-14)", ipaq="IPAQ (MET-min/week)", waist="Waist (cm)", arm="Arm (cm)",
 wrist="Wrist (cm)", frail="FRAIL (0-5)", yesavage="Yesavage", gad7="GAD-7", pfeiffer="Pfeiffer errors",
 satisfaction="Life satisfaction", education="Education (code)", zone="Zone (code)",
 stratum="Socioeconomic stratum", marital="Marital status (code)", insurance="Health insurance (code)",
 occupation="Occupation (code)")

with assess_tab:
    with st.form("person"):
        cols, r = st.columns(4), {}
        for i, f in enumerate(d.columns):
            box, s = cols[i % 4], d[f].dropna()
            if f == "sex":
                r[f] = box.selectbox("Sex", [1-MALE, MALE], format_func=lambda v: "Male" if v == MALE else "Female")
            elif f in NOMINAL + ["education","zone","stratum"]:
                r[f] = box.selectbox(LABELS[f], sorted(s.unique().astype(int)))
            else:
                r[f] = box.number_input(LABELS[f], float(s.min()), float(s.max()), float(s.median()))
        st.markdown("Optional measurements (leave at 0 if not measured)")
        a, b = st.columns(2)
        grip = a.number_input("Handgrip strength (kg)", 0.0, 80.0, 0.0)
        asmi = b.number_input("Appendicular muscle mass index (kg/m²)", 0.0, 15.0, 0.0)
        go = st.form_submit_button("Assess risk", type="primary")
    if go:
        level, why = assess(r)
        [st.success, st.warning, st.error][level](f"**{LEVELS[level]} risk** by clinical screening rules")
        st.write("Reasons: " + ("; ".join(why) if why else "no indicators met."))
        male = r["sex"] == MALE
        if grip:
            st.write("Handgrip: " + ("low strength, probable sarcopenia" if grip < (27 if male else 16) else "not low"))
        if asmi:
            st.write("Muscle mass: " + ("low" if asmi < (7.0 if male else 5.5) else "not low"))
        st.info(["Encourage activity and good nutrition; rescreen yearly.",
                 "Recommend clinical review, grip strength test and nutrition assessment.",
                 "Refer for full assessment: grip strength and muscle mass (DXA or BIA)."][level])
        for set_name, (name, feats, model) in B["models"].items():
            X = pd.DataFrame([r])[feats]
            p = model.predict_proba(X)[0]; k = int(p.argmax())
            st.subheader(f"Model estimate: {set_name.lower()}")
            st.write(f"{name}: " + ", ".join(f"{l} {v:.0%}" for l, v in zip(LEVELS, p)))
            with st.spinner("Explaining the estimate"):
                f = lambda a: model.predict_proba(pd.DataFrame(a, columns=feats))
                bg = d[feats].fillna(d[feats].median()).sample(50, random_state=1)
                sv = shap.PermutationExplainer(f, bg.values, seed=1)(X.fillna(bg.median()).values).values[0, :, 2]
            top = pd.Series(sv, index=[LABELS[c] for c in feats]).sort_values(key=abs, ascending=False).head(8)
            st.caption("SHAP: what raises (positive) or lowers (negative) the High-risk probability")
            st.bar_chart(top, horizontal=True)


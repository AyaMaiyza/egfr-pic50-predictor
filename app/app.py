"""EGFR pIC50 predictor.

Serves the tuned scaffold-split XGBoost model and, with every prediction,
the error that model actually made on held-out compounds of comparable
similarity to the training set.

The honesty rules this app is built around:

  1. A prediction is never shown without its measured error band.
  2. Below the similarity range where error was measured on a usable number
     of compounds, no band is quoted at all - the app says it does not know.
  3. The lowest similarity bin in the source table has n=2 and an RMSE of
     0.356, the smallest in the table. Shown as-is it would hand the most
     reassuring error bar to the most novel compound. It is suppressed.
  4. The model ranks better than it predicts absolute values, and says so.
"""

import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from features import FeatureBuilder, max_tanimoto

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

# Below this, the measured-error table rests on too few compounds to quote.
MIN_SIM_FOR_BAND = 0.4
MIN_N_FOR_BAND = 30

st.set_page_config(page_title="EGFR pIC50 predictor", layout="wide")


@st.cache_resource
def load_everything():
    import joblib
    fb = FeatureBuilder(ASSETS)
    model = joblib.load(os.path.join(ASSETS, "model.joblib"))
    train_fp = np.load(os.path.join(ASSETS, "train_fp.npy"))
    with open(os.path.join(ASSETS, "model_card.json"), encoding="utf-8") as fh:
        card = json.load(fh)
    err_path = os.path.join(ASSETS, "error_by_similarity.csv")
    err = pd.read_csv(err_path) if os.path.isfile(err_path) else None
    return fb, model, train_fp, card, err


def parse_bin(label):
    """'[0.6, 0.8)' -> (0.6, 0.8)."""
    nums = label.strip("[]()").split(",")
    return float(nums[0]), float(nums[1])


def band_for(sim, err):
    """Measured RMSE for this similarity, or None with a reason."""
    if err is None:
        return None, "no measured error table was exported"
    if sim < MIN_SIM_FOR_BAND:
        return None, (
            "this compound is less similar to the training set than the range "
            "where error was measured on enough compounds to be meaningful")
    for _, row in err.iterrows():
        lo, hi = parse_bin(str(row["sim_bin"]))
        if lo <= sim < hi:
            if int(row["n"]) < MIN_N_FOR_BAND:
                return None, ("only %d held-out compounds fall in this "
                              "similarity range" % int(row["n"]))
            return (float(row["RMSE"]), float(row["MAE"]), int(row["n"])), None
    return None, "similarity falls outside every measured band"


fb, model, train_fp, card, err = load_everything()

_HEADER = os.path.join(ASSETS, "header.png")
if os.path.isfile(_HEADER):
    # width= and use_container_width= swapped roles across Streamlit
    # releases; try the current spelling and fall back rather than let the
    # banner take down the page it decorates.
    try:
        st.image(_HEADER, width="stretch")
    except Exception:
        st.image(_HEADER, use_container_width=True)

tab_predict, tab_why = st.tabs(["Predict", "Why these numbers"])

with tab_predict:
    st.title("EGFR pIC50 predictor")
    st.caption(
        "Tuned XGBoost on RDKit descriptors and ECFP4, trained under a "
        "scaffold-aware split. Predicts pIC50 (-log10 M): higher is more potent."
    )

    smiles = st.text_area(
        "SMILES, one per line",
        value="CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
        height=110,
        help="The default is imatinib, which is not an EGFR drug - replace it.")

    if st.button("Predict", type="primary"):
        lines = [s.strip() for s in smiles.splitlines() if s.strip()]
        if not lines:
            st.warning("Enter at least one SMILES string.")
        else:
            rows = []
            for s in lines:
                mol = fb.parse(s)
                if mol is None:
                    rows.append({"SMILES": s, "pIC50": None,
                                 "note": "could not be parsed"})
                    continue
                feat, fp, failed = fb.build(mol)
                if feat.shape[0] != fb.n_features:
                    rows.append({"SMILES": s, "pIC50": None,
                                 "note": "feature width mismatch"})
                    continue
                pred = float(model.predict(feat.reshape(1, -1))[0])
                sim, _ = max_tanimoto(fp, train_fp)
                band, reason = band_for(sim, err)

                note = ""
                if failed:
                    note = ("%d descriptor(s) could not be computed and were "
                            "set to the training median" % len(failed))
                rows.append({
                    "SMILES": s,
                    "pIC50": round(pred, 2),
                    "IC50 (nM)": round(10 ** (9 - pred), 1),
                    "nearest training similarity": round(sim, 3),
                    "measured error (RMSE)": (round(band[0], 2) if band
                                              else None),
                    "note": note or ("no error band: " + reason if reason
                                     else ""),
                })

            out = pd.DataFrame(rows)
            st.dataframe(out, use_container_width=True, hide_index=True)

            # Count only compounds that were actually predicted. A SMILES
            # that could not be parsed has no band either, but it is not a
            # compound outside the measured similarity range, and saying so
            # would miscount the warning.
            predicted = out["pIC50"].notna()
            n_pred = int(predicted.sum())
            bands = out["measured error (RMSE)"] if \
                "measured error (RMSE)" in out.columns else None
            n_band = int(bands[predicted].notna().sum()) if bands is not None \
                else 0
            if n_pred and n_band < n_pred:
                st.warning(
                    "%d of %d predicted compounds fall outside the similarity "
                    "range where this model's error has been measured. For "
                    "those, the prediction is shown without an error band "
                    "because there is no honest figure to quote - not because "
                    "the prediction is precise."
                    % (n_pred - n_band, n_pred))

            st.info(
                "An error of RMSE r means a typical prediction is wrong by "
                "about r log units in either direction. At r = 0.78, a "
                "predicted pIC50 of 7.0 is consistent with a true value "
                "between roughly 6.2 and 7.8, i.e. an IC50 between about "
                "16 nM and 630 nM.")

with tab_why:
    st.title("Why these numbers")

    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out RMSE", "%.3f" % card["test_RMSE"])
    c2.metric("Held-out R2", "%.3f" % card["test_R2"])
    c3.metric("Test compounds", "%d" % card["n_test"])

    st.markdown("""
### What this model is for

It ranks compounds within a chemical series better than it predicts any single
compound's potency. On chemotypes it has never seen, leave-one-scaffold-out
validation gives a mean per-scaffold Spearman correlation of **0.431** and a
mean per-scaffold R2 of **-0.006** - that is, it places a new scaffold at
roughly the right potency level but explains almost none of the variation
*within* it.

**Use it to prioritise within a series. Do not use it to decide whether an
unfamiliar scaffold is worth making.**

### What the error band means

It is not a confidence interval. It is the RMSE this model actually achieved
on held-out compounds whose similarity to the training set matches your
query's. Error falls as similarity rises:
""")

    if err is not None:
        show = err.copy()
        # Display only. The stored table's final edge is 1.01 so that a
        # similarity of exactly 1.0 falls inside the last bin; written that
        # way it reads like a similarity above 1, which cannot happen.
        # band_for() reads the real edges from err, not from this copy.
        show["sim_bin"] = show["sim_bin"].str.replace(
            "1.01)", "1.0]", regex=False)
        show.columns = ["similarity to training set", "compounds",
                        "RMSE", "MAE"]
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption(
            "The first row rests on 2 compounds. Its RMSE is the lowest in "
            "the table, which is an artefact of the sample size, not accuracy. "
            "This app suppresses any band below similarity %.1f or fewer than "
            "%d compounds rather than report it."
            % (MIN_SIM_FOR_BAND, MIN_N_FOR_BAND))

    st.markdown("""
### How much of this is the model, and how much is lookup

A k-nearest-neighbour lookup on Tanimoto similarity, which fits no model at
all, reaches **RMSE 0.8436** on the same held-out set against this model's
**0.8174**. The gain from the trained ensemble over simply retrieving the most
similar training compound is **0.026 log units**.

Every nonlinear model tried spans only **0.064 log units** on this data - gradient
boosting, random forest, SVR, a graph neural network trained on SMILES alone, and
two nearest-neighbour lookups all land between 0.8044 and 0.8684. Only the linear
Ridge baseline falls outside, at 0.9103.

The limit is the data, not the algorithm: independent published measurements of the
same compound disagree by more than 1.0 log unit in about 27% of pairs.

### Provenance
""")
    st.json(card)

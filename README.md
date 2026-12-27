# EGFR pIC50 predictor

A web app that predicts EGFR inhibitory potency (pIC50) from a SMILES string,
and reports the error the model actually made on held-out compounds of
comparable similarity to its training set.

It accompanies a study of what a scaffold-split QSAR metric does and does not
establish.

## What it predicts

pIC50, the negative base-10 logarithm of IC50 in molar units. Higher is more
potent: pIC50 7.0 is an IC50 of 100 nM.

## What it is for, and what it is not for

**For:** ranking compounds within a chemical series.

**Not for:** deciding whether an unfamiliar scaffold is worth synthesising.

That distinction is measured, not cautionary boilerplate. Under
leave-one-scaffold-out validation the model achieves a mean per-scaffold
Spearman correlation of **0.431** and a mean per-scaffold R2 of **-0.006** on
chemotypes absent from training. It places a new scaffold at roughly the right
potency level and explains almost none of the variation within it.

## How accurate is it

On a scaffold-aware held-out set of 1844 compounds: **RMSE 0.817 log units,
R2 0.591, Spearman 0.768**.

That number needs a comparison to be meaningful. A k-nearest-neighbour lookup
on Tanimoto similarity, which fits no model at all, reaches **RMSE 0.8436** on
the same set. The trained ensemble's advantage over retrieving the most similar
training compound is **0.026 log units**. Every nonlinear model tried - gradient boosting, random forest, SVR, a graph neural
network trained on SMILES alone, and two nearest-neighbour lookups - lands within
**0.064 log units** of every other (0.8044 to 0.8684). Only the linear Ridge baseline
falls outside that band, at 0.9103.

The app displays this on its second tab rather than hiding it.

## The error band

Every prediction is shown with the RMSE this model achieved on held-out
compounds whose similarity to the training set matches the query's. It is a
measured error, not a confidence interval.

Below Tanimoto similarity 0.4, **no band is quoted**. The measured-error table's
lowest bin contains two compounds and has the smallest RMSE in the table, which
is an artefact of sample size; reported as-is it would hand the most reassuring
error bar to the most novel compound. The app says it does not know instead.

## Running it locally

    pip install -r requirements.txt
    streamlit run app/app.py

`app/assets/` must contain the exported model and reference data (about 6 MB),
produced by `scripts/20_export_for_app.py` in the analysis pipeline.

## Verifying it before trusting it

`app/selftest.py` rebuilds the features of compounds the pipeline already
scored, predicts with the served model, and compares against the predictions
stored at training time. If they agree, the app's feature pipeline is the
training pipeline.

    python3 app/selftest.py --assets app/assets \
        --predictions <pipeline>/results/full_scaffold/predictions_XGBoost_desc+fp.csv

This matters because a feature vector built in a different order, or with a
different fingerprint radius, still produces a confident number - and nothing
in the interface would reveal that it is wrong.

## Model

Tuned XGBoost on 166 RDKit descriptors and 2048-bit ECFP4, trained on 7347
compounds under a Bemis-Murcko scaffold-aware split. Data: ChEMBL 37, target
CHEMBL203, retrieved 2026-12-24.

LightGBM scores marginally better (RMSE 0.8044) but is not the model served
here: the error bands come from an applicability-domain analysis computed on
the XGBoost predictions, and a point estimate from one model with an error bar
from another describes neither.

## Licence

[TO SUPPLY]

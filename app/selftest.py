#!/usr/bin/env python3
"""Prove the app rebuilds the training feature vector, before anyone trusts it.

The app recomputes descriptors and fingerprints from SMILES. If that
computation differs from the pipeline's in any way - a descriptor in a
different order, a different fingerprint radius, a different dtype - the app
still returns a confident number, and it is wrong. Nothing in the interface
would reveal it.

This test removes the doubt. It takes compounds the pipeline already scored,
rebuilds their features through the app's own code path, predicts with the
served model, and compares against the predictions stored at training time.
If the two agree, the app's features ARE the training features.

Run it on the cluster, from the pipeline root:

  python3 app/selftest.py \
      --assets app/assets \
      --predictions results/full_scaffold/predictions_XGBoost_desc+fp.csv \
      --n 200
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FeatureBuilder, max_tanimoto


def main():
    ap = argparse.ArgumentParser(description="Self-test the app's features.")
    ap.add_argument("--assets", default="app/assets")
    ap.add_argument("--predictions",
                    default="results/full_scaffold/predictions_XGBoost_desc+fp.csv")
    ap.add_argument("--n", type=int, default=200,
                    help="how many stored predictions to reproduce")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="largest acceptable disagreement in pIC50")
    args = ap.parse_args()

    import joblib

    if not os.path.isfile(args.predictions):
        print("[error] no stored predictions at %s" % args.predictions)
        return 1

    fb = FeatureBuilder(args.assets)
    model = joblib.load(os.path.join(args.assets, "model.joblib"))
    train_fp = np.load(os.path.join(args.assets, "train_fp.npy"))
    print("[info] %d descriptors + %d bits = %d features"
          % (len(fb.desc_names), fb.n_bits, fb.n_features))

    df = pd.read_csv(args.predictions)
    for col in ("smiles", "pIC50_predicted"):
        if col not in df.columns:
            print("[error] %s has no '%s' column" % (args.predictions, col))
            return 1
    df = df.dropna(subset=["smiles", "pIC50_predicted"]).head(args.n)
    print("[info] reproducing %d stored predictions" % len(df))

    diffs = []
    unparsed = 0
    imputed = 0
    width_bad = 0
    for _, row in df.iterrows():
        mol = fb.parse(str(row["smiles"]))
        if mol is None:
            unparsed += 1
            continue
        feat, fp, failed = fb.build(mol)
        if feat.shape[0] != fb.n_features:
            width_bad += 1
            continue
        if failed:
            imputed += 1
        pred = float(model.predict(feat.reshape(1, -1))[0])
        diffs.append(abs(pred - float(row["pIC50_predicted"])))

    if not diffs:
        print("[error] nothing could be compared.")
        return 1

    diffs = np.asarray(diffs)
    print()
    print("  compared          : %d" % len(diffs))
    print("  unparseable SMILES: %d" % unparsed)
    print("  wrong width       : %d" % width_bad)
    print("  needed imputation : %d" % imputed)
    print("  max  |difference| : %.3e" % diffs.max())
    print("  mean |difference| : %.3e" % diffs.mean())
    print("  within %.0e       : %d of %d"
          % (args.tol, int((diffs <= args.tol).sum()), len(diffs)))
    print()

    # These are held-out compounds, so similarity to training should be high
    # but below 1.0. A value of exactly 0 would mean the fingerprint path is
    # broken in a way the prediction comparison might not expose.
    sims = []
    for _, row in df.head(25).iterrows():
        m = fb.parse(str(row["smiles"]))
        if m is None:
            continue
        _, fpq, _ = fb.build(m)
        s, _ = max_tanimoto(fpq, train_fp)
        sims.append(s)
    if sims:
        sims = np.asarray(sims)
        print("  nearest-training similarity over %d held-out compounds:"
              % len(sims))
        print("    min %.3f | median %.3f | max %.3f"
              % (sims.min(), np.median(sims), sims.max()))
        if sims.max() <= 0.0:
            print("[FAIL] every similarity is zero - the fingerprint path is "
                  "broken.")
            return 1

    ok = diffs.max() <= args.tol
    if ok:
        print("[ok] the app reproduces the stored predictions. Its feature "
              "pipeline is the training pipeline.")
        return 0
    print("[FAIL] the app does NOT reproduce the stored predictions. Do not "
          "serve it. The feature vector differs from the one the model was "
          "trained on, and every number it returns would be wrong in a way "
          "the interface cannot show.")
    worst = int(np.argmax(diffs))
    print("       worst disagreement: %.4f log units on row %d"
          % (diffs.max(), worst))
    return 1


if __name__ == "__main__":
    sys.exit(main())

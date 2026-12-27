"""Rebuild the training feature vector for a new molecule.

This file exists so that the app cannot drift from the pipeline. Every
decision here is copied from scripts/04_features.py and then CHECKED against
the exported artefacts at load time:

  - descriptors come from Descriptors._descList, selected BY NAME in the
    order feature_names.json records, not by position
  - the fingerprint generator is constructed with the radius and bit count
    from fp_config.json, not with literals

Position-based selection would be the obvious shortcut and would be wrong:
the RDKit descriptor list changes between releases, so column 97 under one
version is not column 97 under another. Name-based selection fails loudly
instead, which is what we want.
"""

import json
import os

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# name -> callable, for every descriptor this RDKit build provides
_DESC_BY_NAME = {name: fn for name, fn in Descriptors._descList}


class FeatureBuilder:
    def __init__(self, assets_dir):
        with open(os.path.join(assets_dir, "feature_names.json"),
                  encoding="utf-8") as fh:
            self.desc_names = json.load(fh)["descriptors"]
        with open(os.path.join(assets_dir, "fp_config.json"),
                  encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.n_bits = int(cfg["n_bits"])
        self.radius = int(cfg["radius"])

        # Fail at start-up, not per prediction. If this RDKit build does not
        # provide a descriptor the model was trained on, there is no honest
        # way to produce that column and the app must not open.
        missing = [n for n in self.desc_names if n not in _DESC_BY_NAME]
        if missing:
            raise RuntimeError(
                "This RDKit build is missing %d descriptor(s) the model was "
                "trained on: %s. The model cannot be served under this "
                "version." % (len(missing), ", ".join(missing[:8])))

        self.fns = [_DESC_BY_NAME[n] for n in self.desc_names]
        self.gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits)

        med_path = os.path.join(assets_dir, "desc_median.npy")
        self.median = (np.load(med_path) if os.path.isfile(med_path)
                       else np.zeros(len(self.desc_names)))

    @property
    def n_features(self):
        return len(self.desc_names) + self.n_bits

    def parse(self, smiles):
        return Chem.MolFromSmiles(smiles)

    def build(self, mol):
        """Return (feature_row, fingerprint_bits, list_of_failed_descriptors)."""
        vals = np.empty(len(self.fns), dtype=float)
        failed = []
        for i, (name, fn) in enumerate(zip(self.desc_names, self.fns)):
            try:
                v = float(fn(mol))
            except Exception:
                v = np.nan
            if not np.isfinite(v):
                failed.append(name)
                v = float(self.median[i])
            vals[i] = v

        fp = self.gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        # float32, and descriptors before fingerprints, because training built
        # the matrix as np.hstack([X_desc, X_fp]) with X_desc stored float32.
        # Matching the dtype as well as the order is what lets the self-test
        # reproduce stored predictions exactly rather than approximately.
        row = np.concatenate([vals, fp.astype(float)]).astype(np.float32)
        return row, fp, failed


def max_tanimoto(query_bits, packed_train):
    """Highest Tanimoto similarity between one query and the training set.

    packed_train is bit-packed (np.packbits along axis 1), which is how the
    export stores it; unpacking 7347 x 2048 bits on every query would cost
    15 MB of allocation per prediction for no benefit.
    """
    q = np.packbits(query_bits.astype(bool))
    both = np.bitwise_and(packed_train, q)
    either = np.bitwise_or(packed_train, q)
    inter = np.unpackbits(both, axis=1).sum(axis=1).astype(float)
    union = np.unpackbits(either, axis=1).sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    idx = int(np.argmax(sim))
    return float(sim[idx]), idx

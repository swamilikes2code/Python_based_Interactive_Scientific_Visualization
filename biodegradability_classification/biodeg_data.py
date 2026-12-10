"""Data shared by every Bokeh session of the biodegradability module.

Bokeh runs the app script again for each browser session, so an lru_cache
defined in the script starts empty for every user, and each user who trained
on a fingerprint dataset kept a private 70 MB copy of it. This module is
imported once per server process, so each dataset is read once and shared.
The returned objects are shared: callers must not modify them in place.
"""
import os
from functools import lru_cache

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATASET_PATHS = tuple(os.path.join(DATA_DIR, f"option_{index}.csv") for index in range(1, 5))


@lru_cache(maxsize=4)
def load_dataset(data_index):
    data = pd.read_csv(DATASET_PATHS[data_index], na_filter=False, low_memory=False)
    features = data.iloc[:, 3:]
    # Fingerprint datasets hold 0/1 bits: uint8 stores them in 1/8 of the
    # memory of int64, and scikit-learn sees exactly the same values.
    if data_index > 0 and all(dtype.kind in "iu" for dtype in features.dtypes) \
            and features.min().min() >= 0 and features.max().max() <= 1:
        data = pd.concat([data.iloc[:, :3], features.astype(np.uint8)], axis=1)
    return data


@lru_cache(maxsize=4)
def table_preview(data_index):
    preview = pd.read_csv(DATASET_PATHS[data_index], nrows=15, usecols=range(10), na_filter=False)
    return preview.round(3) if data_index == 0 else preview


@lru_cache(maxsize=1)
def dataset_molecules():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    smiles =pd.read_csv(DATASET_PATHS[0], usecols=["SMILES"], na_filter=False)["SMILES"]
    return tuple(Chem.MolFromSmiles(value) for value in smiles)


@lru_cache(maxsize=3)
def dataset_fingerprints(kind):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    molecules = dataset_molecules()
    if kind == 'morgan':
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=2048)
        return tuple(generator.GetFingerprint(mol) for mol in molecules)
    if kind == 'ecfp':
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        return tuple(generator.GetFingerprint(mol) for mol in molecules)
    if kind == 'path':
        return tuple(Chem.RDKFingerprint(mol, maxPath=2) for mol in molecules)
    raise ValueError(f"Unknown fingerprint kind: {kind}")


@lru_cache(maxsize=512)
def lookup_iupac_name(smiles):
    import pubchempy

    return pubchempy.get_compounds(smiles, namespace='smiles')[0].iupac_name

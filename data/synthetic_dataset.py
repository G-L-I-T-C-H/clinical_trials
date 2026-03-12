"""
data/synthetic_dataset.py
──────────────────────────
Generates a realistic synthetic clinical-trial dataset when real datasets
(TrialBench, SCT, MIMIC-IV) are not yet downloaded.

Each sample contains:
  - trial_text        : eligibility-criteria description (string)
  - smiles            : drug SMILES string
  - patient_features  : 32-dim numeric vector
  - image_features    : 64-dim imaging proxy (random; replace with MONAI)
  - demographic_group : 0 or 1 (for fairness evaluation)
  - labels            : dict with success / safety_risk / efficacy_risk / dropout
"""

import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

# ── sample SMILES strings (real drug molecules) ──────────────────────────────
SMILES_POOL: List[str] = [
    "CC(=O)Oc1ccccc1C(=O)O",            # aspirin
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",  # testosterone
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",    # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",      # ibuprofen
    "O=C(O)c1ccccc1O",                  # salicylic acid
    "CC(=O)Nc1ccc(O)cc1",              # paracetamol
    "OC(=O)C1CCCN1",                   # proline
    "Clc1ccc(cc1)C(c1ccc(Cl)cc1)C(Cl)(Cl)Cl",  # DDT (placeholder)
    "c1ccc2ccccc2c1",                   # naphthalene
    "C1COCCN1",                         # morpholine
]

# ── sample eligibility text fragments ────────────────────────────────────────
TEXT_TEMPLATES: List[str] = [
    "Inclusion: age 18-65, diagnosed with {condition}. "
    "Exclusion: prior {drug} therapy, renal impairment.",
    "Adults with {condition} eligible if ECOG ≤ 2. "
    "No prior {drug} within 6 months.",
    "Patients aged ≥ 18 with confirmed {condition}. "
    "Exclusion: pregnancy, severe hepatic dysfunction, allergy to {drug}.",
    "Phase II randomized trial for {condition}. "
    "Must have failed at least one prior {drug} regimen.",
    "Open-label study. Criteria: {condition} stage III/IV, "
    "no concurrent {drug} treatment.",
]

CONDITIONS = ["NSCLC", "breast cancer", "T2DM", "hypertension", "CKD",
              "Alzheimer's disease", "rheumatoid arthritis", "melanoma"]
DRUGS_TEXT  = ["pembrolizumab", "metformin", "atorvastatin", "adalimumab",
               "trastuzumab", "osimertinib", "semaglutide", "ibrutinib"]


def _random_text() -> str:
    tmpl = random.choice(TEXT_TEMPLATES)
    return tmpl.format(
        condition=random.choice(CONDITIONS),
        drug=random.choice(DRUGS_TEXT),
    )


def _random_patient_features(rng: np.random.Generator) -> np.ndarray:
    """32-dim feature vector: age, vitals, labs, comorbidity flags."""
    feats = np.zeros(32, dtype=np.float32)
    feats[0]  = rng.uniform(18, 85)           # age
    feats[1]  = rng.uniform(55, 130)          # weight kg
    feats[2]  = rng.uniform(150, 195)         # height cm
    feats[3]  = rng.uniform(60, 180)          # systolic BP
    feats[4]  = rng.uniform(40, 110)          # diastolic BP
    feats[5]  = rng.uniform(4.0, 12.0)        # haemoglobin
    feats[6]  = rng.uniform(60, 120)          # creatinine
    feats[7]  = rng.uniform(0, 6)             # ECOG score (0-4)
    feats[8]  = float(rng.integers(0, 2))     # diabetes
    feats[9]  = float(rng.integers(0, 2))     # hypertension
    feats[10] = float(rng.integers(0, 2))     # cardiac disease
    feats[11] = float(rng.integers(0, 4))     # prior therapies count
    # remaining dims: random lab values
    feats[12:] = rng.standard_normal(20).astype(np.float32)
    return feats


def _random_labels(rng: np.random.Generator, patient_feats: np.ndarray) -> Dict[str, float]:
    """
    Weakly correlated labels so the model has a learnable signal.
    """
    age_norm   = (patient_feats[0] - 18) / (85 - 18)
    comorbid   = patient_feats[8] + patient_feats[9] + patient_feats[10]
    base       = 0.65 - 0.15 * age_norm - 0.05 * comorbid + rng.normal(0, 0.1)
    success    = float(np.clip(base, 0.0, 1.0))
    safety     = float(np.clip(1 - base + rng.normal(0, 0.05), 0.0, 1.0))
    efficacy   = float(np.clip(base + rng.normal(0, 0.08), 0.0, 1.0))
    dropout    = float(np.clip(age_norm * 0.3 + rng.normal(0, 0.1), 0.0, 1.0))
    return {
        "success":       success,
        "safety_risk":   safety,
        "efficacy_risk": 1.0 - efficacy,
        "dropout":       dropout,
        "success_label": int(success >= 0.5),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(
    n_samples: int = 2000,
    missing_rate: float = 0.15,
    seed: int = 42,
    save_dir: str = "data/raw",
) -> pd.DataFrame:
    """
    Generate and (optionally) save a synthetic clinical-trial dataset.

    Parameters
    ----------
    n_samples    : number of trial records
    missing_rate : fraction of patient features to mask with NaN
    seed         : RNG seed
    save_dir     : directory to write CSV; None to skip saving

    Returns
    -------
    pd.DataFrame with columns:
        trial_id, trial_text, smiles, patient_feat_* (32),
        image_feat_* (64), demographic_group,
        success, safety_risk, efficacy_risk, dropout, success_label
    """
    random.seed(seed)
    rng = np.random.default_rng(seed)

    rows = []
    for i in range(n_samples):
        text   = _random_text()
        smiles = random.choice(SMILES_POOL)
        p_feat = _random_patient_features(rng)
        i_feat = rng.standard_normal(64).astype(np.float32)   # imaging proxy
        demo   = int(rng.random() < 0.40)                     # 0=majority, 1=minority
        labels = _random_labels(rng, p_feat)

        row: Dict = {
            "trial_id":         f"TRIAL_{i:05d}",
            "trial_text":       text,
            "smiles":           smiles,
            "demographic_group": demo,
        }
        for j, v in enumerate(p_feat):
            row[f"patient_feat_{j}"] = v
        for j, v in enumerate(i_feat):
            row[f"image_feat_{j}"] = v
        row.update(labels)
        rows.append(row)

    df = pd.DataFrame(rows)

    # ── simulate missingness ──────────────────────────────────────────────────
    patient_cols = [c for c in df.columns if c.startswith("patient_feat_")]
    mask = rng.random(size=(len(df), len(patient_cols))) < missing_rate
    df_patient = df[patient_cols].values.astype(float)
    df_patient[mask] = np.nan
    df[patient_cols] = df_patient

    # ── save ──────────────────────────────────────────────────────────────────
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(save_dir) / "synthetic_trials.csv"
        df.to_csv(out_path, index=False)
        print(f"[dataset] Saved {len(df)} samples → {out_path}")

    return df


def load_or_generate(
    path: str = "data/raw/synthetic_trials.csv",
    **kwargs,
) -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        print(f"[dataset] Loading existing dataset from {p}")
        return pd.read_csv(p)
    print("[dataset] Dataset not found – generating synthetic data …")
    return generate_synthetic_dataset(save_dir=str(p.parent), **kwargs)


if __name__ == "__main__":
    df = generate_synthetic_dataset()
    print(df.shape)
    print(df.head(2).T)

"""
preprocessing/preprocessor.py
──────────────────────────────
Multimodal preprocessing pipeline:
  1. Text         → BioGPT token-ids / cached embeddings
  2. Molecules    → RDKit Morgan fingerprints (2048-bit)
  3. Patient data → imputation + normalisation (VAE handles residual missingness)
  4. Imaging      → MONAI-style intensity normalisation on proxy vectors

All transforms are stateless callables so they can be used inside a
torch Dataset or applied offline.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── optional heavy deps ──────────────────────────────────────────────────────
try:
    from transformers import AutoTokenizer, AutoConfig
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False
    logger.warning("transformers not installed – text will use random embeddings")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    _RDKIT_AVAILABLE = True
except ImportError:
    _RDKIT_AVAILABLE = False
    logger.warning("rdkit not installed – molecules will use random fingerprints")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Text preprocessing (BioGPT tokeniser)
# ─────────────────────────────────────────────────────────────────────────────

class TextPreprocessor:
    """
    Tokenises clinical-trial eligibility text using BioGPT tokeniser.
    Returns input_ids and attention_mask tensors ready for the BioGPT encoder.
    """

    def __init__(
        self,
        model_name: str = "microsoft/biogpt",
        max_length: int = 512,
    ) -> None:
        self.max_length = max_length
        if _HF_AVAILABLE:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                logger.info(f"[TextPreprocessor] Loaded tokeniser: {model_name}")
            except Exception as e:
                logger.warning(f"[TextPreprocessor] Could not load tokeniser: {e}")
                self.tokenizer = None
        else:
            self.tokenizer = None

    def __call__(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        if self.tokenizer is not None:
            enc = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            return {"input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"]}
        # Fallback: random integer ids
        B, L = len(texts), self.max_length
        return {
            "input_ids":      torch.randint(0, 30000, (B, L)),
            "attention_mask": torch.ones(B, L, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Molecular preprocessing (RDKit Morgan fingerprints)
# ─────────────────────────────────────────────────────────────────────────────

class MolecularPreprocessor:
    """
    Converts SMILES strings to Morgan (circular) fingerprints via RDKit.
    Falls back to random binary vectors when RDKit is unavailable.
    """

    def __init__(self, n_bits: int = 2048, radius: int = 2) -> None:
        self.n_bits = n_bits
        self.radius = radius

    def smiles_to_fp(self, smiles: str) -> np.ndarray:
        if _RDKIT_AVAILABLE:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logger.debug(f"[MolPreprocessor] Invalid SMILES: {smiles!r} → zeros")
                return np.zeros(self.n_bits, dtype=np.float32)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, self.n_bits)
            arr = np.zeros(self.n_bits, dtype=np.float32)
            from rdkit.DataStructs import ConvertToNumpyArray
            ConvertToNumpyArray(fp, arr)
            return arr
        # Fallback
        rng = np.random.default_rng(abs(hash(smiles)) % (2**31))
        return rng.integers(0, 2, size=self.n_bits).astype(np.float32)

    def __call__(self, smiles_list: List[str]) -> torch.Tensor:
        fps = [self.smiles_to_fp(s) for s in smiles_list]
        return torch.tensor(np.stack(fps), dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Patient-feature preprocessing
# ─────────────────────────────────────────────────────────────────────────────

class PatientPreprocessor:
    """
    Handles structured patient features:
      - Median imputation for missing values (initial; VAE refines)
      - StandardScaler normalisation
      - Returns a missing-value mask (True = was missing)
    """

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler  = StandardScaler()
        self._fitted = False

    def fit(self, X: np.ndarray) -> "PatientPreprocessor":
        self.imputer.fit(X)
        X_imp = self.imputer.transform(X)
        self.scaler.fit(X_imp)
        self._fitted = True
        return self

    def transform(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        X_scaled : (N, D) float32 – imputed + scaled
        mask     : (N, D) bool   – True where original value was NaN
        """
        missing_mask = np.isnan(X)
        X_imp    = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp).astype(np.float32)
        return X_scaled, missing_mask

    def fit_transform(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(X)
        return self.transform(X)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Imaging preprocessing (MONAI-style; proxy for real scans)
# ─────────────────────────────────────────────────────────────────────────────

class ImagingPreprocessor:
    """
    Applies intensity normalisation and clipping to imaging feature vectors.
    In production replace with a real MONAI transform chain operating on 3-D
    volumes (NIfTI / DICOM).
    """

    def __init__(self, clip_percentile: float = 99.0) -> None:
        self.clip_pct = clip_percentile
        self._p_low:  Optional[float] = None
        self._p_high: Optional[float] = None
        self._mean:   Optional[np.ndarray] = None
        self._std:    Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "ImagingPreprocessor":
        self._p_low  = float(np.percentile(X,  (100 - self.clip_pct) / 2))
        self._p_high = float(np.percentile(X,  self.clip_pct))
        X_clipped    = np.clip(X, self._p_low, self._p_high)
        self._mean   = X_clipped.mean(axis=0, keepdims=True)
        self._std    = X_clipped.std(axis=0,  keepdims=True) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_clipped  = np.clip(X, self._p_low, self._p_high)
        X_norm     = (X_clipped - self._mean) / self._std
        return X_norm.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Combined pipeline
# ─────────────────────────────────────────────────────────────────────────────

class ClinicalTrialPreprocessor:
    """
    Orchestrates all modality preprocessors over a DataFrame.
    """

    def __init__(self, cfg: Dict) -> None:
        self.text_pp    = TextPreprocessor(
            model_name=cfg["model"]["biogpt_model"],
            max_length =cfg["model"]["text_max_length"],
        )
        self.mol_pp     = MolecularPreprocessor(
            n_bits=cfg["model"]["mol_fp_bits"],
        )
        self.patient_pp = PatientPreprocessor()
        self.imaging_pp = ImagingPreprocessor()

    # ── column helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _patient_cols(df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if c.startswith("patient_feat_")]

    @staticmethod
    def _image_cols(df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if c.startswith("image_feat_")]

    # ── fit (on training split only) ─────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> "ClinicalTrialPreprocessor":
        p_cols = self._patient_cols(df)
        i_cols = self._image_cols(df)
        self.patient_pp.fit(df[p_cols].values)
        self.imaging_pp.fit(df[i_cols].values)
        return self

    # ── transform ────────────────────────────────────────────────────────────
    def transform(self, df: pd.DataFrame) -> Dict[str, object]:
        p_cols = self._patient_cols(df)
        i_cols = self._image_cols(df)

        # Patient
        patient_arr, missing_mask = self.patient_pp.transform(df[p_cols].values)

        # Imaging
        imaging_arr = self.imaging_pp.transform(df[i_cols].values)

        # Molecular
        mol_fp = self.mol_pp(df["smiles"].tolist())   # (N, 2048) tensor

        # Text (returns dict of tensors)
        text_enc = self.text_pp(df["trial_text"].tolist())

        # Labels
        label_cols = ["success", "safety_risk", "efficacy_risk", "dropout"]
        labels = torch.tensor(
            df[label_cols].values.astype(np.float32), dtype=torch.float32
        )
        success_label = torch.tensor(
            df["success_label"].values.astype(np.int64), dtype=torch.long
        )
        demo = torch.tensor(
            df["demographic_group"].values.astype(np.int64), dtype=torch.long
        )

        return {
            "text":           text_enc,
            "mol_fp":         mol_fp,
            "patient_feats":  torch.tensor(patient_arr, dtype=torch.float32),
            "missing_mask":   torch.tensor(missing_mask, dtype=torch.bool),
            "image_feats":    torch.tensor(imaging_arr, dtype=torch.float32),
            "labels":         labels,
            "success_label":  success_label,
            "demographic":    demo,
        }

    def fit_transform(self, df: pd.DataFrame) -> Dict[str, object]:
        self.fit(df)
        return self.transform(df)
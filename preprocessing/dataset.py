"""
preprocessing/dataset.py
─────────────────────────
PyTorch Dataset that wraps the preprocessed tensors and a DataLoader factory.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from data.synthetic_dataset import load_or_generate
from preprocessing.preprocessor import ClinicalTrialPreprocessor
from utils.helpers import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ClinicalTrialDataset(Dataset):
    """
    Each item is a flat dict of tensors for one clinical-trial record.
    """

    def __init__(self, processed: Dict[str, object], indices: np.ndarray) -> None:
        self.data    = processed
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        i = self.indices[idx]
        item = {
            "input_ids":      self.data["text"]["input_ids"][i],
            "attention_mask": self.data["text"]["attention_mask"][i],
            "mol_fp":         self.data["mol_fp"][i],
            "patient_feats":  self.data["patient_feats"][i],
            "missing_mask":   self.data["missing_mask"][i],
            "image_feats":    self.data["image_feats"][i],
            "labels":         self.data["labels"][i],          # (4,) float
            "success_label":  self.data["success_label"][i],   # scalar long
            "demographic":    self.data["demographic"][i],     # scalar long
        }
        return item


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    cfg: Dict,
    data_path: str = "data/raw/synthetic_trials.csv",
) -> Tuple[DataLoader, DataLoader, DataLoader, ClinicalTrialPreprocessor]:
    """
    Returns (train_loader, val_loader, test_loader, preprocessor).
    """
    # 1. Load / generate dataset
    df = load_or_generate(
        path=data_path,
        n_samples=cfg["data"]["synthetic_samples"],
        missing_rate=cfg["data"]["missing_rate"],
        seed=cfg["project"]["seed"],
    )
    logger.info(f"[data] Dataset shape: {df.shape}")

    N = len(df)
    rng = np.random.default_rng(cfg["project"]["seed"])
    indices = rng.permutation(N)

    n_test = int(N * cfg["data"]["test_split"])
    n_val  = int(N * cfg["data"]["val_split"])
    n_train = N - n_val - n_test

    train_idx = indices[:n_train]
    val_idx   = indices[n_train : n_train + n_val]
    test_idx  = indices[n_train + n_val :]

    # 2. Fit preprocessor on training split only
    train_df = df.iloc[train_idx]
    pp = ClinicalTrialPreprocessor(cfg)
    pp.fit(train_df)

    # 3. Transform full dataset (indices handle splits)
    processed = pp.transform(df)

    # 4. Wrap in Datasets
    train_ds = ClinicalTrialDataset(processed, train_idx)
    val_ds   = ClinicalTrialDataset(processed, val_idx)
    test_ds  = ClinicalTrialDataset(processed, test_idx)

    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=nw, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    logger.info(
        f"[data] Splits → train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )
    return train_loader, val_loader, test_loader, pp

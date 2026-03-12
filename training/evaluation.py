"""
training/evaluation.py
───────────────────────
Evaluation metrics:
  - AUC (per task + macro)
  - F1 score
  - Accuracy
  - Fairness: ΔAUC between demographic groups
  - Calibration: ECE (Expected Calibration Error)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    average_precision_score,
)

TASK_NAMES = ["success", "safety_risk", "efficacy_risk", "dropout"]


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Per-task metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_task_metrics(
    probs:  np.ndarray,   # (N, 4) – sigmoid probabilities
    labels: np.ndarray,   # (N, 4) – ground-truth in [0,1]
    threshold: float = 0.5,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    aucs, f1s = [], []

    for i, name in enumerate(TASK_NAMES):
        y_true = labels[:, i]
        y_prob = probs[:, i]
        y_pred = (y_prob >= threshold).astype(int)
        y_bin  = (y_true >= threshold).astype(int)

        try:
            auc = roc_auc_score(y_bin, y_prob)
        except ValueError:
            auc = float("nan")

        f1 = f1_score(y_bin, y_pred, zero_division=0)
        acc = accuracy_score(y_bin, y_pred)

        metrics[f"{name}_auc"] = auc
        metrics[f"{name}_f1"]  = f1
        metrics[f"{name}_acc"] = acc
        aucs.append(auc)
        f1s.append(f1)

    metrics["macro_auc"] = float(np.nanmean(aucs))
    metrics["macro_f1"]  = float(np.mean(f1s))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Fairness metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_fairness_metrics(
    probs:      np.ndarray,   # (N, 4)
    labels:     np.ndarray,   # (N, 4)
    demo_group: np.ndarray,   # (N,)  int – 0 or 1
    threshold:  float = 0.5,
) -> Dict[str, float]:
    """
    Compute ΔAUC = |AUC_group0 − AUC_group1| for each task.
    Lower is fairer; target ΔAUC < 0.05.
    """
    fairness: Dict[str, float] = {}
    groups = np.unique(demo_group)

    for i, name in enumerate(TASK_NAMES):
        y_true = labels[:, i]
        y_prob = probs[:, i]
        y_bin  = (y_true >= threshold).astype(int)

        group_aucs = []
        for g in groups:
            mask = demo_group == g
            if mask.sum() < 5 or len(np.unique(y_bin[mask])) < 2:
                continue
            try:
                gauc = roc_auc_score(y_bin[mask], y_prob[mask])
                group_aucs.append(gauc)
            except ValueError:
                pass

        if len(group_aucs) >= 2:
            delta = abs(group_aucs[0] - group_aucs[1])
        else:
            delta = float("nan")

        fairness[f"{name}_delta_auc"] = delta

    fairness["mean_delta_auc"] = float(np.nanmean(list(fairness.values())))
    return fairness


# ─────────────────────────────────────────────────────────────────────────────
# Expected Calibration Error
# ─────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(
    probs:  np.ndarray,  # (N,) – primary task probs
    labels: np.ndarray,  # (N,) – binary labels
    n_bins: int = 10,
) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        acc  = labels[mask].mean()
        conf = probs[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return float(ece / len(probs))


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:      torch.nn.Module,
    loader:     torch.utils.data.DataLoader,
    device:     torch.device,
    threshold:  float = 0.5,
) -> Dict[str, float]:
    """
    Run full evaluation over a DataLoader and return all metrics.
    """
    model.eval()

    all_probs  = []
    all_labels = []
    all_demo   = []

    for batch in loader:
        out = model(
            input_ids      = batch["input_ids"].to(device),
            attention_mask = batch["attention_mask"].to(device),
            mol_fp         = batch["mol_fp"].to(device),
            patient_feats  = batch["patient_feats"].to(device),
            missing_mask   = batch["missing_mask"].to(device),
            image_feats    = batch["image_feats"].to(device),
        )
        probs  = torch.sigmoid(out["task_logits"]).cpu()
        labels = batch["labels"].cpu()
        demo   = batch["demographic"].cpu()

        all_probs.append(_to_numpy(probs))
        all_labels.append(_to_numpy(labels))
        all_demo.append(_to_numpy(demo))

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_demo   = np.concatenate(all_demo,   axis=0)

    task_metrics     = compute_task_metrics(all_probs, all_labels, threshold)
    fairness_metrics = compute_fairness_metrics(all_probs, all_labels, all_demo, threshold)
    ece              = expected_calibration_error(all_probs[:, 0], (all_labels[:, 0] >= threshold).astype(int))

    return {**task_metrics, **fairness_metrics, "ece": ece}

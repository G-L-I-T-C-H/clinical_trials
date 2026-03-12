"""
training/train_pipeline.py
───────────────────────────
Three-stage training pipeline:

  Stage 1 – Contrastive Pre-training (InfoNCE)
    • Text ↔ Molecular embeddings are pulled together for the same trial
    • Trains text encoder + mol encoder jointly

  Stage 2 – Full Model Training
    • VAE loss + Multi-task prediction loss + Adversarial fairness loss
    • Cosine LR scheduler with warm-up

  Stage 3 – LoRA Fine-tuning
    • Freeze base weights, only LoRA adapters + task heads update
    • Enables efficient adaptation to sub-populations or new endpoints

Usage:
  python -m training.train_pipeline
"""

from __future__ import annotations

import os
import time
import math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from models.full_model  import ClinicalTrialSystem
from preprocessing.dataset import build_dataloaders
from training.evaluation   import evaluate
from utils.helpers import (
    load_config, set_seed, get_device, get_logger,
    save_checkpoint, load_checkpoint, move_batch_to_device,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# InfoNCE contrastive loss
# ─────────────────────────────────────────────────────────────────────────────

class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temp = temperature

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """
        z_a, z_b : (B, D) – L2-normalised embeddings from two modalities
        """
        z_a = F.normalize(z_a, dim=-1)
        z_b = F.normalize(z_b, dim=-1)
        logits = torch.matmul(z_a, z_b.T) / self.temp   # (B, B)
        labels = torch.arange(z_a.size(0), device=z_a.device)
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.T, labels)
        return (loss_a + loss_b) / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# LR scheduler factory
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(
    optimizer:    torch.optim.Optimizer,
    warmup_steps: int,
    total_steps:  int,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = CosineAnnealingLR(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=1e-7
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 – Contrastive Pre-training
# ─────────────────────────────────────────────────────────────────────────────

def pretrain_contrastive(
    model:  ClinicalTrialSystem,
    loader: torch.utils.data.DataLoader,
    cfg:    Dict,
    device: torch.device,
) -> None:
    logger.info("=== Stage 1: Contrastive Pre-training (InfoNCE) ===")
    epochs = cfg["training"]["pretrain_epochs"]
    lr     = cfg["training"]["learning_rate"]

    # Only train the two modal encoders
    params = (
        list(model.text_encoder.parameters())
        + list(model.mol_encoder.parameters())
    )
    optimizer = AdamW(params, lr=lr, weight_decay=cfg["training"]["weight_decay"])
    criterion = InfoNCELoss(temperature=0.07)
    total_steps = epochs * len(loader)
    scheduler = build_scheduler(optimizer, cfg["training"]["warmup_steps"], total_steps)

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()

            text_emb = model.text_encoder(batch["input_ids"], batch["attention_mask"])
            mol_emb  = model.mol_encoder(batch["mol_fp"])

            loss = criterion(text_emb, mol_emb)
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["training"]["grad_clip"])
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(loader)
        logger.info(f"  [Pretrain] Epoch {epoch}/{epochs}  InfoNCE={avg:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 – Full Model Training
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model:     ClinicalTrialSystem,
    loader:    torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device:    torch.device,
    cfg:       Dict,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    n = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()

        out = model(
            input_ids      = batch["input_ids"],
            attention_mask = batch["attention_mask"],
            mol_fp         = batch["mol_fp"],
            patient_feats  = batch["patient_feats"],
            missing_mask   = batch["missing_mask"],
            image_feats    = batch["image_feats"],
        )

        # VAE loss
        vae_total, vae_recon, vae_kl = model.vae.loss(
            x      = batch["patient_feats"],
            x_hat  = out["vae_recon"],
            mu     = out["vae_mu"],
            logvar = out["vae_logvar"],
            mask   = batch["missing_mask"],
        )

        # Multi-task + adversarial loss
        pred_losses = model.predictor.compute_loss(
            predictions  = out,
            labels       = batch["labels"],
            demographics = batch["demographic"],
            adv_weight   = cfg["model"]["adv_lambda"],
        )

        total_loss = pred_losses["total"] + 0.1 * vae_total

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
        optimizer.step()
        scheduler.step()

        # Accumulate
        for k, v in pred_losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        totals["vae_total"] = totals.get("vae_total", 0.0) + vae_total.item()
        n += 1

    return {k: v / n for k, v in totals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 – LoRA Fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

def finetune_lora(
    model:      ClinicalTrialSystem,
    train_loader: torch.utils.data.DataLoader,
    val_loader:   torch.utils.data.DataLoader,
    cfg:          Dict,
    device:       torch.device,
    epochs:       int = 10,
) -> None:
    logger.info("=== Stage 3: LoRA Fine-tuning ===")
    model.enable_lora(cfg)

    trainable = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"  Trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = AdamW(trainable, lr=cfg["training"]["learning_rate"] * 0.1,
                      weight_decay=cfg["training"]["weight_decay"])
    total_steps = epochs * len(train_loader)
    scheduler   = build_scheduler(optimizer, 50, total_steps)

    best_auc  = 0.0
    ckpt_path = Path(cfg["training"]["checkpoint_dir"]) / "best_lora.pt"

    for epoch in range(1, epochs + 1):
        losses = train_epoch(model, train_loader, optimizer, scheduler, device, cfg)
        metrics = evaluate(model, val_loader, device)
        auc     = metrics.get("macro_auc", 0.0)
        delta   = metrics.get("mean_delta_auc", 999.0)
        logger.info(
            f"  [LoRA] Epoch {epoch}/{epochs}  "
            f"loss={losses['total']:.4f}  AUC={auc:.4f}  ΔAUC={delta:.4f}"
        )
        if auc > best_auc:
            best_auc = auc
            save_checkpoint(model, optimizer, epoch, metrics, str(ckpt_path))


# ─────────────────────────────────────────────────────────────────────────────
# Main training entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_training(cfg_path: str = "config/config.yaml") -> ClinicalTrialSystem:
    cfg    = load_config(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["training"]["device"])
    logger.info(f"Using device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, preprocessor = build_dataloaders(cfg)

    # ── Model ────────────────────────────────────────────────────────────────
    model = ClinicalTrialSystem(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {n_params:,}")

    # ── Stage 1: Contrastive pre-training ─────────────────────────────────
    pretrain_contrastive(model, train_loader, cfg, device)

    # ── Stage 2: Full model training ─────────────────────────────────────
    logger.info("=== Stage 2: Full Model Training ===")
    optimizer   = AdamW(
        model.parameters(),
        lr           = cfg["training"]["learning_rate"],
        weight_decay = cfg["training"]["weight_decay"],
    )
    total_steps = cfg["training"]["epochs"] * len(train_loader)
    scheduler   = build_scheduler(optimizer, cfg["training"]["warmup_steps"], total_steps)

    best_auc    = 0.0
    patience    = 0
    max_patience = cfg["training"]["early_stopping_patience"]
    ckpt_path   = Path(cfg["training"]["checkpoint_dir"]) / "best_model.pt"
    Path(cfg["training"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t0     = time.time()
        losses = train_epoch(model, train_loader, optimizer, scheduler, device, cfg)
        metrics = evaluate(model, val_loader, device)

        auc   = metrics.get("macro_auc", 0.0)
        delta = metrics.get("mean_delta_auc", 999.0)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:3d}/{cfg['training']['epochs']}  "
            f"loss={losses['total']:.4f}  AUC={auc:.4f}  "
            f"ΔAUC={delta:.4f}  [{elapsed:.1f}s]"
        )

        if auc > best_auc:
            best_auc = auc
            patience = 0
            save_checkpoint(model, optimizer, epoch, metrics, str(ckpt_path))
            logger.info(f"  → Saved best checkpoint (AUC={best_auc:.4f})")
        else:
            patience += 1
            if patience >= max_patience:
                logger.info("Early stopping triggered.")
                break

    # ── Load best & test ─────────────────────────────────────────────────
    load_checkpoint(model, str(ckpt_path), device=device)
    test_metrics = evaluate(model, test_loader, device)
    logger.info("=== Test Results ===")
    for k, v in sorted(test_metrics.items()):
        logger.info(f"  {k}: {v:.4f}")

    # ── Stage 3: LoRA fine-tuning ────────────────────────────────────────
    finetune_lora(model, train_loader, val_loader, cfg, device, epochs=10)

    return model


if __name__ == "__main__":
    run_training()

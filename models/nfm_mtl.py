"""
models/nfm_mtl.py
──────────────────
Neural Factorization Machine – Multi-Task Learning (NFM-MTL) prediction head.

Architecture:
  ┌─────────────────────────────────────────────────────┐
  │ Input: fused graph embedding (B, D)                 │
  │                                                     │
  │ 1. Feature embedding layer  → (B, n_fields, E)     │
  │ 2. Bi-Interaction pooling   → (B, E)  [NFM core]   │
  │ 3. Shared MLP backbone      → (B, H_last)           │
  │ 4. Task-specific heads      → 4 × (B, 1)           │
  │    • success probability                            │
  │    • safety risk                                    │
  │    • efficacy risk                                  │
  │    • dropout probability                            │
  └─────────────────────────────────────────────────────┘

Multi-task losses:
  - BCEWithLogitsLoss for binary classification
  - MSELoss for regression targets
  - Task weights can be tuned

Adversarial fairness head:
  - Gradient Reversal Layer flips gradients → encoder forgets demographics
  - Demographic classifier on top of shared representation
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Reversal Layer
# ─────────────────────────────────────────────────────────────────────────────

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.alpha)


# ─────────────────────────────────────────────────────────────────────────────
# NFM Bi-Interaction Pooling
# ─────────────────────────────────────────────────────────────────────────────

class BiInteractionPooling(nn.Module):
    """
    NFM's core: (∑ e_i)² − ∑ e_i²  all divided by 2
    where e_i are the per-field embeddings.
    """

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        embeddings : (B, n_fields, E)
        returns    : (B, E)
        """
        sq_sum = embeddings.sum(dim=1).pow(2)       # (B, E)
        sum_sq = embeddings.pow(2).sum(dim=1)        # (B, E)
        return 0.5 * (sq_sum - sum_sq)


# ─────────────────────────────────────────────────────────────────────────────
# NFM-MTL
# ─────────────────────────────────────────────────────────────────────────────

class NFMMTL(nn.Module):
    """
    Neural Factorization Machine Multi-Task Learning predictor.

    Parameters
    ----------
    input_dim      : dimension of the fused graph embedding
    embed_dim      : NFM per-field embedding dimension
    hidden_dims    : MLP layer widths for shared backbone
    dropout        : shared backbone dropout
    num_tasks      : 4 (success, safety, efficacy, dropout)
    n_demographics : number of demographic groups (for adversarial head)
    adv_lambda     : gradient reversal strength
    adv_hidden_dim : demographic classifier hidden size
    """

    def __init__(
        self,
        input_dim:      int   = 128,
        embed_dim:      int   = 64,
        hidden_dims:    List[int] = [256, 128, 64],
        dropout:        float = 0.3,
        num_tasks:      int   = 4,
        n_demographics: int   = 2,
        adv_lambda:     float = 0.1,
        adv_hidden_dim: int   = 64,
    ) -> None:
        super().__init__()
        self.num_tasks = num_tasks
        self.embed_dim = embed_dim

        # ── Field embedding (treat input as one big field; split into chunks) ──
        self.n_fields  = 4
        field_dim      = input_dim // self.n_fields
        self.field_emb = nn.ModuleList([
            nn.Linear(field_dim, embed_dim, bias=False)
            for _ in range(self.n_fields)
        ])
        self.field_dim = field_dim

        # ── Bi-interaction pooling ────────────────────────────────────────────
        self.bi_pool = BiInteractionPooling()

        # ── Shared MLP backbone ───────────────────────────────────────────────
        layers: List[nn.Module] = []
        in_dim = embed_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        self.shared_mlp = nn.Sequential(*layers)

        # ── Task-specific prediction heads ────────────────────────────────────
        self.task_heads = nn.ModuleList([
            nn.Linear(in_dim, 1) for _ in range(num_tasks)
        ])

        # ── Adversarial demographic classifier ───────────────────────────────
        self.grl = GradientReversalLayer(alpha=adv_lambda)
        self.adv_classifier = nn.Sequential(
            nn.Linear(in_dim, adv_hidden_dim),
            nn.ReLU(),
            nn.Linear(adv_hidden_dim, n_demographics),
        )

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        graph_emb: torch.Tensor,              # (B, input_dim)
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict:
          task_logits  : (B, num_tasks)   raw logits
          adv_logits   : (B, n_demographics)
          shared_repr  : (B, H_last)      for contrastive / LoRA
        """
        # Split into fields and embed
        chunks = torch.chunk(graph_emb, self.n_fields, dim=-1)
        field_embs = torch.stack(
            [proj(c) for proj, c in zip(self.field_emb, chunks)],
            dim=1,
        )   # (B, n_fields, E)

        # Bi-interaction
        interaction = self.bi_pool(field_embs)    # (B, E)

        # Shared MLP
        shared = self.shared_mlp(interaction)     # (B, H_last)

        # Task heads
        task_logits = torch.cat(
            [head(shared) for head in self.task_heads], dim=-1
        )   # (B, num_tasks)

        # Adversarial head
        adv_logits = self.adv_classifier(self.grl(shared))

        return {
            "task_logits":  task_logits,
            "adv_logits":   adv_logits,
            "shared_repr":  shared,
        }

    # ── loss ─────────────────────────────────────────────────────────────────
    def compute_loss(
        self,
        predictions:   Dict[str, torch.Tensor],
        labels:        torch.Tensor,               # (B, 4) float in [0,1]
        demographics:  torch.Tensor,               # (B,)   long
        task_weights:  Optional[List[float]] = None,
        adv_weight:    float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns a dict of individual losses and 'total'.
        """
        logits = predictions["task_logits"]        # (B, 4)
        task_w = task_weights or [1.0] * self.num_tasks

        # Per-task BCE loss (treat all as Bernoulli)
        task_losses = []
        for i in range(self.num_tasks):
            loss_i = F.binary_cross_entropy_with_logits(
                logits[:, i], labels[:, i], reduction="mean"
            )
            task_losses.append(task_w[i] * loss_i)

        task_total = sum(task_losses)

        # Adversarial loss (demographic classifier)
        adv_loss = F.cross_entropy(
            predictions["adv_logits"], demographics, reduction="mean"
        )

        total = task_total + adv_weight * adv_loss
        return {
            "total":        total,
            "task":         task_total,
            "adv":          adv_loss,
            "success":      task_losses[0],
            "safety":       task_losses[1],
            "efficacy":     task_losses[2],
            "dropout_risk": task_losses[3],
        }


# ─────────────────────────────────────────────────────────────────────────────
# LoRA wrapper (lightweight fine-tuning on the shared MLP)
# ─────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Wraps an existing nn.Linear with low-rank adaptation matrices A and B.
    Forward: W·x + scale · (B·A)·x
    """

    def __init__(
        self,
        linear:  nn.Linear,
        rank:    int   = 8,
        alpha:   float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.linear  = linear
        self.rank    = rank
        self.scale   = alpha / rank
        in_f, out_f  = linear.in_features, linear.out_features

        self.lora_A = nn.Linear(in_f,  rank,  bias=False)
        self.lora_B = nn.Linear(rank,  out_f, bias=False)
        self.drop   = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

        # Freeze original weights
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base   = self.linear(x)
        lora   = self.lora_B(self.lora_A(self.drop(x)))
        return base + self.scale * lora


def apply_lora_to_model(
    model: NFMMTL,
    rank:    int   = 8,
    alpha:   float = 16.0,
    dropout: float = 0.05,
) -> NFMMTL:
    """
    Replace the linear layers inside the shared MLP with LoRA-wrapped versions.
    Call AFTER pre-training to enable efficient fine-tuning.
    """
    for i, layer in enumerate(model.shared_mlp):
        if isinstance(layer, nn.Linear):
            model.shared_mlp[i] = LoRALinear(layer, rank=rank, alpha=alpha, dropout=dropout)
    return model
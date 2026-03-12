"""
models/full_model.py
─────────────────────
Integrates all components into one nn.Module:

  BioGPT text encoder
       ↓
  Modal encoders (mol MLP, patient MLP, image MLP)
       ↓
  ClinicalVAE (impute missing patient features)
       ↓
  BayesianGNN (relational graph over modalities)
       ↓
  NFMMTL (multi-task predictions + fairness)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vae        import ClinicalVAE
from models.bayesian_gnn import BayesianGNN
from models.nfm_mtl    import NFMMTL, apply_lora_to_model

# ── Auto-detect model type ───────────────────────────────────────────────────
try:
    from transformers import AutoModel, AutoConfig
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False

BIOGPT_MODELS = ["microsoft/biogpt", "microsoft/biogpt-large"]


class TextEncoder(nn.Module):
    """
    Flexible text encoder — works with BioGPT, DistilBERT, or any HuggingFace
    model. Automatically detects the model type and loads it correctly.
    """

    def __init__(self, model_name: str = "microsoft/biogpt", out_dim: int = 256) -> None:
        super().__init__()
        self.out_dim     = out_dim
        self.model_name  = model_name
        self._loaded     = False
        self.hidden_size = 768   # default fallback

        if _HF_AVAILABLE:
            try:
                # Load any HuggingFace model generically via AutoModel
                self.encoder = AutoModel.from_pretrained(model_name)
                cfg = AutoConfig.from_pretrained(model_name)
                # Get hidden size — different models use different attr names
                self.hidden_size = getattr(cfg, "hidden_size",
                                   getattr(cfg, "d_model",
                                   getattr(cfg, "n_embd", 768)))
                self.proj    = nn.Linear(self.hidden_size, out_dim)
                self._loaded = True
                print(f"[TextEncoder] Loaded: {model_name}  hidden_size={self.hidden_size}")
            except Exception as e:
                print(f"[TextEncoder] Could not load {model_name}: {e} — using random embeddings")
                self.proj = nn.Linear(768, out_dim)
        else:
            self.proj = nn.Linear(768, out_dim)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self._loaded:
            out      = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            # Mean-pool over token dimension
            mask_exp = attention_mask.unsqueeze(-1).float()
            pooled   = (out.last_hidden_state * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1e-9)
        else:
            # Fallback: random embeddings (same shape)
            pooled = torch.randn(input_ids.size(0), 768, device=input_ids.device)
        return self.proj(pooled)   # (B, out_dim)


class MolEncoder(nn.Module):
    """Project Morgan fingerprints to a dense embedding."""

    def __init__(self, fp_dim: int = 2048, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        return self.net(fp)


class PatientEncoder(nn.Module):
    """Encode imputed patient features."""

    def __init__(self, feat_dim: int = 32, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageEncoder(nn.Module):
    """Project imaging proxy features."""

    def __init__(self, feat_dim: int = 64, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full System
# ─────────────────────────────────────────────────────────────────────────────

class ClinicalTrialSystem(nn.Module):
    """
    End-to-end AI-Driven Clinical Trial Optimization model.
    """

    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        m = cfg["model"]

        # ── Encoders ─────────────────────────────────────────────────────────
        self.text_encoder    = TextEncoder(
            model_name=m["biogpt_model"],
            out_dim=m["text_embed_dim"] // 3,      # keep lightweight for prototype
        )
        self.mol_encoder     = MolEncoder(
            fp_dim=m["mol_fp_bits"],
            out_dim=m["mol_embed_dim"],
        )
        self.patient_encoder = PatientEncoder(
            feat_dim=m["patient_feat_dim"],
            out_dim=m["patient_embed_dim"],
        )
        self.image_encoder   = ImageEncoder(
            feat_dim=64,
            out_dim=64,
        )

        # ── VAE (missing data) ────────────────────────────────────────────────
        self.vae = ClinicalVAE(
            input_dim=m["patient_feat_dim"],
            hidden_dim=m["vae_hidden_dim"],
            latent_dim=m["vae_latent_dim"],
        )

        # ── Bayesian GNN ──────────────────────────────────────────────────────
        text_dim_reduced = m["text_embed_dim"] // 3
        self.gnn = BayesianGNN(
            text_dim    =text_dim_reduced,
            mol_dim     =m["mol_embed_dim"],
            patient_dim =m["patient_embed_dim"],
            image_dim   =64,
            node_dim    =m["gnn_hidden_dim"],
            num_layers  =m["gnn_num_layers"],
            heads       =m["gnn_heads"],
            dropout     =m["gnn_dropout"],
        )

        # ── NFM-MTL prediction head ───────────────────────────────────────────
        self.predictor = NFMMTL(
            input_dim      =m["gnn_hidden_dim"],
            embed_dim      =m["nfm_embed_dim"],
            hidden_dims    =m["nfm_hidden_dims"],
            dropout        =m["nfm_dropout"],
            num_tasks      =m["num_tasks"],
            adv_lambda     =m["adv_lambda"],
            adv_hidden_dim =m["adv_hidden_dim"],
        )

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids:      torch.Tensor,   # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
        mol_fp:         torch.Tensor,   # (B, 2048)
        patient_feats:  torch.Tensor,   # (B, 32)
        missing_mask:   torch.Tensor,   # (B, 32) bool
        image_feats:    torch.Tensor,   # (B, 64)
    ) -> Dict[str, torch.Tensor]:
        """
        Returns
        -------
        task_logits : (B, 4)
        adv_logits  : (B, 2)
        shared_repr : (B, H)
        vae_recon   : (B, 32)
        vae_mu      : (B, latent)
        vae_logvar  : (B, latent)
        graph_emb   : (B, node_dim)
        """
        # 1. VAE imputation
        vae_recon, _, vae_mu, vae_logvar = self.vae(patient_feats, missing_mask)
        patient_imputed = self.vae.impute(patient_feats, missing_mask)

        # 2. Modality encoders
        text_emb    = self.text_encoder(input_ids, attention_mask)
        mol_emb     = self.mol_encoder(mol_fp)
        patient_emb = self.patient_encoder(patient_imputed)
        image_emb   = self.image_encoder(image_feats)

        # 3. Bayesian GNN
        graph_emb, _ = self.gnn(text_emb, mol_emb, patient_emb, image_emb)

        # 4. NFM-MTL
        pred = self.predictor(graph_emb)

        pred["vae_recon"]  = vae_recon
        pred["vae_mu"]     = vae_mu
        pred["vae_logvar"] = vae_logvar
        pred["graph_emb"]  = graph_emb
        return pred

    # ── uncertainty via MC dropout ────────────────────────────────────────────
    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        batch:     Dict[str, torch.Tensor],
        n_samples: int = 20,
        device:    Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Monte-Carlo dropout inference.
        Returns mean predictions + std deviation per task.
        """
        self.train()      # activate dropout
        preds = []
        for _ in range(n_samples):
            out = self.forward(
                input_ids      = batch["input_ids"].to(device or next(self.parameters()).device),
                attention_mask = batch["attention_mask"].to(device or next(self.parameters()).device),
                mol_fp         = batch["mol_fp"].to(device or next(self.parameters()).device),
                patient_feats  = batch["patient_feats"].to(device or next(self.parameters()).device),
                missing_mask   = batch["missing_mask"].to(device or next(self.parameters()).device),
                image_feats    = batch["image_feats"].to(device or next(self.parameters()).device),
            )
            preds.append(torch.sigmoid(out["task_logits"]))   # (B, 4)
        self.eval()

        stack = torch.stack(preds, dim=0)          # (S, B, 4)
        return {
            "mean":        stack.mean(0),          # (B, 4)
            "std":         stack.std(0),           # (B, 4)
            "uncertainty": stack.std(0).mean(-1),  # (B,) scalar per sample
        }

    # ── enable LoRA for fine-tuning ────────────────────────────────────────────
    def enable_lora(self, cfg: Dict) -> None:
        self.predictor = apply_lora_to_model(
            self.predictor,
            rank    = cfg["model"]["lora_rank"],
            alpha   = cfg["model"]["lora_alpha"],
            dropout = cfg["model"]["lora_dropout"],
        )
        # Freeze everything except LoRA params and task heads
        for name, param in self.named_parameters():
            if "lora" not in name and "task_heads" not in name:
                param.requires_grad = False
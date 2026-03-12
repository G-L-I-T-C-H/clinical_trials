"""
models/vae.py
─────────────
Variational Autoencoder (VAE) for reconstructing missing patient features.

Architecture:
  Encoder: fc → fc → μ, log σ²
  Decoder: fc → fc → reconstruction
  Training objective: ELBO = reconstruction loss + β·KL divergence

During forward, only the *observed* features are fed to the encoder; the
decoder reconstructs the *full* feature vector.  The missing-value mask is
used to apply the reconstruction loss only on missing positions (or all
positions depending on mode).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        self.mu_head     = nn.Linear(hidden_dim // 2, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim // 2, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h      = self.net(x)
        mu     = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-10, 10)
        return mu, logvar


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ClinicalVAE(nn.Module):
    """
    Full VAE for patient feature imputation.

    Parameters
    ----------
    input_dim  : number of patient features (e.g. 32)
    hidden_dim : width of hidden layers
    latent_dim : latent space dimensionality
    beta       : β-VAE coefficient for KL weight
    """

    def __init__(
        self,
        input_dim:  int = 32,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        beta:       float = 1.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.beta       = beta

        self.encoder = VAEEncoder(input_dim, hidden_dim, latent_dim)
        self.decoder = VAEDecoder(latent_dim, hidden_dim, input_dim)

    # ── reparameterisation trick ───────────────────────────────────────────
    @staticmethod
    def reparameterise(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled():          # inference mode
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x    : (B, D) patient features (NaN already imputed to 0 or median)
        mask : (B, D) bool – True where feature was *missing*

        Returns
        -------
        x_hat  : (B, D) reconstruction
        z      : (B, latent_dim) sampled latent
        mu     : (B, latent_dim)
        logvar : (B, latent_dim)
        """
        # Zero-out missing positions so encoder sees only observed data
        if mask is not None:
            x_obs = x.clone()
            x_obs[mask] = 0.0
        else:
            x_obs = x

        mu, logvar = self.encoder(x_obs)
        z          = self.reparameterise(mu, logvar)
        x_hat      = self.decoder(z)
        return x_hat, z, mu, logvar

    # ── loss ─────────────────────────────────────────────────────────────────
    def loss(
        self,
        x:     torch.Tensor,
        x_hat: torch.Tensor,
        mu:    torch.Tensor,
        logvar:torch.Tensor,
        mask:  torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ELBO = -reconstruction_loss - β·KL

        If mask provided, reconstruction loss is computed only on
        *missing* positions (semi-supervised style).
        """
        if mask is not None and mask.any():
            # Imputation loss: only on missing values
            recon_loss = F.mse_loss(x_hat[mask], x[mask], reduction="mean")
        else:
            recon_loss = F.mse_loss(x_hat, x, reduction="mean")

        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total   = recon_loss + self.beta * kl_loss
        return total, recon_loss, kl_loss

    # ── imputation utility ────────────────────────────────────────────────────
    @torch.no_grad()
    def impute(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Replace missing values in *x* with VAE reconstructions.
        """
        x_hat, _, _, _ = self.forward(x, mask)
        x_imputed      = x.clone()
        x_imputed[mask] = x_hat[mask]
        return x_imputed

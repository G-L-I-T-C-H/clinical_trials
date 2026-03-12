"""
models/bayesian_gnn.py
───────────────────────
Bayesian Graph Neural Network (Bayesian GNN) for relational learning over
patient–drug–trial graphs.

Design:
  • Node types  : patients, drugs, trials (heterogeneous graph, simplified to
                  homogeneous by projecting each type to the same embedding space)
  • Edge types  : patient↔trial (enrolled), drug↔trial (tested), patient↔drug
  • Bayesian    : Monte-Carlo Dropout at inference time to estimate uncertainty
  • Aggregation : Multi-head graph attention (GAT-style)

For prototyping the full graph is built *per batch* from node embeddings;
in production feed in a proper DGL / PyG HeteroGraph.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Bayesian linear layer via MC Dropout
# ─────────────────────────────────────────────────────────────────────────────

class BayesianLinear(nn.Module):
    """Standard linear + always-active dropout for MC Bayes approximation."""

    def __init__(self, in_features: int, out_features: int, p: float = 0.2) -> None:
        super().__init__()
        self.linear  = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(p=p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # dropout is active even in eval() for MC sampling
        return self.dropout(self.linear(x))


# ─────────────────────────────────────────────────────────────────────────────
# Graph Attention layer (simplified single-head for clarity; stacked for multi)
# ─────────────────────────────────────────────────────────────────────────────

class GraphAttentionLayer(nn.Module):
    """
    Single-head graph attention operating on a dense batch adjacency.
    Input shape : (B, N, D)  – B graphs, N nodes each, D features
    Output shape: (B, N, D_out)
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.W     = nn.Linear(in_dim, out_dim, bias=False)
        self.a     = nn.Linear(2 * out_dim, 1,  bias=False)
        self.leaky = nn.LeakyReLU(0.2)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        h:   torch.Tensor,   # (B, N, D)
        adj: torch.Tensor,   # (B, N, N) adjacency (0/1 or weighted)
    ) -> torch.Tensor:
        B, N, _ = h.shape
        Wh = self.W(h)                          # (B, N, D_out)

        # Attention coefficients
        Wh_i = Wh.unsqueeze(2).expand(-1, -1, N, -1)   # (B, N, N, D_out)
        Wh_j = Wh.unsqueeze(1).expand(-1, N, -1, -1)   # (B, N, N, D_out)
        e    = self.leaky(self.a(torch.cat([Wh_i, Wh_j], dim=-1)).squeeze(-1))

        # Mask non-edges
        neg_inf = torch.full_like(e, -1e9)
        e       = torch.where(adj.bool(), e, neg_inf)

        alpha = F.softmax(e, dim=-1)            # (B, N, N)
        alpha = self.drop(alpha)

        out = torch.bmm(alpha, Wh)              # (B, N, D_out)
        return out


class MultiHeadGAT(nn.Module):
    def __init__(
        self,
        in_dim:  int,
        out_dim: int,
        heads:   int   = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        head_dim = out_dim // heads
        self.heads_layers = nn.ModuleList([
            GraphAttentionLayer(in_dim, head_dim, dropout) for _ in range(heads)
        ])
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        head_outs = [layer(h, adj) for layer in self.heads_layers]
        out = torch.cat(head_outs, dim=-1)       # (B, N, out_dim)
        return self.norm(out)


# ─────────────────────────────────────────────────────────────────────────────
# Node embedding projections
# ─────────────────────────────────────────────────────────────────────────────

class NodeProjector(nn.Module):
    """Projects each modality embedding to a common graph node dimension."""

    def __init__(self, input_dims: List[int], node_dim: int) -> None:
        super().__init__()
        self.projectors = nn.ModuleList([
            nn.Sequential(nn.Linear(d, node_dim), nn.LayerNorm(node_dim), nn.GELU())
            for d in input_dims
        ])

    def forward(self, embeddings: List[torch.Tensor]) -> torch.Tensor:
        """
        embeddings : list of (B, D_i) tensors (one per modality)
        returns    : (B, n_modalities, node_dim)
        """
        nodes = [proj(e) for proj, e in zip(self.projectors, embeddings)]
        return torch.stack(nodes, dim=1)          # (B, N_nodes, node_dim)


# ─────────────────────────────────────────────────────────────────────────────
# Adjacency builder (fully connected within batch item)
# ─────────────────────────────────────────────────────────────────────────────

def build_full_adjacency(n_nodes: int, batch_size: int, device: torch.device) -> torch.Tensor:
    """Fully-connected adjacency (self-loops excluded) for prototype."""
    adj = torch.ones(batch_size, n_nodes, n_nodes, device=device)
    eye = torch.eye(n_nodes, device=device).unsqueeze(0)
    adj = adj - eye   # no self loops
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Bayesian GNN
# ─────────────────────────────────────────────────────────────────────────────

class BayesianGNN(nn.Module):
    """
    Full Bayesian GNN integrating patient, drug, and trial embeddings via GAT.

    Forward pass builds a mini-graph per sample in the batch, runs L layers
    of multi-head graph attention, and returns:
      - node_embeddings : (B, N_nodes, node_dim) – per-node representations
      - graph_embedding : (B, node_dim)           – mean-pooled graph summary
      - uncertainty     : scalar – MC dropout variance (populated at inference)
    """

    def __init__(
        self,
        text_dim:    int = 768,
        mol_dim:     int = 256,
        patient_dim: int = 128,
        image_dim:   int = 64,
        node_dim:    int = 128,
        num_layers:  int = 3,
        heads:       int = 4,
        dropout:     float = 0.3,
    ) -> None:
        super().__init__()
        input_dims = [text_dim, mol_dim, patient_dim, image_dim]
        self.projector = NodeProjector(input_dims, node_dim)

        self.gat_layers = nn.ModuleList([
            MultiHeadGAT(node_dim, node_dim, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.readout = nn.Sequential(
            BayesianLinear(node_dim, node_dim, p=dropout),
            nn.GELU(),
        )
        self.n_nodes = len(input_dims)

    def forward(
        self,
        text_emb:    torch.Tensor,     # (B, text_dim)
        mol_emb:     torch.Tensor,     # (B, mol_dim)
        patient_emb: torch.Tensor,     # (B, patient_dim)
        image_emb:   torch.Tensor,     # (B, image_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        graph_emb     : (B, node_dim)
        node_emb      : (B, n_nodes, node_dim)
        """
        # Project to common node space
        h   = self.projector([text_emb, mol_emb, patient_emb, image_emb])
        adj = build_full_adjacency(self.n_nodes, h.size(0), h.device)

        # Stack GAT layers with residual
        for layer in self.gat_layers:
            h = layer(h, adj) + h          # residual

        # Graph-level readout (mean pool over nodes)
        graph_emb = self.readout(h.mean(dim=1))   # (B, node_dim)
        return graph_emb, h

    @torch.no_grad()
    def mc_uncertainty(
        self,
        *args,
        n_samples: int = 20,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run n Monte-Carlo forward passes (with dropout active) and return
        mean graph embedding + per-sample variance (uncertainty proxy).
        """
        self.train()     # activate dropout
        samples = [self.forward(*args, **kwargs)[0] for _ in range(n_samples)]
        self.eval()
        stack = torch.stack(samples, dim=0)   # (S, B, D)
        return stack.mean(0), stack.var(0).mean(-1)   # (B, D), (B,)

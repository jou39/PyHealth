from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel

DEFAULT_VARIABLES = (
    "Weight", "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K",
    "Lactate", "MAP", "Mg", "NIDiasABP", "NIMAP", "NISysABP", "Na", "PaCO2",
    "PaO2", "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI",
    "TroponinT", "Urine", "WBC", "pH",
)

DEFAULT_GROUPS: dict[str, tuple[str, ...]] = {
    "nervous": ("GCS",),
    "circulatory": ("HR", "SysABP", "DiasABP", "MAP", "NISysABP", "NIDiasABP",
                    "NIMAP", "TroponinI", "TroponinT"),
    "hematologic": ("HCT", "Platelets"),
    "immune": ("WBC",),
    "liver": ("ALP", "ALT", "AST", "Albumin", "Bilirubin"),
    "pulmonary": ("RespRate", "FiO2", "PaO2", "PaCO2", "SaO2"),
    "renal": ("BUN", "Creatinine", "Urine"),
    "other": ("Weight", "Temp", "Glucose", "HCO3", "K", "Mg", "Na", "pH",
              "Cholesterol", "Lactate"),
}


class FTTEncoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        keep = torch.cat([torch.ones_like(observed[:, :1]), observed], dim=1) > 0
        out = self.encoder(tokens, src_key_padding_mask=~keep)
        return self.norm(out[:, 0])


class GroupAttentionPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.key = nn.Linear(d_model, d_model)
        self.query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = math.sqrt(d_model)

    def forward(self, g: torch.Tensor, g_obs: torch.Tensor) -> torch.Tensor:
        scores = (self.key(g) @ self.query) / self.scale
        w = torch.softmax(scores.masked_fill(~g_obs, -1e9), dim=-1) * g_obs
        return (w.unsqueeze(-1) * g).sum(dim=1)


class StepWiseTransformer(BaseModel):
    def __init__(
        self,
        dataset: SampleDataset,
        embedding_type: str = "grouped",
        variables: Sequence[str] = DEFAULT_VARIABLES,
        groups: Mapping[str, Sequence[str]] = DEFAULT_GROUPS,
        d_model: int = 32,
        n_embed_layers: int = 1,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_steps: int = 48,
    ) -> None:
        super().__init__(dataset)
        if embedding_type not in ("raw", "direct", "grouped"):
            raise ValueError(f"unknown embedding_type {embedding_type!r}")
        self.embedding_type = embedding_type
        self.label_key = self.label_keys[0]
        n_vars = len(variables)

        if embedding_type == "raw":
            self.embed = nn.Linear(2 * n_vars, d_model)
        elif embedding_type == "direct":
            self.embed = FTTEncoder(n_vars, d_model, n_embed_layers, n_heads, dropout)
        else:
            col = {v: i for i, v in enumerate(variables)}
            idx = [[col[v] for v in vs if v in col] for vs in groups.values()]
            idx = [i for i in idx if i]
            covered = {i for g in idx for i in g}
            if covered != set(range(n_vars)):
                raise ValueError("groups must cover every variable exactly once")
            self.group_idx = [torch.tensor(g) for g in idx]
            self.encoders = nn.ModuleList(
                FTTEncoder(len(g), d_model, n_embed_layers, n_heads, dropout)
                for g in idx
            )
            self.pool = GroupAttentionPool(d_model)

        self.pos = nn.Parameter(torch.zeros(1, max_steps, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )
        self.backbone = nn.TransformerEncoder(
            layer, n_layers, enable_nested_tensor=False
        )
        static_dim = 8
        self.static_norm = nn.BatchNorm1d(static_dim)
        self.static_proj = nn.Linear(static_dim, d_model)
        self.head = nn.Linear(2 * d_model, self.label_processor.output_size())

    def _embed_steps(self, x: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        if self.embedding_type == "raw":
            return self.embed(torch.cat([x, obs], dim=-1))
        if self.embedding_type == "direct":
            return self.embed(x, obs)
        vecs, seen = [], []
        for idx, enc in zip(self.group_idx, self.encoders):
            idx = idx.to(x.device)
            vecs.append(enc(x[:, idx], obs[:, idx]))
            seen.append(obs[:, idx].sum(dim=-1) > 0)
        return self.pool(torch.stack(vecs, 1), torch.stack(seen, 1))

    def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
        x = kwargs["measurements"].to(self.device).float()
        obs = kwargs["observed"].to(self.device).float()
        pad = kwargs["padding_mask"].to(self.device).float()
        static = kwargs["static"].to(self.device).float()
        B, T, V = x.shape

        h = self._embed_steps(x.reshape(B * T, V), obs.reshape(B * T, V))
        h = h.view(B, T, -1) + self.pos[:, :T]
        h = self.backbone(h, src_key_padding_mask=(pad == 0))
        m = pad.unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)

        s = self.static_proj(self.static_norm(static))
        logit = self.head(torch.cat([pooled, s], dim=-1))
        out = {"logit": logit, "y_prob": self.label_processor.activation(logit)}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["loss"] = self.label_processor.loss(logit, y_true)
            out["y_true"] = y_true
        return out

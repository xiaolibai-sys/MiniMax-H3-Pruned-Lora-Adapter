"""Manual silu(t_emb) grid computation from the full model time embedder."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .reader import SafetensorsReader


def compute_silu_grid(reader: SafetensorsReader, device: torch.device) -> torch.Tensor:
    proj_in = reader.get_tensors([
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.bias",
    ])
    proj_out = reader.get_tensors([
        "time_embedder.proj_out.weight",
        "time_embedder.proj_out.bias",
    ])

    half = 128
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(
            half, dtype=torch.float32, device=device) / half)
    t = torch.linspace(0.0, 1.0, 1025, device=device, dtype=torch.float32)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    x = F.linear(
        emb,
        proj_in["time_embedder.proj_in.weight"].to(device).float(),
        proj_in["time_embedder.proj_in.bias"].to(device).float())
    x = F.linear(
        F.silu(x),
        proj_out["time_embedder.proj_out.weight"].to(device).float(),
        proj_out["time_embedder.proj_out.bias"].to(device).float())
    return F.silu(x)

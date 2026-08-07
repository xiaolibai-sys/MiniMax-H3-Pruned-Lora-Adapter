"""Regression test for legacy DoRA -> official ComfyUI dora_scale output."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from adaln_builder.alignment import _bake_pruned_lora
from adaln_builder.reader import SafetensorsReader


def test_legacy_dora_converts_to_official_dora_scale():
    torch.manual_seed(0)
    out, in_, rank = 8, 6, 2
    w0 = torch.randn(out, in_)
    a = torch.randn(rank, in_)
    b = torch.randn(out, rank)
    diff_b = torch.randn(out, 1) * 0.05

    base_dir = tempfile.mkdtemp(prefix="dora_scale_test_")
    full_path = os.path.join(base_dir, "full.safetensors")
    lora_path = os.path.join(base_dir, "legacy.safetensors")
    save_file({"blocks.0.attn.qkv_proj.weight": w0}, full_path)
    save_file({
        "blocks.0.attn.qkv_proj.lora_A.weight": a,
        "blocks.0.attn.qkv_proj.lora_B.weight": b,
        "blocks.0.attn.qkv_proj.diff_b": diff_b,
    }, lora_path)

    full_reader = SafetensorsReader(full_path)
    lora_reader = SafetensorsReader(lora_path)
    config = SimpleNamespace(loras=[
        SimpleNamespace(path=lora_path, strength=0.8)
    ])
    out_sd = _bake_pruned_lora(config, {}, [lora_reader], full_reader)
    full_reader.close()
    lora_reader.close()

    base = "blocks.0.attn.qkv_proj"
    assert f"{base}.dora_scale" in out_sd
    assert f"{base}.diff_b" not in out_sd
    assert f"{base}.diff" not in out_sd

    a_out = out_sd[f"{base}.lora_A.weight"]
    b_out = out_sd[f"{base}.lora_B.weight"]
    scale = out_sd[f"{base}.dora_scale"]
    delta = b_out.float() @ a_out.float()
    w_temp = w0.float() + delta
    n0 = w0.norm(dim=1, keepdim=True).clamp(min=1e-8)
    nt = w_temp.norm(dim=1, keepdim=True).clamp(min=1e-8)
    expected = (n0 + diff_b.float()) * w_temp / nt
    official = w_temp * (scale.float() / n0)
    assert torch.allclose(expected, official, atol=1e-5)

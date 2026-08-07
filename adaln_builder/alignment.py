"""Rank-8 AdaLN table fitting with PCA initialization and ALS refinement."""

from __future__ import annotations

import os

import torch
from safetensors.torch import save_file

from .config import BuildConfig
from .reader import SafetensorsReader
from .time_embed import compute_silu_grid


def _bake_pruned_lora(config: BuildConfig, adaln_sd: dict,
                      lora_readers: list[SafetensorsReader],
                      full_reader: SafetensorsReader) -> dict:
    merged: dict[str, dict] = {}
    for reader, item in zip(lora_readers, config.loras):
        for key in reader.keys():
            if "adaln_proj.linear" in key or key == "adaln_t_table":
                continue
            base = None
            kind = None
            for suffix, kk in (
                (".lora_A.weight", "a"),
                (".lora_B.weight", "b"),
                (".alpha", "alpha"),
                (".diff_b", "diff_b"),
                (".diff", "diff"),
            ):
                if key.endswith(suffix):
                    base = key[: -len(suffix)] + ".weight"
                    kind = kk
                    break
            if base is None:
                continue
            entry = merged.setdefault(base, {
                "a": [], "b": [], "alpha": [], "diff_b": [],
                "diff": [], "strength": [],
            })
            entry[kind].append(reader.get_tensors([key])[key])
            if kind in ("a", "b", "diff_b", "diff") and not entry["strength"]:
                entry["strength"].append(item.strength)

    out = {}
    for base, entry in merged.items():
        out_base = base[:-len(".weight")] if base.endswith(".weight") else base
        if entry["a"]:
            if len(entry["a"]) > 1 and (entry["diff_b"] or entry["diff"]):
                raise ValueError(
                    "multiple DoRA backbone entries are not supported in "
                    "complete LoRA output; bake them into a table instead")
            a_parts = []
            b_parts = []
            for idx, a in enumerate(entry["a"]):
                b = entry["b"][idx]
                alpha = (
                    entry["alpha"][idx]
                    if idx < len(entry["alpha"]) else None)
                strength = entry["strength"][idx]
                rank = a.shape[0]
                if alpha is None:
                    alpha_val = float(rank)
                else:
                    try:
                        alpha_val = float(
                            alpha.item() if alpha.numel() == 1 else alpha)
                    except Exception:
                        alpha_val = float(rank)
                scale = float(strength) * (alpha_val / rank)
                a_parts.append(a.to(torch.float32))
                b_parts.append((b.to(torch.float32) * scale))
            out[out_base + ".lora_A.weight"] = torch.cat(a_parts, dim=0)
            out[out_base + ".lora_B.weight"] = torch.cat(b_parts, dim=1)
        if entry["diff_b"]:
            if len(entry["diff_b"]) > 1:
                raise ValueError(
                    "multiple diff_b entries are not supported in "
                    "complete LoRA output")
            if not entry["a"] or not entry["b"]:
                raise ValueError(
                    "diff_b without lora_A/lora_B is not a supported DoRA "
                    "backbone entry")
            a = entry["a"][0].to(torch.float32)
            b = entry["b"][0].to(torch.float32)
            alpha = (
                entry["alpha"][0]
                if entry["alpha"] else None)
            strength = float(entry["strength"][0])
            rank = a.shape[0]
            if alpha is None:
                alpha_val = float(rank)
            else:
                try:
                    alpha_val = float(
                        alpha.item() if alpha.numel() == 1 else alpha)
                except Exception:
                    alpha_val = float(rank)
            scale = strength * (alpha_val / rank)
            W = full_reader.get_tensors([base])[base].to(torch.float32)
            delta = scale * (b @ a)
            W_temp = W + delta
            norm_w = W.norm(dim=1, keepdim=True).clamp(min=1e-8)
            norm_wt = W_temp.norm(dim=1, keepdim=True).clamp(min=1e-8)
            diff_b = entry["diff_b"][0].to(torch.float32).reshape(-1, 1)
            m = (norm_w + diff_b).clamp(min=0.0)
            dora_scale = m / norm_wt * norm_w
            out[out_base + ".dora_scale"] = dora_scale
        if entry["diff"] and not entry["diff_b"]:
            if len(entry["diff"]) > 1:
                raise ValueError(
                    "multiple diff entries are not supported in "
                    "complete LoRA output")
            out[out_base + ".diff"] = (
                entry["diff"][0].to(torch.float32) *
                float(entry["strength"][0]))

    out.update(adaln_sd)
    return out


def build_alignment(config: BuildConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.validate()

    full_reader = SafetensorsReader(config.full_model)
    lora_readers = [SafetensorsReader(item.path) for item in config.loras]
    grid_reader = SafetensorsReader(config.grid) if config.grid else None

    print("computing silu(t_emb) grid from full model...", flush=True)
    E_manual = compute_silu_grid(full_reader, device)
    if grid_reader is not None:
        official = grid_reader.get_tensors(["silu_t_emb_grid"])["silu_t_emb_grid"]
        official = official.to(device)
        print("using official h3_silu_temb_grid", flush=True)
        E = official.to(torch.float32)
    else:
        print("using computed silu(t_emb) grid (no --grid provided)", flush=True)
        E = E_manual

    blocks = sorted({
        int(k.split(".")[1])
        for k in full_reader.keys()
        if k.startswith("blocks.") and k.endswith(".adaln_proj.linear.weight")
    })
    final_base = "final_layer.adaln_proj.linear"
    print(f"building table over {len(blocks)} blocks + final layer", flush=True)

    lora_cache: dict[str, list] = {}
    for i in blocks:
        base = f"blocks.{i}.adaln_proj.linear"
        for reader, item in zip(lora_readers, config.loras):
            if reader.has(base + ".lora_A.weight"):
                vals = reader.get_tensors([
                    base + ".lora_A.weight", base + ".lora_B.weight"])
                diff_b = (
                    reader.get_tensors([base + ".diff_b"])[base + ".diff_b"]
                    if reader.has(base + ".diff_b") else None
                )
                diff = (
                    reader.get_tensors([base + ".diff"])[base + ".diff"]
                    if reader.has(base + ".diff") else None
                )
                lora_cache.setdefault(base, []).append((
                    vals[base + ".lora_A.weight"],
                    vals[base + ".lora_B.weight"],
                    item.strength,
                    diff_b,
                    diff,
                ))
    for reader, item in zip(lora_readers, config.loras):
        if reader.has(final_base + ".lora_A.weight"):
            vals = reader.get_tensors([
                final_base + ".lora_A.weight",
                final_base + ".lora_B.weight"])
            diff_b = (
                reader.get_tensors([final_base + ".diff_b"])[final_base + ".diff_b"]
                if reader.has(final_base + ".diff_b") else None
            )
            diff = (
                reader.get_tensors([final_base + ".diff"])[final_base + ".diff"]
                if reader.has(final_base + ".diff") else None
            )
            lora_cache.setdefault(final_base, []).append((
                vals[final_base + ".lora_A.weight"],
                vals[final_base + ".lora_B.weight"],
                item.strength,
                diff_b,
                diff,
            ))

    def target_matrix(full_key: str, lora_key: str) -> torch.Tensor:
        W = full_reader.get_tensors([full_key])[full_key].to(device)
        bias_key = full_key[: -len("weight")] + "bias"
        bias = full_reader.get_tensors([bias_key])[bias_key].to(device)
        Wf = W.to(torch.float32)
        for A, B, strength, diff_b, diff in lora_cache.get(lora_key, []):
            before_norm = None
            if diff_b is not None:
                before_norm = Wf.norm(dim=1, keepdim=True).clamp(min=1e-8)
            d = (B.to(device).float() * strength) @ A.to(device).float()
            Wf = Wf + d
            if before_norm is not None:
                m = (before_norm + diff_b.to(device).float().reshape(-1, 1)).clamp(min=0.0)
                Wf = m * Wf / Wf.norm(dim=1, keepdim=True).clamp(min=1e-8)
        M = E @ Wf.T + bias.to(torch.float32).unsqueeze(0)
        del W, bias, Wf
        return M

    target_specs = []
    S = torch.zeros((1025, 1025), dtype=torch.float64, device=device)
    mean_acc = torch.zeros(1025, dtype=torch.float64, device=device)
    total_features = 0

    for i in blocks:
        base = f"blocks.{i}.adaln_proj.linear"
        M = target_matrix(base + ".weight", base)
        target_specs.append((base, M.shape[1]))
        S += M.double() @ M.T.double()
        mean_acc += M.double().sum(dim=1)
        total_features += M.shape[1]
        del M

    M = target_matrix(final_base + ".weight", final_base)
    target_specs.append((final_base, M.shape[1]))
    S += M.double() @ M.T.double()
    mean_acc += M.double().sum(dim=1)
    total_features += M.shape[1]
    del M

    if config.init_table:
        if config.init_table.startswith("builtin:"):
            from .init_tables import load as load_init_table
            T_init = torch.tensor(
                load_init_table(config.init_table.split(":", 1)[1]),
                dtype=torch.float32,
            ).reshape(1025, 8).to(device)
        else:
            init_reader = SafetensorsReader(config.init_table)
            T_init = init_reader.get_tensors(["adaln_t_table"])[
                "adaln_t_table"].to(device).float()
            init_reader.close()
        T_center = T_init - T_init.mean(dim=0, keepdim=True)
        Q, _ = torch.linalg.qr(T_center)
        T = Q[:, :8].to(torch.float32)
        print("using pruned adaln_t_table as T initialization", flush=True)
    else:
        mean = mean_acc / total_features
        C = S / total_features - torch.outer(mean, mean)
        _, eigvecs = torch.linalg.eigh(C)
        T = eigvecs[:, -8:].to(torch.float32)
        for j in range(T.shape[1]):
            if T[0, j] < 0:
                T[:, j] = -T[:, j]
    T = T.contiguous()
    ones = torch.ones(1025, 1, dtype=torch.float32, device=device)
    X = torch.cat([T, ones], dim=1)

    if config.optimize_table and config.als_iters > 0:
        print(f"running {config.als_iters} ALS iterations", flush=True)
        for iteration in range(config.als_iters):
            AtA = X.double().T @ X.double()
            XTX_t = torch.zeros((8, 8), dtype=torch.float64, device=device)
            XTY_t = torch.zeros((8, 1025), dtype=torch.float64, device=device)
            for base, _ in target_specs:
                M = target_matrix(base + ".weight", base)
                Mf = M.float()
                P = torch.linalg.solve(
                    AtA, X.double().T @ Mf.double()).float().T
                P8 = P[:, :8].double()
                bias = P[:, 8].double()
                Y = Mf.double() - ones.double() * bias.unsqueeze(0)
                XTX_t += P8.T @ P8
                XTY_t += P8.T @ Y.T
                del M, Mf, P, P8, bias, Y
            T_als = torch.linalg.solve(XTX_t, XTY_t).T.float()
            T_center = T_als - T_als.mean(dim=0, keepdim=True)
            Q, _ = torch.linalg.qr(T_center)
            X = torch.cat([Q[:, :8], ones], dim=1)
            print(f"ALS iter {iteration + 1} done", flush=True)
    elif not config.optimize_table:
        print("fixed table mode: solving projections only", flush=True)

    T = X[:, :8].contiguous()
    XtX = X.T @ X
    out_sd = {"adaln_t_table": T.cpu()}

    for base, _ in target_specs:
        M = target_matrix(base + ".weight", base)
        Mf = M.float()
        P = torch.linalg.solve(
            XtX.double(), X.double().T @ Mf.double()).float()

        weight_key = base + ".weight"
        bias_key = base + ".bias"
        out_sd[weight_key] = P[:8].T.contiguous().cpu()
        out_sd[bias_key] = P[8].contiguous().cpu()
        del M, Mf, P

    if config.table_output:
        table_dir = os.path.dirname(os.path.abspath(config.table_output))
        os.makedirs(table_dir, exist_ok=True)
        save_file(out_sd, config.table_output)
        print(f"saved table/projection {config.table_output}", flush=True)

    lora_sd = _bake_pruned_lora(
        config, out_sd, lora_readers, full_reader)
    lora_dir = os.path.dirname(os.path.abspath(config.lora))
    os.makedirs(lora_dir, exist_ok=True)
    save_file(lora_sd, config.lora)
    print(f"saved complete pruned LoRA {config.lora}", flush=True)

    full_reader.close()
    for reader in lora_readers:
        reader.close()
    if grid_reader is not None:
        grid_reader.close()

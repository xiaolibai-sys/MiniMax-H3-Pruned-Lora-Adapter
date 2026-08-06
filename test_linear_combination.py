"""Verify the linear-combination convention with random small LoRA deltas.

Case 1: shared fixed table T -> combined P/b is exact.
Case 2: independently optimized tables -> naive P combination is not exact.
"""

from __future__ import annotations

import torch

torch.manual_seed(123)

M, F, K, R = 1025, 128, 8, 4


def random_table(M: int, K: int) -> torch.Tensor:
    t = torch.randn(M, K, dtype=torch.float64)
    t = t - t.mean(dim=0, keepdim=True)
    q, _ = torch.linalg.qr(t)
    return q[:, :K]


def random_lora_delta(F: int, K: int, R: int) -> torch.Tensor:
    A = torch.randn(R, K, dtype=torch.float64)
    B = torch.randn(F, R, dtype=torch.float64)
    return B @ A


def solve_projection(T: torch.Tensor, M_target: torch.Tensor):
    ones = torch.ones(T.shape[0], 1, dtype=torch.float64)
    X = torch.cat([T, ones], dim=1)
    P = torch.linalg.solve(X.T @ X, X.T @ M_target).T
    return P[:, :K], P[:, K]


def reconstruct(T: torch.Tensor, P: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return T @ P.T + b.unsqueeze(0)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item() / max(1e-12, b.abs().max().item())


# Shared fixed table.
T_shared = random_table(M, K)
P_base = torch.randn(F, K, dtype=torch.float64)
b_base = torch.randn(F, dtype=torch.float64)
E = torch.randn(M, K, dtype=torch.float64)
D1 = E @ random_lora_delta(F, K, R).T
D2 = E @ random_lora_delta(F, K, R).T

M_base = reconstruct(T_shared, P_base, b_base)
M1 = M_base + D1
M2 = M_base + D2
M_combined = M_base + D1 + D2

P1, b1 = solve_projection(T_shared, M1)
P2, b2 = solve_projection(T_shared, M2)
P_comb_pred = P_base + (P1 - P_base) + (P2 - P_base)
b_comb_pred = b_base + (b1 - b_base) + (b2 - b_base)

P_comb_fit, b_comb_fit = solve_projection(T_shared, M_combined)
err_shared = rel_err(
    reconstruct(T_shared, P_comb_pred, b_comb_pred),
    reconstruct(T_shared, P_comb_fit, b_comb_fit))
print(f"shared table linear-combination rel_err={err_shared:.3e}")
assert err_shared < 1e-10

# Independently optimized tables.
T1 = random_table(M, K)
T2 = random_table(M, K)
P1_i, b1_i = solve_projection(T1, M1)
P2_i, b2_i = solve_projection(T2, M2)

# Naive combination on T1 with P from a different table basis.
P_naive = P_base + (P1_i - P_base) + (P2_i - P_base)
b_naive = b_base + (b1_i - b_base) + (b2_i - b_base)
err_independent = rel_err(
    reconstruct(T1, P_naive, b_naive),
    reconstruct(T_shared, P_comb_fit, b_comb_fit))
print(f"independent-table naive combination rel_err={err_independent:.3e}")
assert err_independent > 1e-2

print("LINEAR COMBINATION TEST OK")

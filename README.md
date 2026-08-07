# MiniMax H3 pruned AdaLN table builder

Builds the rank-8 `adaln_t_table` + per-block projection used by pruned
MiniMax-H3 checkpoints with one or more LoRAs.

## Structure

```text
.
├── run_build_adaln.py
├── bake_init_table.py
├── config.json
├── LICENSE.txt
├── NOTICE.txt
├── README.md
└── adaln_builder/
    ├── reader.py
    ├── time_embed.py
    ├── config.py
    ├── init_tables.py
    ├── init_tables.json
    └── alignment.py
```

## Requirements

- Python 3.10+
- PyTorch with CUDA (the fitting step is GPU-accelerated)
- `safetensors`
- A full MiniMax-H3 BF16 model with `time_embedder` and full AdaLN weights
- One or more AdaLN LoRA files

## Quick start

1. Edit `config.json` directly.
2. Fill in the full model path, LoRA paths, and output paths.
3. Run:

```powershell
python run_build_adaln.py
```

## Detailed usage

1. Put the full BF16 model and LoRA files on the machine.
2. Edit `config.json`:

   - `inputs.full_model`: full MiniMax-H3 BF16 safetensors.
   - `inputs.loras`: list of LoRA files with per-LoRA `strength`.
   - `inputs.grid`: optional official `h3_silu_temb_grid.safetensors`.
     Leave empty to compute the grid from the full model.
   - `optimization.optimize_table`: `true` for joint ALS optimization,
     `false` for a fixed table with projection-only fitting.
   - `optimization.init_table`: built-in preset or a path to a pruned
     `adaln_t_table.safetensors`.
   - `outputs.lora`: complete pruned LoRA output path.
   - `outputs.table`: optional aligned table/projection output path.

3. Run:

```powershell
python run_build_adaln.py
```

4. The tool prints progress and saves:

```text
complete pruned LoRA file
table/projection file (if outputs.table is set)
```

5. To load the complete LoRA in ComfyUI:

   - Copy the generated `.safetensors` into `ComfyUI/models/loras/`.
   - Use `MiniMaxH3LoraLoader` after the model loader.
   - No `h3_silu_temb_grid` is required for this complete LoRA.

## Config

```json
{
  "inputs": {
    "full_model": "/path/to/minimax_h3_fl2va_bf16.safetensors",
    "loras": [
      { "path": "/path/to/lora-a.safetensors", "strength": 1.0 },
      { "path": "/path/to/lora-b.safetensors", "strength": 0.5 },
      { "path": "/path/to/lora-c.safetensors", "strength": 0.8 }
    ],
    "grid": ""
  },
  "optimization": {
    "optimize_table": true,
    "init_table": "builtin:fl2va",
    "als_iters": 5
  },
  "outputs": {
    "lora": "/path/to/pruned_complete_lora.safetensors",
    "table": ""
  }
}
```

All paths are user-provided. The tool is standalone and does not depend on
ComfyUI or a custom-node installation. `grid` is optional: when omitted, the
tool computes `silu(t_emb)` directly from the full model's `time_embedder`.
`init_table` is also optional: point it at a pruned model's
`adaln_t_table.safetensors` to use that table as the ALS starting point
instead of PCA, or use a built-in preset.

`optimize_table` controls the optimization semantics:

```text
false: table is fixed, only projection/bias are solved.
       Required for multiple LoRA linear combination.

true: table and projection/bias are jointly optimized with ALS.
      Better for a single complete LoRA, but output tables from different
      runs are not linearly combinable.
```

Config fields:

```text
inputs.full_model            required, full BF16 safetensors
inputs.loras[].path          required, LoRA safetensors
inputs.loras[].strength      LoRA weight, default 1.0
inputs.grid                  optional official grid
optimization.optimize_table  false or true
optimization.init_table      builtin:fl2va, builtin:ref2va, or a path
optimization.als_iters       ALS iterations, used when optimize_table=true
outputs.lora                 required complete pruned LoRA output
outputs.table                optional aligned table output
```

### ALS vs fixed-projection accuracy

Measured on the real FL2VA BF16 model with the 4-step Turbo LoRA(larryvrh/MiniMax-H3-Turbo-Lora):

```text
block max/mean:
  ALS    = 0.000015 / 0.000006
  fixed  = 0.000088 / 0.000060

final layer:
  ALS    = 0.000045
  fixed  = 0.000127
```

Use `optimize_table=true` when only one complete LoRA is needed.

Use `optimize_table=false` when multiple LoRA outputs must be combined
linearly with a shared fixed table. The precision loss is about one order of
magnitude but stays around `1e-4` relative error.

### What is the baseline?

The numbers above compare the fitted AdaLN modulation against the exact
modulation matrix of the BF16 full model with the LoRA applied:

```text
M_i = E @ W_i.T + b_i + E @ (B_i @ A_i).T
```

where:

```text
E  = silu(time_embedder(t)) from the BF16 model
W_i, b_i = full BF16 AdaLN weight/bias
A, B     = LoRA AdaLN matrices
```

The error is an AdaLN modulation reconstruction error. It is not a final
video/audio output error. End-to-end quality still needs a pruned-model
sampling comparison.

### Built-in init table

This tool ships two built-in presets:

```text
builtin:fl2va
builtin:ref2va
```

They are derived from MiniMax H3 pruned checkpoints and distributed under the
MiniMax H3 Community License Agreement. See `LICENSE.txt` and `NOTICE.txt`.

To bake an additional local table into the tool:

```powershell
python bake_init_table.py --table /path/to/pruned.safetensors --name ref2va
```

Then use:

```json
{
  "init_table": "builtin:ref2va"
}
```

## Principle

The tool fits a rank-8 AdaLN representation:

```text
M_i ≈ T @ P_i.T + b_i
```

where:

```text
T   [1025, 8]  shared time-conditioning table
P_i [96768, 8] per-block projection
b_i [96768]    per-block bias
```

### 1. Compute the full 2688-dim target

The full BF16 model provides the full AdaLN branch and time embedder. The tool
computes:

```text
E = silu(time_embedder(t))
```

for 1025 timesteps from `t=0` to `t=1`. If an official
`h3_silu_temb_grid.safetensors` is provided, it is used instead.

For each block, the target modulation is:

```text
M_i = E @ W_i.T + b_i + E @ delta_i.T
```

where:

```text
delta_i = Σ strength_j * B_j @ A_j
```

`A_j/B_j` are the AdaLN LoRA matrices. Multiple LoRAs are accumulated with
their configured strengths.

LyCORIS-style DoRA is supported for AdaLN fitting and converted to ComfyUI's
official `dora_scale` format in the complete pruned LoRA output. When a LoRA
carries `diff_b`, the full AdaLN weight is adjusted sequentially in LoRA order.
For each DoRA entry:

```text
W' = (||W_cur|| + diff_b) * (W_cur + strength * B @ A) / ||W_cur + strength * B @ A||
```

`W_cur` starts as the full model AdaLN weight and is updated by each LoRA in
order, so multiple DoRA LoRAs are well-defined. Then `M_i` is computed from the
final DoRA-adjusted `W'`.  The generated complete LoRA stores backbone DoRA as
`dora_scale` so the official ComfyUI LoraLoader can apply it without treating
the legacy `diff_b` key as a bias diff.

Multiple DoRA backbone entries are intentionally rejected in the complete LoRA
output because DoRA is order-dependent and not linearly composable.

### 2. Initialize the shared table

If `init_table` is set, the table starts from:

```text
builtin:fl2va
builtin:ref2va
```

or a user-provided `adaln_t_table.safetensors`.

Otherwise the tool computes a PCA initializer from the covariance of all
target rows and takes the top-8 eigenvectors.

### 3. Alternating least squares

With `als_iters > 0`, the tool alternates:

```text
fix T -> solve P_i, b_i for every block
fix P_i, b_i -> update T
```

Using augmented matrices:

```text
X = [T, ones]
Q_i = [P_i, b_i]
```

The per-block solve is:

```text
Q_i = solve(X^T X, X^T M_i).T
```

The table update is:

```text
Y_i = M_i - 1 * b_i.T
T = solve(Σ P_i.T P_i, Σ P_i.T Y_i.T).T
```

After each table update, the table is mean-centered and QR-orthonormalized.
This keeps the eight basis directions orthogonal and decoupled from the bias
column, avoiding a degenerate least-squares basis.

### 4. Final solve

After ALS, the table is fixed and each block's final projection/bias is solved
one last time:

```text
P_i, b_i = solve(X^T X, X^T M_i).T
```

The result is saved as a pruned-model-compatible AdaLN table file.

The tool always writes a complete pruned LoRA file:

```text
original backbone LoRA keys
+ adaln_t_table
+ blocks.*.adaln_proj.linear.weight/bias
+ final_layer.adaln_proj.linear.weight/bias
```

If `outputs.table` is also set, the aligned table/projection file is written
as well. The complete LoRA file can be loaded directly by the MiniMax-H3 node
package on a pruned
model. Backbone keys fold normally, while AdaLN keys replace the pruned table
and projections instead of using 2688-dim runtime injection.

## Multiple LoRA and linearity

For standard LoRA, the combined target modulation is linear:

```text
M_base       = E @ W0.T + b
M_j          = M_base + E @ Δ_j.T
M_combined   = M_base + Σ (M_j - M_base)
```

Projection/table fitting is not automatically linear because each separately
fitted LoRA can choose a different table basis `T_j`:

```text
Each T_j can have a different rotation, permutation, and sign convention.
```

So this does **not** work in general:

```text
T_combined = average(T_j)
P_combined = average(P_j)
```

It **does** work if a common shared table `T` is fixed:

```text
P_combined = P_base + Σ (P_j - P_base)
b_combined = b_base + Σ (b_j - b_base)

M_combined = T @ P_combined.T + b_combined
```

This is the simplification path:

```text
Use one shared T (for example the official pruned table).
Solve P_j and b_j for each LoRA separately.
Combine them linearly with the formulas above.
```

Exceptions:

```text
Standard LoRA + shared fixed T: linear.
Standard LoRA + independently optimized T: not linear.
ALS joint optimization of T: not linear.
DoRA: not linear.
```

## Output

### Aligned table file (optional)

When `outputs.table` is set, the aligned table file contains:

```text
adaln_t_table [1025, 8] F32
blocks.N.adaln_proj.linear.weight [96768, 8] F32
blocks.N.adaln_proj.linear.bias [96768] F32
final_layer.adaln_proj.linear.weight [10752, 8] F32
final_layer.adaln_proj.linear.bias [10752] F32
```

Tensor format:

```text
key                                            shape              dtype
adaln_t_table                                   [1025, 8]         F32
blocks.N.adaln_proj.linear.weight              [96768, 8]        F32
blocks.N.adaln_proj.linear.bias                [96768]           F32
final_layer.adaln_proj.linear.weight           [10752, 8]        F32
final_layer.adaln_proj.linear.bias             [10752]           F32
```

### Complete pruned LoRA file

The complete LoRA file contains:

```text
backbone LoRA keys from the source LoRA
adaln_t_table
blocks.N.adaln_proj.linear.weight/bias
final_layer.adaln_proj.linear.weight/bias
```

Backbone keys keep their original LoRA key format. The AdaLN keys are full
replacements for the pruned model's AdaLN table/projection.

The table itself is only:

```text
1025 * 8 * 4 = 32 KiB
```

The output file is much larger because it also contains every block's
projection and bias:

```text
50 × ([96768, 8] F32 + [96768] F32)
```

This is why the generated `safetensors` is roughly 100-170 MiB.

The complete LoRA file is larger because it also contains backbone LoRA
weights; the exact size depends on the original LoRA.

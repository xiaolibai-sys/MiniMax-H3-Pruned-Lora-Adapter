"""Bake a pruned model's adaln_t_table into the tool as a built-in init table.

The official table is not shipped with this repository. Run this script locally
to embed a table you are licensed to redistribute.
"""

from __future__ import annotations

import argparse
import json
import os

from adaln_builder.reader import SafetensorsReader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bake adaln_t_table into adaln_builder/init_tables.json")
    parser.add_argument("--table", required=True,
                        help="Safetensors containing adaln_t_table")
    parser.add_argument("--name", required=True,
                        help="Built-in preset name, e.g. ref2va or fl2va")
    parser.add_argument("--output", default="",
                        help="Output JSON path")
    args = parser.parse_args()

    reader = SafetensorsReader(args.table)
    try:
        table = reader.get_tensors(["adaln_t_table"])[
            "adaln_t_table"].float().cpu().reshape(-1).tolist()
    finally:
        reader.close()

    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "adaln_builder", "init_tables.json")
    data = {}
    if os.path.exists(output):
        with open(output, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[args.name] = table
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"baked builtin init_table '{args.name}' -> {output}", flush=True)


if __name__ == "__main__":
    main()

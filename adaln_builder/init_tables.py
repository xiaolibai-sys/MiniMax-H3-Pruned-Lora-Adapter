"""Loader for locally baked official adaln_t_table presets."""

from __future__ import annotations

import json
import os


def load(name: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "init_tables.json")
    if not os.path.exists(path):
        raise ValueError(
            "no built-in init tables found; run bake_init_table.py first")
    with open(path, "r", encoding="utf-8") as f:
        tables = json.load(f)
    if name not in tables:
        raise ValueError(
            f"builtin init_table {name!r} not found; "
            "run bake_init_table.py with --name " + name)
    return tables[name]

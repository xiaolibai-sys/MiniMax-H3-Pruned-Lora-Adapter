"""User-facing configuration loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class LoraInput:
    path: str
    strength: float = 1.0


@dataclass
class BuildConfig:
    full_model: str
    lora: str
    loras: list[LoraInput] = field(default_factory=list)
    grid: str = ""
    init_table: str = ""
    table_output: str = ""
    optimize_table: bool = False
    als_iters: int = 5

    @classmethod
    def from_dict(cls, data: dict) -> "BuildConfig":
        inputs = data.get("inputs", data)
        optimization = data.get("optimization", {})
        outputs = data.get("outputs", data)
        loras = []
        for item in inputs.get("loras", []):
            if isinstance(item, str):
                loras.append(LoraInput(path=item, strength=1.0))
            else:
                loras.append(LoraInput(
                    path=str(item["path"]),
                    strength=float(item.get("strength", 1.0)),
                ))
        return cls(
            full_model=str(inputs["full_model"]),
            grid=str(inputs.get("grid", "")),
            init_table=str(optimization.get(
                "init_table", "builtin:fl2va")),
            lora=str(outputs["lora"]),
            table_output=str(outputs.get("table", "")),
            loras=loras,
            optimize_table=bool(optimization.get(
                "optimize_table", False)),
            als_iters=int(optimization.get("als_iters", 5)),
        )

    def validate(self) -> None:
        if not self.full_model:
            raise ValueError("full_model is required")
        if not self.loras:
            raise ValueError("at least one lora is required")
        if not self.lora:
            raise ValueError("lora output is required")
        if self.optimize_table and self.als_iters < 1:
            raise ValueError(
                "als_iters must be >= 1 when optimize_table is true")


def load_config(path: str) -> BuildConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return BuildConfig.from_dict(data)

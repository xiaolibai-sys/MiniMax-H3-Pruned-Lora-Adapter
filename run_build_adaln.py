"""Run the AdaLN table builder from the root config.json."""

from __future__ import annotations

import os

from adaln_builder.alignment import build_alignment
from adaln_builder.config import load_config


def main() -> None:
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "config.json")
    config = load_config(config_path)
    build_alignment(config)


if __name__ == "__main__":
    main()

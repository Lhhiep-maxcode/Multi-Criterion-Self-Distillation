from __future__ import annotations

import argparse

from .config import load_config
from .trainer import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MCSD on-policy KL distillation.")
    parser.add_argument("--config", type=str, default="config/on_policy.json", help="Path to a JSON config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()

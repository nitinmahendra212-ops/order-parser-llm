"""Fine-tune a LoRA/QLoRA adapter from a YAML config.

    python scripts/train.py --config configs/qlora.yaml
    python scripts/train.py --config configs/qlora.yaml --set max_steps=50 output_dir=outputs/smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orderparser.train import TrainConfig, parse_overrides, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/qlora.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    args = ap.parse_args()
    cfg = TrainConfig.from_yaml(args.config, parse_overrides(args.set))
    print(json.dumps(cfg.to_dict(), indent=2))
    if args.dry_run:
        return
    print(f"adapter saved to {train(cfg)}")


if __name__ == "__main__":
    main()

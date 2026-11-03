"""Generate every dataset listed in a YAML config (default: experiments/data.yaml)."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .generate import generate
from .pdes import SUITE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="experiments/data.yaml")
    ap.add_argument("--only", nargs="*", help="restrict to these PDEs")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg.get("out", "data"))
    for name in cfg["pdes"]:
        if args.only and name not in args.only:
            continue
        for split, count in cfg["samples"].items():
            info = generate(SUITE[name], split, int(count), int(cfg["seed"]), out)
            print(f"{name:18s} {split:5s} {count:6d} samples  {info['generation_seconds']:7.1f}s  "
                  f"self-convergence {info['self_convergence']:.1e}", flush=True)


if __name__ == "__main__":
    main()

"""Precompute the occlusion map of every demo question into the bundle, so a CPU server answers fast.

    python scripts/precompute_occlusion.py [--config configs/hr_config.yaml]

Writes <demo_bundle_dir>/occlusion.npy (float16, one 256-cell map per demo question). Run it on a
machine with a GPU or Apple MPS (~4 s per question on an M1); the app then skips the 256 model runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demo.predict import OCCLUSION_FILE, Demo, precompute_occlusion_maps  # noqa: E402


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hr_config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    bundle = ROOT / config["demo_bundle_dir"]
    demo = Demo(bundle, ROOT / config["demo_index_dir"], config, use_llm=False)
    if demo.occlusion_maps is not None:
        print(f"{bundle / OCCLUSION_FILE} already exists; delete it to recompute")
        return
    maps = precompute_occlusion_maps(demo)
    np.save(bundle / OCCLUSION_FILE, maps)
    print(f"saved {maps.shape[0]} maps to {bundle / OCCLUSION_FILE} on {demo.device.type}")


if __name__ == "__main__":
    _main()

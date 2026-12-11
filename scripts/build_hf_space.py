"""Assemble the folder that becomes the Hugging Face Space (Docker SDK) for the demo.

    python scripts/build_hf_space.py [--config configs/hr_config.yaml] [--out ../rsvqa_hf_space]

The folder holds the deploy files (Dockerfile, README, requirements), the Python code under src/,
the config, the demo bundle (data/bundle) and the retrieval index (data/index). It is rebuilt from
scratch each time and is meant to live outside this repo: the bundle and index are not in git.
Upload it with:  hf upload <user>/<space> <out> . --repo-type space
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INDEX_FILES = ("manifest.json", "vectors.npy", "pred_class.npy", "pred_count.npy")


def build(config_path: Path, out: Path) -> Path:
    config = yaml.safe_load(config_path.read_text())
    bundle = ROOT / config["demo_bundle_dir"]
    index = ROOT / config["demo_index_dir"]
    for path in (bundle, *(index / name for name in INDEX_FILES)):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: export the demo bundle and copy the index first")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("Dockerfile", "README.md", "requirements.txt"):
        shutil.copy2(ROOT / "deploy" / "hf_space" / name, out / name)
    shutil.copytree(ROOT / "src", out / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    (out / "configs").mkdir()
    shutil.copy2(config_path, out / "configs" / "hr_config.yaml")
    shutil.copytree(bundle, out / "data" / "bundle", ignore=shutil.ignore_patterns(".DS_Store"))
    (out / "data" / "index").mkdir(parents=True)
    for name in INDEX_FILES:
        shutil.copy2(index / name, out / "data" / "index" / name)
    (out / ".gitattributes").write_text("*.npy filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.pt filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.npz filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.png filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.jpg filter=lfs diff=lfs merge=lfs -text\n")
    return out


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hr_config.yaml")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "rsvqa_hf_space")
    args = parser.parse_args()
    out = build(args.config, args.out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Space folder ready: {out} ({size:.0f} MB)")


if __name__ == "__main__":
    _main()

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping

from tile_pipeline.config import RunConfig
from tile_pipeline.pipeline import run_pipeline
from tile_pipeline.providers.fsspec_template import TemplatedFsspecSource


def build_sources(sources_cfg: Mapping[str, Any]):
    """
    Build a mapping of source_name -> DatasetSource from JSON.
    """
    sources = {}
    for name, cfg in sources_cfg.items():
        typ = cfg.get("type", "fsspec_template")
        if typ == "fsspec_template":
            sources[name] = TemplatedFsspecSource(
                templates=cfg["templates"],
                open_params=cfg.get("open_params", {}),
            )
        elif typ == "herbie_hrrr":
            from tile_pipeline.providers.herbie_hrrr import HerbieHRRRSource
            sources[name] = HerbieHRRRSource(
                model=cfg.get("model", "hrrr"),
                product=cfg.get("product", "sfc"),
                fxx=int(cfg.get("fxx", 0)),
            )
        else:
            raise ValueError(f"Unknown source type: {typ!r}")
    return sources


def main():
    p = argparse.ArgumentParser(description="Run the modular tile pipeline.")
    p.add_argument("--config", required=True, help="Path to JSON run config.")
    p.add_argument("--weights-dir", default=None, help="Directory to cache regrid weights (xESMF).")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        raw = json.load(f)

    cfg = RunConfig.from_dict(raw)
    sources_cfg = raw.get("sources", {"default": {"type": "fsspec_template", "templates": {}}})
    sources = build_sources(sources_cfg)

    run_pipeline(cfg, sources=sources, weights_dir=args.weights_dir)


if __name__ == "__main__":
    main()

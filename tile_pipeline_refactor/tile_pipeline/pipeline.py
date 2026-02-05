from __future__ import annotations

from typing import Mapping, Any

import xarray as xr

from tile_pipeline.config import RunConfig
from tile_pipeline.core.logging import setup_logging
from tile_pipeline.core.tile import build_tile
from tile_pipeline.core.regrid import RegridderCache
from tile_pipeline.core.validate import validate_dataset_on_tile
from tile_pipeline.core.zarr_writer import write_dataset_to_zarr
from tile_pipeline.datasets.base import ProcessContext
from tile_pipeline.datasets.registry import get_processor
from tile_pipeline.providers.base import DatasetSource


def run_pipeline(
    cfg: RunConfig,
    *,
    sources: Mapping[str, DatasetSource],
    weights_dir: str | None = None,
) -> xr.Dataset:
    """
    Main orchestration:
      - build tile
      - for each requested dataset, run its processor
      - merge variables into one Dataset
      - write Zarr
    """
    logger = setup_logging(cfg.log_level)
    tile = build_tile(cfg.tile)
    regrid_cache = RegridderCache(weights_dir=weights_dir)

    ctx = ProcessContext(run=cfg, tile=tile, logger=logger, regrid_cache=regrid_cache, sources=sources)

    ds_parts: list[xr.Dataset] = []

    # Always include grid coordinates and lat/lon
    ds_grid = tile.ds
    ds_parts.append(ds_grid)

    dataset_time_meta: dict[str, Any] = {}

    for ds_req in cfg.datasets:
        processor = get_processor(ds_req.dataset)
        result = processor.process(ctx, ds_req)

        # Validation: x/y alignment should always match
        validate_dataset_on_tile(result.ds, tile, strict_z=False)

        ds_parts.append(result.ds)
        dataset_time_meta[f"{result.dataset}_chosen_time"] = result.chosen_time.isoformat()
        dataset_time_meta[f"{result.dataset}_offset_seconds"] = result.time_offset.total_seconds()

    # Merge everything into one dataset
    merged = xr.merge(ds_parts, compat="override")

    merged.attrs.update(
        {
            "requested_time": cfg.time.isoformat(),
            **dataset_time_meta,
        }
    )

    # Write output
    write_dataset_to_zarr(merged, cfg.output_zarr, overwrite=cfg.overwrite, consolidated=True)
    logger.info(
        f"Wrote Zarr to {cfg.output_zarr}",
        extra={"extra": {"event": "zarr_written", "path": cfg.output_zarr}},
    )

    return merged

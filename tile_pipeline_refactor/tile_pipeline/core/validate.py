from __future__ import annotations

import numpy as np
import xarray as xr

from tile_pipeline.core.tile import TileGrid


class TileValidationError(ValueError):
    pass


def _coords_equal(a: xr.DataArray, b: xr.DataArray, *, atol: float = 1e-6) -> bool:
    if a.size != b.size:
        return False
    return bool(np.allclose(a.values, b.values, atol=atol, equal_nan=True))


def validate_dataset_on_tile(ds: xr.Dataset, tile: TileGrid, *, strict_z: bool = False) -> None:
    """
    Validate that all variables using x/y are aligned to the tile x/y coordinates.
    If strict_z=True, also enforce that variables with dim 'z' use the tile's canonical z.

    Variables may legally use alternative vertical dims (e.g. z_2d, z_hrrr_2layer).
    """
    if "x" not in ds.coords or "y" not in ds.coords:
        raise TileValidationError("Dataset must include 'x' and 'y' coords.")

    if not _coords_equal(ds["x"], tile.x):
        raise TileValidationError("x coordinate does not match canonical tile x.")
    if not _coords_equal(ds["y"], tile.y):
        raise TileValidationError("y coordinate does not match canonical tile y.")

    if strict_z and "z" in ds.coords:
        if not _coords_equal(ds["z"], tile.z):
            raise TileValidationError("z coordinate does not match canonical tile z.")

    # Check variable shapes for x/y usage
    nx = tile.x.size
    ny = tile.y.size
    for name, var in ds.data_vars.items():
        if "x" in var.dims and var.sizes["x"] != nx:
            raise TileValidationError(f"Variable {name!r} has x size {var.sizes['x']} != {nx}")
        if "y" in var.dims and var.sizes["y"] != ny:
            raise TileValidationError(f"Variable {name!r} has y size {var.sizes['y']} != {ny}")

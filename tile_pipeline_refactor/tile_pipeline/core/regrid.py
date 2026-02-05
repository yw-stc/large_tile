from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Hashable

import numpy as np
import xarray as xr

from tile_pipeline.core.tile import TileGrid


def _hash_grid_latlon(lat: np.ndarray, lon: np.ndarray) -> str:
    """
    Create a stable-ish hash for grid shape + samples.
    """
    # sample a few points to avoid huge hashing
    h = 1469598103934665603
    for arr in (lat, lon):
        h ^= hash(arr.shape)
        # sample corners and center
        pts = [
            arr[0, 0],
            arr[0, -1],
            arr[-1, 0],
            arr[-1, -1],
            arr[arr.shape[0] // 2, arr.shape[1] // 2],
        ]
        for p in pts:
            h ^= hash(float(p))
            h *= 1099511628211
            h &= 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


@dataclass
class RegridderCache:
    """
    Cache xESMF regridders (and optionally weight files) per input/output grid + method.
    """
    weights_dir: str | None = None
    _cache: dict[tuple[str, str, str], Any] = None  # (in_hash, out_hash, method) -> regridder

    def __post_init__(self):
        if self._cache is None:
            self._cache = {}

    def get_xesmf_regridder(
        self,
        ds_in: xr.Dataset,
        ds_out: xr.Dataset,
        method: str,
        *,
        periodic: bool = False,
        reuse_weights: bool = True,
    ):
        try:
            import xesmf as xe  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "xESMF is not available. Install with `pip install xesmf` "
                "or use a dataset-specific fallback regrid method."
            ) from e

        # xESMF expects ds with 'lat' and 'lon' variables; they can be 1D or 2D.
        in_lat = ds_in["lat"].values
        in_lon = ds_in["lon"].values
        out_lat = ds_out["lat"].values
        out_lon = ds_out["lon"].values

        in_hash = _hash_grid_latlon(np.asarray(in_lat), np.asarray(in_lon))
        out_hash = _hash_grid_latlon(np.asarray(out_lat), np.asarray(out_lon))
        key = (in_hash, out_hash, method)

        if key in self._cache:
            return self._cache[key]

        weight_file = None
        if self.weights_dir:
            Path(self.weights_dir).mkdir(parents=True, exist_ok=True)
            weight_file = str(Path(self.weights_dir) / f"weights_{in_hash}_{out_hash}_{method}.nc")

        regridder = xe.Regridder(
            ds_in,
            ds_out,
            method=method,
            periodic=periodic,
            reuse_weights=reuse_weights and weight_file is not None and Path(weight_file).exists(),
            filename=weight_file,
        )
        self._cache[key] = regridder
        return regridder


def regrid_dataset_latlon(
    ds_in: xr.Dataset,
    tile: TileGrid,
    *,
    method: str = "nearest_s2d",
    cache: RegridderCache | None = None,
    keep_attrs: bool = True,
) -> xr.Dataset:
    """
    Regrid ds_in (with lat/lon grid) to the tile lat/lon grid using xESMF.

    Required in ds_in:
      - variables 'lat' and 'lon' as 1D or 2D
    """
    cache = cache or RegridderCache()

    ds_out_grid = xr.Dataset({"lat": tile.lat, "lon": tile.lon})
    regridder = cache.get_xesmf_regridder(ds_in, ds_out_grid, method=method)
    ds_out = regridder(ds_in, keep_attrs=keep_attrs)
    return ds_out


def regrid_dataarray_xy(
    da: xr.DataArray,
    *,
    x_name: str,
    y_name: str,
    x_target: xr.DataArray,
    y_target: xr.DataArray,
    method: str = "nearest",
) -> xr.DataArray:
    """
    Interpolate a DataArray on a rectilinear x/y grid to a target rectilinear x/y grid.
    This is a fast fallback when the source and target share a projection and x/y are 1D.

    NOTE: this uses xarray.interp which performs 1D interpolation along each dimension.
    """
    if x_name not in da.coords or y_name not in da.coords:
        raise ValueError(f"da must have coords {x_name!r} and {y_name!r}")
    # Ensure monotonic coordinates
    da2 = da.sortby([y_name, x_name])
    return da2.interp(
        {x_name: x_target, y_name: y_target},
        method=method,
    )


def ensure_latlon_coords(ds: xr.Dataset, *, lat_name: str = "lat", lon_name: str = "lon") -> xr.Dataset:
    """
    Normalize coordinate names to 'lat'/'lon' variables if possible.
    Many datasets use latitude/longitude or y/x with 2D lat/lon.
    """
    if "lat" in ds and "lon" in ds:
        return ds
    rename = {}
    if lat_name in ds:
        rename[lat_name] = "lat"
    if lon_name in ds:
        rename[lon_name] = "lon"
    if rename:
        ds = ds.rename(rename)
    return ds

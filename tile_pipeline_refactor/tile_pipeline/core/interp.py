from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr


def interp_vertical(
    da: xr.DataArray,
    *,
    z_in: str,
    z_out: xr.DataArray,
    method: str = "linear",
    extrapolate: bool = False,
) -> xr.DataArray:
    """
    Interpolate along vertical coordinate z_in to the target z_out coordinate.

    - z_in is the name of the vertical coordinate in da.
    - z_out is a 1D coordinate DataArray (tile z).
    """
    if z_in not in da.dims:
        raise ValueError(f"{z_in!r} not in da.dims {da.dims}")

    # Ensure z_in coordinate exists
    if z_in not in da.coords:
        raise ValueError(f"{z_in!r} must be a coordinate in the DataArray for vertical interp")

    kwargs: dict[str, Any] = {}
    if extrapolate:
        # requires scipy
        kwargs["fill_value"] = "extrapolate"

    da2 = da.sortby(z_in)
    out = da2.interp({z_in: z_out}, method=method, kwargs=kwargs)
    return out


def as_3d_single_layer(
    da2d: xr.DataArray,
    *,
    z_dim: str = "z_2d",
    z_value: float = 0.0,
) -> xr.DataArray:
    """
    Store a 2D field (y,x) as a 3D-like field (z_dim=1,y,x).
    This avoids padding to the full canonical 'z' grid.
    """
    if "y" not in da2d.dims or "x" not in da2d.dims:
        raise ValueError("Expected 2D field with dims ('y','x') or including them.")
    da3 = da2d.expand_dims({z_dim: [z_value]})
    return da3

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer

from tile_pipeline.config import TileSpec


@dataclass(frozen=True)
class TileGrid:
    """
    Canonical tile definition:
      - x, y in meters in a local projection centered on (center_lat, center_lon)
      - z in meters (altitude)
      - lat(y,x), lon(y,x) in degrees for convenience
    """
    spec: TileSpec
    ds: xr.Dataset
    crs: CRS
    transformer_to_ll: Transformer
    transformer_from_ll: Transformer

    @property
    def x(self) -> xr.DataArray:
        return self.ds["x"]

    @property
    def y(self) -> xr.DataArray:
        return self.ds["y"]

    @property
    def z(self) -> xr.DataArray:
        return self.ds["z"]

    @property
    def lat(self) -> xr.DataArray:
        return self.ds["lat"]

    @property
    def lon(self) -> xr.DataArray:
        return self.ds["lon"]

    def bbox_lonlat(self) -> Tuple[float, float, float, float]:
        """
        Returns (lon_min, lon_max, lat_min, lat_max) for the tile.
        """
        lon = self.lon.values
        lat = self.lat.values
        return float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))


def _compute_centered_axis(width_m: float, d_m: float) -> np.ndarray:
    """
    Create an axis centered on 0 with spacing d_m and total span ~ width_m.
    We use N = round(width_m / d_m) + 1 so that span=(N-1)*d_m.
    """
    if d_m <= 0:
        raise ValueError("d_m must be > 0")
    n = int(round(width_m / d_m)) + 1
    if n < 2:
        n = 2
    # ensure symmetric around 0
    return (np.arange(n) - (n - 1) / 2.0) * d_m


def build_tile(spec: TileSpec) -> TileGrid:
    # CRS: local azimuthal equidistant
    if spec.projection.lower() != "aeqd":
        raise ValueError(f"Only 'aeqd' is implemented in this template (got {spec.projection!r}).")

    proj4 = (
        f"+proj=aeqd +lat_0={spec.center_lat} +lon_0={spec.center_lon} "
        f"+datum=WGS84 +units=m +no_defs"
    )
    crs = CRS.from_proj4(proj4)

    to_ll = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    from_ll = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)

    x = _compute_centered_axis(spec.width_m, spec.dx_m).astype("float32")
    y = _compute_centered_axis(spec.width_m, spec.dy_m).astype("float32")

    # vertical coordinate
    if spec.dz_m <= 0:
        raise ValueError("dz_m must be > 0")
    nz = int(round((spec.z_max_m - spec.z_min_m) / spec.dz_m)) + 1
    if nz < 1:
        nz = 1
    z = (spec.z_min_m + np.arange(nz) * spec.dz_m).astype("float32")

    # 2D mesh for lat/lon
    xx, yy = np.meshgrid(x, y, indexing="xy")
    lon, lat = to_ll.transform(xx, yy)
    lat = lat.astype("float32")
    lon = lon.astype("float32")

    ds = xr.Dataset(
        data_vars=dict(
            lat=(("y", "x"), lat),
            lon=(("y", "x"), lon),
        ),
        coords=dict(
            x=("x", x, {"units": "m", "long_name": "local_x"}),
            y=("y", y, {"units": "m", "long_name": "local_y"}),
            z=("z", z, {"units": "m", "long_name": "altitude"}),
        ),
        attrs=dict(
            projection="aeqd",
            crs_proj4=proj4,
            center_lat=spec.center_lat,
            center_lon=spec.center_lon,
            width_km=spec.width_km,
            dx_m=spec.dx_m,
            dy_m=spec.dy_m,
            z_min_m=spec.z_min_m,
            z_max_m=spec.z_max_m,
            dz_m=spec.dz_m,
        ),
    )

    return TileGrid(spec=spec, ds=ds, crs=crs, transformer_to_ll=to_ll, transformer_from_ll=from_ll)

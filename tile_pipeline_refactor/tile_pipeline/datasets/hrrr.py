from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any, Mapping, Sequence

import xarray as xr

from tile_pipeline.config import VariableRequest
from tile_pipeline.core.regrid import ensure_latlon_coords, regrid_dataset_latlon
from tile_pipeline.core.interp import interp_vertical, as_3d_single_layer
from tile_pipeline.datasets.base import DatasetProcessor, ProcessContext
from tile_pipeline.providers.base import DatasetSource


def _infer_vert_dim(da: xr.DataArray) -> str | None:
    # pick first non-(y,x,time) dim as "vertical-ish"
    for d in da.dims:
        if d in ("y", "x", "time"):
            continue
        return d
    return None


class HRRRProcessor(DatasetProcessor):
    name = "HRRR"
    cadence = dt.timedelta(hours=1)
    default_tolerance = dt.timedelta(minutes=30)

    def supported_variables(self) -> Sequence[str]:
        # Customize for your needs / Herbie inventory
        return [
            "REFC",     # composite refl (2D)
            "REFD",     # derived refl (sometimes 2D)
            "REFD_3D",  # simulated 3D reflectivity (placeholder)
        ]

    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # For HRRR, it's common to open a single GRIB2 and select variables.
        var_names = [v.name for v in variables] if variables else None
        return source.open_dataset(self.name, time, variables=var_names, options=options)

    def to_tile(
        self,
        raw: xr.Dataset,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # Normalize lat/lon naming. Herbie often provides 2D latitude/longitude.
        raw2 = ensure_latlon_coords(
            raw,
            lat_name=options.get("lat_name", "latitude"),
            lon_name=options.get("lon_name", "longitude"),
        )
        if "lat" not in raw2 or "lon" not in raw2:
            # Some HRRR datasets are on projection x/y; you'd add lat/lon here.
            raise ValueError(
                "HRRR raw dataset missing lat/lon. Integrate your HRRR georeferencing here "
                "(e.g., from CF grid mapping or pyproj)."
            )

        default_method = options.get("horiz_regrid_method", "bilinear")
        groups: dict[str, list[VariableRequest]] = defaultdict(list)
        for vreq in variables:
            m = vreq.horiz_interp or default_method
            groups[m].append(vreq)

        out_vars: dict[str, xr.DataArray] = {}
        coords_out = {"x": ctx.tile.x, "y": ctx.tile.y, "z": ctx.tile.z}

        for method, vreqs in groups.items():
            needed = [v.name for v in vreqs if v.name in raw2.data_vars]
            ds_in = raw2[needed] if needed else xr.Dataset()
            ds_in["lat"] = raw2["lat"]
            ds_in["lon"] = raw2["lon"]

            ctx.logger.info(
                f"HRRR horizontal regrid ({method})",
                extra={"extra": {"event": "regrid", "dataset": self.name, "method": method, "vars": [v.name for v in vreqs]}},
            )
            raw_on_tile = regrid_dataset_latlon(ds_in, ctx.tile, method=method, cache=ctx.regrid_cache)

            for vreq in vreqs:
                src = vreq.name
                if src not in raw_on_tile:
                    ctx.logger.warning(
                        f"HRRR variable {src!r} not found after regrid.",
                        extra={"extra": {"event": "var_missing", "dataset": self.name, "var": src}},
                    )
                    continue

                da = raw_on_tile[src]

                # Determine vertical handling
                is_3d = vreq.is_3d
                vert_dim = _infer_vert_dim(da)

                if is_3d is None:
                    # heuristic: if a vertical dimension exists and length > 2, treat as 3D
                    if vert_dim and da.sizes.get(vert_dim, 0) > 2:
                        is_3d = True
                    else:
                        is_3d = False

                if is_3d:
                    if not vert_dim:
                        raise ValueError(f"Requested 3D for {src!r} but no vertical dim found.")
                    z_coord = da.coords.get(vert_dim)
                    if z_coord is None:
                        raise ValueError(f"Vertical dim {vert_dim!r} has no coordinate values.")
                    units = str(z_coord.attrs.get("units", "")).lower()
                    if ("m" not in units) and ("meter" not in units) and ("height" not in vert_dim.lower()):
                        raise ValueError(
                            f"HRRR variable {src!r} vertical coord {vert_dim!r} is not in meters (units={units!r}). "
                            "Integrate your existing vertical conversion/interpolation here."
                        )
                    vert_method = vreq.vert_interp or ctx.run.default_vert_interp
                    ctx.logger.info(
                        f"HRRR vertical interp ({vert_method})",
                        extra={"extra": {"event": "vert_interp", "dataset": self.name, "var": src, "method": vert_method, "z_in": vert_dim}},
                    )
                    da3 = interp_vertical(
                        da,
                        z_in=vert_dim,
                        z_out=ctx.tile.z,
                        method=vert_method,
                        extrapolate=bool(options.get("vert_extrapolate", False)),
                    ).rename({vert_dim: "z"})
                else:
                    # special case: HRRR '2-layer' reflectivity product
                    if vert_dim and da.sizes.get(vert_dim, 0) == 2:
                        zdim = "z_hrrr_2layer"
                        coords_out[zdim] = da.coords.get(vert_dim, xr.DataArray([0, 1], dims=(zdim,))).values
                        da3 = da.rename({vert_dim: zdim})
                    else:
                        da3 = as_3d_single_layer(da, z_dim="z_2d", z_value=0.0)
                        coords_out.setdefault("z_2d", [0.0])

                out_name = vreq.output_name or f"hrrr_{src.lower()}"
                out_vars[out_name] = da3

        ds_out = xr.Dataset(out_vars, coords=coords_out)
        ds_out.attrs.update({"source_dataset": "HRRR"})
        return ds_out

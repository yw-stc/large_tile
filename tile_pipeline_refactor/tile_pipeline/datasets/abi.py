from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any, Mapping, Sequence

import xarray as xr

from tile_pipeline.config import VariableRequest
from tile_pipeline.core.regrid import ensure_latlon_coords, regrid_dataset_latlon
from tile_pipeline.core.interp import as_3d_single_layer
from tile_pipeline.datasets.base import DatasetProcessor, ProcessContext
from tile_pipeline.providers.base import DatasetSource


class ABIProcessor(DatasetProcessor):
    name = "ABI"
    cadence = dt.timedelta(minutes=5)
    default_tolerance = dt.timedelta(minutes=10)

    def supported_variables(self) -> Sequence[str]:
        # Example: cloud-top temperature, etc. Replace with your catalog.
        return ["cloud_top_temperature", "reflectance", "brightness_temperature"]

    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # Many ABI products are one-file-per-channel; use `{var}` in template if needed.
        dsets = []
        for v in variables:
            opt = dict(options)
            opt.setdefault("var", v.name)
            ds_v = source.open_dataset(self.name, time, variables=None, options=opt)
            dsets.append(ds_v)
        if not dsets:
            return xr.Dataset()
        return xr.merge(dsets, compat="override")

    def to_tile(
        self,
        raw: xr.Dataset,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # ABI NetCDF often has GOES projection coords; you must compute lat/lon.
        # If your current code already does this (SatPy or custom), integrate it here.
        raw2 = ensure_latlon_coords(raw, lat_name=options.get("lat_name", "lat"), lon_name=options.get("lon_name", "lon"))
        if "lat" not in raw2 or "lon" not in raw2:
            raise ValueError(
                "ABI raw dataset missing lat/lon. Integrate your existing ABI geolocation "
                "(e.g., SatPy Scene resampling or GOES fixed grid projection -> lat/lon)."
            )

        default_method = options.get("horiz_regrid_method", "bilinear")
        groups: dict[str, list[VariableRequest]] = defaultdict(list)
        for vreq in variables:
            m = vreq.horiz_interp or default_method
            groups[m].append(vreq)

        out_vars: dict[str, xr.DataArray] = {}

        for method, vreqs in groups.items():
            needed = [v.name for v in vreqs if v.name in raw2.data_vars]
            ds_in = raw2[needed] if needed else xr.Dataset()
            ds_in["lat"] = raw2["lat"]
            ds_in["lon"] = raw2["lon"]

            ctx.logger.info(
                f"ABI horizontal regrid ({method})",
                extra={"extra": {"event": "regrid", "dataset": self.name, "method": method, "vars": [v.name for v in vreqs]}},
            )
            raw_on_tile = regrid_dataset_latlon(ds_in, ctx.tile, method=method, cache=ctx.regrid_cache)

            for vreq in vreqs:
                if vreq.name not in raw_on_tile:
                    ctx.logger.warning(
                        f"ABI variable {vreq.name!r} not found after regrid.",
                        extra={"extra": {"event": "var_missing", "dataset": self.name, "var": vreq.name}},
                    )
                    continue
                da = raw_on_tile[vreq.name]
                da3 = as_3d_single_layer(da, z_dim="z_2d", z_value=0.0)
                out_name = vreq.output_name or f"abi_{vreq.name}"
                out_vars[out_name] = da3

        ds_out = xr.Dataset(out_vars, coords={"x": ctx.tile.x, "y": ctx.tile.y, "z_2d": [0.0]})
        ds_out.attrs.update({"source_dataset": "ABI"})
        return ds_out

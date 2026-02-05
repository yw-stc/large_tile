from __future__ import annotations

import datetime as dt
from typing import Any, Mapping, Sequence

import numpy as np
import xarray as xr

from tile_pipeline.config import VariableRequest
from tile_pipeline.core.interp import as_3d_single_layer
from tile_pipeline.datasets.base import DatasetProcessor, ProcessContext
from tile_pipeline.providers.base import DatasetSource


class GLMProcessor(DatasetProcessor):
    name = "GLM"
    cadence = dt.timedelta(seconds=20)
    default_tolerance = dt.timedelta(minutes=1)

    def supported_variables(self) -> Sequence[str]:
        # Common derived fields (you may compute from events/groups/flashes):
        return ["flash_count", "event_count"]

    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # GLM L2 files can include events/groups/flashes tables.
        # TODO: integrate your exact GLM product selection and reading here.
        return source.open_dataset(self.name, time, variables=None, options=options)

    def to_tile(
        self,
        raw: xr.Dataset,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        out_vars = {}

        # Example: if raw provides event lat/lon arrays, bin them.
        # Use options to specify which arrays represent points.
        lat_var = options.get("event_lat_name", "event_lat")
        lon_var = options.get("event_lon_name", "event_lon")

        if lat_var in raw and lon_var in raw:
            lat = raw[lat_var].values
            lon = raw[lon_var].values

            # project points to tile x/y
            x, y = ctx.tile.transformer_from_ll.transform(lon, lat)
            x = np.asarray(x)
            y = np.asarray(y)

            # build histogram edges from tile x/y centers
            x_centers = ctx.tile.x.values
            y_centers = ctx.tile.y.values
            dx = float(ctx.tile.spec.dx_m)
            dy = float(ctx.tile.spec.dy_m)
            x_edges = np.concatenate([x_centers - dx / 2, [x_centers[-1] + dx / 2]])
            y_edges = np.concatenate([y_centers - dy / 2, [y_centers[-1] + dy / 2]])

            H, _, _ = np.histogram2d(y, x, bins=[y_edges, x_edges])
            counts = xr.DataArray(H.astype("float32"), dims=("y", "x"), coords={"y": ctx.tile.y, "x": ctx.tile.x})

            # Store per requested variable name (simple example: both map to same counts)
            for vreq in variables:
                out_name = vreq.output_name or f"glm_{vreq.name}"
                out_vars[out_name] = as_3d_single_layer(counts, z_dim="z_2d", z_value=0.0)
        else:
            # fallback: if raw already has gridded variables on lat/lon, integrate regrid here.
            raise ValueError(
                "GLM template expects event_lat/event_lon arrays for point binning. "
                "If you use gridded GLM products, integrate regridding here."
            )

        ds_out = xr.Dataset(out_vars, coords={"x": ctx.tile.x, "y": ctx.tile.y, "z_2d": [0.0]})
        ds_out.attrs.update({"source_dataset": "GLM"})
        return ds_out

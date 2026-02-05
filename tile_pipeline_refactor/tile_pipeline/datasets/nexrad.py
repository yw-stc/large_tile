from __future__ import annotations

import datetime as dt
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import xarray as xr

from tile_pipeline.config import VariableRequest
from tile_pipeline.datasets.base import DatasetProcessor, ProcessContext
from tile_pipeline.providers.base import DatasetSource


class NEXRADProcessor(DatasetProcessor):
    name = "NEXRAD"
    cadence = dt.timedelta(minutes=5)
    default_tolerance = dt.timedelta(minutes=10)

    def supported_variables(self) -> Sequence[str]:
        return ["reflectivity", "velocity"]

    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> Any:
        """
        For Level-II radar, raw data may be a file path or bytes, not an xarray.Dataset.
        The injected DatasetSource decides.

        TODO: Integrate your current NEXRAD discovery logic (station selection, AWS bucket paths, etc).
        """
        return source.open_dataset(self.name, time, variables=None, options=options)

    def to_tile(
        self,
        raw: Any,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        """
        Grid NEXRAD radial data to the tile Cartesian grid.

        This template uses Py-ART if available. Replace with your existing proven logic.
        """
        try:
            import pyart  # type: ignore
        except Exception as e:
            raise RuntimeError("Py-ART is required for NEXRAD Level-II gridding in this template.") from e

        # raw may be path, bytes, or already a Radar object
        radar = None
        tmp_path = None
        if hasattr(raw, "fields") and hasattr(raw, "latitude"):
            radar = raw
        elif isinstance(raw, (str, bytes)):
            if isinstance(raw, bytes):
                # write to temp file
                fd, tmp_path = tempfile.mkstemp(suffix=".ar2v")
                with open(fd, "wb") as f:  # type: ignore
                    f.write(raw)
                path = tmp_path
            else:
                path = raw
            radar = pyart.io.read(path)
        else:
            raise TypeError(f"Unsupported NEXRAD raw type: {type(raw)}")

        # Build grid parameters from tile spec
        nx = ctx.tile.x.size
        ny = ctx.tile.y.size
        nz = ctx.tile.z.size

        x0 = float(ctx.tile.x.min())
        x1 = float(ctx.tile.x.max())
        y0 = float(ctx.tile.y.min())
        y1 = float(ctx.tile.y.max())
        z0 = float(ctx.tile.z.min())
        z1 = float(ctx.tile.z.max())

        grid_shape = (nz, ny, nx)
        grid_limits = ((z0, z1), (y0, y1), (x0, x1))

        # Choose fields to grid based on requested variables
        # Map requested names -> PyART field names
        field_map = options.get("field_map", {
            "reflectivity": "reflectivity",
            "velocity": "velocity",
        })
        fields = []
        for vreq in variables:
            if vreq.name in field_map:
                fields.append(field_map[vreq.name])

        if not fields:
            fields = list(field_map.values())

        grid = pyart.map.grid_from_radars(
            (radar,),
            grid_shape=grid_shape,
            grid_limits=grid_limits,
            grid_origin=(ctx.tile.spec.center_lat, ctx.tile.spec.center_lon),
            fields=fields,
            # TODO: carry over your exact gridding parameters from your current code:
            weighting_function=options.get("weighting_function", "CRESSMAN"),
            roi_func=options.get("roi_func", "constant"),
            constant_roi=options.get("constant_roi", 5000.0),
        )

        out_vars = {}
        for vreq in variables:
            pyart_field = field_map.get(vreq.name)
            if pyart_field is None:
                continue
            if pyart_field not in grid.fields:
                continue
            data = grid.fields[pyart_field]["data"]  # masked array
            arr = np.asarray(data.filled(np.nan), dtype="float32")

            out_name = vreq.output_name or f"nexrad_{vreq.name}"
            out_vars[out_name] = xr.DataArray(arr, dims=("z", "y", "x"), coords={"z": ctx.tile.z, "y": ctx.tile.y, "x": ctx.tile.x})

        ds_out = xr.Dataset(out_vars, coords={"x": ctx.tile.x, "y": ctx.tile.y, "z": ctx.tile.z})
        ds_out.attrs.update({"source_dataset": "NEXRAD"})
        return ds_out

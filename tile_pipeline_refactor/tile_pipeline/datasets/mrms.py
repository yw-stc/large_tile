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


class MRMSProcessor(DatasetProcessor):
    name = "MRMS"

    # MRMS cadence is commonly 2 minutes (many products). Keep configurable.
    cadence = dt.timedelta(minutes=2)

    # Default tolerance: 5 minutes
    default_tolerance = dt.timedelta(minutes=5)

    def supported_variables(self) -> Sequence[str]:
        # Template list; customize to your product catalog
        return [
            "reflectivity_lowest_altitude",
            "reflectivity_3d",
            "mht",
            "vil",
            "mesh",
        ]

    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        """
        MRMS products are often one-file-per-variable. We open each requested variable and merge.

        Configure your TemplatedFsspecSource template to include `{var}` if needed.
        Example template:
            s3://.../MRMS/{var}/{YYYY}/{MM}/{DD}/{var}_{YYYYMMDD}-{HHmmSS}.grib2
        """
        dsets = []
        for v in variables:
            opt = dict(options)
            opt.setdefault("var", v.name)  # allow template like .../{var}/...
            ds_v = source.open_dataset(self.name, time, variables=None, options=opt)
            dsets.append(ds_v)
        if not dsets:
            return xr.Dataset()
        # Merge along shared coords; override conflicts (common for metadata vars)
        return xr.merge(dsets, compat="override")

    def to_tile(
        self,
        raw: xr.Dataset,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        # Normalize lat/lon variables names if needed
        raw2 = ensure_latlon_coords(
            raw,
            lat_name=options.get("lat_name", "lat"),
            lon_name=options.get("lon_name", "lon"),
        )

        # If lat/lon are not present, you should add them here using your MRMS grid metadata.
        if "lat" not in raw2 or "lon" not in raw2:
            raise ValueError(
                "MRMS raw dataset must include 'lat' and 'lon' variables (1D or 2D) in this template. "
                "Integrate your existing MRMS georeferencing here."
            )

        # Group variables by horizontal regrid method (nearest for reflectivity, bilinear for continuous fields, etc.)
        default_method = options.get("horiz_regrid_method", "nearest_s2d")
        groups: dict[str, list[VariableRequest]] = defaultdict(list)
        for vreq in variables:
            m = vreq.horiz_interp or default_method
            groups[m].append(vreq)

        out_vars: dict[str, xr.DataArray] = {}

        for method, vreqs in groups.items():
            # Regrid *only needed vars* for this method (plus lat/lon grid variables).
            needed = [v.name for v in vreqs if v.name in raw2.data_vars]
            ds_in = raw2[needed] if needed else xr.Dataset()

            # Ensure lat/lon are present for xESMF
            if "lat" in raw2:
                ds_in["lat"] = raw2["lat"]
            if "lon" in raw2:
                ds_in["lon"] = raw2["lon"]

            ctx.logger.info(
                f"MRMS horizontal regrid ({method})",
                extra={"extra": {"event": "regrid", "dataset": self.name, "method": method, "vars": [v.name for v in vreqs]}},
            )
            raw_on_tile = regrid_dataset_latlon(ds_in, ctx.tile, method=method, cache=ctx.regrid_cache)

            for vreq in vreqs:
                src_name = vreq.name
                if src_name not in raw_on_tile:
                    ctx.logger.warning(
                        f"MRMS variable {src_name!r} not found after regrid.",
                        extra={"extra": {"event": "var_missing", "dataset": self.name, "var": src_name}},
                    )
                    continue

                da = raw_on_tile[src_name]

                # Decide if 3D: user override > detect vertical dim presence
                is_3d = vreq.is_3d
                if is_3d is None:
                    is_3d = any(d in da.dims for d in ("z", "height", "altitude", "level"))

                if is_3d:
                    # Pick an input vertical dim
                    z_in = "z" if "z" in da.dims else ("height" if "height" in da.dims else ("altitude" if "altitude" in da.dims else "level"))
                    vert_method = vreq.vert_interp or ctx.run.default_vert_interp
                    ctx.logger.info(
                        f"MRMS vertical interp ({vert_method})",
                        extra={"extra": {"event": "vert_interp", "dataset": self.name, "var": src_name, "method": vert_method, "z_in": z_in}},
                    )
                    da3 = interp_vertical(
                        da,
                        z_in=z_in,
                        z_out=ctx.tile.z,
                        method=vert_method,
                        extrapolate=bool(options.get("vert_extrapolate", False)),
                    ).rename({z_in: "z"})
                else:
                    # store as z_2d=1 layer
                    da3 = as_3d_single_layer(da, z_dim="z_2d", z_value=0.0)

                out_name = vreq.output_name or f"mrms_{src_name}"
                out_vars[out_name] = da3

        ds_out = xr.Dataset(
            out_vars,
            coords={
                "x": ctx.tile.x,
                "y": ctx.tile.y,
                # canonical z always included for 3D variables
                "z": ctx.tile.z,
                # z_2d is used by 2D fields
                "z_2d": [0.0],
            },
        )
        ds_out.attrs.update({"source_dataset": "MRMS"})
        return ds_out

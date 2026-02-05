from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import fsspec
import xarray as xr

from tile_pipeline.providers.base import DatasetSource


def _fmt_time(t: dt.datetime) -> dict[str, str]:
    t = t.astimezone(dt.timezone.utc)
    return {
        "YYYY": f"{t:%Y}",
        "MM": f"{t:%m}",
        "DD": f"{t:%d}",
        "HH": f"{t:%H}",
        "mm": f"{t:%M}",
        "SS": f"{t:%S}",
        "YYYYMMDD": f"{t:%Y%m%d}",
        "HHmm": f"{t:%H%M}",
        "HHmmSS": f"{t:%H%M%S}",
        "ISO": t.isoformat(),
    }


@dataclass
class TemplatedFsspecSource(DatasetSource):
    """
    A generic source that checks/opens dataset files using URI templates.

    You configure per dataset:
      templates[dataset] = "s3://bucket/path/{YYYY}/{MM}/{DD}/file_{HH}{mm}.nc"
    plus optional open params:
      open_params[dataset] = {"engine": "h5netcdf", "chunks": {...}, ...}

    This keeps data access decoupled from processing; switching to internal API can be done by
    implementing a new DatasetSource with the same interface.
    """

    templates: Mapping[str, str]
    open_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    # filesystem cache: scheme -> fs
    _fs_cache: dict[str, Any] = field(default_factory=dict, init=False)

    def _uri_for(self, dataset: str, time: dt.datetime, options: Mapping[str, Any]) -> str:
        if dataset not in self.templates:
            raise KeyError(f"No URI template configured for dataset {dataset!r}")
        template = self.templates[dataset]
        fmt = _fmt_time(time)
        fmt.update({k: str(v) for k, v in options.items()})
        fmt["DATASET"] = dataset
        return template.format(**fmt)

    def _fs_for(self, uri: str):
        # scheme is text before "://"
        scheme = uri.split("://", 1)[0] if "://" in uri else "file"
        if scheme not in self._fs_cache:
            self._fs_cache[scheme] = fsspec.filesystem(scheme)
        return self._fs_cache[scheme]

    def exists(self, dataset: str, time: dt.datetime, options: Mapping[str, Any]) -> tuple[bool, dict | None]:
        uri = self._uri_for(dataset, time, options)
        fs = self._fs_for(uri)
        try:
            ok = fs.exists(uri)
        except Exception:
            ok = False
        detail = {"uri": uri}
        return ok, detail

    def open_dataset(
        self,
        dataset: str,
        time: dt.datetime,
        variables: Sequence[str] | None,
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        uri = self._uri_for(dataset, time, options)
        params = dict(self.open_params.get(dataset, {}))
        # allow per-request override
        params.update(options.get("open_params", {}))

        # fsspec + xarray can open via mapper or open file objects depending on format.
        # For many NetCDF/HDF sources, open_dataset can read from fsspec URL directly.
        ds = xr.open_dataset(uri, **params)
        # variable subsetting (optional)
        if variables:
            keep = [v for v in variables if v in ds.data_vars]
            if keep:
                ds = ds[keep]
        return ds

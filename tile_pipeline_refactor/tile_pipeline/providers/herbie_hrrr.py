from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import xarray as xr

from tile_pipeline.providers.base import DatasetSource


@dataclass
class HerbieHRRRSource(DatasetSource):
    """
    Optional HRRR access via Herbie.

    This is a thin wrapper around Herbie so the rest of the pipeline only depends on DatasetSource.
    You may prefer to keep Herbie usage inside datasets/hrrr.py instead—both patterns work.

    NOTE: Herbie API can evolve; adapt `exists()`/`open_dataset()` to your pinned Herbie version.
    """

    model: str = "hrrr"
    product: str = "sfc"
    fxx: int = 0

    def exists(self, dataset: str, time: dt.datetime, options: Mapping[str, Any]) -> tuple[bool, dict | None]:
        try:
            from herbie import Herbie  # type: ignore
        except Exception as e:
            return False, {"error": "Herbie not installed"}

        if dataset.upper() != "HRRR":
            return False, {"error": "HerbieHRRRSource only supports HRRR"}

        H = Herbie(time, model=self.model, product=self.product, fxx=int(options.get("fxx", self.fxx)))
        ok = bool(getattr(H, "exists", False))
        detail = {"herbie": {"model": self.model, "product": self.product, "fxx": int(options.get("fxx", self.fxx))}}
        return ok, detail

    def open_dataset(
        self,
        dataset: str,
        time: dt.datetime,
        variables: Sequence[str] | None,
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        from herbie import Herbie  # type: ignore

        if dataset.upper() != "HRRR":
            raise ValueError("HerbieHRRRSource only supports HRRR")

        H = Herbie(time, model=self.model, product=self.product, fxx=int(options.get("fxx", self.fxx)))

        # This returns a Dataset; keyword args depend on your Herbie version.
        if variables:
            ds = H.xarray(variables=variables)  # type: ignore
        else:
            ds = H.xarray()  # type: ignore
        return ds

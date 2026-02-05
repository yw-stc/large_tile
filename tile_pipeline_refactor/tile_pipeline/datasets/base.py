from __future__ import annotations

import abc
import datetime as dt
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import xarray as xr

from tile_pipeline.config import DatasetRequest, RunConfig, VariableRequest
from tile_pipeline.core.tile import TileGrid
from tile_pipeline.core.regrid import RegridderCache
from tile_pipeline.providers.base import DatasetSource


@dataclass(frozen=True)
class ProcessContext:
    run: RunConfig
    tile: TileGrid
    logger: Any  # logging.Logger
    regrid_cache: RegridderCache
    sources: Mapping[str, DatasetSource]  # key -> source instance


@dataclass(frozen=True)
class DatasetProcessResult:
    dataset: str
    chosen_time: dt.datetime
    requested_time: dt.datetime
    time_offset: dt.timedelta
    ds: xr.Dataset


class DatasetProcessor(abc.ABC):
    """
    One processor per dataset.

    Responsibilities:
      - select the nearest available time within tolerance
      - load raw data via an injected DatasetSource
      - regrid/resample/interpolate to the canonical tile
      - return a tile-aligned xarray.Dataset with requested variables
    """

    name: str  # e.g. "MRMS"
    default_tolerance: dt.timedelta
    cadence: dt.timedelta

    @abc.abstractmethod
    def supported_variables(self) -> Sequence[str]:
        ...

    def get_source(self, ctx: ProcessContext, req: DatasetRequest) -> DatasetSource:
        """
        Resolve which DatasetSource to use.

        Priority:
          1) req.source (explicit)
          2) ctx.sources[self.name] (dataset-specific)
          3) ctx.sources['default']
        """
        if req.source:
            if req.source not in ctx.sources:
                raise KeyError(f"Requested source {req.source!r} is not configured.")
            return ctx.sources[req.source]
        if self.name in ctx.sources:
            return ctx.sources[self.name]
        if "default" in ctx.sources:
            return ctx.sources["default"]
        raise KeyError("No suitable data source configured (need req.source or ctx.sources['default']).")

    def effective_tolerance(self, req: DatasetRequest) -> dt.timedelta:
        return req.tolerance if req.tolerance is not None else self.default_tolerance

    @abc.abstractmethod
    def open_raw(
        self,
        source: DatasetSource,
        time: dt.datetime,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> Any:
        """Load raw dataset for the chosen time."""
        ...

    @abc.abstractmethod
    def to_tile(
        self,
        raw: Any,
        ctx: ProcessContext,
        variables: Sequence[VariableRequest],
        options: Mapping[str, Any],
    ) -> xr.Dataset:
        """Transform raw data to tile-aligned variables."""
        ...

    def select_time(self, ctx: ProcessContext, source: DatasetSource, req: DatasetRequest):
        """
        Select the dataset time to load given the run time and tolerance.

        Default behavior: probe candidate times on a fixed cadence (self.cadence).
        Datasets with irregular acquisition times (e.g. polar-orbiting swaths) should override this.
        """
        import tile_pipeline.core.time_align as ta

        tol = self.effective_tolerance(req)
        target_time = ta.ensure_aware_utc(ctx.run.time)

        def exists_fn(t: dt.datetime):
            ok, detail = source.exists(self.name, t, req.options)
            return ok, detail

        return ta.select_nearest_existing_time(
            target=target_time,
            tolerance=tol,
            cadence=self.cadence,
            exists_fn=exists_fn,
        )

    def process(self, ctx: ProcessContext, req: DatasetRequest) -> DatasetProcessResult:
        import tile_pipeline.core.time_align as ta

        source = self.get_source(ctx, req)
        tol = self.effective_tolerance(req)
        target_time = ta.ensure_aware_utc(ctx.run.time)

        selection = self.select_time(ctx, source, req)
        if selection is None:
            ctx.logger.warning(
                f"No {self.name} data found within tolerance.",
                extra={"extra": {"event": "time_select_failed", "dataset": self.name, "tolerance_s": tol.total_seconds()}},
            )
            empty = xr.Dataset(coords={"x": ctx.tile.x, "y": ctx.tile.y, "z": ctx.tile.z})
            return DatasetProcessResult(
                dataset=self.name,
                chosen_time=target_time,
                requested_time=target_time,
                time_offset=dt.timedelta(0),
                ds=empty,
            )

        chosen_time = selection.chosen_time
        ctx.logger.info(
            f"Selected {self.name} time {chosen_time.isoformat()}",
            extra={"extra": {
                "event": "time_selected",
                "dataset": self.name,
                "requested_time": selection.requested_time.isoformat(),
                "chosen_time": chosen_time.isoformat(),
                "offset_s": selection.offset.total_seconds(),
                "tolerance_s": tol.total_seconds(),
                **(selection.source_detail or {}),
            }},
        )

        raw = self.open_raw(source, chosen_time, req.variables, req.options)
        ds_tile = self.to_tile(raw, ctx, req.variables, req.options)

        # Always attach canonical x/y for merge safety
        ds_tile = ds_tile.assign_coords({"x": ctx.tile.x, "y": ctx.tile.y})

        return DatasetProcessResult(
            dataset=self.name,
            chosen_time=chosen_time,
            requested_time=selection.requested_time,
            time_offset=selection.offset,
            ds=ds_tile,
        )

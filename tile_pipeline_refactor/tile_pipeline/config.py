from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
import datetime as dt
import json


def _parse_timedelta(value: Any) -> dt.timedelta:
    """
    Accept:
      - timedelta already
      - seconds as int/float
      - string like "300s", "10m", "1h"
      - dict {"seconds": 300}
    """
    if value is None:
        raise ValueError("timedelta value is None")

    if isinstance(value, dt.timedelta):
        return value

    if isinstance(value, (int, float)):
        return dt.timedelta(seconds=float(value))

    if isinstance(value, str):
        s = value.strip().lower()
        # crude suffix parser: s/m/h
        if s.endswith("ms"):
            return dt.timedelta(milliseconds=float(s[:-2]))
        if s.endswith("s"):
            return dt.timedelta(seconds=float(s[:-1]))
        if s.endswith("m"):
            return dt.timedelta(minutes=float(s[:-1]))
        if s.endswith("h"):
            return dt.timedelta(hours=float(s[:-1]))
        if s.endswith("d"):
            return dt.timedelta(days=float(s[:-1]))
        # fall back: try ISO 8601 duration? (not implemented)
        raise ValueError(f"Unsupported timedelta string: {value!r}")

    if isinstance(value, dict):
        return dt.timedelta(**value)

    raise TypeError(f"Unsupported timedelta type: {type(value)}")


def _parse_datetime(value: Any) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value
    if isinstance(value, str):
        # Expect ISO-8601. If timezone missing, interpret as UTC.
        s = value.strip()
        if s.endswith("Z"):
            return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        try:
            d = dt.datetime.fromisoformat(s)
        except ValueError as e:
            raise ValueError(f"Invalid datetime: {value!r}") from e
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d
    raise TypeError(f"Unsupported datetime type: {type(value)}")


@dataclass(frozen=True)
class TileSpec:
    center_lat: float
    center_lon: float

    width_km: float = 150.0   # side length
    dx_m: float = 1000.0
    dy_m: float = 1000.0

    z_min_m: float = 0.0
    z_max_m: float = 20000.0
    dz_m: float = 500.0

    projection: str = "aeqd"  # local azimuthal equidistant

    @property
    def width_m(self) -> float:
        return self.width_km * 1000.0


@dataclass(frozen=True)
class VariableRequest:
    """
    A single variable requested by the UI.

    `name` is the dataset-native (or processor-canonical) variable identifier.
    `output_name` is the variable name written into the Zarr store.
    """
    name: str
    output_name: str | None = None

    # Optional overrides
    horiz_interp: str | None = None   # "nearest", "bilinear", ...
    vert_interp: str | None = None    # "nearest", "linear", ...
    is_3d: bool | None = None         # override if ambiguous


@dataclass(frozen=True)
class DatasetRequest:
    dataset: str                         # "MRMS", "HRRR", ...
    variables: Sequence[VariableRequest] = field(default_factory=list)

    # time alignment
    tolerance: dt.timedelta | None = None

    # data access selection (which provider entry to use)
    source: str | None = None            # e.g. "aws", "herbie", "internal_api"

    # dataset-specific options (passed through to processors)
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    tile: TileSpec
    time: dt.datetime

    datasets: Sequence[DatasetRequest] = field(default_factory=list)

    output_zarr: str = "tile.zarr"
    overwrite: bool = True

    # global defaults that processors may use
    default_horiz_interp: str = "nearest"
    default_vert_interp: str = "linear"

    # logging
    log_level: str = "INFO"

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "RunConfig":
        tile_d = d.get("tile", {})
        tile = TileSpec(
            center_lat=float(tile_d["center_lat"]),
            center_lon=float(tile_d["center_lon"]),
            width_km=float(tile_d.get("width_km", 150.0)),
            dx_m=float(tile_d.get("dx_m", 1000.0)),
            dy_m=float(tile_d.get("dy_m", 1000.0)),
            z_min_m=float(tile_d.get("z_min_m", 0.0)),
            z_max_m=float(tile_d.get("z_max_m", 20000.0)),
            dz_m=float(tile_d.get("dz_m", 500.0)),
            projection=str(tile_d.get("projection", "aeqd")),
        )

        time = _parse_datetime(d["time"])

        ds_reqs: list[DatasetRequest] = []
        for item in d.get("datasets", []):
            vars_list = []
            for v in item.get("variables", []):
                vars_list.append(
                    VariableRequest(
                        name=str(v["name"]),
                        output_name=str(v.get("output_name")) if v.get("output_name") is not None else None,
                        horiz_interp=v.get("horiz_interp"),
                        vert_interp=v.get("vert_interp"),
                        is_3d=v.get("is_3d"),
                    )
                )
            tol = item.get("tolerance")
            tol_td = _parse_timedelta(tol) if tol is not None else None
            ds_reqs.append(
                DatasetRequest(
                    dataset=str(item["dataset"]).upper(),
                    variables=vars_list,
                    tolerance=tol_td,
                    source=item.get("source"),
                    options=item.get("options", {}),
                )
            )

        return RunConfig(
            tile=tile,
            time=time,
            datasets=ds_reqs,
            output_zarr=str(d.get("output_zarr", "tile.zarr")),
            overwrite=bool(d.get("overwrite", True)),
            default_horiz_interp=str(d.get("default_horiz_interp", "nearest")),
            default_vert_interp=str(d.get("default_vert_interp", "linear")),
            log_level=str(d.get("log_level", "INFO")),
        )

    @staticmethod
    def from_json(path: str) -> "RunConfig":
        with open(path, "r", encoding="utf-8") as f:
            return RunConfig.from_dict(json.load(f))

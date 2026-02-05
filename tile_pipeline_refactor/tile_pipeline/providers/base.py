from __future__ import annotations

import abc
import datetime as dt
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Protocol

import xarray as xr


class DatasetSource(Protocol):
    """
    Data access abstraction.

    A source may point to:
      - AWS S3 buckets via fsspec
      - Herbie downloads
      - an internal API (future)
      - local cache

    The DatasetProcessor should not need to know how the source works.
    """

    def exists(self, dataset: str, time: dt.datetime, options: Mapping[str, Any]) -> tuple[bool, dict | None]:
        """
        Return whether data for (dataset, time) exists.

        Returns:
          (exists, detail)
        where detail is a dict used for structured logging (e.g., {"uri": "..."}).
        """
        ...

    def open_dataset(
        self,
        dataset: str,
        time: dt.datetime,
        variables: Sequence[str] | None,
        options: Mapping[str, Any],
    ) -> Any:
        """
        Open the raw dataset for (dataset, time).
        """
        ...

from __future__ import annotations

from typing import Dict, Type, Sequence

from tile_pipeline.datasets.base import DatasetProcessor

# Import built-ins
from tile_pipeline.datasets.mrms import MRMSProcessor
from tile_pipeline.datasets.hrrr import HRRRProcessor
from tile_pipeline.datasets.nexrad import NEXRADProcessor
from tile_pipeline.datasets.abi import ABIProcessor
from tile_pipeline.datasets.viirs import VIIRSProcessor
from tile_pipeline.datasets.glm import GLMProcessor


_PROCESSORS: Dict[str, Type[DatasetProcessor]] = {
    "MRMS": MRMSProcessor,
    "HRRR": HRRRProcessor,
    "NEXRAD": NEXRADProcessor,
    "ABI": ABIProcessor,
    "VIIRS": VIIRSProcessor,
    "GLM": GLMProcessor,
}


def list_available_processors() -> Sequence[str]:
    return sorted(_PROCESSORS.keys())


def get_processor(name: str) -> DatasetProcessor:
    key = name.upper()
    if key not in _PROCESSORS:
        raise KeyError(f"Unknown dataset processor {name!r}. Available: {list_available_processors()}")
    return _PROCESSORS[key]()  # instantiate

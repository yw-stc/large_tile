from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import xarray as xr


def _default_chunks_for_dims(dims: tuple[str, ...], sizes: Mapping[str, int]) -> tuple[int, ...]:
    """
    Choose conservative chunks for typical (z,y,x) or (y,x) arrays.
    """
    chunks = []
    for d in dims:
        n = int(sizes[d])
        if d.lower().startswith("z"):
            chunks.append(min(n, 8))
        elif d in ("y", "x"):
            chunks.append(min(n, 256))
        else:
            chunks.append(min(n, 32))
    return tuple(chunks)


def build_zarr_encoding(ds: xr.Dataset) -> dict[str, dict[str, Any]]:
    """
    Build per-variable encoding with chunking.
    """
    enc: dict[str, dict[str, Any]] = {}
    sizes = ds.sizes
    for name, var in ds.data_vars.items():
        dims = tuple(var.dims)
        enc[name] = {
            "chunks": _default_chunks_for_dims(dims, sizes),
            # compressor can be set here if desired (numcodecs.Blosc), but keep template minimal.
        }
    return enc


def write_dataset_to_zarr(
    ds: xr.Dataset,
    path: str,
    *,
    overwrite: bool = True,
    consolidated: bool = True,
) -> None:
    """
    Write a single Dataset to a Zarr store.
    """
    zpath = Path(path)
    if overwrite and zpath.exists():
        # remove directory zarr store
        import shutil
        shutil.rmtree(zpath)

    encoding = build_zarr_encoding(ds)
    ds.to_zarr(
        path,
        mode="w",
        consolidated=consolidated,
        encoding=encoding,
    )

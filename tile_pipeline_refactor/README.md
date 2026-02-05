# Tile Pipeline Refactor (Modular, Pluggable Datasets → One Zarr)

This is a **refactor template** that decouples:
1) **Data access** (S3/Herbie/etc)  
2) **Dataset-specific processing** (MRMS, HRRR, NEXRAD, ABI, VIIRS, GLM, …)  
3) **Common tile/grid + regridding/interpolation**  
4) **Output writer** (single Zarr store)

The goal is that a client/UI can request any subset of datasets/variables, and the pipeline will:
- select the nearest available time per dataset within a per-dataset tolerance,
- load/access the source data via a **swappable provider** interface,
- regrid/resample/interpolate into a **common Cartesian tile**:
  - horizontal: configurable (default 150 km × 150 km)
  - dx=dy: configurable (default 1 km)
  - vertical: dz configurable (default 500 m) for true-3D fields
- write everything into a single Zarr store.

> Important: the dataset modules here include **working structure + robust grid/time plumbing**,
> but the *exact* IO paths, variable names, and any specialized algorithms (e.g., your current
> NEXRAD gridding, SatPy recipes, MRMS product naming, etc.) should be copied into the marked
> `# TODO: integrate existing logic` blocks.

## Quickstart (developer)

```bash
pip install -U xarray dask zarr fsspec s3fs pyproj numpy scipy
# Optional but recommended for high-quality regridding:
pip install -U xesmf
# Optional dataset-specific:
pip install -U herbie-data pyart satpy
```

Run a sample config:

```bash
python -m tile_pipeline.cli --config examples/request_example.json
```

Outputs:
- a Zarr directory at the configured `output_zarr` path.

## Design highlights

- `tile_pipeline/core/tile.py`: builds the canonical tile grid (x,y,z + lat/lon).
- `tile_pipeline/core/time_align.py`: nearest-time selection within tolerance.
- `tile_pipeline/providers/*`: data access backends (templated fsspec URIs, Herbie, etc).
- `tile_pipeline/datasets/*`: **one file per dataset**; each returns tile-aligned variables.
- `tile_pipeline/pipeline.py`: orchestrates dataset selection + merges variables + writes Zarr.
- Structured logging is emitted as JSON per event.

## Vertical dimension strategy

True 3D variables share the canonical `z` coordinate.

For variables that are not on that canonical vertical grid (2D fields, 2-layer HRRR products, etc),
we store them with their own vertical dimensions (e.g. `z_2d`, `z_hrrr_2layer`), to avoid wasting
space by padding to full `z`.

This matches your optimization requirement while keeping everything in a single Zarr store.

If you absolutely must store **all variables** on the same `z` dimension, you can add a post-step
that expands/pads 2D fields to full `z` (but that is not storage-optimal).

## Where to plug your existing code

Each dataset file has two responsibilities:
1) use an injected `DatasetSource` to pick a file/time and open raw data
2) regrid/transform raw data onto the tile

Copy your existing algorithmic functions into:
- `datasets/<dataset>.py` → `open_raw()` and `to_tile()`.

The rest of the pipeline should not need changes.


"""Open a Tanager ortho product as a georeferenced, labelled :class:`xarray.Dataset`.

What this saves you, in order of how long each one takes to discover the hard way:

1. The data live in an HDF-EOS5 group whose name contains a space
   (``HDFEOS/GRIDS/HYP/Data Fields``), and the file carries no dimension scales, so a
   plain ``xr.open_dataset`` yields ``phony_dim_0/1/2`` and no coordinates at all.
2. The wavelengths are an *attribute* of the ``surface_reflectance`` variable
   (``wavelengths``, with ``fwhm`` and ``good_wavelengths`` beside it), not a coordinate
   variable, so nothing links band index to nanometres until you attach it.
3. The georeferencing is in ``StructMetadata.0`` (see :mod:`tanager_io.grid`), and the
   grid is corner-registered — pixel *centres* sit half a pixel inside the stated origin.
4. Fill is ``-9999`` on the float fields and ``255`` on the ``uint8`` masks; letting
   xarray mask the masks turns them into float NaN, which is not what you want.

Everything is opened lazily through dask, so ``open_sr`` on a 1.2 GB scene is
instantaneous and you pay only for the bands you touch.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from .grid import (
    DATA_FIELDS_GROUP,
    GRID_GROUP,
    STRUCT_METADATA_PATH,
    GridSpec,
    parse_struct_metadata,
)

#: Fields that are per-pixel flags, not measurements: keep them integral, never masked
#: into floats. ``nodata_pixels`` is the one that says whether a pixel was imaged at all.
FLAG_FIELDS = ("beta_cloud_mask", "beta_cirrus_mask", "nodata_pixels")

#: The three-dimensional fields, band-first as stored.
CUBE_FIELDS = ("surface_reflectance", "surface_reflectance_uncertainty")


def _open_h5(source: str | Path) -> h5py.File:
    """An :class:`h5py.File` for a local path or an http(s) URL."""
    text = str(source)
    if text.startswith(("http://", "https://", "s3://", "gs://")):
        import fsspec
        return h5py.File(fsspec.open(text, "rb", block_size=4 * 2**20).open(), "r")
    return h5py.File(text, "r")


def read_grid(source: str | Path) -> GridSpec:
    """The :class:`~tanager_io.grid.GridSpec` of a Tanager ortho product."""
    with _open_h5(source) as handle:
        blob = handle[STRUCT_METADATA_PATH][()]
        epsg = handle[GRID_GROUP].attrs.get("epsg_code")
    return parse_struct_metadata(blob, epsg=int(epsg) if epsg is not None else None)


def read_band_metadata(source: str | Path) -> dict[str, np.ndarray]:
    """Wavelengths (nm), FWHM (nm) and the good-band flag, from the cube's attributes."""
    with _open_h5(source) as handle:
        attrs = handle[f"{DATA_FIELDS_GROUP}/surface_reflectance"].attrs
        return {"wavelength": np.asarray(attrs["wavelengths"], dtype="float64"),
                "fwhm": np.asarray(attrs["fwhm"], dtype="float64"),
                "good_wavelength": np.asarray(attrs["good_wavelengths"]).astype(bool)}


def open_sr(source: str | Path, *, chunks: str | dict | None = "auto") -> xr.Dataset:
    """Open a Tanager ``ortho_sr_hdf5`` product, labelled and georeferenced.

    Returns a lazy dataset with dimensions ``(wavelength, y, x)``; ``wavelength`` in
    nanometres, ``x``/``y`` as UTM easting/northing of pixel centres in metres. The
    coordinate reference system is on ``ds.attrs["crs"]`` as an ``EPSG:xxxxx`` string
    and the GDAL-ordered affine on ``ds.attrs["transform"]``.

    The flag fields listed in :data:`FLAG_FIELDS` keep their integer dtype and their
    sentinel; every other field has its ``-9999`` fill turned into NaN.

    Raises ``ValueError`` if the EPSG code recorded in the file disagrees with the UTM
    zone in the grid metadata — the two describe the same thing, and a disagreement
    means one of them is not describing this file.
    """
    grid = read_grid(source)
    bands = read_band_metadata(source)

    with _open_h5(source) as handle:
        recorded = handle[GRID_GROUP].attrs.get("epsg_code")
        strip_id = handle[GRID_GROUP].attrs.get("strip_id", "")
    if recorded is not None and int(recorded) != grid.derived_epsg:
        raise ValueError(f"file says EPSG:{int(recorded)} but ZoneCode {grid.zone_code} "
                         f"and origin northing {grid.ul_y:.0f} imply "
                         f"EPSG:{grid.derived_epsg}")

    dataset = xr.open_dataset(source, engine="h5netcdf", group=DATA_FIELDS_GROUP,
                              phony_dims="access", chunks=chunks, mask_and_scale=False)

    # The phony dims come back sized, not named: match them by length. y before x,
    # because a square scene would otherwise be ambiguous and this file is not square.
    sizes = dict(dataset.sizes)
    rename: dict[str, str] = {}
    for name, size in sizes.items():
        if size == grid.n_y and "y" not in rename.values():
            rename[name] = "y"
        elif size == grid.n_x and "x" not in rename.values():
            rename[name] = "x"
        elif size == bands["wavelength"].size:
            rename[name] = "wavelength"
    missing = {"y", "x"} - set(rename.values())
    if missing:
        raise ValueError(f"cannot match dimensions {sorted(missing)} against the grid "
                         f"({grid.n_y} rows x {grid.n_x} cols); file dims were {sizes}")
    dataset = dataset.rename(rename)

    for field in CUBE_FIELDS:
        if field in dataset:
            dataset[field] = dataset[field].transpose("wavelength", "y", "x")

    fill = -9999.0
    for name, variable in dataset.data_vars.items():
        if name in FLAG_FIELDS:
            continue
        dataset[name] = variable.where(variable != fill)

    dataset = dataset.assign_coords(
        x=("x", grid.x, {"units": "m", "long_name": "UTM easting of pixel centre"}),
        y=("y", grid.y, {"units": "m", "long_name": "UTM northing of pixel centre"}),
        wavelength=("wavelength", bands["wavelength"], {"units": "nm"}),
        fwhm=("wavelength", bands["fwhm"], {"units": "nm"}),
        good_wavelength=("wavelength", bands["good_wavelength"]),
    )
    dataset.attrs.update({
        "crs": f"EPSG:{grid.epsg}",
        "transform": grid.transform,
        "utm_zone": grid.zone_code,
        "strip_id": str(strip_id),
        "source": str(source),
        "pixel_size_m": grid.dx,
    })
    return dataset


def band_index(wavelength: np.ndarray, target_nm: float) -> int:
    """Index of the band nearest ``target_nm``. Tanager's sampling is ~5 nm."""
    return int(np.abs(np.asarray(wavelength) - target_nm).argmin())


def band(dataset: xr.Dataset, target_nm: float,
         field: str = "surface_reflectance") -> xr.DataArray:
    """The single band nearest ``target_nm``, as a 2-D array with its true wavelength."""
    index = band_index(dataset["wavelength"].values, target_nm)
    return dataset[field].isel(wavelength=index)


def to_lonlat(dataset: xr.Dataset, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project UTM ``x``/``y`` (metres) from this dataset's grid to WGS84 lon/lat."""
    from pyproj import Transformer
    transformer = Transformer.from_crs(dataset.attrs["crs"], "EPSG:4326", always_xy=True)
    return transformer.transform(np.asarray(x), np.asarray(y))

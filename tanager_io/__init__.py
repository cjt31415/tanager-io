"""Read Planet Tanager hyperspectral imagery as a labeled, georeferenced xarray Dataset.

Tanager-1 carries a Dyson imaging spectrometer: 426 bands from 376 to 2499 nm at about
5 nm, on a 30 m grid. Planet publishes a growing set of scenes openly under CC-BY-4.0.
The data are correct and complete, but HDF-EOS5 carries its structure in places xarray
does not look: a plain open gives unnamed dimensions, no wavelengths and no georeferencing.

    >>> import tanager_io as tio
    >>> url = tio.asset_url("20250514_193937_64_4001")
    >>> ds = tio.open_sr(url)                    # lazy; nothing is read yet
    >>> ds.surface_reflectance.dims
    ('wavelength', 'y', 'x')
    >>> water = tio.water_mask(ds)               # SWIR + cloud flags, Otsu threshold
    >>> rrs = tio.to_rrs(ds).where(water)        # dark-pixel-corrected Rrs proxy

See :mod:`tanager_io.grid` for the georeferencing, :mod:`tanager_io.reader` for the
labeled dataset, :mod:`tanager_io.water` for masking and the Rrs proxy, and
:mod:`tanager_io.stac` for walking the open catalog.
"""
from __future__ import annotations

from .grid import GridSpec, parse_struct_metadata
from .reader import band, band_index, open_sr, read_band_metadata, read_grid, to_lonlat
from .stac import CATALOG_URL, asset_url, iter_items, scene_table
from .water import (
    band_ratio,
    dark_spectrum_offset,
    ndwi,
    otsu_threshold,
    to_rrs,
    valid_mask,
    water_mask,
)

__version__ = "0.1.0"

__all__ = [
    "CATALOG_URL",
    "GridSpec",
    "asset_url",
    "band",
    "band_index",
    "band_ratio",
    "iter_items",
    "open_sr",
    "parse_struct_metadata",
    "read_band_metadata",
    "read_grid",
    "scene_table",
    "dark_spectrum_offset",
    "ndwi",
    "otsu_threshold",
    "to_lonlat",
    "to_rrs",
    "valid_mask",
    "water_mask",
]

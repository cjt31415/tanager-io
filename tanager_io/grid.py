"""The map grid of a Tanager ortho product, parsed from HDF-EOS5 ``StructMetadata.0``.

Tanager's ortho products are HDF-EOS5 grids. The georeferencing lives in a single
newline-delimited text blob at ``HDFEOS INFORMATION/StructMetadata.0`` rather than in
CF attributes or a GeoTIFF header, so neither ``xarray`` nor ``rasterio`` will find it
for you. This module is the twenty lines that turn that blob into pixel coordinates.

The blob looks like this (a real one, trimmed)::

    GROUP=GridStructure
        GROUP=GRID_1
            GridName="HYP"
            XDim=852
            YDim=867
            UpperLeftPointMtrs=(548580.00,4207350.00)
            LowerRightMtrs=(574140.00,4181340.00)
            Projection=HE5_GCTP_UTM
            ZoneCode=10
            PixelRegistration=HE5_HDFE_CORNER
            GridOrigin=HE5_HDFE_GD_UL

``PixelRegistration=HE5_HDFE_CORNER`` with ``GridOrigin=HE5_HDFE_GD_UL`` means the
``UpperLeftPointMtrs`` pair is the *outer corner* of the first pixel, not its centre —
so pixel centres are offset by half a pixel, which is the one detail that silently
misregisters a comparison by 15 m if you skip it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

#: Where the grid metadata blob lives in every Tanager ortho HDF-EOS5 file.
STRUCT_METADATA_PATH = "HDFEOS INFORMATION/StructMetadata.0"

#: Where the data fields live. The space in "Data Fields" is part of the HDF-EOS5 spec.
GRID_GROUP = "HDFEOS/GRIDS/HYP"
DATA_FIELDS_GROUP = f"{GRID_GROUP}/Data Fields"


@dataclass(frozen=True)
class GridSpec:
    """The georeferencing of one Tanager ortho grid.

    ``epsg`` is the authority: the file's own ``epsg_code`` attribute where present,
    otherwise the code derived from the grid metadata. ``derived_epsg`` is *always* the
    one derived from ``zone_code`` and the origin northing, kept separately so the two
    can actually be compared — :func:`~tanager_io.reader.open_sr` raises when they
    disagree. Storing only the override would make that check compare a value with
    itself.
    """

    n_x: int
    n_y: int
    ul_x: float
    ul_y: float
    lr_x: float
    lr_y: float
    zone_code: int
    epsg: int
    derived_epsg: int
    projection: str = "HE5_GCTP_UTM"
    corner_registered: bool = True

    @property
    def dx(self) -> float:
        """Pixel width in projection units (metres). Positive."""
        return (self.lr_x - self.ul_x) / self.n_x

    @property
    def dy(self) -> float:
        """Pixel height in projection units (metres). Positive; y decreases with row."""
        return (self.ul_y - self.lr_y) / self.n_y

    @property
    def x(self) -> np.ndarray:
        """Easting of each pixel *centre*, west to east."""
        offset = 0.5 if self.corner_registered else 0.0
        return self.ul_x + (np.arange(self.n_x) + offset) * self.dx

    @property
    def y(self) -> np.ndarray:
        """Northing of each pixel *centre*, north to south (descending, as stored)."""
        offset = 0.5 if self.corner_registered else 0.0
        return self.ul_y - (np.arange(self.n_y) + offset) * self.dy

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """The affine transform as GDAL orders it: (ul_x, dx, 0, ul_y, 0, -dy)."""
        return (self.ul_x, self.dx, 0.0, self.ul_y, 0.0, -self.dy)

    def corners_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """The four outer corners (x, y), clockwise from upper left."""
        return (np.array([self.ul_x, self.lr_x, self.lr_x, self.ul_x]),
                np.array([self.ul_y, self.ul_y, self.lr_y, self.lr_y]))


def _scalar(blob: str, key: str) -> str | None:
    """The right-hand side of ``key=value`` in the metadata blob, or None."""
    match = re.search(rf"^\s*{key}=(.+)$", blob, flags=re.MULTILINE)
    return match.group(1).strip().strip('"') if match else None


def _pair(blob: str, key: str) -> tuple[float, float] | None:
    """The ``(a,b)`` pair on the right of ``key=(a,b)``, or None."""
    match = re.search(rf"^\s*{key}=\(([^)]+)\)", blob, flags=re.MULTILINE)
    if not match:
        return None
    first, second = (float(part) for part in match.group(1).split(","))
    return first, second


def parse_struct_metadata(blob: str | bytes, epsg: int | None = None) -> GridSpec:
    """Turn a ``StructMetadata.0`` blob into a :class:`GridSpec`.

    ``epsg`` overrides the code derived from ``ZoneCode`` — pass the file's own
    ``epsg_code`` attribute when you have it, which is the authority.

    Raises ``ValueError`` if any field the georeferencing depends on is missing, rather
    than defaulting: a grid that silently falls back to a guessed origin is worse than
    one that refuses to load.
    """
    text = blob.decode() if isinstance(blob, bytes) else blob
    upper_left = _pair(text, "UpperLeftPointMtrs")
    lower_right = _pair(text, "LowerRightMtrs")
    n_x, n_y = _scalar(text, "XDim"), _scalar(text, "YDim")
    zone = _scalar(text, "ZoneCode")
    if upper_left is None or lower_right is None or n_x is None or n_y is None:
        missing = [name for name, value in
                   (("UpperLeftPointMtrs", upper_left), ("LowerRightMtrs", lower_right),
                    ("XDim", n_x), ("YDim", n_y)) if value is None]
        raise ValueError(f"StructMetadata.0 is missing {', '.join(missing)}")
    if zone is None:
        raise ValueError("StructMetadata.0 has no ZoneCode and no EPSG was supplied")

    zone_code = int(zone)
    # UTM north is EPSG:326xx, south 327xx. A northern-hemisphere grid has a positive
    # northing well under the 10,000,000 m false northing the southern zones carry.
    derived_epsg = (32600 if upper_left[1] < 1e7 else 32700) + abs(zone_code)
    registration = _scalar(text, "PixelRegistration") or "HE5_HDFE_CORNER"
    return GridSpec(
        n_x=int(n_x), n_y=int(n_y),
        ul_x=upper_left[0], ul_y=upper_left[1],
        lr_x=lower_right[0], lr_y=lower_right[1],
        zone_code=zone_code,
        epsg=int(epsg) if epsg is not None else derived_epsg,
        derived_epsg=derived_epsg,
        projection=_scalar(text, "Projection") or "HE5_GCTP_UTM",
        corner_registered=registration.endswith("CORNER"),
    )

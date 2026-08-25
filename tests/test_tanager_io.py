"""Synthetic tests for tanager-io. No network, no real scenes.

The reader tests build a genuine HDF-EOS5 file in a temporary directory — the same group
layout, attribute names and fill values a real Tanager ortho product uses — and read it
back. That is worth more than mocking, because every bug this library exists to absorb is
a bug about the file's shape: the group name with a space in it, the wavelengths living
in an attribute, the georeferencing hiding in a text blob, and the half-pixel offset of a
corner-registered grid.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

import tanager_io as tio
from tanager_io.grid import DATA_FIELDS_GROUP, GRID_GROUP, STRUCT_METADATA_PATH

# A real StructMetadata.0, trimmed to the fields the parser reads. The values are the
# 2025-05-14 San Francisco Bay scene's.
STRUCT_METADATA = """GROUP=GridStructure
\tGROUP=GRID_1
\t\tGridName="HYP"
\t\tBand=426
\t\tXDim=852
\t\tYDim=867
\t\tUpperLeftPointMtrs=(548580.00,4207350.00)
\t\tLowerRightMtrs=(574140.00,4181340.00)
\t\tProjection=HE5_GCTP_UTM
\t\tZoneCode=10
\t\tSphereCode=12
\t\tPixelRegistration=HE5_HDFE_CORNER
\t\tGridOrigin=HE5_HDFE_GD_UL
\tEND_GROUP=GRID_1
END_GROUP=GridStructure
END"""

N_BANDS, N_ROWS, N_COLS = 6, 5, 4
WAVELENGTHS = np.array([443.0, 490.0, 560.0, 665.0, 865.0, 1600.0])


def _struct_metadata(n_x: int = N_COLS, n_y: int = N_ROWS, zone: int = 10,
                     ul_y: float = 4207350.0) -> str:
    """A StructMetadata blob for a grid of the given size, 30 m pixels."""
    return STRUCT_METADATA.replace("XDim=852", f"XDim={n_x}") \
        .replace("YDim=867", f"YDim={n_y}") \
        .replace("ZoneCode=10", f"ZoneCode={zone}") \
        .replace("UpperLeftPointMtrs=(548580.00,4207350.00)",
                 f"UpperLeftPointMtrs=(548580.00,{ul_y:.2f})") \
        .replace("LowerRightMtrs=(574140.00,4181340.00)",
                 f"LowerRightMtrs=({548580.0 + 30 * n_x:.2f},{ul_y - 30 * n_y:.2f})")


def _write_scene(path, reflectance: np.ndarray | None = None, epsg: int = 32610,
                 nodata: np.ndarray | None = None) -> None:
    """Write a minimal but structurally faithful Tanager ortho HDF-EOS5 product."""
    if reflectance is None:
        reflectance = np.zeros((N_BANDS, N_ROWS, N_COLS), dtype="float32")
    with h5py.File(path, "w") as handle:
        handle.create_dataset(STRUCT_METADATA_PATH, data=np.bytes_(_struct_metadata()))
        grid = handle.create_group(GRID_GROUP)
        grid.attrs["epsg_code"] = np.int64(epsg)
        grid.attrs["strip_id"] = "test_strip"
        fields = handle.create_group(DATA_FIELDS_GROUP)

        cube = fields.create_dataset("surface_reflectance", data=reflectance)
        cube.attrs["wavelengths"] = WAVELENGTHS
        cube.attrs["fwhm"] = np.full(N_BANDS, 5.5)
        cube.attrs["good_wavelengths"] = np.ones(N_BANDS, dtype="int32")
        cube.attrs["_FillValue"] = np.float32(-9999.0)

        uncertainty = fields.create_dataset(
            "surface_reflectance_uncertainty",
            data=np.full_like(reflectance, 0.001, dtype="float32"))
        uncertainty.attrs["_FillValue"] = np.float32(-9999.0)

        blank = np.zeros((N_ROWS, N_COLS), dtype="uint8")
        for name in ("beta_cloud_mask", "beta_cirrus_mask"):
            fields.create_dataset(name, data=blank)
        fields.create_dataset("nodata_pixels",
                              data=blank if nodata is None else nodata.astype("uint8"))
        aerosol = fields.create_dataset("aerosol_optical_depth",
                                        data=np.full((N_ROWS, N_COLS), 0.1, dtype="float32"))
        aerosol.attrs["_FillValue"] = np.float32(-9999.0)


@pytest.fixture
def scene(tmp_path):
    """A synthetic scene: column 0 is water-like, the rest vegetation-like."""
    reflectance = np.zeros((N_BANDS, N_ROWS, N_COLS), dtype="float32")
    #                       443    490    560    665    865   1600
    water = np.array([0.030, 0.032, 0.040, 0.020, 0.008, 0.002], dtype="float32")
    vegetation = np.array([0.026, 0.022, 0.042, 0.019, 0.259, 0.110], dtype="float32")
    reflectance[:, :, 0] = water[:, None]
    reflectance[:, :, 1:] = vegetation[:, None, None]
    path = tmp_path / "synthetic_ortho_sr_hdf5.h5"
    _write_scene(path, reflectance)
    return path


# --------------------------------------------------------------------------- grid


def test_struct_metadata_gives_thirty_metre_pixels():
    grid = tio.parse_struct_metadata(STRUCT_METADATA)
    assert grid.n_x == 852
    assert grid.n_y == 867
    assert grid.dx == pytest.approx(30.0)
    assert grid.dy == pytest.approx(30.0)
    assert grid.zone_code == 10
    assert grid.corner_registered


def test_pixel_centres_are_offset_half_a_pixel_from_the_stated_origin():
    """The registration detail that misregisters a comparison by 15 m if missed."""
    grid = tio.parse_struct_metadata(STRUCT_METADATA)
    assert grid.x[0] == pytest.approx(grid.ul_x + 15.0)
    assert grid.y[0] == pytest.approx(grid.ul_y - 15.0)
    assert grid.y[1] < grid.y[0], "northing must decrease with row"
    assert grid.transform == (grid.ul_x, 30.0, 0.0, grid.ul_y, 0.0, -30.0)


def test_epsg_is_derived_north_or_south_from_the_origin_northing():
    north = tio.parse_struct_metadata(_struct_metadata(zone=10, ul_y=4_207_350.0))
    south = tio.parse_struct_metadata(_struct_metadata(zone=19, ul_y=1.2e7))
    assert north.epsg == 32610
    assert south.epsg == 32719


def test_an_explicit_epsg_overrides_the_derived_one():
    assert tio.parse_struct_metadata(STRUCT_METADATA, epsg=32611).epsg == 32611


def test_missing_georeferencing_raises_rather_than_defaulting():
    """A grid that quietly falls back to a guessed origin is worse than one that refuses."""
    blob = STRUCT_METADATA.replace("UpperLeftPointMtrs=(548580.00,4207350.00)", "")
    with pytest.raises(ValueError, match="UpperLeftPointMtrs"):
        tio.parse_struct_metadata(blob)


# ------------------------------------------------------------------------- reader


def test_open_sr_labels_the_dimensions_and_attaches_wavelengths(scene):
    dataset = tio.open_sr(scene)
    assert dataset["surface_reflectance"].dims == ("wavelength", "y", "x")
    np.testing.assert_allclose(dataset["wavelength"].values, WAVELENGTHS)
    assert dataset["fwhm"].dims == ("wavelength",)
    assert bool(dataset["good_wavelength"].all())
    assert dataset.attrs["crs"] == "EPSG:32610"
    assert dataset.attrs["pixel_size_m"] == pytest.approx(30.0)


def test_open_sr_masks_float_fill_but_leaves_flags_integral(tmp_path):
    reflectance = np.zeros((N_BANDS, N_ROWS, N_COLS), dtype="float32")
    reflectance[:, 0, 0] = -9999.0
    path = tmp_path / "fill_ortho_sr_hdf5.h5"
    _write_scene(path, reflectance)

    dataset = tio.open_sr(path)
    assert np.isnan(float(dataset["surface_reflectance"].isel(wavelength=0, y=0, x=0).compute()))
    assert dataset["nodata_pixels"].dtype.kind in "iu", "flags must not become float NaN"


def test_open_sr_refuses_a_file_whose_epsg_contradicts_its_zone(tmp_path):
    path = tmp_path / "wrong_ortho_sr_hdf5.h5"
    _write_scene(path, epsg=32633)  # zone 33, but StructMetadata says zone 10
    with pytest.raises(ValueError, match="EPSG"):
        tio.open_sr(path)


def test_band_index_and_band_pick_the_nearest_wavelength(scene):
    dataset = tio.open_sr(scene)
    assert tio.band_index(WAVELENGTHS, 668.0) == 3
    assert tio.band(dataset, 668.0).shape == (N_ROWS, N_COLS)


def test_to_lonlat_round_trips_through_the_scene_crs(scene):
    dataset = tio.open_sr(scene)
    lon, lat = tio.to_lonlat(dataset, dataset["x"].values[:1], dataset["y"].values[:1])
    assert -124 < lon[0] < -120, "UTM zone 10 is around 123W"
    assert 36 < lat[0] < 40


# -------------------------------------------------------------------------- water


def test_ndwi_separates_water_from_vegetation(scene):
    """The discriminator that works on this product; a SWIR threshold does not."""
    dataset = tio.open_sr(scene)
    index = tio.ndwi(dataset).values
    assert index[:, 0].min() > 0, "water column must be positive"
    assert index[:, 1:].max() < 0, "vegetation must be negative"


def test_water_mask_selects_only_the_water_column(scene):
    dataset = tio.open_sr(scene)
    mask = tio.water_mask(dataset, threshold=0.0, open_radius=0).values
    assert mask[:, 0].all()
    assert not mask[:, 1:].any()


def test_water_mask_reports_the_threshold_it_chose(scene):
    dataset = tio.open_sr(scene)
    mask, threshold = tio.water_mask(dataset, open_radius=0, return_threshold=True)
    assert -1.0 <= threshold <= 1.0
    assert mask.attrs["ndwi_threshold"] == threshold


def test_valid_mask_excludes_flagged_pixels(tmp_path):
    nodata = np.zeros((N_ROWS, N_COLS), dtype="uint8")
    nodata[0, :] = 1
    path = tmp_path / "nodata_ortho_sr_hdf5.h5"
    _write_scene(path, nodata=nodata)
    valid = tio.valid_mask(tio.open_sr(path)).values
    assert not valid[0, :].any()
    assert valid[1:, :].all()


def test_otsu_falls_back_when_there_is_no_valley_to_find():
    """One mode has no split; inventing one is how a mask becomes noise."""
    assert tio.otsu_threshold(np.array([0.1, 0.2]), lo=-1, hi=1, fallback=0.0) == 0.0


def test_dark_spectrum_offset_is_per_band(scene):
    dataset = tio.open_sr(scene)
    water = tio.water_mask(dataset, threshold=0.0, open_radius=0)
    offset = tio.dark_spectrum_offset(dataset, water)
    assert offset.dims == ("wavelength",)
    assert offset.sizes["wavelength"] == N_BANDS


def test_to_rrs_removes_the_pedestal_and_divides_by_pi(scene):
    dataset = tio.open_sr(scene)
    water = tio.water_mask(dataset, threshold=0.0, open_radius=0)
    plain = float(tio.to_rrs(dataset, method="none").isel(wavelength=0, y=0, x=0).compute())
    assert plain == pytest.approx(0.030 / np.pi)

    # The synthetic water column is uniform, so its own dark spectrum is itself and the
    # pedestal-removed result is zero. That is the arithmetic, stated as a check.
    corrected = float(tio.to_rrs(dataset, water=water).isel(wavelength=0, y=0, x=0).compute())
    assert corrected == pytest.approx(0.0, abs=1e-9)


def test_to_rrs_needs_water_or_an_offset(scene):
    with pytest.raises(ValueError, match="dark_spectrum"):
        tio.to_rrs(tio.open_sr(scene), method="dark_spectrum")


def test_to_rrs_rejects_an_unknown_method(scene):
    with pytest.raises(ValueError, match="unknown method"):
        tio.to_rrs(tio.open_sr(scene), method="magic")


def test_band_ratio_uses_the_nearest_bands_and_records_them(scene):
    dataset = tio.open_sr(scene)
    ratio = tio.band_ratio(dataset, 560.0, 490.0)
    assert ratio.attrs["numerator_nm"] == pytest.approx(560.0)
    assert ratio.attrs["denominator_nm"] == pytest.approx(490.0)
    assert float(ratio.isel(y=0, x=0).compute()) == pytest.approx(0.040 / 0.032)


def test_band_ratio_of_a_constant_field_has_zero_spread(scene):
    """The sign check behind any within-pixel variability claim."""
    dataset = tio.open_sr(scene)
    water = tio.water_mask(dataset, threshold=0.0, open_radius=0).values
    ratio = tio.band_ratio(dataset, 560.0, 490.0).values[water]
    assert np.nanstd(ratio) == pytest.approx(0.0, abs=1e-7)


# --------------------------------------------------------------------------- stac


def test_asset_url_builds_the_documented_layout():
    assert tio.asset_url("20250514_193937_64_4001").endswith(
        "ortho_sr_hdf5/20250514_193937_64_4001_ortho_sr_hdf5.h5")
    assert tio.asset_url("20250514_193937_64_4001", "thumbnail").endswith(
        "thumbnail/20250514_193937_64_4001_thumb.png")
    assert tio.asset_url("20250514_193937_64_4001", "ortho_beta_udm").endswith(
        "ortho_beta_udm/20250514_193937_64_4001_ortho_beta_udm.tif")


def test_public_api_is_importable():
    for name in tio.__all__:
        assert hasattr(tio, name), f"{name} is exported but missing"


def test_open_sr_is_lazy(scene):
    """A 1.2 GB scene must not be read into memory just to look at its labels."""
    dataset = tio.open_sr(scene)
    assert dataset["surface_reflectance"].chunks is not None, "cube should be dask-backed"

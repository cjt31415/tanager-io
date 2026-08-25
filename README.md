# tanager-io

Read [Planet Tanager](https://www.planet.com/constellations/tanager/) hyperspectral
imagery without fighting HDF-EOS5.

Tanager-1 carries a Dyson imaging spectrometer: **426 bands, 376–2499 nm at ~5 nm, on a
30 m grid**. Planet publishes a growing set of scenes openly under CC-BY-4.0 in a
[static STAC catalog](https://www.planet.com/data/stac/tanager-core-imagery/catalog.json).
The data are correct and complete — they are just packaged in a way that gives you
nothing useful on a naive open.

```python
import xarray as xr
xr.open_dataset("20250514_193937_64_4001_ortho_sr_hdf5.h5")
# <xarray.Dataset> Size: 0B
# Dimensions:  ()
# Data variables:
#     *empty*
```

With `tanager-io`:

```python
import tanager_io as tio

ds = tio.open_sr(tio.asset_url("20250514_193937_64_4001"))   # lazy: nothing read yet
ds.surface_reflectance.dims          # ('wavelength', 'y', 'x')
ds.wavelength.values[:3]             # array([376.44, 381.41, 386.38])
ds.attrs["crs"]                      # 'EPSG:32610'

water = tio.water_mask(ds)                       # NDWI + cloud flags, Otsu threshold
rrs   = tio.to_rrs(ds, water=water)              # pedestal-removed reflectance
red   = tio.band(ds, 665).where(water)           # nearest band to 665 nm
```

## Install

Not on PyPI yet — install from source:

```bash
pip install git+https://github.com/cjt31415/tanager-io.git
pip install "tanager-io[water,stac,remote] @ git+https://github.com/cjt31415/tanager-io.git"
```

The extras are genuinely optional: `water` adds scikit-image for Otsu thresholding and
morphological opening, `stac` adds pystac for the catalog walk, `remote` adds fsspec for
reading straight from `https://` or `s3://`. The core reader needs none of them.

## What it actually does for you

Four things, in the order you would otherwise discover them the hard way.

**1. The data are in a group whose name contains a space.**
`HDFEOS/GRIDS/HYP/Data Fields`. The file carries no dimension scales, so even once you
find the group you get `phony_dim_0/1/2` and no coordinates.

**2. The wavelengths are an attribute, not a coordinate.**
`wavelengths`, `fwhm` and `good_wavelengths` hang off the `surface_reflectance` variable.
Nothing links band index to nanometres until you attach them. `open_sr` makes
`wavelength` a real coordinate, with `fwhm` and `good_wavelength` alongside — so
`ds.sel(wavelength=665, method="nearest")` just works.

**3. The georeferencing is in a text blob.**
`HDFEOS INFORMATION/StructMetadata.0` holds `UpperLeftPointMtrs`, `LowerRightMtrs`,
`ZoneCode` and the pixel registration — not a CF attribute or a GeoTIFF header in sight,
so neither xarray nor rasterio will find it. `tanager_io.grid` parses it. The grid is
**corner-registered**, so pixel *centres* sit half a pixel inside the stated origin;
getting that wrong misregisters everything by 15 m, silently.

**4. Fill values differ by field.**
`-9999` on the float fields, `255` on the `uint8` masks. Letting xarray mask the masks
turns your flags into float NaN.

## Working over water

Tanager's surface reflectance is atmospherically corrected for **land**, and over water
it shows. A 16×16-pixel box of deep open water in central San Francisco Bay
(`20250514_193937_64_4001`) returns:

| nm | SR | | nm | SR |
|---|---|---|---|---|
| 441 | 0.1370 | | 756 | 0.1156 |
| 491 | 0.1492 | | 866 | 0.1067 |
| 561 | 0.1628 | | 1242 | 0.1001 |
| 621 | 0.1427 | | 1598 | 0.0933 |
| 666 | 0.1240 | | 2201 | 0.0799 |

Liquid water is effectively black beyond ~1000 nm — a true surface reflectance at 1598 nm
is under 0.01, not 0.093. What this is: real water-leaving signal (note the green peak at
561 nm above the blue) sitting on a **large additive pedestal of ~0.08–0.10 that rises
towards the blue** — uncorrected Rayleigh and aerosol path reflectance that a land-tuned
correction leaves behind over a dark target.

Three consequences, and what this library does about each:

- **A shortwave-infrared threshold cannot find water here.** The pedestal lifts water at
  1598 nm (0.093) to just under vegetation (0.110); Otsu on that histogram splits bright
  land from dark land and calls the result water. `water_mask` uses **NDWI** (green vs
  near-infrared) instead, where water sits at +0.21 and land at −0.18 (urban) to −0.72
  (vegetation), because the pedestal is common to both terms and cancels in the difference.
- **Absolute reflectance is not usable; shape and spatial variance are.**
  `dark_spectrum_offset` estimates the pedestal per band from the darkest water in the
  scene, so `to_rrs` removes a *spectrum* rather than the single number a near-infrared
  dark-pixel correction assumes. The result is still a proxy, not a retrieval: no
  bidirectional correction, no Raman term.
- **An additive pedestal biases a coefficient of variation downwards** — it inflates the
  mean and leaves the standard deviation alone. Sub-pixel heterogeneity measured from
  uncorrected Tanager surface reflectance is a conservative lower bound, which is the
  useful direction to be wrong in.

## API

| | |
|---|---|
| `open_sr(source)` | labelled, georeferenced, lazy `xarray.Dataset` |
| `read_grid` / `parse_struct_metadata` | the `GridSpec`: pixel centres, transform, EPSG |
| `band(ds, nm)` / `band_index` | nearest band to a wavelength |
| `to_lonlat(ds, x, y)` | project the UTM grid to WGS84 |
| `ndwi` / `water_mask` / `valid_mask` | water and validity masks |
| `dark_spectrum_offset` / `to_rrs` | pedestal estimation and removal |
| `band_ratio` | ratio of two bands (pass pedestal-removed input) |
| `scene_table()` / `iter_items` / `asset_url` | walk the open STAC catalog |

`source` may be a local path or an `http(s)://`, `s3://` or `gs://` URL — remote opens
are range-read, so `open_sr` on a 1.2 GB scene costs a few seconds and you pay only for
the bands you touch.

## A note on the STAC catalog

Two things will bite you if you walk it yourself:

- A collection's `extent.spatial.bbox` is a **list**: element 0 is the union over the
  whole collection, elements 1..n are the individual scene footprints. Reading element 0
  as "the scene" gives you a box spanning continents.
- The same scene appears in several themed collections (a coastal city scene is filed
  under both `coastal-water-bodies` and `urban`), so `scene_table()` merges by scene id
  and returns the *set* of collections each belongs to.

## Provenance

Written for an entry to Planet's Tanager Open Data Competition. Every claim about the
data above is a measurement from the open scenes, not a reading of the documentation.

## License

MIT.

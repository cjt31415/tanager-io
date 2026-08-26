# tanager-io

Read [Planet Tanager](https://www.planet.com/constellations/tanager/) hyperspectral
imagery as a labeled, georeferenced `xarray.Dataset`.

Tanager-1 carries a Dyson imaging spectrometer: **426 bands, 376–2499 nm at ~5 nm, on a
30 m grid**. Planet publishes a growing set of scenes openly under CC-BY-4.0 in a
[static STAC catalog](https://www.planet.com/data/stac/tanager-core-imagery/catalog.json).
The data are correct and complete, but HDF-EOS5 carries its structure in places xarray
does not look, so a plain open returns an empty `Dataset`.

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

## What it does

Four HDF-EOS5 conventions, handled in one place.

**1. The data are in a group whose name contains a space.**
`HDFEOS/GRIDS/HYP/Data Fields`. The file carries no dimension scales, so even once you
find the group you get `phony_dim_0/1/2` and no coordinates.

**2. The wavelengths are an attribute, not a coordinate.**
`wavelengths`, `fwhm` and `good_wavelengths` hang off the `surface_reflectance` variable.
Nothing links band index to nanometers until you attach them. `open_sr` makes
`wavelength` a real coordinate, with `fwhm` and `good_wavelength` alongside — so
`ds.sel(wavelength=665, method="nearest")` just works.

**3. The georeferencing is in a text blob.**
`HDFEOS INFORMATION/StructMetadata.0` holds `UpperLeftPointMtrs`, `LowerRightMtrs`,
`ZoneCode` and the pixel registration — not a CF attribute or a GeoTIFF header in sight,
so neither xarray nor rasterio will find it. `tanager_io.grid` parses it. The grid is
**corner-registered**, so pixel *centers* sit half a pixel inside the stated origin;
getting that wrong misregisters everything by 15 m, silently.

**4. Fill values differ by field.**
`-9999` on the float fields, `255` on the `uint8` masks. Letting xarray mask the masks
turns your flags into float NaN.

## Working over water

Tanager's surface reflectance is atmospherically corrected for **land**. Over clear water
it holds up; over a hazy scene it does not. Median surface reflectance over water,
measured on three open scenes:

| scene | Planet `light_haze_percent` | 443 nm | 560 nm | 865 nm | 1600 nm |
|---|---|---|---|---|---|
| Lake Ontario, 2025-09-19 | 0 | 0.0276 | 0.0235 | 0.0026 | **0.0025** |
| Loreto, Gulf of California, 2025-08-31 | – | 0.0612 | 0.0274 | 0.0113 | **0.0090** |
| San Francisco Bay, 2025-05-14 | 29 | 0.1220 | 0.1458 | 0.1122 | **0.0971** |

Liquid water is effectively black beyond ~1000 nm, so a true surface reflectance at
1600 nm is under 0.01. Lake Ontario's 0.0025 is physical, and its visible spectrum is a
credible water spectrum. San Francisco Bay's 0.0971 is not — that scene sits on a **large
additive pedestal of ~0.09 rising towards the blue**: uncorrected Rayleigh and aerosol
path reflectance a land-tuned correction leaves over a dark target when the atmosphere is
loaded.

**So the pedestal is a property of the scene, not of the product — and the diagnostic is
free. Look at 1600 nm over water.** Under ~0.01, the correction has worked. Well above
it, you are looking at atmosphere, and absolute reflectance in that scene is not usable.

Three consequences, and what this library does about each:

- **Don't threshold the shortwave infrared to find water.** It works in a clear scene and
  fails in a hazy one, where the pedestal lifts water at 1600 nm (0.097) to just under
  vegetation (0.110); Otsu on that histogram splits bright land from dark land and calls
  the result water. `water_mask` uses **NDWI** (green vs near-infrared), which survives
  both cases — the pedestal is common to both terms and cancels in the difference, so
  water stays at +0.21 and land at −0.18 (urban) to −0.72 (vegetation).
- **Absolute reflectance is scene-dependent; shape and spatial variance are robust.**
  `dark_spectrum_offset` estimates whatever pedestal is present per band from the darkest
  water in the scene, so `to_rrs` removes a *spectrum* rather than the single number a
  near-infrared dark-pixel correction assumes. The result is still a proxy, not a
  retrieval: no bidirectional correction, no Raman term.
- **A pedestal biases a coefficient of variation downwards** — it inflates the mean and
  leaves the standard deviation alone. Variability statistics from a hazy scene are
  conservative lower bounds, which is a reason to prefer clear scenes for that work.

## API

| | |
|---|---|
| `open_sr(source)` | labeled, georeferenced, lazy `xarray.Dataset` |
| `read_grid` / `parse_struct_metadata` | the `GridSpec`: pixel centers, transform, EPSG |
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

Two things to know if you walk it yourself:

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

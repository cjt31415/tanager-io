"""Water masking and a reflectance-to-Rrs proxy for Tanager surface reflectance.

Tanager's surface reflectance is atmospherically corrected for *land*. Over clear water
it holds up well; over a hazy scene it does not, and the difference is large enough that
you must check rather than assume. Median surface reflectance over water, measured on
three open scenes:

===============  =====  ======  ======  ======  ======
scene            haze%  443 nm  560 nm  865 nm  1600 nm
===============  =====  ======  ======  ======  ======
Lake Ontario         0  0.0276  0.0235  0.0026  0.0025
Loreto               -  0.0612  0.0274  0.0113  0.0090
San Francisco Bay   29  0.1220  0.1458  0.1122  0.0971
===============  =====  ======  ======  ======  ======

Liquid water is effectively black beyond about 1000 nm, so a true surface reflectance at
1600 nm is under 0.01. Lake Ontario's 0.0025 is physical and its visible spectrum is a
credible water spectrum. San Francisco Bay's 0.0971 is not: that scene carries a **large
additive pedestal of roughly 0.09, rising towards the blue** — uncorrected Rayleigh and
aerosol path reflectance that a land-tuned correction leaves behind over a dark target
when the atmosphere is loaded. Planet's own ``light_haze_percent`` on that scene is 29.

**The diagnostic is free: look at 1600 nm over water.** Under ~0.01 and the correction
has worked; well above it and you are looking at atmosphere, and absolute reflectance in
that scene is not usable.

Three consequences, and what this module does about each:

1. **Do not threshold the shortwave infrared to find water.** It works in a clear scene
   and fails in a hazy one, where the pedestal lifts water at 1600 nm (0.097) to just
   under vegetation (0.110) — Otsu on that histogram splits bright land from dark land
   and calls the result water. :func:`ndwi` (green against near-infrared) survives both
   cases, because the pedestal is common to its two terms and largely cancels in the
   difference: water sits at +0.21 and land at -0.18 (urban) to -0.72 (vegetation).
2. **Absolute reflectance is scene-dependent; spectral shape and spatial variance are
   robust.** :func:`dark_spectrum_offset` estimates whatever pedestal is present, per
   band, from the darkest water in the scene, so :func:`to_rrs` removes a *spectrum*
   rather than the single number a near-infrared dark-pixel correction assumes.
3. **A pedestal biases a coefficient of variation downwards**, since it inflates the mean
   and leaves the standard deviation alone. Any variability statistic from a hazy scene
   is a conservative lower bound — the useful direction to be wrong in, but worth saying
   out loud, and a reason to prefer clear scenes for variability work.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from .reader import band, band_index

#: Green band for the water index — near the reflectance peak of turbid water.
GREEN_NM = 560.0

#: Near-infrared band for the water index. Water absorbs strongly; vegetation peaks.
NIR_NM = 865.0

#: Shortwave-infrared band, kept for diagnostics. NOT a reliable water test here — see
#: the module docstring.
SWIR_NM = 1600.0

#: Band window averaged as the scalar dark-pixel term in :func:`to_rrs`.
NIR_WINDOW_NM = (860.0, 880.0)

#: Fallback NDWI cut when Otsu finds no valley. Zero is the physical dividing line.
DEFAULT_NDWI_THRESHOLD = 0.0

#: Percentile of water pixels taken, per band, as the additive pedestal estimate.
DARK_PERCENTILE = 1.0


def valid_mask(dataset: xr.Dataset, *, drop_cloud: bool = True,
               drop_cirrus: bool = True) -> xr.DataArray:
    """Pixels that were imaged and are not flagged cloud or cirrus.

    The flag fields carry 255 where they are themselves undefined; that is treated as
    "not flagged" rather than "flagged", because the sentinel appears on the rotated
    strip's nodata margin, which ``nodata_pixels`` already excludes.
    """
    valid = dataset["nodata_pixels"] == 0
    if drop_cloud and "beta_cloud_mask" in dataset:
        flag = dataset["beta_cloud_mask"]
        valid = valid & ((flag == 0) | (flag == 255))
    if drop_cirrus and "beta_cirrus_mask" in dataset:
        flag = dataset["beta_cirrus_mask"]
        valid = valid & ((flag == 0) | (flag == 255))
    return valid


def ndwi(dataset: xr.Dataset, *, green_nm: float = GREEN_NM,
         nir_nm: float = NIR_NM) -> xr.DataArray:
    """McFeeters normalised difference water index, ``(green - nir) / (green + nir)``.

    This is the discriminator to use on Tanager surface reflectance. Both terms carry
    the same additive atmospheric pedestal, so it largely cancels in the numerator,
    while the denominator only compresses the index towards zero rather than moving its
    sign. Water stays positive; vegetation, soil and built surfaces stay negative.
    """
    green = band(dataset, green_nm)
    near_infrared = band(dataset, nir_nm)
    total = green + near_infrared
    index = (green - near_infrared) / total.where(total != 0)
    index.name = "ndwi"
    wavelength = dataset["wavelength"].values
    index.attrs.update({"green_nm": float(wavelength[band_index(wavelength, green_nm)]),
                        "nir_nm": float(wavelength[band_index(wavelength, nir_nm)])})
    return index


def otsu_threshold(values: np.ndarray, *, lo: float, hi: float, bins: int = 256,
                   fallback: float) -> float:
    """Otsu's threshold on the finite values inside ``[lo, hi]``, else ``fallback``.

    Returns ``fallback`` when there are too few samples or the histogram has no usable
    valley: a distribution with one mode has no split to find, and inventing one is how
    a mask ends up looking plausible and being noise.
    """
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size < 1000:
        return fallback
    step = finite.size // 2_000_000 + 1
    sample = np.clip(finite[::step], lo, hi)
    try:
        from skimage.filters import threshold_otsu
        return float(np.clip(threshold_otsu(sample, nbins=bins), lo, hi))
    except (ImportError, ValueError):
        return fallback


def water_mask(dataset: xr.Dataset, *, threshold: float | None = None,
               open_radius: int = 1, green_nm: float = GREEN_NM, nir_nm: float = NIR_NM,
               return_threshold: bool = False) -> xr.DataArray | tuple[xr.DataArray, float]:
    """Boolean water mask on the Tanager grid, from :func:`ndwi`.

    ``threshold`` is an NDWI cut; ``None`` picks it with Otsu over ``[-1, 1]`` and, with
    ``return_threshold=True``, returns it so the number can be reported rather than
    trusted silently. Zero is the physical default if Otsu declines.

    ``open_radius`` is a binary morphological opening in pixels, which removes boats,
    wakes and single-pixel shoreline speckle. Set 0 to skip.

    Note what this mask does *not* know: it marks any water, including inland lakes and
    reservoirs, which are water but are not what a 300 m or 1 km ocean-colour pixel is
    measuring. Exclude those by requiring a valid retrieval from the coarse sensor you
    are comparing against — not by trusting this mask alone.
    """
    index = ndwi(dataset, green_nm=green_nm, nir_nm=nir_nm).compute()
    valid = valid_mask(dataset).compute()
    cut = (otsu_threshold(index.where(valid).values, lo=-1.0, hi=1.0,
                          fallback=DEFAULT_NDWI_THRESHOLD)
           if threshold is None else float(threshold))

    mask = (index > cut) & valid & np.isfinite(index)
    if open_radius > 0:
        try:
            from skimage.morphology import binary_opening, disk
            mask = xr.DataArray(binary_opening(mask.values, disk(open_radius)),
                                dims=mask.dims, coords=mask.coords)
        except ImportError:
            pass
    mask.name = "water"
    mask.attrs.update({"ndwi_threshold": cut, "open_radius_px": open_radius,
                       "green_nm": index.attrs["green_nm"], "nir_nm": index.attrs["nir_nm"]})
    return (mask, cut) if return_threshold else mask


def dark_spectrum_offset(dataset: xr.Dataset, water: xr.DataArray, *,
                         percentile: float = DARK_PERCENTILE) -> xr.DataArray:
    """Per-band additive pedestal, estimated as a low percentile over water pixels.

    The darkest water in a scene is the closest thing it contains to a black target, so
    what that pixel still reports is very nearly all path reflectance. Taking a low
    percentile per band gives the pedestal as a *spectrum*, which is what it is — it
    rises towards the blue — rather than the single number a near-infrared dark-pixel
    correction assumes.

    This removes the additive term. It does not make the result a calibrated Rrs: there
    is no bidirectional correction, no Raman scattering term, and any pedestal that
    varies across the scene is only removed on average.
    """
    cube = dataset["surface_reflectance"]
    stack = cube.where(water).stack(pixel=("y", "x"))
    offset = stack.quantile(percentile / 100.0, dim="pixel", skipna=True).drop_vars("quantile")
    offset.name = "dark_spectrum"
    offset.attrs.update({"percentile": percentile, "n_water_px": int(water.sum()),
                         "long_name": "additive atmospheric pedestal over water"})
    return offset


def to_rrs(dataset: xr.Dataset, *, water: xr.DataArray | None = None,
           method: str = "dark_spectrum", nir_window: tuple[float, float] = NIR_WINDOW_NM,
           offset: xr.DataArray | None = None) -> xr.DataArray:
    """Remote-sensing-reflectance proxy: ``(SR - pedestal) / pi``.

    ``method`` selects the pedestal:

    ``"dark_spectrum"``
        Per-band, from :func:`dark_spectrum_offset` — needs ``water`` (or a precomputed
        ``offset``). Handles the blue-ward slope of the residual; the default.
    ``"nir"``
        The scalar mean over ``nir_window``, the classic dark-pixel correction. Cheaper,
        and wrong by the amount the residual slopes across the visible.
    ``"none"``
        Plain ``SR / pi``, so the size of the correction can be shown rather than
        asserted.

    Use the result for spectral *shape* and for *ratios*. Its absolute magnitude
    inherits whatever the pedestal estimate got wrong; see the module docstring.
    """
    reflectance = dataset["surface_reflectance"]
    if method == "dark_spectrum":
        if offset is None:
            if water is None:
                raise ValueError("method='dark_spectrum' needs `water` or a precomputed `offset`")
            offset = dark_spectrum_offset(dataset, water)
        reflectance = reflectance - offset
    elif method == "nir":
        wavelength = dataset["wavelength"]
        in_window = (wavelength >= nir_window[0]) & (wavelength <= nir_window[1])
        if not bool(in_window.any()):
            raise ValueError(f"no bands in the NIR window {nir_window} nm")
        reflectance = reflectance - reflectance.isel(
            wavelength=np.flatnonzero(in_window.values)).mean("wavelength")
    elif method != "none":
        raise ValueError(f"unknown method {method!r}; use dark_spectrum, nir or none")

    rrs = reflectance / np.pi
    rrs.name = "rrs"
    rrs.attrs.update({"units": "sr-1", "long_name": "remote-sensing reflectance proxy",
                      "pedestal_method": method})
    return rrs


def band_ratio(dataset: xr.Dataset, numerator_nm: float, denominator_nm: float, *,
               source: xr.DataArray | None = None) -> xr.DataArray:
    """Ratio of two bands — the quantity that survives a multiplicative error.

    Pass ``source=to_rrs(...)`` rather than raw surface reflectance: a ratio divides out
    multiplicative error but an *additive* pedestal pushes every ratio towards one, so
    the pedestal has to come off first for the ratio to mean anything.
    """
    cube = dataset["surface_reflectance"] if source is None else source
    wavelength = dataset["wavelength"].values
    top = cube.isel(wavelength=band_index(wavelength, numerator_nm))
    bottom = cube.isel(wavelength=band_index(wavelength, denominator_nm))
    ratio = top / bottom.where(bottom != 0)
    ratio.name = "band_ratio"
    ratio.attrs.update({"numerator_nm": float(wavelength[band_index(wavelength, numerator_nm)]),
                        "denominator_nm": float(wavelength[band_index(wavelength, denominator_nm)])})
    return ratio

"""Walk Planet's open Tanager SpatioTemporal Asset Catalog (STAC) into a table.

Planet publishes the open Tanager scenes as a static STAC catalog: a root catalog, one
child collection per application theme, and one item per scene. Static means there is no
search endpoint — you walk it. That is quick to write and slow to run (one HTTP request
per item, and a scene can appear in several themed collections), which is why
:func:`scene_table` exists and why you should cache what it returns.

Two things about this particular catalog are worth knowing before you trust it:

* A collection's ``extent.spatial.bbox`` is a *list*: element 0 is the union over the
  collection and elements 1..n are the individual scene footprints. Reading element 0
  as "the scene" gives you a box spanning continents.
* The same scene id appears in more than one collection (a coastal city scene is filed
  under both ``coastal-water-bodies`` and ``urban``), so a scene is identified by its id
  and carries the *set* of collections it belongs to.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

import pandas as pd

#: Root of Planet's open Tanager core-imagery catalog.
CATALOG_URL = "https://www.planet.com/data/stac/tanager-core-imagery/catalog.json"

#: The asset keys a Tanager core-imagery item carries.
ASSET_KEYS = ("ortho_sr_hdf5", "ortho_radiance_hdf5", "basic_sr_hdf5", "basic_radiance_hdf5",
              "ortho_beta_udm", "basic_beta_udm", "geolocation_array", "ortho_visual",
              "thumbnail")

#: Item properties worth carrying into the table.
_PROPERTY_COLUMNS = ("cloud_percent", "light_haze_percent", "location_description",
                     "quality_category", "collection_mode", "gsd", "view:off_nadir",
                     "view:sun_elevation", "view:sun_azimuth")


def iter_items(catalog_url: str = CATALOG_URL,
               collections: Iterable[str] | None = None) -> Iterator[tuple[str, object]]:
    """Yield ``(collection_id, pystac.Item)`` for every item in the catalog.

    ``collections`` restricts the walk to those collection ids — pass
    ``["coastal-water-bodies"]`` rather than walking all nine themes when that is all
    you need, because each theme costs one request per scene.
    """
    import pystac

    root = pystac.Catalog.from_file(catalog_url)
    wanted = set(collections) if collections is not None else None
    for child in root.get_children():
        if wanted is not None and child.id not in wanted:
            continue
        for item in child.get_items():
            yield child.id, item


def scene_table(catalog_url: str = CATALOG_URL,
                collections: Iterable[str] | None = None) -> pd.DataFrame:
    """Every open Tanager scene as one row: id, time, footprint, quality, asset hrefs.

    Columns: ``id``, ``datetime``, ``lon_min``/``lat_min``/``lon_max``/``lat_max``,
    ``collections`` (comma-joined), the properties in :data:`_PROPERTY_COLUMNS`, and one
    column per key in :data:`ASSET_KEYS` holding that asset's href.

    Scenes appearing in several collections are merged to one row, so
    ``len(scene_table())`` is the number of distinct scenes, not the number of items.
    """
    rows: dict[str, dict[str, object]] = {}
    for collection_id, item in iter_items(catalog_url, collections):
        row = rows.setdefault(item.id, {"id": item.id, "collections": set()})
        row["collections"].add(collection_id)  # type: ignore[union-attr]
        if "datetime" in row:
            continue
        bbox = list(item.bbox or [None] * 4)
        row.update({
            "datetime": pd.Timestamp(item.datetime) if item.datetime else pd.NaT,
            "lon_min": bbox[0], "lat_min": bbox[1], "lon_max": bbox[2], "lat_max": bbox[3],
        })
        row.update({name: item.properties.get(name) for name in _PROPERTY_COLUMNS})
        row.update({key: (item.assets[key].href if key in item.assets else None)
                    for key in ASSET_KEYS})

    table = pd.DataFrame(list(rows.values()))
    if table.empty:
        return table
    table["collections"] = table["collections"].map(lambda names: ",".join(sorted(names)))
    return table.sort_values("datetime", ignore_index=True)


def asset_url(scene_id: str, asset: str = "ortho_sr_hdf5",
              base: str = "https://storage.googleapis.com/open-cogs/planet-stac/"
                          "tanager1-release2-core-imagery") -> str:
    """The direct object-store URL of one asset, without walking the catalog.

    The open assets follow a fixed layout, so once you have a scene id you can address
    an asset directly. Prefer the href from :func:`scene_table` when you have it; this
    is for when you have only an id and do not want to pay for a walk.
    """
    suffix = "png" if asset == "thumbnail" else ("h5" if asset.endswith("hdf5") else "tif")
    name = f"{scene_id}_thumb.png" if asset == "thumbnail" else f"{scene_id}_{asset}.{suffix}"
    return f"{base}/{asset}/{name}"

"""Raster -> vector conversion so results can be stored in PostGIS and exported as GeoJSON (FR-13)."""
from __future__ import annotations

import json

import numpy as np
from rasterio import features
from rasterio.transform import Affine
from shapely.geometry import mapping, shape


def mask_to_features(mask: np.ndarray, names: dict, transform: Affine | None = None, crs: str | None = None,
                     min_px: int = 20, simplify: float = 0.0, to_wgs84: bool = True):
    """Polygonise a class/label raster. Returns a GeoJSON FeatureCollection (dict).

    If a geotransform is given, coordinates are in map units (and reprojected to WGS84 for
    web maps); otherwise they are pixel coordinates.
    """
    transform = transform or Affine.identity()
    feats = []
    for geom, val in features.shapes(mask.astype(np.int32), mask=mask > 0, transform=transform):
        val = int(val)
        if val not in names:
            continue
        g = shape(geom)
        px_area = abs(transform.a * transform.e) or 1.0
        if g.area / px_area < min_px:
            continue
        if simplify:
            g = g.simplify(simplify * abs(transform.a or 1.0))
        feats.append({"type": "Feature", "geometry": mapping(g),
                      "properties": {"class_id": val, "class": names[val], "area_map_units": round(g.area, 2)}})
    fc = {"type": "FeatureCollection", "features": feats}
    if crs and to_wgs84 and transform != Affine.identity():
        from rasterio.warp import transform_geom
        for f in fc["features"]:
            f["geometry"] = transform_geom(crs, "EPSG:4326", f["geometry"])
    return fc


def save_geojson(fc: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f)

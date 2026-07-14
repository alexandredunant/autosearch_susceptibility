# Data

The input data for this project is hosted on Zenodo (not in git):

> **Zenodo DOI:** [10.5281/zenodo.21360535](https://doi.org/10.5281/zenodo.21360535)
> Download the archive and extract it so the layout below sits at the repo root
> under `data/`.

```bash
# adjust the filename to match the file(s) attached to the record:
curl -L -o data.zip "https://zenodo.org/records/21360535/files/data.zip?download=1"
unzip data.zip            # creates data/points_*.geojson and data/grids/*.tif
```

## Contents

```
data/
  points_wildfire.geojson     wildfire event points (85 KB)
  points_landslide.geojson    landslide event points (87 KB)
  grids/                      static predictor rasters (feature name = file stem)
    aspect.tif  dem.tif  distroads.tif  eastness.tif  flammability.tif
    lightning.tif  mean_precipitation30.tif  mean_temperature30.tif
    northness.tif  slope.tif  treecoverdensity.tif  tri.tif
    walking_time_to_bldg.tif  walking_time_to_elec_infra.tif
```

## Grid specification

- **CRS:** WGS 84 / UTM zone 32N (EPSG:32632)
- **Resolution / extent:** 250 m, 642 × 398 (defined by `dem.tif`, the reference grid)
- **Format:** single-band GeoTIFF; `cat_`-prefixed stems (if any) are categorical

## Provenance and licensing  — _to complete before public release_

Each layer and both inventories must be credited to their source. Fill in:

| Layer / inventory | Source & citation | License |
|---|---|---|
| `points_wildfire.geojson` | _[FILL IN: inventory author, year, DOI]_ | _[FILL IN]_ |
| `points_landslide.geojson` | _[FILL IN]_ | _[FILL IN]_ |
| DEM & derivatives (dem, slope, aspect, tri, northness, eastness) | _[FILL IN: e.g. Copernicus DEM]_ | _[FILL IN]_ |
| climate (mean_precipitation30, mean_temperature30) | _[FILL IN]_ | _[FILL IN]_ |
| land cover / fuel (flammability, treecoverdensity) | _[FILL IN]_ | _[FILL IN]_ |
| access (distroads, walking_time_to_bldg, walking_time_to_elec_infra) | _[FILL IN]_ | _[FILL IN]_ |
| lightning | _[FILL IN]_ | _[FILL IN]_ |

Non-events (absences) are **generated**, not observed, following the
absence-sampling protocol of Moreno et al. (2025) — see `prepare.py`.

# Mapping Post-War Deprivation in Sri Lanka

Spatial analysis of household living-conditions deprivation across Sri Lanka's 331 Divisional Secretariat (DS) Divisions, using the Census of Population and Housing 2012.

## Methods
- Living-conditions Deprivation Index (LDI) from seven housing indicators using principal component analysis (PCA)
- Spatial weights (fuzzy Queen contiguity, with island links)
- Global Moran's I and LISA hotspot analysis
- OLS, spatial lag and spatial error regression
- Geographically weighted regression (GWR)
- Output check in QGIS

## Files
| File | Purpose |
|---|---|
| `COMP1890_analysis_sri_lanka.py` | Full analysis: data preparation, index, spatial statistics, regression, figures |
| `qgis_check.py` | Run in the QGIS Python Console to load, style and validate the output |
| `dsd_deprivation_2012.gpkg` | Output GeoPackage: DS Division boundaries (EPSG:5235) with all indicators and results |
| `results.json` | Every statistic quoted in the report (Moran's I, LISA counts, regression and GWR results) |

## How to run
1. Get the source data: `git clone https://github.com/nuuuwan/gig-data`
2. Install packages: `pip install geopandas libpysal esda spreg mgwr mapclassify scikit-learn scipy matplotlib`
3. Run: `python COMP1890_analysis_sri_lanka.py <path-to-gig-data> <output-folder>` (about 1 minute; the exhaustive GWR bandwidth search runs ~180 fits, twice)
4. Optional: in QGIS, set `FOLDER` in `qgis_check.py` to your output folder, then run it from the Python Console.

## Data
Census 2012 tables (Department of Census and Statistics) and DS Division boundaries from the open gig-data repository (Senaratna, 2021).

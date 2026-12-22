# Nick_build/scripts

The code that builds LUTO's externally built inputs. Everything in this folder is version-controlled; everything
else in `input/Nick_build/` (the built data, download caches) is ignored by git (`input/.gitignore`).

```
input/Nick_build/
  scripts/            tracked: the build code, and any hand-made table or config it reads
  <dataset>/          ignored, except its README.md: built by scripts/<dataset>.py (folder = script stem)
  ag_mgt_caps_2021/   ignored, except its README.md: scripts/ag_mgt_caps.py on the 2020-21 map
  inherited_2010/     ignored, except its README.md: frozen old-format 2010-build files the 2021-base scripts read
  _cache/             ignored, except its README.md: shared content-addressed download cache of the 2021-base scripts
  ag_mgt_caps_cache/  ignored: downloads of ag_mgt_caps.py
```

Each dataset folder's `README.md` gives the raw data's source and link, the release, the script and the output files.

## Rules

1. **Data-processing code goes here, never in `luto/`.** One script per dataset, writing into its own folder
   `input/Nick_build/<dataset>/`. A hand-made input the script reads (a lookup table, a config) also goes in
   `scripts/`, not in the ignored data folder.
2. **No `luto` imports.** A build script runs on its own from the repository root; `luto/` reads only the finished
   files, through the paths in `luto/settings.py` / `luto/data.py`.
3. **Every output folder holds a `provenance.csv`** written by the script: the script's sha256, each source's URL or
   path and sha256, and the sha256 of every file written. The data is not in git, so this file is the only record of
   which code and sources built it.
4. **Never commit built data or downloads.** Large or rebuilt files stay in the ignored folders.
5. **Packages:** list any package a script needs that the model does not (below), rather than adding it to the
   model's `requirements.yml` unannounced.
6. **Handing over data:** build locally; the data is copied to Gadi by hand (`rsync` without `--inplace`), and the
   two copies' `provenance.csv` should match.

## Scripts

| Script | Builds | Run (from the repository root) | Third-party packages |
|---|---|---|---|
| `abares_demand.py` | [abares_demand/](../abares_demand/README.md) for the optional ABARES demand source, independent of the base map build | `python input/Nick_build/scripts/abares_demand.py [--offline]` | pandas, openpyxl |
| `ghg_targets.py` | `ghg_targets/`: the split GHG target series (NIR 2024, DCCEEW 2025) | `python input/Nick_build/scripts/ghg_targets.py --out input/Nick_build/ghg_targets --scope-matrix input/Nick_build/ghg_targets/scope_matrix.csv [--cache DIR]` | pandas, openpyxl |
| `ag_mgt_caps.py` | `ag_mgt_caps/`: observed ag-management adoption caps, existing HIR project cells (CER register, CEA files, ABS 4627.0); with `--lumap` and `--base-year 2021`, `ag_mgt_caps_2021/` on the 2020-21 map | `python input/Nick_build/scripts/ag_mgt_caps.py --out input/Nick_build/ag_mgt_caps --input input --cache input/Nick_build/ag_mgt_caps_cache`; 2021: add `--lumap input/Nick_build/livestock_map/lumap.nc --base-year 2021` and `--out input/Nick_build/ag_mgt_caps_2021` | numpy, pandas, xarray, geopandas, rasterio, shapely, xlrd (pandas reads the ABS `.xls` with it) |
| `stubble_dse.py` | `stubble_dse/`: the stubble carrying rate LUTO reads (`STUBBLE_DSE_FILE`): Nick's raw rate, 0 on cells without sheep per-head data | `python input/Nick_build/scripts/stubble_dse.py --raw <Nick's raw file> --input input --out input/Nick_build/stubble_dse` | numpy, xarray |
| `nlum_map.py` | `nlum_map/`: NLUM v7.1 class allocation on the LUTO grid (2010-11, 2015-16, 2020-21), SA2 2021 code per cell | `python input/Nick_build/scripts/nlum_map.py --input input/Nick_build/inherited_2010 --out input/Nick_build/nlum_map --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, rasterio, pyproj, geopandas, scipy |
| `pasture_productivity.py` | `pasture_productivity/`: pasture productivity layer (AussieGRASS total pasture growth, FY2016-FY2025) | `python input/Nick_build/scripts/pasture_productivity.py --input input/Nick_build/inherited_2010 --out input/Nick_build/pasture_productivity --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, rasterio, scipy, xarray, netCDF4 |
| `livestock_map.py` | `livestock_map/`: 2021-base land-use map with livestock typing, stubble rate, stocking calibration k | `python input/Nick_build/scripts/livestock_map.py --input input/Nick_build/inherited_2010 --nlum-map input/Nick_build/nlum_map --pasture input/Nick_build/pasture_productivity/pasture_kg_dm_ha.h5 --hir-cells input/Nick_build/ag_mgt_caps --out input/Nick_build/livestock_map --cache input/Nick_build/_cache [--offline] [--live-check] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl, rasterio, geopandas, scipy, xarray, netCDF4 |
| `nc_layout.py` | module: the NetCDF layout writers, read-back check and content hash the scripts import | imported, not run | numpy, pandas, xarray (netCDF4 backend for `to_netcdf`) |
| `eligibility.py` | `eligibility/`: 2021-base land-use eligibility (`x_mrj`) and zone layers | `python input/Nick_build/scripts/eligibility.py --input input/Nick_build/inherited_2010 --nlum-map input/Nick_build/nlum_map --map-dir input/Nick_build/livestock_map --out input/Nick_build/eligibility --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, xarray, netCDF4, rasterio, pyproj, geopandas, scipy |
| `cci_fill.py` | `cci_fill/`: the eight climate-change-impact multiplier files, missing values filled on the 2021-base map | `python input/Nick_build/scripts/cci_fill.py --input input/Nick_build/inherited_2010 --livestock-map input/Nick_build/livestock_map --x-mrj input/Nick_build/eligibility/x_mrj.npy --sa2 input/Nick_build/nlum_map/sa2_2021_cells.npy --out input/Nick_build/cci_fill` | numpy, pandas, PyTables, xarray, netCDF4 |
| `ghg_factors.py` | `ghg_factors/`: 2021-base agricultural GHG emission factors (livestock, off-land, crop and irrigated-pasture SOIL, residues, burning, rice CH4) | `python input/Nick_build/scripts/ghg_factors.py --input input/Nick_build/inherited_2010 --nlum-map input/Nick_build/nlum_map --map-dir input/Nick_build/livestock_map --x-mrj input/Nick_build/eligibility/x_mrj.npy --out input/Nick_build/ghg_factors --cache input/Nick_build/_cache [--offline] [--live-check] [--source NAME=PATH] [--source-dir DIR]` | numpy, pandas, PyTables, openpyxl, rasterio, scipy, xarray, netCDF4 |
| `hir_layer.py` | `hir_layer/`: HIR regrowth rate layer (CER issuance per CEA hectare, grossed up, by NRM region) | `python input/Nick_build/scripts/hir_layer.py --input input/Nick_build/inherited_2010 --lumap input/Nick_build/livestock_map/lumap.h5 --base-year 2021 --caps input/Nick_build/ag_mgt_caps_2021 --out input/Nick_build/hir_layer --cache input/Nick_build/_cache [--offline] [--live-check] [--source NAME=PATH]` | numpy, pandas, PyTables, rasterio, xarray, netCDF4 |
| `clearing_layer.py` | `clearing_layer/`: land-clearing emissions layer (NVIS forest share x NIR primary-clearing emission per hectare) | `python input/Nick_build/scripts/clearing_layer.py --input input/Nick_build/inherited_2010 --out input/Nick_build/clearing_layer --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl, xarray, netCDF4 |
| `crop_economics.py` | `crop_economics/`: 2021-base crop economics and crop energy and lifecycle GHG fields | `python input/Nick_build/scripts/crop_economics.py --input input/Nick_build/inherited_2010 --nlum-map input/Nick_build/nlum_map --map-dir input/Nick_build/livestock_map --x-mrj input/Nick_build/eligibility/x_mrj.npy --ghg-crops input/Nick_build/ghg_factors/agGHG_crops.h5 --out input/Nick_build/crop_economics --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl, xlrd, rasterio, geopandas, scipy, xarray, netCDF4 |
| `livestock_economics.py` | `livestock_economics/`: 2021-base livestock economics, interim water delivery price, flat-wool productivity table | `python input/Nick_build/scripts/livestock_economics.py --input input/Nick_build/inherited_2010 --livestock-map input/Nick_build/livestock_map --pasture input/Nick_build/pasture_productivity/pasture_kg_dm_ha.h5 --sa2 input/Nick_build/nlum_map/sa2_2021_cells.npy --out input/Nick_build/livestock_economics --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl, xlrd, rasterio, scipy, xarray, netCDF4 |
| `water_domestic.py` | `water_domestic/`: 2021-base domestic and industrial water use by water region (`Water_Use_Domestic.csv`) | `python input/Nick_build/scripts/water_domestic.py --input input/Nick_build/inherited_2010 --out input/Nick_build/water_domestic --cache input/Nick_build/_cache [--offline] [--live-check] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl |
| `water_licence_price.py` | `water_licence_price/`: water licence price layer, FY2020-21 entitlement prices, FY2021 dollars | `python input/Nick_build/scripts/water_licence_price.py --input input/Nick_build/inherited_2010 --map-dir input/Nick_build/livestock_map --out input/Nick_build/water_licence_price --cache input/Nick_build/_cache [--offline] [--source NAME=PATH]` | numpy, pandas, PyTables, openpyxl, xarray, netCDF4 |
| `compare_inputs.py` | `compare_inputs/`: comparison tables of the 2010-base inputs, the 2021-base products and public reference data (builds no model input) | `python input/Nick_build/scripts/compare_inputs.py --input input/Nick_build/inherited_2010 --base2021 input/Nick_build --out input/Nick_build/compare_inputs --cache input/Nick_build/_cache [--offline] [--live-check] [--source NAME=PATH] [--source-dir DIR]` | numpy, pandas, numexpr, PyTables, openpyxl, xlrd, rasterio, scipy |

The 2020-21 inputs build in this order (each step reads the folders of earlier steps): 1 `ag_mgt_caps` (2010 map),
2 `nlum_map`, 3 `pasture_productivity`, 4 `livestock_map`, 5 `eligibility`, 6 `ghg_factors`, 7 `ag_mgt_caps_2021`,
8 `hir_layer`, 9 `clearing_layer`, 10 `crop_economics`, 11 `livestock_economics`, 12 `cci_fill`, 13 `water_domestic`,
14 `water_licence_price`, 15 `stubble_dse` (`--raw livestock_map/stubble_dse_ha.nc`; `--input` a staging folder of links to
`livestock_economics/agec_lvstk.nc`, `livestock_economics/water_delivery_price.nc`, `ghg_factors/agGHG_lvstk.nc`),
16 `compare_inputs` (tables only). The 2021-base scripts read old-format 2010-build files from `inherited_2010/` until their
readers are ported to NetCDF.

`stubble_dse/` for the 2010 base is not built: Nick's raw stubble rate is not here yet. `ag_mgt_caps/` needs the pinned CER register: the live file no longer matches the script's sha256 pin, so it builds only from an `ag_mgt_caps_cache/` that holds the pinned copy.

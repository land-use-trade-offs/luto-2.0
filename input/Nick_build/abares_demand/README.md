# ABARES demand

The optional `DEMAND_SOURCE = 'ABARES'` uses ten national series for twelve on-land commodities. The default `'food demand model'` reads neither file. Unmapped commodities retain their existing paths.

For ABARES, set `YR_CAL_BASE = 2021`, `DEMAND_REANCHOR_TO_BASE_YEAR = True` and `APPLY_DEMAND_MULTIPLIERS = False`. The Home demand chart shows the original food demand model projections. Its drawer lists the commodities this run takes from ABARES.

## Build

From the repository root, with pandas and openpyxl installed, run

```sh
python input/Nick_build/scripts/abares_demand.py
```

The script downloads three Excel workbooks to `input/Nick_build/_cache/` and checks their SHA-256 hashes. Use `--offline` to require cached copies. The optional `--cache` and `--out` arguments select other folders. No other Nick_build step is required.

## Sources

ABARES, *Agricultural commodities*, March and December quarters 2026, CC BY 4.0. The script reads financial years by their ending year. FY2028 means 2027–28.

| Workbook | Series used |
|---|---|
| [March 2026 outlook tables](https://daff.ent.sirsidynix.net.au/client/en_AU/search/asset/1038003/2/02_AgCommodities202603_Tables_v1.0.0.xlsx) | Crop production, animal numbers and live sheep exports through FY2031 |
| [March 2026 statistical tables](https://daff.ent.sirsidynix.net.au/client/en_AU/search/asset/1038003/3/03_AgCommodities202603_Stats_v1.0.0.xlsx) | Historical crop production and sheep exports from Table 8, herds and flocks from Table 10 |
| [December 2026 statistical tables](https://daff.ent.sirsidynix.net.au/client/en_AU/search/asset/1038801/3) | Table 8, crop-year canola production for FY2023–25 |

To download December manually, follow the [publications record](https://doi.org/10.25814/ywbm-hx65) and choose attachment **3, Statistical tables, MS Excel**. Save the unmodified workbook as `input/Nick_build/_cache/45322fac11bb77445942d6934d7e66b3f846ab3b6e1a1efb481422426f834381.xlsx`. The filename stem is the expected SHA-256. For the March workbooks use the hashes in `SOURCES` in the script.

## Outputs and use

The default output directory is `input/Nick_build/abares_demand/`. With an external input directory, copy the two data files into `Nick_build/abares_demand/` under that directory. Keep the provenance file with them. The generated files and workbook cache are ignored by Git.

- `demand_abares.csv` contains each series, its unit and annual observations through FY2031.
- `demand_abares_map.csv` maps each model commodity to a series and a basis.
- `provenance.csv` records the script, source URLs and hashes, output hashes, history replacements and unit adjustments.

## Method and assumptions

March supplies history through FY2025 and outlook from FY2026. December replaces March's marketing-year canola history for FY2023–25 with crop-year estimates. The March outlook retains its marketing-year basis. For winter cereals, wheat and barley drive growth in the aggregate including oats and triticale. For summer cereals, sorghum drives the aggregate including maize. Where the FY2025 difference exceeds 1%, the script rescales the outlook to match history at that year.

The model anchors each mapped path to base-year production using the FY2017–25 series mean. It interpolates geometrically to FY2027–28, the first outlook year used directly in demand. The earlier forecast years remain in the source data.

| Basis | Commodities | Default after FY2031 |
|---|---|---|
| Production | Winter and summer cereals, winter oilseeds, cotton, sugar, grapes | Apply the original production projections' growth to the FY2031 level |
| Herd | Beef meat and live exports, sheep meat and wool, dairy | Hold herd and flock counts at FY2031 while modelled per-head productivity continues |
| Exports | Live sheep | Hold the FY2031 export reference level |

The herd basis multiplies the animal-number index by the model's per-head output index, weighted by base-year production. Live sheep exports use their own head-count series with constant weight per head. The ABARES live sheep row has a zero floor and no cap. The export series remains a reference for demand and price calculations. The model sets the live sheep price multiplier to zero from Year 2029 for grazing and cereal stubble. Physical co-production remains possible.

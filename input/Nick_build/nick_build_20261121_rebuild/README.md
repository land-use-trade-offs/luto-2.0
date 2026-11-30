# Nick_build rebuild set (2026-11-21 build)

What the build scripts in `input/Nick_build/scripts/` need, besides the scripts, to rebuild the run set offline. Copy
`Nick_build/` into `input/`. 2,390 files, 4,762,582,226 bytes (4.76 GB).

Check: `sha256sum -c SHA256SUMS` from this folder. `MANIFEST.csv`: set, folder, path, bytes, sha256.

| Folder | Files | Bytes | Content |
|---|---|---|---|
| `inherited_2010/` | 40 | 1,361,914,383 | 38 frozen old-format 2010-build input files, their `SHA256SUMS.csv` and `README.md` (which script reads each). Goes once the readers are ported to NetCDF. |
| `_cache/` | 2,037 | 1,742,889,476 | shared download cache of the 2021-base scripts, by sha256, with `index.csv`; run the scripts with `--offline` |
| `ag_mgt_caps_cache/` | 313 | 1,657,778,367 | `ag_mgt_caps.py`'s cache, holding the CER register version the script's sha256 pin needs (the live register has moved) |

`stubble_dse.py` reads its three inputs from one `--input` folder; the build used a local folder of links to
`livestock_economics/agec_lvstk.nc`, `livestock_economics/water_delivery_price.nc` and `ghg_factors/agGHG_lvstk.nc`
(not included). Build order and arguments: `input/Nick_build/scripts/README.md`.

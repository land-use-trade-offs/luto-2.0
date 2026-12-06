# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

LUTO2 is the Land-Use Trade-Offs Model Version 2, an integrated land systems optimization model for Australia. It simulates optimal spatial arrangement of land use and management decisions to achieve climate and biodiversity targets while maintaining economic productivity. The model uses GUROBI optimization solver and processes large spatial datasets.

## Documentation Structure

The LUTO2 documentation is split into themed files for better memory efficiency. **Read the relevant documentation file based on your current task**:

### 📁 [docs/CLAUDE_SETUP.md](docs/CLAUDE_SETUP.md)

**Read this when working on:**

- Environment setup and dependencies
- Running tests or simulations
- Configuring model parameters (settings.py)
- Setting up GUROBI license
- Performance optimization and memory management
- Memory profiling with `@trace_mem_usage` decorator
- **xr.dot() optimization** (CRITICAL: use `xr.dot()` instead of broadcasting for memory efficiency)

### 📁 [docs/CLAUDE_ARCHITECTURE.md](docs/CLAUDE_ARCHITECTURE.md)

**Read this when working on:**

- Core simulation engine (simulation.py, data.py)
- Economic modules (agricultural, non-agricultural, off-land)
- Solver integration (GUROBI, optimization)
- Biodiversity calculations (GBF framework)
- Data flow and preprocessing (dataprep.py)
- Dynamic pricing and demand elasticity

### 📁 [docs/CLAUDE_GBF2.md](docs/CLAUDE_GBF2.md)

**Read this when working on:**

- GBF2 priority degraded areas logic (mask construction, Zonation performance curve)
- `BIO_GBF2_BASE_YR`, `BIO_GBF2_MASK`, savanna-burning LDS correction
- `get_GBF2_target_for_yr_cal()` — baseline / base-year / restoration-fraction interpolation
- `get_GBF2_targets()` + `build_GBF_rows()` in row_builder.py — how the (hard) constraint is built
- `write_biodiversity_GBF2_scores()` in write_output.py — denominator, ag/non-ag/am numerators, `Relative_Contribution_Percentage` formula and why it sums to ~30%
- Settings: `GBF2_TARGET`, `GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT`, `BIO_CONTRIBUTION_LDS`

### 📁 [docs/CLAUDE_OUTPUT.md](docs/CLAUDE_OUTPUT.md)

**Read this when working on:**

- NetCDF output format and structure
- Mosaic layer generation (write_output.py)
- **Valid layers implementation pattern** (memory/disk optimization)
- save2nc() optimization
- create_report_layers.py workflow
- Carbon sequestration data format
- Data transformation pipeline (1D→2D→EPSG:3857→RGBA→base64)
- Dimension hierarchies (Ag, Am, NonAg, GHG, Economics)

### 📁 [docs/CLAUDE_VUE_REPORTING.md](docs/CLAUDE_VUE_REPORTING.md)

**Read this when working on:**

- Vue.js 3 reporting interface
- Progressive selection pattern
- Cascade watcher implementation
- Data hierarchies for all modules (Area, Economics, GHG, Production, Water, Biodiversity, DVAR)
- Chart vs Map data structures
- Special cases (Economics dual map-types, GHG Ag Source level, Biodiversity multi-metric, Water Am chart series-by-AgMgt)
- File structure (views, data, services, routes)

### 📁 [docs/CLAUDE_SKILL/](docs/CLAUDE_SKILL/)

**Step-by-step skill guides for common tasks:**

- [make_run_index_html.md](docs/CLAUDE_SKILL/make_run_index_html.md): Generate a self-contained interactive `index.html` for any task run directory — reads GEP params from `merged_grid_search_parameters_unique.csv`, full settings from `merged_grid_search_template.csv`, and model status from PBS stdout logs
- [create_task_runs.md](docs/CLAUDE_SKILL/create_task_runs.md): Create and submit multi-scenario task runs — write create_tasks.py with lean BASE_GRID (intentional overrides only), RUN_OVERRIDES, generate CSVs, and submit to cluster
- [diagnose_infeasible_or_numerical.md](docs/CLAUDE_SKILL/diagnose_infeasible_or_numerical.md): Find what makes a year infeasible or numerically unstable (`Numerical trouble`, `Sub-optimal termination`, `Infeasible`, barrier at its iteration limit) by elimination on the exact model — `WRITE_DEBUG_MPS` writes it, the script `diagnose_mps.py` (kept in full in the guide's last section, written out with the `sed` line at its top; no `luto` import; row families by constraint name) reproduces it, splits infeasible from cannot-reach-the-optimum (`feas`, `relax`), removes one row family at a time (`drop:<family>`), lists the suspect family row by row (`rows:<family>`) and splits it both ways; reading rules, what does not find the cause, and the worked example (RES1 2042: six adoption rows at a 100 % limit repeating the link rows)
- [editable_pptx_slides.md](docs/CLAUDE_SKILL/editable_pptx_slides.md): Build a slide deck once as 1280×720 HTML artboards and get an editable pptx that matches it 1:1 (headless Edge measures every box, python-pptx places native shapes) — project-local pinned plotting env (never the luto env, never edit `environment.yml`), standalone variant slides outside the deck, and proving a rebuild reproduces the old slide

## Diagnostic Tools

- **Bound propagation** (`luto/solvers/row_bounds.py`, every solve step, before the model is built): every row's activity interval against its rhs, over the column box and under the bounds the rows themselves imply (caps bound their columns, all-ones rows bound them together — among them the sum of each cell's node-balance rows, Σ X = Σ base, which `row_bounds` forms itself: the model carries no cell-usage row). `out_<year>/bound_report_<year>.csv` names each IMPOSSIBLE row with its shortfall in raw units (ha, ML, tCO2e, t, MWh; `best_raw` from the implied interval), each REDUNDANT row and the TIGHT rows of the unit-carrying families; `bound_preflight_<year>.csv` counts columns no row touches and NaN / inverted bounds. Engine-independent — arithmetic on the row and column tables — so the report can be shared without a solver. It proves single-row facts only: rows competing for the same cells stay invisible to it.
- **A year that does not solve** (infeasible, `Numerical trouble`, `Sub-optimal termination`): follow [docs/CLAUDE_SKILL/diagnose_infeasible_or_numerical.md](docs/CLAUDE_SKILL/diagnose_infeasible_or_numerical.md) — elimination on the debug MPS with the script `diagnose_mps.py` the guide holds, which sees what bound propagation cannot: rows made impossible or redundant by a set of other rows.
- The former `luto/tests/find_infeasible_ecnes.py` (per-community LHS maximisation on a saved MPS) is no longer in the tree.

## Quick Reference

### Common Development Commands

```bash
# Testing
python -m pytest

# Run simulation
python -c "import luto.simulation as sim; data = sim.load_data(); sim.run(data=data)"

# Batch processing
python luto/tools/create_task_runs/create_grid_search_tasks.py
```

## Architecture Overview

### Core Modules

- **`luto/simulation.py`**: Main simulation engine and state management singleton
- **`luto/data.py`**: Core data management, loading, and spatial data structures
- **`luto/settings.py`**: Configuration parameters for all model aspects
- **`luto/solvers/`**: Optimization solver interface and input data preparation
  - **Read [`luto/solvers/README.md`](luto/solvers/README.md) first**: the design in seven points (the row and column spaces, the pre-solve range of a row, row generation, the shortfall, the two-pass step) and the module map
  - `solver.py`: GUROBI solver wrapper (LutoSolver class)
    - Biodiversity constraint methods: `_add_GBF2_constraints()`, `_add_GBF3_NVIS_constraints()`, `_add_GBF4_SNES_constraints()`, `_add_GBF4_ECNES_constraints()`, `_add_GBF8_constraints()`. IBRA bioregion targets have **no separate constraint method** — they run through `_add_GBF3_NVIS_constraints()` when `GBF3_NVIS_REGION_MODE = 'IBRA_REG'`.
    - Renewable energy constraint method: `_add_renewable_energy_constraints()` — enforces state-level solar and wind generation targets
  - `col_builder.py`: the COLUMN side — `get_cols(data, base_year) -> (cols, col_support)` builds the column space from the base-year state alone (transition bounds, feasibility, sources, masks): `cols`, every unknown as one row of the long table, and beside it a `ColSupport` — supporting data that maps the sparse column variables onto the dense input arrays, . The column table carries NO attrs (2026-09-23): every column is labelled with its `block` (a string — ag / nonag / am / ag2ag / ag2nonag / nonag2ag — so a block is the mask `cols['block'].values == name`) and its fields (`m, j, k, am_idx, j_idx, from_*, local_r, cell`) say where it reads its input, so a coefficient is `input[m, cell, j]` at the block's columns; the support holds the input masks `valid_ag_mrj`, `valid_nonag_rk` and `valid_ag2ag` / `valid_ag2nonag` / `valid_nonag2ag` (one per source: the shape of its solved deltas); `region2cell`, the region of every cell as data variables, no attrs (`state` / `nrm` / `ibra` / `water_region` names as object strings, None where a cell has none), so a region's cells are `region2cell[layer].values == region` and its columns are those in its cells, `(region2cell[layer].values == region)[cols['cell'].values]` (there is no per-column copy); and, beside them, `cell2col` (cell × col, 1 where a variable sits in the cell: every cell's variables, for the layer families) and the `ag_mrj2col` / `nonag_rk2col` position → column grids (in the inputs' layout, every ag / non-ag column written at its own position), −1 = no column, the join families look up
  - `row_inputs.py`: the row side's INPUT DATA, purely downstream of the economics modules — it never sees the column space. `get_row_inputs(data, base_year, target_year)` loads every coefficient stream, target and layer straight from the economics modules and `Data` (no wrapper layer; the setting that turns a family off is read at the call, and a family that is off gets an empty default) and returns them as ONE `RowInputs`; `get_economics(data, base_year, target_year)` does the same for the objective's own streams (cost, revenue, per-arc transition cost) as an `EconomicInputs` — kept separate because it is ~300 MB at RES5 (~7.2 GB at RES1) and is wanted only while the objective block is built, whereas a `RowInputs` lives as long as the solve
  - `row_builder.py`: the row side's ROW CONSTRUCTION (every row built up front; the lazy rows are `rowgen.py`'s), written as the mirror of `col_builder.py` — `get_rows(inputs, cols, col_support)` at the top, one function that lists every family's `(row_matrix, table)` pair in `parts` (a family that is off returns `None, None`), whose body IS the model's row order — first the wide rows (demand, GHG, ag-mgt adoption, regional adoption, water, renewable targets: few rows, each wide over the columns), then the structural rows (ag-mgt link, renewable ceiling, source cap, node balance: millions of rows of a few entries each), and LAST the five GBF families (GBF2, GBF3 NVIS, GBF4 SNES, GBF4 ECNES, GBF8 — wide rows too), each appended to `parts` after the list by its own `parts += [build_GBF_rows(...)]` line (2026-10-14: the end of the table is where row generation appends its rows too, so the biodiversity rows sit last whether built up front or generated; with every target off, or under `BIO_ROW_GENERATION`, none is appended). Everything `get_rows` calls is defined below it, the GBF functions among the policy rows, after GHG. The model is one matrix, rows × cols: every family that is a SUM over cells produces its ROWS the same way — `gather` (one coefficient per column: every column reads its block's input at its own fields — ag at `[m, cell, j]`, an option's am at `[m, cell, j_idx]`, an arc at its source's `[m, local_r, j]` / `[local_r, k]`) → pick the row's columns — a regional family (water, renewable) by the region of the column's cell, `(col_support.region2cell[layer].values == region)[cols['cell'].values]`, regional adoption by the cap's own cell set at the column's cell; a layer family by weighing (`weight_rows(W) @ (cell2col @ diags(coeff))`, `col_support.cell2col`, built in `get_cols` from the table's `cell` field: the family's weight rows over cells times the coefficient laid on the support, one float32 product per entry) → `contract` (ONE loop over the stacked rows: stored zeros out, indices sorted, then for the policy families the geomean row rescale; no coefficient is dropped since 2026-11-23). The JOIN families (ag-mgt link, adoption, demand groups, node balance) look their nodes up on the column-id grids (`col_support.ag_mrj2col` / `nonag_rk2col`, in the inputs' own layout, −1 = no column / no row — built in `get_cols` by writing every ag / non-ag column at its own (m, cell, j) / (cell, k)), source cap groups the arcs by their source's flat position in (lm, lu, cell) order, and the ag-mgt rows take the am columns off the table by their fields (`am_idx`, `j_idx`, `m`). The GBF families mask a regional target to its cells with `col_support.region2cell['nrm']` (GBF3 in `IBRA_REG` mode: `region2cell['ibra']`, loaded by `data.py` from `bio_GBF3_IBRA_Regions.nc` in that mode only); a target region the layer does not know raises. `simulation.solve_timeseries` frees `cell2col` / `ag_mrj2col` / `nonag_rk2col` right after `get_rows` (only `get_rows` reads them; GBs at RES1), so they are not held through the solve. `get_rows` lays the biodiversity contribution on the support ONCE (`bio_S`) for the five GBF families. Every family is a `get_*` written out in full — `get_ag_mgt_link`, `get_ag_mgt_adoption`, `get_renewable_ceiling`, `get_demand`, `get_ghg`, the five biodiversity families as `get_GBF2_targets`, `get_GBF3_NVIS_targets`, `get_GBF4_SNES_targets`, `get_GBF4_ECNES_targets`, `get_GBF8_targets` — each self-contained, returning its TARGETS as the pair `(targets, W)` (a table with `rhs`, `name` and the label columns its rows carry; the (target × cell) weights) — and ONE `build_GBF_rows(family, targets, bio_S)` that turns any family's pair into its rows (2026-10-08; `get_bio_targets` concatenates every family's pair for row generation), `get_regional_adoption_ag` / `_nonag` / `_nonag_sum`, `get_water`, `get_renewable`, `get_source_cap_ag` / `_nonag`, `get_node_balance_ag` / `_nonag` (19 in all; there is no cell-usage family — every arc leaves one node of its cell and lands on another, so the cell's node-balance rows already sum to Σ X = Σ base, and a second statement of the cell total would be a redundant equality whose constant differs from that one by float noise) — each ONE plain section read top to bottom (its own loop, skip rules, names and `make_part` call), with no generic wrapper taking behaviour in as lambdas and no shared row constructor or row-rule helper to jump into. Each returns a PART — the pair `(row_matrix, table)` from `row_table.make_part`, one fixed row schema — and the last section of `get_rows` walks the list of `(row_matrix, table)` pairs (`parts`, in the model's row order), drops the `(None, None)`s, and stacks them: `sparse.vstack(blocks)` into the ONE matrix, `xr.concat([ROW_SCHEMA, *tables], 'row', fill_value=ROW_FILL)` into the ROW TABLE (see below; no stacking function — the concat fills a field a family does not carry with −1 / None, the empty `ROW_SCHEMA` template keeps every field and dtype); `get_rows` returns `(row_matrix, rows)`, nothing beside them. `get_obj(econ, cols, inputs)` is the objective coefficient of every column (million AUD; nothing floored), a plain vector over the columns. `LutoSolver(cols, rows, row_matrix, obj, inputs)` is A x T and obj · x — the two tables, the matrix and the objective vector, and the inputs it reads the names that spell `m` / `am_idx` in a variable's name off (`RowInputs.landmans`, `RowInputs.am_options`); `solve()` returns the raw x; `post_solve.post_solve(x, cols, col_support, inputs)` turns it into the LUTO format
    - Biodiversity data attributes use `*_pre_1750_area_*` naming (e.g., `GBF3_NVIS_pre_1750_area_vr`, `GBF4_SNES_pre_1750_area_sr`)
    - **No input rescaling** (2026-09-03): the coefficient streams reach the solver raw (float32). Every constraint block is row-rescaled by `row_builder.contract` — per row, scale = geometric mean of max|row| and |RHS| over `RESCALE_FACTOR`, row and RHS divided by it — and the factor is kept on the row table (`scale`); `solvers/reports.record_shadow_prices` reads it per row straight off the table (So = 1e6: the objective is raw AUD / 1e6). Row scaling is an exact LP transformation; the gate compares models in RESTORED space (rows × their factor).
    - **No small coefficient is dropped** (2026-11-23): `SOLVER_COEFF_MIN` (1e-4: an entry under it dropped before the row rescale and floored again after it, the objective floored at 100 AUD) and `CELL_GROUPING_DROP_REL` (the grouped wide rows' entries under 1e-6 of the row's largest) are retired. Measured: no gain in speed or stability from either at RES1 or RES5, and the group-level drop put the full model's GHG 2 to 5 Mt over its cap (`docs/FINDINGS.md`, 20261123). `row_builder.contract` now only removes stored zeros, sorts the indices and rescales; the matrix range is wider for it (smallest entry about 1e-9 at RES5, 1e-11 at RES1).
  - `rowgen.py`: the biodiversity targets by ROW GENERATION (`settings.BIO_ROW_GENERATION`, default False; 2026-10-08; `docs/FINDINGS.md`, 20261008) — EVERY family (GBF2, GBF3 NVIS, GBF4 SNES / ECNES, GBF8) through one process: `get_rows` builds none of their rows and `simulation.solve_timeseries` builds `RowGen` right after it (while `cell2col` / `ag_mrj2col` still exist) over `row_builder.get_bio_targets` (every family's targets, one table, one sparse (target × cell) W). A SCREEN per cell (floor / ceiling = Σ lb·c + the cell's free share, base − Σ lb, laid on its open columns worst / best contribution first, each up to its room ub − lb — the upper bounds are fractional and carry the transition rules) classes every target safe / unattainable / open; a target's MODE is may_drop when its family is in `ELASTIC_FAMILIES`, else hard (a hard target proven unattainable stops the year, as bound propagation does). A family is EAGER (every open target in round 0 — one solve, as built up front) when its open rows take at most `ROWGEN_EAGER_MAX_ENTRIES` entries, LAZY (the short ones, hardest first, batched by `ROWGEN_BATCH_*`) otherwise — GBF8 alone is lazy at RES5. The rounds (`rowgen.solve_rounds`, one pass of `step.solve_pass` when row generation is on): append the rows of the targets due to the tables (`tables.append_rows`, the block widened to `row_matrix`'s columns) — a may-drop row relaxed by `tables.relax` — build a fresh `LutoSolver` from the tables and solve, score every target (W @ H(x)), the open ones short and without a row join the next round, until none is. What happens when relaxed rows fall short is NOT the generator's: `step.solve_step` (`luto/solvers/step.py`, 2026-10-14) owns it for every row, generated or built up front (see the two-pass step below). Every per-target fact lives in ONE table, `RowGen.targets` (a DataFrame: the target, its mode, the screen's floor / ceiling / class, start, carried, eager, and the step's bookkeeping — row_of, round / pass added, dropped, pass-1 shortfall, final), the source of the report; the screen's margin is `ROWGEN_SCREEN_TOL` (1e-6). Writes `out_<year>/rowgen_<year>.csv` (every target of every family: class, mode, status, pass and round added, pass-1 shortfall, dropped, the score at the start and the solution as a fraction of the target, shadow price) and `rowgen_rounds_<year>.csv`
  - `aggregate.py`: CELL GROUPING (`settings.CELL_GROUPING`, default False; 2026-11-18; `docs/FINDINGS.md`, 20261118) — cells that are alike share one decision, so the solver sees a smaller model. `group_tables(tables, data.REAL_AREA, col_support.region2cell)` runs in `simulation.solve_timeseries` between `get_obj` and `solve_step`: `get_blobs` gives every cell its blob (the same KEY, exact — the column types the cell holds with their base, its region in every `region2cell` layer, Riparian Plantings' ub in `CELL_GROUPING_RIPARIAN_BINS` natural-break bins, the set of GBF rows the cell has a coefficient in (their footprints: without GBF2's, 9.3 % objective loss at RES5) — and the same SVD bin, close — its coefficients per hectare in the objective and the wide rows on `CELL_GROUPING_SVD_DIMS` directions, binned at `CELL_GROUPING_TOLERANCE`), `aggregate` returns the tables over blobs with `col_map` / `row_map` (`row_map @ row_matrix @ col_map`; a grouped column is one (blob, column type), coefficients summed, lb the largest and ub the smallest; a per-cell row — `PER_CELL_FAMILIES`, declared in `row_builder` beside `get_rows` — is averaged with the rows of its blob that read the same, the others stay separate). The solver's x is mapped back (`x = col_map @ x_grouped`) before `post_solve`, which reads the FULL column table; `report_grouping` checks every row and bound of the full model at the mapped x (`out_<year>/grouping_<year>.csv`, `grouping_rows_<year>.csv`). A grouped solution is feasible for the full model; the cost is optimality. It saves the solve only (the full tables are still built), needs crossover, raises with `BIO_ROW_GENERATION` or `ELASTIC_FAMILIES`, warns with GBF8 targets. After `aggregate`, `condition_grouped` rescales the grouped WIDE rows again when asked (a grouped column sums its blob, so RES1 rows span [3e-7, 4e5]): `CELL_GROUPING_RESCALE` (default True; `contract` the wide rows again, an exact change of each row's unit); per-cell rows never touched; nothing is dropped (the relative drop of 2026-11-20 was retired on 2026-11-23). Design and limits: `luto/solvers/README.md`
  - `row_table.py`: how the rows are STORED and how they are ASKED — `make_part` (a family's table), `ROW_SCHEMA` (the ONE declaration of the table, every field at its dtype; `ROW_FILL` derives from it — what `get_rows`' `xr.concat` stacks the families' tables onto) and `rows_where` (its query: a mask over the table — a family's rows are `rows['family'].values == name`; no attr, no index), read by `row_builder.py`, `row_bounds.py` and `tables.py`. Split out of `row_builder.py` on 2026-09-10 so that file holds only `get_rows`, `get_obj` and the families
  - `tables.py`: the STATE of a step (2026-10-15, carved out of `row_builder.py` and `row_table.py`) — `Tables`, the four tables (row_matrix, rows, cols, obj) as ONE immutable NamedTuple, and the operations on it, each taking a `Tables` and returning a new one: `relax` (a shortfall column per row that may fall short), `append_rows` (generated rows under the table), `fix_slack` (every shortfall column's ub = 0), `scale_cost` (the economic part of obj × a factor, applied at a solver build), `elastic_absorbs` (which IMPOSSIBLE rows a slack can hold), and the readers of a relaxed row, `shortfall` / `slack_unit`. `simulation.solve_timeseries` builds the `Tables` after `get_obj`, `step.solve_step` is called with it, `solver.build_solver` builds the model from it; `row_builder` knows nothing of them
  - `reports.py` (`tools.py` until 2026-10-15): the readers after a solve — `record_shadow_prices` (the duals onto the row table, `shadow_prices_<year>.csv`, the per-family presentation in `PRICED`), `report_shortfall` (`shortfall_<year>.csv`), `save_model_to_disk` (the debug MPS, before the first solve)
  - `row_bounds.py`: BOUND PROPAGATION over the row space, run by `simulation.solve_timeseries` on the tables the solver takes, just before the solve — the GROUPED tables under `CELL_GROUPING` (2026-11-23: RES1 170 → 24 s, the same verdicts; a grouped column's box lies inside its cells', so nothing impossible in the full model is missed; `aggregate` labels a blob's per-cell rows with one cell so the conservation rows still form). `get_row_bounds(rows, cols)` is every row's activity interval over the column box — lo = A⁺·lb + A⁻·ub, hi = A⁺·ub + A⁻·lb, float64 over the scaled table, walked in nnz slabs — and its verdict (`STATUS`: straddle / redundant / impossible / tight / near_redundant) within a per-row margin max(10 × `FEASIBILITY_TOLERANCE`, `BOUND_PROP_REL_TOL` × max(|rhs|, Σ|a|·|bound|)), as a Dataset on the row table's own `row` dim, plus a column preflight (columns in no row, NaN / inverted bounds). It reads `row_matrix`, rhs, sense, scale and lb / ub — plus the node-balance rows' `cell` key, for the conservation rows below — and no engine (numpy / scipy / xarray). `drop_redundant_rows(rows, bounds, BOUND_PROP_DROP_FAMILIES)` flags the redundant rows of the listed families `active` off / `redundant` on (exact: every point of the box satisfies them), and `LutoSolver._setup_constraints` builds only active rows; impossible and tight rows are never dropped. `report_row_bounds` writes the log table and `out_<year>/bound_report_<year>.csv` (every redundant and impossible row, and the tight rows of the unit-carrying families, in raw units with `best_raw` / `worst_raw` and the keys) and `bound_preflight_<year>.csv`; under `BOUND_PROP_ON_IMPOSSIBLE = 'stop'` a year with an impossible row stops before the model is built. Because the box overcounts (every column of a cell at its own ub while the cell's shares can only sum to what the cell held; arcs unbounded), every row is also judged under the bounds the rows imply — `lo_implied` / `hi_implied` / `status_implied`: an all-positive `<` / `=` row bounds each of its columns (`implied_ub`), and an all-ones row bounds its columns together (`unit_groups`: each column in the least-room all-ones row; `grouped_intervals`: a row reaches at most its best coefficient × the group's room over a group, a fractional-knapsack bound). The all-ones row of a CELL is no row of the table: `conservation_rows` forms it as the sum of the cell's restored node-balance rows (families `node_balance_ag` / `node_balance_nonag`, by their `cell` label) — the arcs cancel, leaving Σ X = Σ base over the cell's ag and non-ag columns, its margin the sum of the summed rows' margins — and it joins both `implied_ub` and `unit_groups`; a cell whose rows do not cancel to a unit row (or with a node row flagged off) implies nothing, and the log counts both. Those bounds hold at every feasible point, so IMPOSSIBLE under them is a proof too (reported, and it stops the year); a row that implies a bound keeps its box verdict, and only the BOX verdict licenses a drop. The honest limit: no bound here sees rows competing for the same cells, so "nothing proven" is not "feasible"

### Economic Modules

- **`luto/economics/agricultural/`**: Agricultural land use economics
  - Revenue, cost, quantity, water, biodiversity, GHG calculations
  - Transition costs between agricultural land uses
  - **Renewable energy** effects integrated across all economics modules (cost, revenue, quantity, water, biodiversity, transitions)
  - **Dynamic pricing** (`revenue.py`): Demand elasticity-based price adjustments
    - Calculates commodity price multipliers based on supply-demand dynamics
    - Uses elasticity coefficients and demand deltas from 2010 baseline
    - Applied to crops and livestock (beef, sheep, dairy) when `DYNAMIC_PRICE` enabled
  - **Biodiversity module** (`biodiversity.py`): GBF (Global Biodiversity Framework) calculations
    - `get_GBF2_MASK_area()`: Returns GBF2 priority degraded areas (mask × real area)
    - `get_GBF3_NVIS_matrices_vr()`: NVIS vegetation layer matrices for GBF3 (also serves IBRA layers, selected by `GBF3_NVIS_REGION_MODE`)
    - `get_GBF4_SNES_matrix_sr()`, `get_GBF4_ECNES_matrix_sr()`: Species/Ecological Community NES matrices
    - Variable naming convention: `*_pre_1750_area_*` for baseline biodiversity area matrices
- **`luto/economics/non_agricultural/`**: Non-agricultural land use economics
  - Environmental plantings, riparian plantings, agroforestry, carbon plantings, BECCS, destocked natural land
- **`luto/economics/off_land_commodity/`**: Off-land commodity economics

### Data Processing

- **`luto/dataprep.py`**: Data preprocessing utilities
  - **Carbon sequestration data**: Migrated from HDF5/pandas to NetCDF/xarray format
  - Saves tree planting carbon data at specific ages (50, 60, 70, 80, 90 years)
  - Uses compressed NetCDF encoding with chunking for efficient storage
  - Format: `tCO2_ha_{type}.nc` where type is ep_block, ep_belt, ep_rip, cp_block, cp_belt, hir_block, hir_rip
- **`luto/tools/write_output.py`**: Output writing and file generation

### Utilities

- **`luto/tools/create_task_runs/`**: Batch processing and grid search utilities
- **`luto/tools/report/`**: Report generation and visualization
  - `data_tools/`: Data processing for reports
  - `map_tools/`: Spatial visualization utilities
- **`luto/helpers.py`**: General utility functions

## Key Configuration Parameters

### Core Settings (`luto/settings.py`)

- `VERSION`: Model version identifier (current: '2.3')
- `SSP`: Shared Socioeconomic Pathway code (e.g., '245' for SSP2-RCP4.5)
- `SCENARIO`: Auto-derived from SSP (e.g., 'SSP2')
- `YIELD_RCP`: Auto-derived from SSP (e.g., 'rcp4p5'); picks the yield climate-impact file only. SSP '370' gives 'rcp6p0' (GAEZ v4 has no RCP 7.0)
- `SIM_YEARS`: Simulation time periods (default: 2010-2050 in 5-year steps; 2010 is base year)
- `RESFACTOR`: Spatial resolution factor (1 = full resolution, >1 = coarser; a model cell is its block's land-use cells — `docs/FINDINGS.md`, 20261119 'coarse inputs'; gaps to RES1: 20261120, 20261125)
- `OBJECTIVE`: Optimization objective ('maxprofit' or 'mincost')

### Scenario Settings

- `DIET_DOM`: Domestic diet option ('BAU', 'FLX', 'VEG', 'VGN')
- `DIET_GLOB`: Global diet option (varies by year)
- `CONVERGENCE`: Dietary transformation target year (2050 or 2100)
- `IMPORT_TREND`: Import trend assumption ('Static' or 'Trend')
- `WASTE`: Waste multiplier (1 or 0.5)
- `FEED_EFFICIENCY`: Livestock feed efficiency ('BAU' or 'High')
- `APPLY_DEMAND_MULTIPLIERS`: Enable demand scenario effects (True/False)
- `AG_YIELD_MULT`: Agricultural yield multiplier (default: 1.15 = 15% increase)
- `CO2_FERT`: CO2 fertilization effects ('on' or 'off')

### Economic Settings

- `DYNAMIC_PRICE`: Enable demand elasticity-based dynamic pricing (default: False)
- `AMORTISE_UPFRONT_COSTS`: Whether to amortize establishment costs (default: False)
- `DISCOUNT_RATE`: Discount rate for economic calculations (default: 0.07)
- `AMORTISATION_PERIOD`: Period for cost amortization in years (default: 30)

### Environmental Constraints

Every constraint is hard by default: there are no soft / penalised options (the `*_CONSTRAINT_TYPE` settings and `SOLVE_WEIGHT_BETA` are gone); the one exception is opt-in — `ELASTIC_FAMILIES` (default `[]`; `docs/FINDINGS.md`, 20261008) gives each row of the listed families a shortfall column at `ELASTIC_PENALTY` AUD per target missed in full (`tables.relax`, THE one mechanism, 2026-10-08 — a pure function on the tables, applied to the up-front rows of those families at the start of the step and to a generated row as `rowgen` appends it; the column carries the amount missed in the row's own units, |rhs| · s at coefficient ±1 with the penalty / |rhs| — `tables.slack_unit`, every reader divides by it — so the scaled rhs stays out of the matrix; it takes the step's `tables.Tables` (row_matrix, rows, cols, obj — ONE immutable NamedTuple, what `relax` / `append_rows` / `fix_slack` take and return and `solve_step` is called with) and returns a new one with the shortfall columns appended and `rows['slack_col']` set; an equality row — demand — gets a second column that raises it, `slack_col_up`, so the diagnosis can name demand; the structural rows are never relaxed; `tables.shortfall` is the one reader of the fraction missed), the rows that fall short listed in `out_<year>/shortfall_<year>.csv`. With `ELASTIC_DROP_SHORT = True` the step is TWO PASSES (`step.solve_step`, ONE drop point for every relaxed row, generated or not): pass 1 with `ELASTIC_PASS1_PARAMS` (barrier WITHOUT crossover, no simplex fallback — a failed barrier stops the year) and the cost × `ELASTIC_PASS1_COST_SCALE`; then the rows short by more than `ELASTIC_DROP_TOL` (1e-4 of the target; an interior point's residue is ~1e-6; its own setting since 2026-10-14 — `ROWGEN_SHORT_TOL` only says whether a target is short at a solution, for the rounds) are switched off (`active`; still scored), every other relaxed row made hard (`tables.fix_slack`: the shortfall columns' ub = 0), the full cost restored (`scale_cost` is applied to obj at each solver build, the tables keep the raw obj); pass 2 with `RETRY_PARAMS` — that solution stored (never infeasible: pass 1's point meets every kept row; a pass 1 at full cost that missed nothing is kept as it is).

- `GHG_EMISSIONS_LIMITS`: 'off', 'low' or 'high'. Not 'off': two GHG rows (agriculture, net LULUCF) against the series in `input/Nick_build/ghg_targets/` in the years they bind; 'low'/'high' pick only the AusTIMES demand pathway and the 'AS_GHG' carbon price. The GHG rows are what fails the barrier on hard RES1 years, CPU and GPU (`docs/FINDINGS.md`, 20261123 'RES1 years that fail in barrier', 20261204, 20261205, 20261206, 20261207)
- `WATER_LIMITS`: Water yield constraints ('on' or 'off'); a row with a negative limit can stall the barrier (`docs/FINDINGS.md`, 20261127)
- `CARBON_EFFECTS_WINDOW`: Years for carbon accumulation averaging (50, 60, 70, 80, or 90 years)
  - Must match available NetCDF data ages in input files
  - Determines annual sequestration rate by averaging total CO2 over this period
  - Default: 50 years (follows S-curve logic with rapid early accumulation)
- `BIODIVERSITY_TARGET_GBF_*`: Global Biodiversity Framework targets
  - `GBF2_TARGET`: Priority degraded areas restoration ('off', 'low', 'medium', 'high')
  - `GBF3_NVIS_TARGET`: NVIS vegetation group targets ('off', 'medium', 'high', 'CSV_DEFINED')
  - `GBF3_NVIS_REGION_MODE`: 'AUSTRALIA', 'NRM', or 'IBRA_REG' (IBRA bioregion targets are handled through the NVIS stream — there is no separate `BIODIVERSITY_TARGET_GBF_3_IBRA` setting or IBRA constraint method)
  - `GBF4_TARGET_SNES`: Species NES targets ('off', 'medium', 'high', 'SPECIFIED', or 'CSV_DEFINED'; levels apply uniform presets from `GBF4_SNES_TARGETS_DICT` to ALL species, GBF2-style; 'CSV_DEFINED' keeps CSV targets and filters to species with TARGET_LEVEL_2030 > 0; **'SPECIFIED'** = the same species as CSV_DEFINED with **region-specific** uniform levels — `GBF4_SNES_SEL_REGION_TARGETS` is then a dict `{region: {year: pct}}` whose keys select the regions (`{'AUSTRALIA': {...}}` at national scope); a plain list in the other modes)
  - `GBF4_TARGET_ECNES`: Ecological Community NES targets (same semantics with `GBF4_ECNES_TARGETS_DICT` / `GBF4_ECNES_SEL_REGION_TARGETS`)
  - `GBF3_NVIS_TARGET` also accepts 'SPECIFIED' with `GBF3_NVIS_SEL_REGION_TARGETS` as `{region: {year: pct}}`
  - `GBF4_SNES_MIN_AREA_HA` / `GBF4_ECNES_MIN_AREA_HA` / `GBF3_NVIS_MIN_AREA_HA` (100): every (region, item) whose `IN_LUTO_HA` is below the threshold is dropped in `data.py` (LHS ≈ 0 → structurally infeasible; `docs/FINDINGS.md`, 20260502). These replaced the hand-written `GBF4_SNES_EXCLUDE_REGION_SPECIES` / `GBF4_ECNES_EXCLUDE_REGION_COMMUNITIES` / `GBF3_NVIS_EXCLUDE_REGION_GROUPS` lists (removed 2026-08-26)
  - `GBF8_TARGET`: Species conservation targets ('off', 'medium', 'high', or 'CSV_DEFINED'; levels apply uniform presets from `GBF8_TARGETS_DICT` to ALL ~10.6k species; 'CSV_DEFINED' (the former 'on') reads the hand-filled USER_DEFINED_TARGET_PERCENT_* CSV columns); with ALL species set `BIO_ROW_GENERATION = True` (`solvers/rowgen.py`; every biodiversity family then goes through the generator, the small ones eagerly) — building every GBF8 row up front needs ~350 GB at RES5

### Renewable Energy Settings

- `RENEWABLES_OPTIONS`: Dict controlling which renewable energy types are enabled, e.g. `{'Utility Solar PV': True, 'Onshore Wind': True}`. Set values to `False` to disable individual types. Also drives the corresponding `AG_MANAGEMENTS` entries.
- `RENEWABLE_TARGET_SCENARIO_TARGETS`: Generation target scenario (one of: 'AEMO 2026 ISP - Accelerated Transition', 'AEMO 2026 ISP - Slower Growth', 'AEMO 2026 ISP - Step Change', 'Gladstone - BESS Sensitivity', 'Gladstone - Core')
- `RENEWABLE_TARGET_SCENARIO_INPUT_LAYERS`: Spatial layer scenario (one of: 'step_change', 'accelerated_transition', 'ANU_transmission_T3', 'ANU_transmission_T5', 'ANU_transmission_T10')
- `RE_TARGET_LEVEL`: Spatial level for constraints ('STATE' or 'NRM'; only STATE currently supported)
- `INSTALL_CAPACITY_MW_HA`: Per-hectare capacity (MW/ha) per renewable type
- `EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS`: Exclude renewables from high-biodiversity GBF2 cells (default: True); with the national GBF2 cut it can leave a state no renewable land (`docs/FINDINGS.md`, 20260518)
- `EXCLUDE_RENEWABLES_IN_EPBC_MNES_MASK`: Exclude renewables from EPBC MNES high-priority cells (default: True)
- `RENEWABLES_ADOPTION_LIMITS`: Maximum adoption fraction per type (default: 1.0 for both)
- Both renewable types are registered as non-reversible agricultural management options in `AG_MANAGEMENTS`
- Compatible land uses differ: Solar PV excludes Hay; Wind includes Hay and horticulture crops

### Solver Configuration

- `SOLVE_METHOD`: GUROBI algorithm (default: 2 for barrier method)
- `THREADS`: Parallel threads for optimization (default: min(32, cpu_count))
- `LOADING_THREADS`: Threads for the `get_*` calls of a solve step (`solvers/row_inputs.py`: `get_row_inputs`, `get_economics`, each in two waves — wave 1 reads `Data` only, wave 2 a wave-1 result; joblib, `prefer='threads'`; default 4). RES1: 265 → 163 s a step, every result identical; processes (loky) were slower (they need `Data` in every worker: 132 GB in `/dev/shm` at RES1; `docs/FINDINGS.md`, 20261123 'a RES1 step's work')
- `FEASIBILITY_TOLERANCE`: Primal feasibility tolerance (1e-6). Also the precision granule: `ROUND_DECIMALS` is derived from it, and the near-zero bound snap threshold is `FEASIBILITY_TOLERANCE * 10`
- `OPTIMALITY_TOLERANCE`: Optimality tolerance (default: 1e-6, 1e-2 until 2026-11-20: `docs/FINDINGS.md`, 20261120)
- `BARRIER_CONVERGENCE_TOLERANCE`: Barrier method convergence (default: 1e-5)
- `RESCALE_FACTOR`: Target magnitude of the per-row rescale (default: 1e3) — `row_builder.contract` lands max|row| and |RHS| symmetrically around it
- No coefficient threshold: `SOLVER_COEFF_MIN` (1e-4) was retired on 2026-11-23; `row_builder.contract` and `row_builder.get_obj` drop nothing (`docs/FINDINGS.md`, 20261123 'RES1 years that fail in barrier').
- `BOUND_PROP_REL_TOL`: Relative margin of the pre-solve bound propagation, `solvers/row_bounds.py` (default: 1e-6): a row's interval over the column box is compared with its rhs within max(10 × `FEASIBILITY_TOLERANCE`, `BOUND_PROP_REL_TOL` × max(|rhs|, Σ|a|·|bound|)) — relative to the row's term magnitude, never under the solver's tolerance, so IMPOSSIBLE is beyond anything the engine accepts; a row inside the margin is TIGHT / NEAR_REDUNDANT and always kept
- `BOUND_PROP_DROP_FAMILIES`: Row families whose REDUNDANT rows are dropped before the model is built (default: `[]`; e.g. `['GBF3_NVIS', 'GBF4_SNES', 'GBF4_ECNES', 'GBF8']`). Exact; dropped rows are priced 0 in `shadow_prices_<year>.csv` (`dropped = True`); every row is classified and reported whatever the list holds; impossible and tight rows are never dropped
- `BOUND_PROP_ON_IMPOSSIBLE`: `'stop'` (default: a year with an impossible row stops before the model is built) or `'solve'` (report it and solve anyway)

**Other solving engines (in progress: CPLEX, NVIDIA cuOpt)**: we are working on letting a run solve with engines other than GUROBI — IBM CPLEX (CPU; the `cplex` / `docplex` bindings are already in `requirements.yml`, a licensed IBM ILOG CPLEX Optimization Studio 22.2 installation supplies the native runtime) and NVIDIA cuOpt (open-source, GPU; its PDLP first-order LP method targets very large models such as full-resolution years, at a looser default precision than barrier). No model code reads either yet: `LutoSolver` is GUROBI-only, there is no engine setting, and every solve goes through `gurobipy`. Since the row / column tables are plain arrays (`cols`, `rows`, and `row_matrix` as one scipy CSR beside them), a second engine would plug in at `solvers/solver.py` alone — `row_builder` / `col_builder` / `post_solve` stay solver-agnostic. Keep them that way.

### Output Writing Configuration

- `WRITE_REPORT_MAX_MEM_MB`: Max memory (MB) for report generation (default: `64 * 1024`; peak memory of the write: `docs/FINDINGS.md`, 20260521, 20260722)
- `WRITE_CHUNK_SIZE`: Chunk size for NetCDF writing (default: 4096)
- `WRITE_DEBUG_MPS`: write every year's first Gurobi model to `<run>/debug_model_<base>_<year>.mps` before the solve, for the post-mortem of a year that never finishes (default: False — ~5 GB and ~1 min per year at RES5; `solvers/reports.save_model_to_disk`; 2026-10-15)

## Data Flow

1. **Data Loading**: `luto.data.Data` class loads spatial datasets from `/input/`
   - Loads demand scenarios and elasticity coefficients for dynamic pricing
   - Calculates demand deltas (change from 2010 baseline) for price adjustments
   - **Carbon data**: Loads NetCDF files using xarray, selects data at `CARBON_EFFECTS_WINDOW` age
   - Carbon sequestration components: Trees + Debris (aboveground, risk-discounted) + Soil (belowground)
   - **Renewable energy data**: Loads targets (CSV), electricity prices (separate CSV per type: solar, wind), spatial layers (NetCDF), and bundle parameters (CSV)
   - **Coarse runs (`RESFACTOR > 1`, 2026-11-19)**: a model cell is its block's **land-use cells** (the cells RES1 models). `REAL_AREA` = their summed area (`Data.block_sum`); every share (`AG_L_MRJ`, `EXCLUDE`, the GBF2 mask, GBF3 / GBF4 layers, existing renewables) = their share (`Data.block_mean`); every per-ha / per-head input = their mean over the cells with a value (`Data.get_resfactored_average(layer, cache_name)`: one DataArray in, the caller loops over a Dataset's variables and casts an integer quantity to float; cached in `input/_cache/cache_<name>_RES<n>.nc`, keyed on the Data's own resolution; no cache at RES1). Codes, labels and flags stay at the representative cell. Measured against RES1: `docs/FINDINGS.md`, 20261119
   - **No NaN guard**: an input must hold no NaN on land a land use may occupy — a data-processing rule, not a check in LUTO (the guards were removed 2026-11-19). The readers' `fillna(0)` / `nan_to_num` stay until the inputs are dense (`docs/FUTURES.md`, 20261119); NaN in a transition matrix still means "not allowed"
   - **Inputs built outside LUTO** sit in `input/Nick_build/` (`ghg_targets/`, `ag_mgt_caps/`), and their build scripts in `input/Nick_build/scripts/` (`ghg_targets.py`, `ag_mgt_caps.py`; 2026-11-20; rules in its `README.md`): every data-processing script that builds an input lives there, never in `luto/`, imports no `luto`, and writes a `provenance.csv` with its output; `dataprep.py` does not run them. `input/` is git-ignored except `input/Nick_build/scripts/` (`input/.gitignore`), so the scripts are version-controlled and the built data is not
2. **Preprocessing**: `dataprep.py` processes raw data into model-ready formats
   - Copies demand elasticity data from source to input directory
   - **Carbon data preparation**: Converts 3D timeseries to NetCDF format with age dimension
   - Selects specific ages (50, 60, 70, 80, 90 years) for carbon accumulation data
   - Applies chunked compression (zlib level 5) for efficient storage
3. **Economic Calculations**: Economics modules calculate costs, revenues, transitions, biodiversity impacts
   - Revenue calculations apply demand elasticity multipliers when `DYNAMIC_PRICE` enabled
   - Elasticity multipliers computed as: `1 + (demand_delta / demand_elasticity)`
4. **Solver Input**: `solvers/col_builder.get_cols` → `(cols, col_support)` (the unknowns, and what the row side reads beside them); `solvers/row_inputs.get_row_inputs` → `inputs` (the coefficient streams and targets); `solvers/row_builder.get_rows(inputs, cols, col_support)` → `(row_matrix, rows)` (the constraints); `solvers/row_builder.get_obj(row_inputs.get_economics(...), cols, inputs)` → `obj` (the objective coefficient of every column, built before grouping and bound propagation, which both read it (a year the bound pass stops has built its economics)); the solver takes them as they are, `LutoSolver(cols, rows, row_matrix, obj, inputs)` — the step reads col / row / obj
   - Biodiversity matrices: GBF2 mask areas, GBF3 NVIS layers (NVIS or IBRA, per `GBF3_NVIS_REGION_MODE`), GBF4 SNES/ECNES matrices, GBF8 species data
   - Renewable energy: Solar/wind yield arrays (`renewable_solar_r`, `renewable_wind_r`), state region mapping, raw targets
   - No input rescaling: the streams reach the solver raw; every constraint block is row-rescaled by `row_builder.contract` (factor kept on the row table) and the objective is raw AUD / 1e6. Every family's stacked block goes through `row_builder.contract`: stored zeros out, indices sorted, then (policy families) the row rescale; nothing is dropped, in the rows or in the objective (`row_builder.get_obj`: million AUD).
   - **The row table** (built by `row_builder.get_rows`, whose body IS the model's row order; stored and queried by `row_table.py`): every constraint family is a generator `get_<family>(...) -> part | None` — it takes `inputs` / `cols` / `side` (the five GBF families take the biodiversity contribution laid on the support, `bio_S`, in place of `side`) — returning its rows as ONE part, `row_table.make_part(family, row_matrix, rhs, sense, names, scale, **labels)`: what the solver takes (its block of `row_matrix`, per-row `rhs`, `sense`, `name`), the `scale` the readers restore raw units with, and — as keyword arguments, only where a report needs them — the labels that say what each row is about (the part is the pair `(row_matrix, table)`), over a fixed row schema: int fields `cell, m, j, k, am_idx, from_m, from_j, from_k, local_r` (int32, −1 where the family has none), `family` (the family's name; a string like the labels — nothing on the table is a code, and it carries no index: a family's rows are the mask `rows['family'].values == name`, 0.07 s at RES5 and 1.7 s at RES1 per mask, some 70 masks a year across the readers) and label fields `region, GBF_target, GBF4_presence, demand_commodity, demand_bound` (object dtype, the labels as they are — one shared object per row, None where the family has none; `region` is the same concept across the GBF, regional-cap, water and renewable families (renewable's state is its `region`), so a reader fills one column for every family; a label fewer families carry is prefixed with what carries it — `GBF_target`, the vegetation group / species / community a GBF3 / GBF4 / GBF8 row targets). A family of one global row (GHG, GBF2) passes no labels. `get_rows` vstacks the blocks into `row_matrix` and `xr.concat`s the tables back to back into `rows` (the solver's `rows`) — `row_matrix` the ONE CSR (rows × cols, a scipy sparse matrix, kept OUT of the Dataset: xarray holds no scipy sparse variable and attrs are dropped by most operations) and `rows`, an `xr.Dataset` on `row` = Constr.index (a part is the same pair for one family, `make_part` returns `(row_matrix, table)`; row i of `row_matrix` is row i of the table; `get_rows` returns `(row_matrix, rows)` and `row_matrix` travels as its own argument: `get_row_bounds(row_matrix, rows, cols)`, `LutoSolver(cols, rows, row_matrix, obj, inputs)`, `post_solve(x, cols, col_support, inputs)` takes no row): and `active` (a dropped row is flagged off — the table never shrinks). `row_table.rows_where` queries it (a mask over the table). `LutoSolver.formulate` creates ONE `addMVar` over the column table and ONE `addMConstr` over the row table's ACTIVE rows (a row `row_bounds.drop_redundant_rows` flagged off before the build never reaches the solver; its handle is None), names both, keeps the Gurobi handles on the table (`constr`); `solvers/reports.record_shadow_prices` is ONE query on the table: the duals read once (one batched `getAttr('Pi')` over the priced rows in the model) and written onto it as `rows['pi']` (NaN where not read, 0 on a row dropped before the build), then every CSV column read off the table at the priced rows — `pi · 1e6 / scale`, `pi · 1e6 · rhs`, the label columns as they are, the per-family presentation in `reports.PRICED` {family: (constraint label, unit)} plus four plain overrides — no per-family reader functions. The solver is STATELESS with respect to the tables (2026-10-08): it is built from (cols, rows, row_matrix, obj) as given, never changes them (the handles and the duals go onto its own shallow copy of the row table), and a step whose tables change — a row appended, relaxed or switched off — builds a new one (`solver.build_solver(tables, inputs, cost_scale)`, called once per solve by `step.solve_pass` and per round by `rowgen.solve_rounds`: one to two minutes at RES5; barrier has no warm start to lose; the four tables travel as `tables.Tables`). `solve()` returns the raw x over the column table; `post_solve.post_solve(x, cols, col_support, inputs)` scatters it into the LUTO format (`SolverSolution`: the maps and the dvars, nothing read off the model); `simulation.store_solution(data, year, solution, obj_val, inputs)` then computes Production and GHG from the stored dvars — Production the way the base year's is (`data.get_actual_production_lyr`, dvar · lu2pr · q · pr2cm, `threshold=0`: every share counted, as the demand rows counted it), GHG as Σ ghg · share over ag / ag-mgt / non-ag plus the ag → ag transition emissions and the off-land constant from the step's `RowInputs`, in float64 (what the GHG row summed, to the contract's drop and float32; reported whether or not the GHG limit is on). The converters' default `threshold=0.01` (`tools.ag_mrj_to_xr` / `non_ag_rk_to_xr` / `am_mrj_to_xr`: a cell whose total share is ≤ 1 % is zeroed) is a map CLEAN-UP, kept for `write_quantity`'s spatial layers and per-region tables, which therefore sum to slightly LESS than the total — at RES50 by 0.1–0.8 % per commodity, almost all of it ag-mgt slivers (found 2026-09-22 when a target year's Production, until then the demand row's own `q_block @ x`, was first computed this way; the contract's coefficient drop of the time, since retired, played no part at RES50).
   - **The column space** (`luto/solvers/col_builder.py`): every unknown of the model as ONE row of a long table, `cols` — an `xr.Dataset` on `col` = Var.index, the rows in block order (`ag | nonag | am | ag2ag | ag2nonag | nonag2ag`), each labelled with its `block` (an object string, one shared str per column: a block's columns are the mask `cols['block'].values == name`) — with the fields of each column, −1 where a field does not apply: `m, j` (the ag (lm, lu) the column lands on: own for ag, host for am, the TO fields of ag2ag / nonag2ag), `k` (own for nonag, the TO field of ag2nonag), `slot`, `am_idx`, `j_idx` (the (am, lu) slot of an am column, its option's fixed index — its position in `settings.AG_MANAGEMENTS` (`data.AGMAN2IDX`, `RowInputs.am_options`) — its land use's position within the option), `from_m, from_j, from_k, local_r` (where an arc comes from), `cell` (every column), `lb` / `ub` (float64), `base` (float32, the node-balance constant) and nothing from the row side (the objective is the solver's own input, `row_builder.get_obj`). No attrs (2026-09-23): the width is `cols.sizes['col']`, a block (the arcs, say) is a mask on `block`, and the names of the codes come from the inputs — `RowInputs.landmans` (what `m` means) and `RowInputs.am_options` (what `am_idx` means: every option, enabled or not, in `settings.AG_MANAGEMENTS` order — a fixed index, so switching an option off never moves another, as a disabled non-ag land use keeps its `k`), read off the inputs by `gather`, `get_obj` and `LutoSolver`; readability bought with memory and time (the `block` strings 58 MB at RES5, ~1.4 GB at RES1; a block mask ~76 ms at RES5). The data facts the rows need beside it (`nlms` / `n_ag_lus` / `n_nonag_lus` / `ncells`, `agman2lu`, `savanna_eligible_r`) live on `RowInputs`. Beside the table `get_cols` returns a `ColSupport` (`col_support`): supporting data that maps the sparse column variables onto the dense input arrays, — the input masks: `valid_ag_mrj` (lm, cell, lu), `valid_nonag_rk` (cell, nonag_lu), `valid_ag2ag` / `valid_ag2nonag` / `valid_nonag2ag` {source: mask} (the shape of a source's solved deltas in `post_solve`) — then `region2cell` (`cell_regions`: an `xr.Dataset` on `cell`, no attrs — the `state`, `nrm`, `water_region` and (IBRA mode) `ibra` names as object strings, None where a cell has none — so the GBF families mask a target to `region2cell[layer].values == region` (a region the layer does not know raises) and water and renewables read the layer at their columns' cells; the regional-adoption caps carry their own cell set, read at every column's cell), then the cell × col incidence the layer families multiply with (`cell2col`: built from the table's `cell` field, read by the renewable ceiling and the five GBF families — a layer family's weight rows over cells W become rows over columns as `W @ (cell2col @ diags(coeff))`) and the position → column grids the join families look up (every ag / non-ag column written at its own position), and nothing else: `ag_mrj2col` (lm, cell, lu) / `nonag_rk2col` (cell, nonag_lu), int32, the table row of the column at each grid entry, −1 = no column (+50 MB at RES5, +1.8 GB at RES1; there is no am grid — the am columns are read off their fields). Every feasible non-ag entry has a column, and no entry whose ub is 0 has one (a disabled land use's ub is 0, and an am entry with ub 0 is no column either: 2026-12-04, a column fixed at 0 stalls cuOpt's barrier), so no value grid is carried for entries without one. The table is the long view, the side its support by position. The module opens with `get_cols`, one function in numbered sections that reads as the module's table of contents, and everything it calls follows below it in that same order: the `get_*` getters (sources, transition bounds, feasibility; the renewable cell sets come from `row_inputs`), then the block builders — every one returns its block's COLUMNS as a field dict beside the mask it enumerated them from (`ag_space` in the ag inputs' (lm, cell, lu) order, `nonag_space` in (cell, nonag_lu) order — every feasible entry; a disabled land use is not feasible — `am_space` in (slot, lm, cell) order, the arc builders per source from their arc masks), — then `column_space(ag_cols, nonag_cols, am_cols, ag2ag_cols, ag2nonag_cols, nonag2ag_cols)`, which takes the six blocks as arguments: their order IS the table's layout and it labels each with its `block` name — `ag`, `nonag`, `am` first (a per-cell policy coefficient accounts over them), then the arcs (priced by the objective, no coefficient of their own). `data.AGMAN2LU` ({option: [land-use codes]}, a `Data` property) fixes the ag-management slot order. The row families read the table and its support: every family that is a SUM over cells gathers one float32 coefficient per column (`row_builder.gather`: every column reads its block's input at its own fields, `coeff[on] = input[m[on], cell[on], j[on]]` for `on` the block's — an option's, a source's — columns; the biodiversity contributions reach the same gather as broadcast views via `get_bio_contribution`, laid on the support ONCE for all five GBF families) and multiplies the support — `weight_rows(W) @ (cell2col @ diags(coeff))` for the GBF families, the region of the column's cell (`(region2cell[layer].values == region)[cell]`) for water and renewables, the cap's own cell set read at the column's cell for regional adoption, `cell2col[cells] @ diags(on)` for the renewable ceiling (one unit row per cell); the objective (`get_obj`) and GHG are the same gather over all six blocks (`gather` takes the per-source arc inputs too; the objective's arc inputs, `EconomicInputs.flow_obj_*`, come signed for `OBJECTIVE` from `row_inputs.get_economics`: −cost under maxprofit, +cost under mincost); the JOIN families look their nodes up on the id grids — the ag-mgt link has one row per am column (X_am − X_ag ≤ 0), its ag column read off `ag_mrj2col[m, cells, j]` (an ag column with no am column gets no row: its lower bound already says X_ag ≥ 0), adoption and demand take their ag / non-ag groups off the grids, node balance finds the row of the node every column and arc lands on / leaves (`ag_mrj2col` / `nonag_rk2col`), −1 = the entry is dropped; source cap groups the arcs by their source's flat position in (lm, lu, cell) order (`np.ravel_multi_index`) and caps each at its source's `base` on the table, found through `ag_mrj2col` (every source has a column: the source map and the ub share one noise floor); the ag-mgt rows (link, adoption, demand) take the am columns off the table by `am_idx` / `j_idx` / `m`. The solver creates ONE `addMVar` over the table (`lb` / `ub` per row, the names from the fields, block by block) and reads the solution back through it. **The transition model is exact** (2026-09-08): every nonzero (lm, lu) fraction of a cell in the base year above the `ROUND_DECIMALS` noise floor is its own source (`data.ag_dvars[base_year]` read as it is; `transitions.get_base_dvar_mj_cell_map`); the former θ fold (`EXACT_REACHABILITY_MIN_FRACTION`, the fold block, the `acct_link_*` rows) is gone — a census showed it touched ≤ 0.02 % of the entries per year at RES5 (`docs/FINDINGS.md`, 20260908).
5. **Optimization**: `solvers/solver.py` runs GUROBI optimization with biodiversity and renewable energy constraints
6. **Output Generation**: `tools/write_output.py` writes results to `/output/`
   - Biodiversity outputs: GBF2/3/4/8 scores, species impacts, vegetation group restoration

## Output Structure

Results saved in `/output/<timestamp>/`:

- `DATA_REPORT/REPORT_HTML/index.html`: Interactive dashboard
- NetCDF files: Spatial outputs (xarray format)
- CSV files: Data tables
- Logs: Execution logs and metrics

## Important Conventions

### Memory Optimization: xr.dot() Pattern (CRITICAL)

**ALWAYS use `xr.dot()` instead of broadcasting for array operations:**

```python
import xarray as xr
# Load NetCDF, select the CARBON_EFFECTS_WINDOW age, and read each variable at the model cells
# (get_resfactored_average: the layer at the land-use cells at RES1, the block mean over them at RESFACTOR > 1)
with xr.open_dataset(Path(settings.INPUT_DIR) / "tCO2_ha_ep_block.nc") as ds:
    ds = ds.sel(age=settings.CARBON_EFFECTS_WINDOW)
    ds = xr.Dataset({name: self.get_resfactored_average(ds[name], f'tCO2_ha_ep_block_age{settings.CARBON_EFFECTS_WINDOW}_{name}')
                     for name in ds.data_vars})

# Calculate total sequestration with risk discounting
total_co2 = (
    (ds.EP_BLOCK_TREES_TOT_T_CO2_HA + ds.EP_BLOCK_DEBRIS_TOT_T_CO2_HA)
    * (fire_risk / 100) * (1 - settings.RISK_OF_REVERSAL)  # Aboveground with risk discount
    + ds.EP_BLOCK_SOIL_TOT_T_CO2_HA  # Belowground (no risk discount)
).values / settings.CARBON_EFFECTS_WINDOW  # Average over window
```

### Risk Discounting

- **Aboveground carbon** (Trees + Debris): Discounted by fire risk and reversal risk
- **Belowground carbon** (Soil): No risk discounting applied
- Formula: `(AG_carbon × fire_risk% × (1 - RISK_OF_REVERSAL)) + BG_carbon`

### Migration Notes

- **Old format**: HDF5 files with pandas DataFrames, separate AG/BG columns
- **New format**: NetCDF files with xarray Datasets, separate component variables
- **Advantages**: Better compression, faster subsetting, age dimension flexibility, xarray integration
- **CARBON_EFFECTS_WINDOW**: Must be one of [50, 60, 70, 80, 90] to match available data ages

## Biodiversity Module Naming Conventions

The biodiversity module follows consistent naming conventions for GBF (Global Biodiversity Framework) variables:

### Variable Naming Pattern

- **Pre-1750 baseline areas**: Use `*_pre_1750_area_*` suffix
  - Examples: `GBF3_NVIS_pre_1750_area_vr`, `GBF4_SNES_pre_1750_area_sr`, `GBF8_pre_1750_area_sr`
  - These represent baseline biodiversity area matrices before land use changes

### Function Naming Pattern

- **GBF constraint methods**: Use `_add_GBF{N}_{TYPE}_constraints()` format
  - Examples: `_add_GBF2_constraints()`, `_add_GBF3_NVIS_constraints()`, `_add_GBF4_SNES_constraints()`, `_add_GBF4_ECNES_constraints()`, `_add_GBF8_constraints()`
  - Maintain consistency between method names and GBF target types

### Data Structure Indices

- `v, r`: Vegetation group / bioregion (v) × cell (r) - used for GBF3 NVIS and IBRA data
- `s, r`: Species/community (s) × cell (r) - used for GBF4 and GBF8 data
- `r`: Cell only - used for GBF2 mask data

### Key GBF Modules

1. **GBF2**: Priority degraded areas restoration
   - Function: `get_GBF2_MASK_area(data)` returns mask × real area
2. **GBF3 NVIS / IBRA**: NVIS major vegetation group targets, or IBRA bioregion targets
   - Function: `get_GBF3_NVIS_matrices_vr(data)` returns the layers for both; `GBF3_NVIS_REGION_MODE` ('AUSTRALIA', 'NRM', or 'IBRA_REG') selects NVIS vs IBRA. There is no separate IBRA function, attribute, setting, or constraint method.
4. **GBF4**: Species and Ecological Community NES
   - SNES: `get_GBF4_SNES_matrix_sr(data)`
   - ECNES: `get_GBF4_ECNES_matrix_sr(data)`
5. **GBF8**: Species conservation
   - Function: `get_GBF8_species_matrices_sr(data, target_year)`

## Renewable Energy Module

The renewable energy module (REM) introduces solar and wind energy generation as agricultural management options, enabling optimization of land use to meet state-level renewable energy targets.

### Architecture

Renewable energy types (Utility Solar PV, Onshore Wind) are implemented as agricultural management options (`AG_MANAGEMENTS`). Each type has effects across all economics modules:

- **`quantity.py`**: `get_quantity_renewable(data, re_type, yr_idx)` — core yield calculation (MWh per cell). Yield = `MW_HA_HR × capacity% × (1 - distribution_loss%) × 8760 × REAL_AREA`
- **`revenue.py`**: `get_utility_solar_pv_effect_r_mrj()` / `get_onshore_wind_effect_r_mrj()` — agricultural revenue change + electricity revenue (quantity × state-level price)
- **`cost.py`**: `get_utility_solar_pv_effect_c_mrj()` / `get_onshore_wind_effect_c_mrj()` — O&M cost multiplier on base ag costs + operational costs from spatial layers
- **`transitions.py`**: `get_utility_solar_pv_effect_t_mrj()` / `get_onshore_wind_effect_t_mrj()` — upfront installation CAPEX (not amortized)
- **`biodiversity.py`**: `get_utility_solar_pv_effect_b_mrj()` / `get_onshore_wind_effect_b_mrj()` — biodiversity compatibility impacts from bundle data
- **`water.py`**: `get_utility_solar_pv_effect_w_mrj()` / `get_onshore_wind_effect_w_mrj()` — water requirement impacts

### Solver Constraints

`_add_renewable_energy_constraints()` in `solver.py` enforces state-level generation targets:

- Separate constraints for solar and wind per state
- Uses `renewable_solar_r` / `renewable_wind_r` yield arrays from `row_inputs.get_rows`
- Targets from `RENEWABLE_TARGETS` CSV, filtered by year and scenario
- Row-rescaled like every other policy family (`row_builder.contract`; factor per (type, state) row in `renewable_scales`)

### Data Loading (`data.py`)

- `RENEWABLE_TARGETS`: State-level generation targets (TWh → MWh) by year, scenario, and product
- `SOLAR_PRICES`: State-level solar electricity prices (AUD/MWh) by year
- `WIND_PRICES`: State-level wind electricity prices (AUD/MWh) by year
- `RENEWABLE_LAYERS`: NetCDF spatial layers with installation cost, operation cost, capacity %, and distribution loss %
- `RENEWABLE_BUNDLE_SOLAR` / `RENEWABLE_BUNDLE_WIND`: Parameters per land use (productivity, revenue, O&M multiplier, biodiversity compatibility, water requirements)
- `REGION_STATE_CODE` / `REGION_STATE_NAME2CODE`: State mapping for state-level constraint aggregation

### Input Files Required

| File | Format | Description |
|------|--------|-------------|
| `renewable_targets.csv` | CSV | Year, STATE, SCENARIO, PRODUCT, Renewable_Target_TWh |
| `renewable_price_AUD_MWh_solar.csv` | CSV | Year, State, Price_AUD_per_MWh (solar) |
| `renewable_price_AUD_MWh_wind.csv` | CSV | Year, State, Price_AUD_per_MWh (wind) |
| `renewable_energy_bundle.csv` | CSV | Year, Commodity, Lever, Productivity, Revenue, OM_Cost_Multiplier, Biodiversity_compatability, INPUT-wrt_water-required |
| `renewable_energy_layers_1D.nc` | NetCDF | Spatial layers: Cost_of_install_AUD_kw, Cost_of_operation_AUD_kw, capacity_factor_multiplier, distribution_loss_factor_multiplier |

### Compatible Land Uses

- **Utility Solar PV**: Unallocated - modified land, Beef/Sheep/Dairy - modified land, Summer/Winter cereals/legumes/oilseeds
- **Onshore Wind**: All Solar PV land uses + Hay, Cotton, Other non-cereal crops, Rice, Sugar, Vegetables

### Key Design Notes

- Both types are **non-reversible** once installed (`AG_MANAGEMENTS_REVERSIBLE = False`)
- Adoption limits enforced via existing `const_ag_man_adoption_limit` solver constraints
- State-level pricing: electricity revenue uses state-specific prices mapped via `REGION_STATE_CODE`
- Effects follow standard pattern: `base_value × (multiplier - 1)` for additive impacts
- **GHG effects return zeros**: No direct on-farm GHG impact; displacement benefits handled externally via AusTIMES energy model
- **Per-row rescaling**: each (type, state) target row carries its own factor (`renewable_scales`); the yield arrays themselves are raw
- **ACT excluded**: Australian Capital Territory skipped in state-level constraints
- **`write_renewable_economics` deleted**: Superseded by xarray injection in `write_economics` (cost/revenue/profit) and `write_renewable_production` (MWh). Old function had a broken parallel task-list call and patched DataFrames post-hoc, causing `KeyError` in `xr.stack(...).sel(layer=valid_layers)`.
- **Existing capacity injection pattern**: Patch the result xarray of `dvar × mat` (after multiplication) with `lu='Existing Capacity'` **before** `add_all` — never patch the dvar arrays or the DataFrame. `lm='dry'` carries real values; `lm='irr'` is zeros to avoid double-counting.
- **`return_cells=True`**: `get_utility_solar_pv_existing_cost_by_region` and `get_onshore_wind_existing_cost_by_region` in `cost.py` accept `return_cells=True` to return per-cell `{'opex_r': DataArray[cell], 'capex_r': DataArray[cell]}` before any regional groupby — used by `write_economics` for xarray injection.

## Vue.js Reporting System Architecture

The LUTO reporting system uses Vue.js 3 with a progressive selection pattern for data visualization.

### Naming Patterns

- **Biodiversity variables**: `*_pre_1750_area_*` for baseline matrices
- **GBF functions**: `_add_GBF{N}_{TYPE}_constraints()`, `get_GBF{N}_*()`
- **Carbon files**: `tCO2_ha_{ep,cp,hir}_{block,belt,rip}.nc`

### NetCDF Dimensions

- **Ag**: `lm[ALL,dry,irr] → lu[ALL,...] → year → cell`
- **Am**: `am[ALL,...] → lm[ALL,dry,irr] → lu[ALL,...] → year → cell`
- **NonAg**: `lu[ALL,...] → year → cell`

### Map Layer Split-File Pattern

Map layers are split into per-combo files — **not** a single nested JS object. `create_report_layers.py` calls `_write_split_by_combo()` which writes:

- `<prefix>__index.js` → `window["<prefix>__index"] = { dims: [...], tree: { dim1val: [dim2vals...], ... } }`
- `<prefix>__<safe(d1)>__<safe(d2)>….js` → `window["..."] = { 2020: {leaf}, 2025: {leaf}, ... }`

**MapService entries** use `{ indexPath, indexName, layerPrefix }` — not `{ path, name }`. Exception: `mask` GeoJSON overlays keep `{ path, name }`.

Views load on demand via `createMapLayerLoader(VIEW_NAME)` from `helpers.js`:

- `ensureComboLayer(layerPrefix, [dim1, …])` — loads the combo file, releases the previous for GC
- `selectMapData = computed(() => currentLayerData.value?.[year] ?? {})` — same expression in every view

### JSON Output Hierarchies (Chart)

Chart JSON files end at `[series array]`. See [CLAUDE_VUE_REPORTING.md](docs/CLAUDE_VUE_REPORTING.md) for the full per-module table.

**Chart JSON (Time Series)** — ends at `[series array]`:

- **Ag**: `region → lm → lu` (standard); `region → lm → source → [series(name=LU)]` (GHG)
- **Am**: `region → lm → lu → [series(name=AgMgt)]`; source removed from Am in GHG/Water
- **NonAg**: `region → [series(name=LU)]`

**`source` dimension** appears only in **Ag** for GHG (emission type) and Economics (cost/revenue type). Am no longer has a source level.

**Valid Layers Pattern** — two approaches:

- **Economics** (revenue/cost/profit/transitions): `ALL` = dvar mosaic (categorical) — load dvar, filter, concat
- **GHG / Biodiversity / Water / Production**: `ALL` = sum aggregate — `xr.concat([data.sum('dim'), data], 'dim')` before stacking

**Greyscale ramp for unselected NRMs** — biodiversity write functions for GBF3 NVIS / GBF4 SNES / GBF4 ECNES attach an `is_selected` cell coord (boolean) to the **source** xarray (e.g. `vegetation_score_vr`, `bio_snes_sr`, `bio_ecnes_sr`) so it propagates automatically through all downstream arithmetic. Always attached — all-ones in Australia mode, NRM-union mask in NRM mode. The render-side `map2base64` maps unselected non-zero cells through palette codes 151-200 (grey ramp). CSV/AUS aggregation applies `.where(is_selected_da)` on the fly (no separate masked-variant arrays). GBF2 (mask-based) and GBF8 (climate-driven) are excluded — no spatial restriction to grey out.

See [CLAUDE_OUTPUT.md](docs/CLAUDE_OUTPUT.md) for detailed examples.

### Vue.js Progressive Selection Hierarchies

- **Standard Full**: Category → AgMgt → Water → Landuse
- **Biodiversity**: Metric → Category → AgMgt → Water → (Species) → Landuse
- **NonAg Simplified**: Category → Landuse
- **DVAR Simplified**: Category → Landuse/AgMgt → Year
- **Economics Extended**: Category → MapType → (AgMgt) → Water → (Source) → Landuse

## Getting Started

1. **New to the project?** Start with [CLAUDE_SETUP.md](docs/CLAUDE_SETUP.md) for environment setup
2. **Working on core model logic?** See [CLAUDE_ARCHITECTURE.md](docs/CLAUDE_ARCHITECTURE.md)
3. **Working on output generation?** See [CLAUDE_OUTPUT.md](docs/CLAUDE_OUTPUT.md)
4. **Working on the reporting UI?** See [CLAUDE_VUE_REPORTING.md](docs/CLAUDE_VUE_REPORTING.md)

**Remember**: Only read the documentation file relevant to your current task to minimize memory usage!

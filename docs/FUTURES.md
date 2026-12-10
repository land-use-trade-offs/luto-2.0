# LUTO2 Futures Log

A running record of to-do items and improvement plans. `FINDINGS.md` records what has been found; this file records what we intend to do.
Entries are in **descending date order** (newest first). Each entry stands on its own.

---

## 20261207 — take pandas out of the economics and the write, step by step

### TL;DR

The economics modules build every coefficient as a pandas DataFrame (cell x (lu, lm, source) columns) and reduce it
with `pd.concat`, `.T` and `groupby(...).sum()`. Each of those copies the whole table: at RES1 the ag cost table is
~10 GB, and `get_cost_matrices` held its two land managements, their concat and its transpose at once (+27 GB). The
first step is done (sparse write branch, 2026-12-07): `get_rev_matrices` / `get_cost_matrices` sum each (lm, lu)'s
sources in numpy, one land management at a time, straight into the (m, r, j) array. Jinzhu accepts the float noise
this brings (~1e-9: pandas' groupby sums with Kahan compensation, numpy does not). To do, one function at a time,
each with a RES1 check against the pandas version (difference, time, peak memory):

1. the other `groupby` / `concat` reductions of the economics modules: `ghg.get_ghg_matrices`,
   `non_agricultural/ghg.py`, `water.py`, the remaining `pd.concat` in `revenue.py` / `cost.py`;
2. the per-land-use builders (`get_rev`, `get_cost`, `get_ghg`, ...) returning arrays with their source labels beside
   them, in place of DataFrames, so no reader needs pandas to slice them;
3. the write: `write_output.py` (~240 pandas uses) — tables become pandas only at `save_csv`;
4. `data.py` last: its inputs are read with pandas (CSV / HDF), which stays at the read line.

### Rules

- A change that moves numbers by float noise only is accepted; state the measured size in the commit.
- Readability first: a numpy loop over labelled columns is fine where it is clearer than a vectorised trick.

---

## 20261207 — what to take from Biarri's 2023 column generation: price the grouped solution, then split only where it pays

### TL;DR

Cell grouping (`CELL_GROUPING`, `solvers/aggregate.py`) solves once on blobs and keeps the answer: feasible for the full
model, but how much objective it gives up is not known for any year. Biarri's 2023 solver (branch
`origin/column_generation`, `luto/solvers/solve_column_generation.py`, written for LUTO 2.0.1) closed that gap by
iterating: solve on clusters, price every cell with the duals, split the clusters whose cells want out, solve again.
Its code cannot be reused: the cluster logic is written into each of the three constraint families LUTO had then.
Its idea can, as one layer outside `aggregate.py`, because the model is now one table. To do, in this order:

1. **The bound (measure first).** After a grouped solve, one sparse product gives an upper bound on what the grouping
   lost. Compute it for solved grouped years before deciding anything else.
2. **Targeted splits.** Split only the blobs holding columns that want to leave the blob's shared share.
3. **Coarse first.** A looser `CELL_GROUPING_TOLERANCE`, refined by 1 and 2 until the bound is under a set gap.

### What Biarri's solver did (2023, LUTO 2.0.1: land, demand and water rows; no non-ag, ag management, arcs, GHG or GBF)

- Initial clusters: cells with the same set of allowed dry / irrigated land uses (so every cluster stays feasible),
  cut by cell index into chunks of at most `CLUSTER_SIZE` = 1,000 cells. Cells were not grouped by how alike their
  coefficients are.
- Each round: solve the cluster LP; read the duals of the land, demand and water rows; compute every cell's reduced
  cost (`_get_reduced_costs_of_cells`); split the clusters holding a cell with a reduced cost beyond 1e-6
  (`_make_new_clusters_from_reduced_costs`, also by land use: `_split_cluster_based_on_land_use`); stop when no cell
  prices out or the objective stalls for 20 rounds; dissolve the remaining small clusters at the end.
- So it converged towards the full model's optimum, at the price of one full solve per round (single-threaded,
  NumericFocus 3).
- Its sister branch `origin/Clustering` (2023-10) hashed per-cell inputs and solved one representative cell per
  cluster: wrong when cell areas differ (see the 20261102 entry 'cell clustering').

### Why it could not be maintained, and why the idea now costs little

- Every constraint family had its own cluster version (limits recomputed per cluster, `cells_to_data_group`, ...):
  1,200 lines for three families. Each family added since (non-ag, ag management, arcs, GHG, GBF2–8, renewables) would
  have needed one more. The branch stopped at 2.0.1.
- Now the model is one column table, one row table and one CSR matrix. Grouping is two maps outside the families
  (`row_matrix_grouped = row_map @ row_matrix @ col_map`, `x = col_map @ x_grouped`), and pricing a column is one
  product over the full tables. A new family needs nothing here.

### 1. The bound

For maxprofit (max cᵀx, rows Ax ≤ / = / ≥ b, lb ≤ x ≤ ub) and any duals π of the right signs on the FULL rows
(≥ 0 for ≤ rows, ≤ 0 for ≥ rows, free for = rows; mincost mirrors this), with x̄ = `col_map @ x_grouped`:

```
d        = c − Aᵀπ                                   (one sparse product over the full tables)
z_full  ≤ πᵀb + Σᵢ max(dᵢ·lbᵢ, dᵢ·ubᵢ)              (Lagrangian bound, no other assumption)
loss    ≤ that bound − cᵀx̄
```

- `c`, `A`, `b`, `lb`, `ub` are the full model's (`obj`, `row_matrix` with its row `scale`, `rows['rhs']`, the column
  table), as built before grouping; `x̄` is what `post_solve` already receives.
- **The open design point: duals of the per-cell rows.** A wide row (demand, GHG, water, GBF, renewables) stays one
  row after grouping, so its π carries over. A per-cell row (`PER_CELL_FAMILIES`: node balance, source cap, ...) was
  joined with the same-reading rows of its blob (`row_map` holds 1 / the number of rows joined), so only the joined
  row has a dual. The natural spread is `π_full = row_mapᵀ π_grouped` (each joined row gets π / k); it reproduces the
  grouped model's own reduced costs on the grouped columns. Any sign-feasible π gives a valid bound; a better spread
  gives a tighter one (Zipkin chooses it per cluster by a small LP). Decide this first, then measure how tight the
  bound is.
- Use the duals of a solve that ended with crossover (grouping requires it): a vertex's duals. The model is highly
  degenerate, so another vertex gives another bound; the bound stays valid.
- Cheap enough to run every year and write beside `grouping_<year>.csv` (the bound, and the loss per blob).

### 2. Targeted splits

- A column with dᵢ > 0 below its ub (or dᵢ < 0 above its lb) wants to leave its blob's shared share. Split such a
  blob into the cells that want out and the rest (by the sign of d, as Biarri split by reduced cost), regroup, solve.
- Barrier has no warm start, so every round is a full grouped solve: split only the blobs whose share of the bound
  is large, and stop when the bound falls under the target (e.g. 0.1 % of the objective), not after a fixed number of
  rounds.

### 3. Coarse first

- Today one `CELL_GROUPING_TOLERANCE` is chosen up front and trusted. With 1 and 2, start looser (a smaller model,
  a faster solve) and refine only where the bound says the grouping costs objective: precision with a guarantee
  instead of a guess.

### Questions it would answer that cannot be answered now

- How much a year's grouping loses. Only scattered comparisons exist (measured 2026-12-06 on Paper 2 RES1 models, not
  yet a FINDINGS entry): putting each column's lb in the grouping key (`84fe87a1`) raised the objective by +0.08 % to
  +1.84 % in five years.
- Which of two groupings of the same year is closer to the optimum when a GHG-binding year's objective depends on the
  grouping (same measurements: SSP585 2045, two groupings of one full model at −77.8k and −114k).

### Not to take

Per-family cluster code; chunking cells by index; a fixed cluster-size cap; single-threaded solves; a stopping rule
by objective stall.

### Relation to other entries

- 20261102 'cell clustering': the grouping design; its 'Error measurement' section names the Zipkin bound and
  adaptive refinement. This entry makes them concrete for the grouping as built (`aggregate.py`, `row_map`,
  `PER_CELL_FAMILIES`).

---

## 20261130 — a fractional base state for 2020-21, from the 250 m national land-use map

### TL;DR

The 2020-21 base map gives each 1 km cell one land use, although its source (NLUM v7.1) is at 250 m and a cell holds
16 to 20 pixels. To do, after the 2020-21 base is complete and tested: keep each cell's shares from the 250 m map as
the starting state, instead of forcing one land use per cell.

### How it is now

- `nlum_map.py` puts every 250 m pixel into its 1 km cell, then hands whole cells to classes within each SA2 so that
  each class keeps its area. A cell's minority classes are moved to other cells.
- The solver already works on shares: at `RESFACTOR > 1` a model cell is a block of cells and its base state is a set
  of shares, each its own source. A fractional start at RES1 is the same design one level down.

### The case, measured on the 2020-21 raster (seven groups of classes)

- 73.7 % of cells are a single group; 24.2 % hold two or more.
- 48.3 of 768.3 Mha (6.3 %) is not its cell's largest group: the area a one-class map must move elsewhere.
- The rangelands are pure (native grazing 3 %, unallocated natural 5 % in a minority position). The farming zone is
  not: cereals 12 %, modified pasture 14 %, the other crops 45 %.
- 10.3 % of cells are partly inside and partly outside the model.
- Counted by the 28 land uses the cells are more mixed than by these seven groups.

### What it takes

1. The build chain after the map (livestock typing, eligibility, emission factors, the HIR layers) assumes one land
   use per cell; each needs a share-based form. Livestock type and irrigation become shares too.
2. In LUTO, the readers of the map as one code per cell (the Destocked rule, the report maps, the masks built from
   `LUMAP`); coarse runs already use an approximation there.
3. Model size: about 1.35 groups per cell on average, so at least a third more land-use columns at RES1, all in the
   farming zone; and fewer cells alike for cell grouping.
4. Try it on one region first, for the effect on model size and results.

---

## 20261130 — the report shows the existing HIR projects beside the model's new HIR

### TL;DR

With `HIR_EXISTING_PROJECTS` on, the registered HIR projects take room from the model's new HIR but appear nowhere in
the report. To do (Jinzhu): an "Existing projects" item in the report, built the way existing renewable capacity is.

### How it is now

- The registered projects (carbon credit register, to FY2024) are a layer of their own, `Data.HIR_EXISTING_SHARE`
  ({option: (lm, cell) share of the cell}). They are never part of the solution: `col_builder.am_space` lowers the
  upper bound of HIR - Beef and HIR - Sheep on a cell to the land use's share less the projects' share.
- The model's HIR is therefore always new regeneration, and the report shows only that.
- The layer is one fixed area in every year: every project to FY2024 is taken as already there in 2021 (613,266 ha on
  beef natural land and 989,862 ha on sheep natural land at RES5).

### To do

1. Follow the renewable pattern (`Existing Capacity`): patch the result array of dvar x matrix with an
   `Existing projects` entry before `add_all`; never patch the dvar arrays or the DataFrame.
2. Area first: the existing area per option, the same in every year.
3. Carbon, if shown, is labelled as already inside the exogenous LULUCF series and is not added to the model's total.
4. Only the project area on beef and sheep natural land can be shown this way (1.60 of the 6.66 Mha mapped); the rest
   is on land where the model has no HIR.

---

## 20261127 — the AusTIMES demand multipliers are not carried to the 2020-21 base

### TL;DR

The demand of sugar, winter cereals and winter oilseeds is multiplied by a pathway from the AusTIMES energy model
(`APPLY_DEMAND_MULTIPLIERS`, default True). We do not want this on the 2020-21 base. For now a 2020-21 run sets
`APPLY_DEMAND_MULTIPLIERS = False` and a 2010 run keeps the default; when the base year is flipped to 2020-21 the
switch and its code are deleted.

### How it is now

- `luto/data.py` reads `input/AusTIMES_demand_multiplier.xlsx` (sheet `1.8C Demand` or `1.5C Demand`, chosen by
  `GHG_EMISSIONS_LIMITS` through `GHG_TARGETS_DICT`) and multiplies `DEMAND_C` by it.
- Three commodities are touched: sugar, winter cereals (the workbook's sorghum column) and winter oilseeds (canola).
  The workbook's cottonseed column is dropped.
- The multipliers are 1 up to 2025 and rise after: on 'low', sugar 1.21 in 2035 and 1.34 in 2050, winter cereals 1.23
  and winter oilseeds 1.48 in 2050; on 'high', sugar 1.78 in 2040.
- They are most of sugar's growth. On the 2020-21 base with demand re-anchored (RES5), sugar demand is 31.0 Mt in 2021
  and, in 2050, 43.2 Mt with the 'low' multiplier against 32.2 Mt without it.

### To do

1. Now: every 2020-21 run sets `APPLY_DEMAND_MULTIPLIERS = False` (listed with the other 2020-21 settings in the
   docstring of `YR_CAL_BASE` in `luto/settings.py`).
2. At the flip to the 2020-21 base: delete `APPLY_DEMAND_MULTIPLIERS`, the workbook read and the multiplier block in
   `luto/data.py`. Keep `GHG_TARGETS_DICT`: the carbon price (`CARBON_PRICES_FIELD = 'AS_GHG'`) still reads it.
3. With the demand file that starts in 2020 (entry 20261126): the working assumption is that it needs no such
   multiplier. To confirm with Michalis: the multipliers stand for the extra crop demand of the energy pathway
   (AusTIMES), so they are needed only if the new demand model leaves that demand out and we still want it.

### Noted, not changed

Sorghum is a summer cereal, but its multiplier is laid on winter cereals. It stays as it is on the 2010 base.

---

## 20261126 — the biodiversity benefit of HIR: a recovery trend instead of all at once

### TL;DR

A cell under HIR (human-induced regeneration) counts its whole biodiversity gain from the year it is adopted. Real
vegetation recovers over decades. We may want the gain to follow a recovery trend. Not planned: it needs a record of
the year each cell entered HIR, a mechanism we do not want to build because of its complexity.

### How it is now

- **Biodiversity** (`economics/agricultural/biodiversity.py`, `get_beef_hir_effect_b_mrj` / `get_sheep_hir_effect_b_mrj`):
  the gain is the score of unallocated natural land times the degradation gap of the grazing land use, less the
  ceiling gap (`1 - HIR_CEILING_PERCENTAGE`). It has no time in it: the same amount in the year of adoption and in
  every year after.
- **Carbon** is different: a flat amount every year (the natural-land stock over `CARBON_EFFECTS_WINDOW`, or the
  regional credit rate when the rate layer is on). So the two benefits of one option run on different clocks.
- The plantings count their biodiversity the same way (all at once), so this is the model's convention, not HIR's alone.

### Why it is not simple

A recovery trend makes a cell's benefit depend on how long it has been under HIR. The model solves each year from the
state of the year before and keeps no adoption year per cell. Carrying one means an age for every (cell, option), kept
through partial adoption (a cell that is 30 % HIR in 2030 and 50 % in 2035 holds two ages) and through cell grouping.
That is the complexity we want to avoid.

### Cheaper routes to weigh first

- A single discount on the gain (the share of full recovery reached on average over the planning horizon): no record
  needed, the benefit stays one number per cell.
- A gain that depends on the target year only (recovery counted from a fixed start year for all HIR): no per-cell
  record, but it treats land adopted late as if adopted early.

### To check alongside

The ceiling gap is subtracted as a plain number (0.2) from a term in score units, where the carbon formula multiplies
it by the cell's stock. On a cell with a low score the gain can be negative. Not measured yet; decide whether it is
intended.

---

## 20261126 — a demand file that starts in 2020: work with Michalis on his 2020-onward demand model

### TL;DR

`demand_projections.nc` is built on the 2010 base. On the 2020-21 inputs its 2021 level does not match what the
base-year map produces, so a 2020-21 run needs `DEMAND_REANCHOR_TO_BASE_YEAR = True`, a temporary switch that scales
each commodity's path by base-year production / the file's base-year demand. A demand file that starts in 2020
removes the switch: work with Michalis to use his 2020-onward demand model. Measured effect of the mismatch:
`docs/FINDINGS.md`, 20261126.

### Why

- Measured at RES5 on the 2020-21 base (2026-11-26): production / demand in 2021 runs from 0.32 (sheep live export)
  to 2.50 (summer legumes); 16 of the 26 on-land commodities are below 1 (dairy 0.72, sugar 0.61, rice 0.55).
- With the switch on, demand is whatever the base-year inputs produce. An error in a yield or livestock map no
  longer shows as a gap between production and demand; it lowers or raises demand instead.
- Demand then depends on the run's settings (`RESFACTOR`, `STUBBLE_GRAZING`, the yield settings), so two runs that
  differ in them do not face the same demand.
- Off-land commodities stay on the file's path, so on-land and off-land demand stand on different bases.

### With Michalis

- His update of 2026-07-20 was not adopted: under `IMPORT_TREND = 'Trend'` imports exceed domestic use plus exports
  for several commodities and demand goes negative (sheep meat −9.3 Mt in 2050 in the default scenario). Settle this
  first.
- Compare his 2020 and 2021 levels with the production of the 2020-21 map, commodity by commodity; each gap that
  remains is either his or an input of ours to correct (sugar and rice first).

### To state when it is done

The base year of the new file, its build script in `input/Nick_build/scripts/` with a `provenance.csv`, the remaining
production / demand ratios at the base year (each explained), the removal of `DEMAND_REANCHOR_TO_BASE_YEAR` and of
its block in `Data`, and a comparability note.

---

## 20261125 — rebuild the climate change impact multipliers from GAEZ v5

### TL;DR

The yield climate-impact files (`climate_change_impacts_<rcp>_CO2_FERT_<ON|OFF>.nc`) are to be recalculated from
GAEZ v5 (`N:\Data-Master\GAEZv5`), by Jinzhu. The files in use come from GAEZ v4 and hold a value only where the
2010-11 land-use map made one relevant.

### Why

- The 2020-21 base puts land uses on cells where the GAEZ v4 file has no value. The 2020-21 input build closes the
  gaps by borrowing: a cell without a value takes its SA2's, failing that its state's, failing that the national one
  (`cci_fill.py`). For dry Beef on modified land that is 2.6 of 6.6 million cells in the worst year. A rebuild from
  the source grids gives every cell its own value and makes the fill unnecessary.
- The multipliers are relative to 2010. A rebuild can write them relative to the model's base year, so `Data` reads
  them as they are and does no re-anchoring at load.
- GAEZ v4 has no RCP 7.0 (SSP '370' reads 'rcp6p0'); check what GAEZ v5 offers.

### To state when it is done

Dense files (no NaN on land a land use may occupy), the base year the multipliers are relative to, the build script
in `input/Nick_build/scripts/` with its `provenance.csv`, and a comparability note: runs before and after differ in
yield.

---

## 20261124 — clear small shares every year, and make irreversibility hold only above the floor

### TL;DR

Every share a solved year leaves in a cell becomes the next year's source: its own transition arcs, a node-balance row
whose constant is that share, and, for an irreversible land use, a lower bound carried on for good. Small shares pile
up year on year (distinct cell-grouping keys in a RES1 annual run: 37 k in 2024, 43 k in 2026, 49 k in 2027), and from
2027 cuOpt's barrier needed 5–10x the iterations it needed before (1,600–3,000 against 210–355). The tool exists:
`settings.SOLUTION_SHARE_FLOOR` (`post_solve.clear_specks`) clears every ag / non-ag share at or below the floor before
the solution is stored and adds it to the cell's largest share of the same kind. It is off (`None`); its comment
recommends `1e-4`, for barrier runs without crossover. The plan is to use it at **0.01** and to amend the
irreversibility rule to match.

### The amended rule

An irreversible land use (the non-ag land uses with `NON_AG_LAND_USES_REVERSIBLE` False; HIR, Utility Solar PV, Onshore
Wind in `AG_MANAGEMENTS_REVERSIBLE`) cannot be removed once its share of a cell is **above** `SOLUTION_SHARE_FLOOR`; a
share at or below it is cleared like any other. The code already behaves this way when the floor is set — the
irreversibility bounds are read from the stored, cleared solution — so the change is to the rule as written (settings
comments, docs). Irreversibility then protects decisions, not the slivers a vertex or numerical dust leaves.

### To decide and to state when it is adopted

- [ ] Test first (Gurobi only, so the effect is the model's size, not one engine's): the same scenario twice, floor
      `None` against `0.01`; compare per-year solve time, model size (rows, columns, nonzeros) and the results
      (objective, production, GHG, GBF scores) year by year.
- [ ] Carbon continuity: a cleared planting's sequestration stops the next year; no emission or transition cost is
      charged for its removal. Small at 1 % of a cell, but an accounting break to state in the report.
- [ ] 1 % of a cell is a different area at each resolution (about 1 ha at RES1, about 25 ha at RES5). A floor in
      hectares would be resolution-free.
- [ ] A floor changes results: runs with it are not comparable with runs without it.
- [ ] Considered and dropped: "at most three land uses per cell" (a cardinality rule needs a binary per (cell, land
      use) — a MIP with hundreds of millions of binaries at RES1).

---

## 20261123 — the two GHG rows (agriculture, net LULUCF): review before talking with Nick

### TL;DR

The GHG constraint was split into an agriculture row and a net LULUCF row (`cdc90a0d`, PR #229, merged 2026-10-22;
before it, one net row over ag + non-ag + ag-mgt + transitions, as in the 2010-base code Xinhao's runs use). A first
read of the code (2026-11-23) found the split's algebra sound — every sub-term sits on exactly one row and the two rows
sum to the old net row — but three accounting questions, and a default under which **neither row ever binds**. Several
parts also break the design rules of `docs/COLLABORATION.md`. Nothing has been changed. To go through, then decide
with Nick.

### 1. Decide first: what the GHG target is meant to do

The rows hold LUTO to the DCCEEW 2025 projection: agriculture ≤ the AG series (about 75 Mt, flat from 2040), net
LULUCF ≤ the projection ("modelled" part 0). In the default RES1 run of 2026-11-18 (2020 → 2050, 5-year steps,
current code) the slack of each row was:

| Year | AG row: LUTO vs series | slack | LULUCF row: LUTO vs series | slack |
|---|---|---|---|---|
| 2025 | 72.8 vs 75.2 Mt | 2.4 Mt | −114.8 vs −51.4 Mt | 63 Mt |
| 2030 | 69.3 vs 75.3 Mt | 6.0 Mt | −126.5 vs −46.3 Mt | 80 Mt |
| 2035 | 66.2 vs 75.7 Mt | 9.5 Mt | −140.5 vs −44.2 Mt | 96 Mt |
| 2040 | 63.9 vs 75.9 Mt | 12.0 Mt | −159.0 vs −47.3 Mt | 112 Mt |

At the carbon price in the objective LUTO already does better than the projection, so the GHG policy has no effect in
the default settings. (The old net row in the 2010-base code binds hard: 73.9 → 47.5 Mt from 2020 to 2021, shadow price
89.5 AUD/t.)

- [ ] Is "no worse than the projection" the intended target, or should it be a reduction pathway?
- [ ] Two rows or one net row? Two rows forbid trading agriculture emissions against LULUCF removals (more cattle paid
      for by more plantings); one net row allows it. A policy choice, not a solver need.
- [ ] Is the cumulative LULUCF budget (`budget.csv`, loaded as `Data.GHG_LULUCF_BUDGET`) meant to be imposed? It is
      read and never used.

### 2. Accounting questions

- [ ] **Double count from the 2010 base year.** In 2020, a reference year, LUTO's LULUCF row is −93.6 Mt against the
      inventory's −60.3 Mt: 33 Mt lower before any target applies. The exogenous series (`LULUCF_EXO`) reflects what
      actually happened, and LUTO's own plantings and regrowth since 2010 are added on top of it as additional. Check
      what EXO contains; the move of the base year to 2021 should shrink this.
- [ ] **Scope of the AG row.** It holds energy and lifecycle emissions NIR sector 3 does not (Precision Agriculture,
      AgTech EI, irrigated pasture energy, the off-land on-farm energy CO2). Nick's comment in
      `economics/agricultural/ghg.py` calls them scope-1 leaks to be moved out. Size them, then decide.
- [ ] **BECCS** is off both inventories but sits on the LULUCF row (off by default).
- [ ] **Savanna burning on LULUCF**: the comment says NIR 2024 reports savanna fire under 4(IV), 3.E being IE. Check
      against the NIR.
- [ ] **AG benchmark tolerance** is ±14.3 Mt (about 20 % of the series): too wide to tell a calibration error.
- [ ] **HIR baseline** (existing projects): LUTO's HIR counts only above the existing projects' regrowth and destocking,
      while those projects are not in LUTO's base-year state. If LUTO does not adopt HIR on those cells, the rows ask
      for the same amount from elsewhere. Would putting the projects in the base-year state be cleaner?
- [ ] Not yet read: the build script `input/Nick_build/scripts/ghg_targets.py` and the NIR category mapping
      (`scope_matrix.csv`).

### 3. Design-rule breaks (`docs/COLLABORATION.md`)

- [ ] **Rule 2, `Data` only reads.** `Data.load_ghg_targets` (`luto/data.py`) selects the plantings-baseline row by
      matching "(LEAN)" in a status text, takes the anchor year out of a free-text field with a regex, and computes
      rate × (year − anchor). The build script should write it as a yearly series file; `Data` should only read it.
- [ ] **Rule 5, fail loudly.**
  - `series_agriculture_exogenous.csv` missing → 0 for every year.
  - The AG tolerance is NaN in years without one.
  - The off-land energy part is found by the substring "energy" in `Emission Type` (`row_inputs.get_row_inputs`); the
    input file should carry the scope as a column.
- [ ] **Rule 5, one quantity in one place.** The rows' left-hand side is computed three times: the row coefficients
      (`row_builder.get_ghg_coeffs`), the GHG total in `simulation.store_solution`, and `simulation.get_ghg_split`,
      which calls the economics functions again and splits term 1 by subtraction a second time (as
      `get_ghg_matrices_parts` does). The constants on the right-hand side (EXO, the two baselines) are written in
      `get_ghg_rhs` and again in `get_ghg_split`. They agree today; a change in one will not show in the other.
- [ ] **One family, one `get_*` (the row_builder rule).** Today one `get_ghg` builds both rows, their coefficients and
      right-hand sides computed together as `{'AG': ..., 'LULUCF': ...}` dicts (`get_ghg_coeffs`, `get_ghg_rhs`), and
      the single net row of Xinhao's Paper 2 runs is a branch inside it (`GHG_NET_ROW`). Jinzhu's alternative: one
      self-contained function per row — `get_ghg_ag`, `get_ghg_lulucf` (and `get_ghg_net`), each reading its own
      target and building its own row — and the year's GHG report read off the rows themselves (each row's
      coefficients · x plus its constants), so that `simulation.get_ghg_split` (Nick's, `cdc90a0d`) no longer computes
      the left-hand side and the constants a second time.
- [ ] **Unused input**: `Data.GHG_LULUCF_BUDGET` (above).
- [ ] Smaller:
  - `get_ghg_rhs` writes the LULUCF right-hand side as (MOD + EXO) − EXO.
  - The HIR baseline indexes by position (`[:, :, 0]`, `ha_mj[fy][m, j]`).
  - `GHG_EMISSIONS_LIMITS` 'low' / 'high' no longer choose the targets, only the AusTIMES demand pathway and the carbon
    price, so the name misleads.

### What is right and should stay

- The sub-term → row tables sit beside the functions that make the sub-terms (`AG_MAN_GHG_SUBTERMS`,
  `NON_AG_GHG_SUBTERMS`), keyed by name; a name that does not match raises.
- The rows are added only in years whose role is BINDING (from 2025); `GHG_BENCHMARK_ROWS` is checked loudly.
- The series files are checked on reading: years aligned, no blanks, the roles of the series agree.

### For the solver (GPU pipeline)

The LULUCF row is what the GPU barrier fails on, even where it does not bind (a 2025 RES1 model: optimal without it,
numerical error with it); the AG row can stay in the matrix. While neither row binds, a solve without the LULUCF row
followed by a check that it holds is enough. A price search on it is needed only once the target binds.

---

## 20261120 — transition matrices: store "not allowed" without NaN

### TL;DR

`docs/COLLABORATION.md` (rules 2 and 5) now says no input file may hold NaN and LUTO never fills NaN. The transition matrices are the written exception: they use NaN to mean "this land-use change is not allowed". Re-encode that so they can follow the rule too.

### Today

| File | Shape | NaN |
|---|---|---|
| `ag_tmatrix.npy` | 28 × 28 (from, to ag land use) | 103 |
| `ag_to_destock_tmatrix.npy` | 28 | 25 |
| `ag_to_ep_tmatrix.npy` | 28 | 4 |
| `ep_to_ag_tmatrix.npy` | 28 | 1 |

`transition_cost_clearing_forest.npz` holds no NaN. The NaN is read as "no arc" (`T_MAT`: `~np.isnan`) and in the `t_ij` / `t_*_j` readers (`agricultural/transitions.py`, `non_agricultural/transitions.py`). Filling it with 0 would make the forbidden changes allowed and free, silently.

### What to do

1. In `dataprep.py`, write each matrix as two files: the cost with 0 where not allowed, and a yes/no file of the allowed changes.
2. Read the allowed mask wherever `np.isnan` of a transition matrix is read today; the cost is then read with no NaN.
3. Check that the arcs and transition costs of one solve step are identical before and after, then drop the exception from `COLLABORATION.md` and the "NaN in a transition matrix" line from `CLAUDE.md`.

---

## 20261119 — inputs: no NaN upstream of dataprep; the exclusion mask alone says where a land use is on

### TL;DR

Every input layer is to be dense over all 6,956,407 land cells, with no NaN, even on cells where its land use is not valid. Whether a land use is on or off in a cell is decided by the exclusion mask (`x_mrj`, read into `Data.EXCLUDE`) and by nothing else. With that, reading a coarse block's inputs at its centre cell always finds a value, and the special handling in `Data` goes away.

### Why

Today an input is filled only where its land use occurs: irrigated pear yield has a value on 6,224 of the 6,956,407 cells and NaN elsewhere. Two things then say "off": the mask, and NaN in the data. At `RESFACTOR > 1` they disagree.

| Step | What happens |
|---|---|
| 1 | A block is on for a land use when any of its full-resolution cells is on (the mask is aggregated over the block) |
| 2 | The block's inputs are read at its centre cell |
| 3 | If the centre cell is off, its inputs are NaN: the block is on with no data (the NaN issue) |
| 4 | Dropping or zeroing that entry discards the land use the block really holds (the dropping issue) |

Measured at RES5 on 2026-11-19 with plain centre picking: 14,555 of 1,441,891 eligible entries had no data; they held 68,500 ha of base-year land, 2-11 % of the area of the small horticultural land uses (pears 10.9 %, apples 6.1 %).

### What to do

1. **Upstream of `dataprep.py`:** each layer is delivered dense. A cell without a value of its own takes the value of the nearest cell that has one (`scipy.ndimage.distance_transform_edt(..., return_indices=True)` on the 2D grid: about 1 s per layer on the 3,364 x 4,071 grid).
2. **Before that fill:** check that every cell where the land use is on already has a real value, and stop if one does not. After the fill a missing value can no longer be seen, so this is the only place the check can run.
3. **`dataprep.py`:** refuse any input that contains NaN.
4. **`Data`:** nothing to remove any more: the NaN guards (`check_eligible_nan` with its `RESFACTOR > 1` not-allowed branch, `check_ag_man_nan`, `raise_nan_report`) were removed on 2026-11-19; no NaN in an input is a rule of data processing, not a check in LUTO. The coarse reader `Data.get_resfactored_average` (`Data.block_mean`: the mean over a block's land-use cells that have a value, cached in `input/_cache`) keeps working on dense inputs: the mean then runs over every land-use cell of the block, so decide at that point whether a land use's values on cells where it is off should count in its block mean. Which inputs hold NaN today (2026-11-19 survey): `AGEC_CROPS` / `AGGHG_CROPS` (87 % of land-use cells, NaN wherever the crop does not occur), `CLIMATE_CHANGE_IMPACT` (82 %, every climate file), `cell_BECCS.nc` (92 %), `AGEC_LVSTK`, `FEED_REQ`, `WATER_DELIVERY_PRICE` (0.11 %); every other input is NaN-free.
5. **Readers:** remove the `fillna(0)` / `np.nan_to_num` calls on these inputs once the files are dense; each one is then dead code. LUTO then breaks fast on a NaN input (Gurobi rejects a NaN coefficient); there is no NaN guard in `Data` any more (`check_eligible_nan`, `check_ag_man_nan`, `raise_nan_report` removed 2026-11-19). The calls, as of 2026-11-19:
   - `luto/data.py`: `FEED_REQ`, `LVSTK_K`, `STUBBLE_DSE_HA` (two), `WREQ_DRY_RJ` / `WREQ_IRR_RJ`, `WATER_LICENCE_PRICE`, `WATER_DELIVERY_PRICE`
   - `luto/economics/agricultural/`: `quantity.py` (climate multiplier filled with 1, stubble quantity, `q_rp`), `cost.py` (stubble cost, `cost.fillna`), `revenue.py` (two), `ghg.py` (stubble, `g_rj`, the four `AGGHG_CROPS` reads), `water.py` (stubble drinking water)
   - `luto/economics/non_agricultural/`: BECCS in `cost.py`, `revenue.py` (two), `ghg.py` (two); in `transitions.py` the two water licence costs (water requirement x licence price: an input, not a transition matrix)
   - `luto/solvers/row_inputs.py`: the three objective arrays (`ag_obj_mrj`, `non_ag_obj_rk`, `ag_man_objs`)

   They stay: NaN in a transition matrix means "transition not allowed" (`agricultural/transitions.py` `t_ij`, every `t_j` / `t_*_j` and `base_ep_to_ag_t` in `non_agricultural/transitions.py`); `solvers/rowgen.py` fills computed values (a shortfall, the duals not read), not inputs; `tools/ag_mgt_caps.py` parses blanks in a source spreadsheet (data building).

### Open points

- An inventory of which input files contain NaN today, and how many cells each, has not been made.
- `T_MAT` uses NaN to mean "this transition is not allowed". It is a land-use by land-use table, not a spatial layer; decide whether the rule covers it.
- Dense files take more disk; a nearest-value fill is piecewise constant and should compress well. Not measured.
- The inputs must be regenerated and copied to every machine that runs the model; runs on the old and the new files are comparable at RES1 (no cell that is on changes) but not at `RESFACTOR > 1`.
- Natural moment: the rebuild of the inputs for the 2021 base year.

---

## 20261119 — stubble grazing: the effective stubble rate comes from the input file, not from a function in `Data`

### Status (20261120)

Steps 2 and the scope-1 open point are done: `get_stubble_effective_rate` and `STUBBLE_SHEEP_AGEC_FIELDS` are gone from `luto/data.py`, which now reads the stubble file and block-averages it, nothing else (a TODO there points here). The rule lives in `input/Nick_build/scripts/stubble_dse.py`, which applies it to the raw rate at full resolution and checks every sheep emission source (on the current inputs exactly the same cells as the scope-1 sources only). Waiting on: Nick's raw stubble rate, to run the script on (step 1); until then `STUBBLE_DSE_FILE` must stay `None`, because a raw file read directly would skip the rule.

### TL;DR

`Data.get_stubble_effective_rate` (`luto/data.py`) rewrites the stubble carrying rate after it is read: the rate is set to 0 on every cell that lacks the sheep per-head data the stubble code needs. That rule is a property of the input and should be applied when the input file is built, so `Data` only reads it. Remove the function and feed the finished rate in.

### What the function does today

It runs once, where `STUBBLE_DSE_HA` is loaded, and only when `settings.STUBBLE_DSE_FILE` is set (default `None`: the feature is off and no stubble file is in `input/`).

| Step | Detail |
|---|---|
| Reads | the stubble rate (DSE per ha, per cell); the sheep fields of `AGEC_LVSTK` listed in `STUBBLE_SHEEP_AGEC_FIELDS`; the sheep sources of `AGGHG_LVSTK` (scope 1 only when `USE_GHG_SCOPE_1`); `water_delivery_price.nc`, read a second time before its NaN fill |
| Rule | a cell missing any of those values gets rate 0: no stubble sheep there, for quantity, revenue, cost, GHG and water alike |
| Keeps | a NaN rate stays NaN (the NaN guard that reported it was removed on 2026-11-19; the fill to 0 follows) |

Why it exists: the five stubble consumers each read different sheep fields and each turn their own NaN into 0. Without one shared rule, a cell with sheep quantities but no water price would produce stubble meat at no water cost.

### What to do

1. Apply the rule where the stubble file is built (the livestock allocation tooling, outside `luto/`), so the file already holds 0 on cells without sheep data. The author of that tooling has stated that its next regeneration does this.
2. In `Data`, read the rate and nothing else: delete `get_stubble_effective_rate` and its call.
3. Check the rule where the file is built: LUTO no longer has a NaN guard (removed 2026-11-19), so a file that breaks it is silently zeroed at load.

### Open points

- The rule depends on `USE_GHG_SCOPE_1` (which sheep emission sources count as needed). A file built once cannot follow a setting. Either build the file for the stricter case (all sources), or drop that dependence.
- Whether stubble grazing stays a fixed co-product of the cereal land uses at all, or becomes an agricultural management option fed from a bundle plus a rate layer (as solar and wind are), is undecided. If it becomes an option, this item is done as part of that change.

---

## 20261118 — model build: stop computing the same input several times a year (caches, one hoisted call)

### TL;DR

At RES1 the model build takes about 12.5 minutes per year before the solver starts, and with cell grouping on it is the larger part of a year. The "Getting ..." functions are vectorised over cells; the time lost is in repeated work. Cache the per-(land use, land management) results that several modules ask for, and move one call out of a loop. Estimated saving: 1–2 minutes of the 12.5 per RES1 year (about 10–15 %), scaled from the RES5 profile and the RES1 step times, not yet measured at RES1.

### What is repeated

Profiled on one step's build at RES5 (39 s in all; `cProfile` over `get_cols`, `get_row_inputs`, `get_rows`, `get_row_bounds`, `get_economics`, `get_obj`).

| What | Evidence | Fix |
|---|---|---|
| Ag-management GHG matrices built twice | `row_inputs.py:259`: `get_agricultural_management_ghg_matrices(..., separate=True)` is called inside the loop over the two GHG sides (AG, LULUCF). RES1: the step takes 40 s | call it once before the loop |
| Crop quantity computed three times | `quantity.get_quantity`: 140 calls a year, 64 from the quantity matrices, 38 from `revenue.get_rev_crop`, 38 from `cost.get_cost_crop` | cache |
| Livestock stocking rate computed about eight times per type | `quantity.get_yield_pot`: 96 calls, from quantity, GHG, cost, revenue, water and the ag-management effects | cache |
| Climate-impact lookup | `quantity.get_ccimpact`: 210 calls, from the two functions above | cache |
| Dynamic pricing rebuilds every quantity matrix | `Data.get_elasticity_multiplier`, first call of a year: `get_potential_production_lyr` recomputes the ag, non-ag and ag-management quantities that `get_row_inputs` built minutes before, then sums them in chunks. Likely why agricultural revenue is the slowest matrix at RES1 (2 min 10 s against 49 s for cost); inferred from the code and the timings, not profiled | the ag part becomes a lookup once `get_quantity` is cached; pass the built matrices in for the rest |

### RES1 timings the entry starts from (2010 → 2020, default settings, one run)

| Step | Time |
|---|---|
| Columns | about 1 min |
| Row inputs | 1 min 49 s |
| Rows | 2 min 55 s (ag-management link 57 s, node balance 55 s) |
| Bound propagation | 2 min 49 s (75.7 M rows) |
| Objective | 3 min 53 s (agricultural revenue 2 min 10 s) |
| Model build | 12 min 33 s |

### Estimated saving at RES1 (per year; scaled from the RES5 profile, to be measured)

| Fix | Saving | From |
|---|---|---|
| Ag-management GHG built once | about 20 s | half of the 40 s step |
| `get_quantity` cached: revenue and cost reuse the crop quantities | about 18 s | the ag quantity matrices take 15 s; crops are 38 of 64 calls, recomputed twice |
| `get_quantity` cached: dynamic pricing's ag quantities | about 15 s | one more build of the ag quantity matrices |
| `get_yield_pot` / `get_ccimpact` cached | about 20 s | 96 calls for about 14 distinct results |
| **Caches and the hoisted call** | **about 75 s** | |
| Dynamic pricing takes the built non-ag and ag-management quantities | up to 35 s more | needs a changed call, not a cache |

The larger costs are not repeated work and a cache does not touch them: bound propagation (2 min 49 s), the row families (2 min 55 s), the chunked sum inside dynamic pricing.

### How

- `functools.lru_cache` on `get_quantity`, `get_yield_pot` and `get_ccimpact`, as the matrix functions already have (`get_cost_matrices`, `get_rev_matrices`, `get_ghg_matrices`, `get_wreq_matrices`).
- **A size limit**, so one year's results are kept and older years are dropped. One result is one value per cell: 17–34 MB at RES1, about 2–4 GB for a year's set.
- **Cached arrays are read-only** (`setflags(write=False)`). A cached array is shared by every caller; one that changes it in place would hand wrong numbers to the next. Read-only makes that an error at once. Check the callers first; a few may need a copy.
- **Check:** build the RES5 tables with and without the caches; the matrix, the bounds and the objective vector must be identical. Then profile again and confirm the call counts fell.

### Two more ideas, noted with the suggestion NOT to implement (2026-11-18)

Both are real gains on paper. Neither is worth its restructuring now; they are recorded so the reasoning is not repeated.

**1. Build next year's inputs while this year solves.**

| Build step | RES1 time | Needs the solved year? |
|---|---|---|
| Columns (bounds, sources, arcs) | about 1 min | yes: built from where the land is now |
| Row inputs (GHG, water, quantity, biodiversity matrices) | 1 min 49 s | mostly no: target year only |
| Rows | 2 min 55 s | yes: built on the columns |
| Bound propagation | 2 min 49 s | yes |
| Cost and revenue matrices | about 3 min 15 s | no: target year only |
| Transition costs, objective | about 40 s | yes: priced per arc from the current state |
| Cell grouping | 5 min 15 s | yes |

- About 5 minutes of a 30–35 minute year could overlap with the solve (about 15 %), and nothing in the last year. A background thread would do it: numpy and Gurobi both release Python's lock during heavy work.
- Why not: `get_row_inputs` returns one object that mixes target-year matrices with pieces read from the current state, so it would have to be split in two; the matrix functions cache ONE year (`lru_cache(maxsize=1)`), so computing the next year would evict the current year's results while they may still be read; and the next year's matrices (about 7 GB of economics plus the row inputs at RES1) would sit on top of the build's memory peak.

**2. Use the processor's chiplets (one L3 cache per 8 cores on the local EPYC 9654P) for the build.**

- Why not: the data load and the build are single-threaded numpy over arrays of 17–34 MB each at RES1, far larger than a chiplet's cache. One thread already sits on one chiplet, and the limit is memory speed, which every chiplet shares on a single-socket machine. Pinning would gain a few percent at most.
- What would use the cores is running the independent matrix functions (cost, revenue, GHG, water, quantity) at the same time. That is the restructuring of idea 1 again, with several matrices in flight at once.
- The one place chiplets may matter is the Gurobi barrier, which runs 28–32 threads across chiplets on a memory-heavy factorisation. A cheap test, if solve time becomes the limit: the same saved model with the threads pinned to 2 and to 4 chiplets against unpinned, compared on time per iteration.

**Where to look first instead:** the cell grouping step itself (5 min 15 s at RES1, single-threaded sorting and hashing, never tuned), and bound propagation (below).

### Also worth a look, same goal

- Bound propagation on the wide rows only, or on the grouped tables: most of its 75.7 M rows are per-cell rows.
- The checkpoint: about 3 minutes per save of the data object at RES1, once before the first year and once after every year. **Done 2026-11-23**: the data object is saved once, and after every year only the solved state (4 s at RES1; `docs/FINDINGS.md`, 20261123).

---

## 20261110 — Vue report: a Hypothesis tab (inputs and assumptions) and a terminology wiki

### TL;DR

Two new features for the dashboard (Jinzhu, 2026-11-10). Noted only: the design of each comes from a walkthrough with Jinzhu, not yet held.

1. **A Hypothesis tab.** A new page that plots the model's input data and assumptions: climate change, demand, yield, water, economics, and the other inputs. The reader then sees what went into a run, not only what came out.
2. **A terminology wiki.** Every term the report uses gets an explanation, with a link to Wikipedia or to an illustration of the concept.

### Why

The report shows results with no view of the inputs or assumptions behind them, and it uses terms a returning reader or someone from another field cannot be expected to know.

### Open

- Everything below the two headlines: which inputs, at what level (national / region / cell), which chart types, where the terms are kept, how a term is opened from a page.

---

## 20261109 — GBF8 suitability with range masks: 5 km suitability + fixed weights `W` + sparse range levels

### TL;DR

The species suitability that GBF8 reads is about to grow new axes: a range mask per species (EOO or AOO), a dispersal option (FLAT or SPECIES) and, for 221 plants, a state mask. Every combination is the same suitability times 0/1 masks, so no combination should be stored.

**Preferred plan:** store only what is truly at each resolution.
- **Suitability stays at 5 km**, as now: 4 GB per SSP for 10,597 species × 5 years.
- **One fixed bilinear weight matrix `W`** (cells × 5 km pixels, 4 weights per cell, ~0.3 GB) turns a 5 km layer into the cells: `W @ layer`.
- **The range is stored sparse on the 1 km cells,** once per species × mask type: one small integer per cell, the level of the smallest buffer that reaches it. It is the same for every SSP and year. Measured for the 1,311 vertebrates, both masks: **5.3 GB** compressed.

At run time a combination is `(W @ suitability) × (level ≤ the level of rate × (year − 2010))`, computed for a block of species when its rows are due. This replaces `xr.interp` and the per-(SSP, RESFACTOR) cache files with one sparse multiply. It is ~25× smaller on disk than storing every combination, and ~8× smaller than storing the suitability sparse at 1 km.

### Why

**Now:** `bio_GBF8_ssp<SSP>_EnviroSuit.nc` holds 10,597 species × 5 years on the 5 km raster (808 × 978, uint8): 4 GB. `match_GBF8_bio_layers` interpolates it linearly to the cell centres (`xr.interp`) and caches the result per SSP and RESFACTOR: the RES5 cache is 10.3 GB, RES10 3.1 GB.

**A native 1 km suitability file is not the answer.** Measured 2026-11-09 on 20 species spread over the list (one year, linear interpolation to all 6,956,407 cells):

| storage | per layer | all 10,597 species × 5 years |
|---|---|---|
| now: 5 km 2-D raster, uint8, zlib 9 | 0.077 MB | 4 GB |
| 1 km cells, uint8, zlib 9 | 6.2 MB | ~330 GB |
| 1 km cells, float32, zlib 4 | 11.0 MB | ~590 GB (the size of a RES1 cache) |

It is ~80× bigger, not 25×: the 5 km raster's zero and sea areas compress to almost nothing, and interpolation gives every cell its own value, so 1 km barely compresses. And it holds no new information: the MaxEnt suitability exists only at 5 km.

**Sparse storage of the suitability saves little.** Measured 2026-11-09:
- Unmasked, a layer is non-zero on ~30 % of land on average (200 species, 1990 and 2090; median 14–18 %, 90th percentile 73–76 %). A sparse entry costs 5–8 bytes (value + int32 cell index) against 1 (uint8) or 4 (float32) dense: ~1.7× smaller than float32, *larger* than uint8.
- Masked, over each species' envelope (the cells within its largest buffer with suitability > 0 in some layer), the vertebrates hold 1.83 G entries for EOO and 1.81 G for AOO. Birds are 70 % of them: their envelope averages 41 % of land (amphibians 4 %, reptiles 7 %, mammals 19 %). Stopping the buffers at 2050 cuts only 14–18 %; the suitability > 0 filter only ~9 %.

**Disk per SSP, 1,311 vertebrates, both masks:**

| design | size |
|---|---|
| every combination stored dense, 1 km uint8 (2 masks × (historic + 2 dispersal × 4 years) = 18 layers per species) | ~164 GB |
| one dense unmasked 1 km layer per species × year | ~46 GB |
| envelope: suitability sparse at 1 km (cell index + distance + 5 years; uncompressed, CSR / COO) | 40 / 47 GB (EOO alone 20 / 24) |
| **preferred: 5 km suitability + `W` + sparse range levels** | ~0.5 GB suitability (the vertebrates' share) + 5.3 GB range levels for both masks, shared by all SSPs and years (compressed) + 0.3 GB `W` |

The envelope copies each 5 km suitability value into ~25 cells and again for every year and SSP; the preferred plan stores the 1 km part — the range — once.

**In memory at RES1 the base is ~100 GB or more.** All species on all cells is 6,956,407 × 10,597 ≈ 74 billion values per year: ~74 GB as uint8, ~295 GB as float32, and the year blend reads two years. Neither design changes that; species must be computed in blocks.

### Design

```
value(cell, species, ssp, year, mask, dispersal)
    = (W @ suitability_5km[species, ssp, year])[cell]
    × 1[ level(cell, species, mask) ≤ level of the buffer rate(species, dispersal) × (year − 2010) ]
    × 1[ cell in the species' native states ]          (only the plants that carry a state mask)
```

| part | depends on | storage |
|---|---|---|
| suitability, 5 km raster, uint8 | species × SSP × year | the current file, 4 GB per SSP |
| `W`, bilinear weights, sparse (cells × 5 km land pixels) | the two grids only | ~28 M entries, ~0.3 GB, once |
| range levels, sparse on the 1 km cells, uint8 | species × mask (EOO / AOO) | 5.3 GB for the vertebrates, both masks (compressed); plants add less per species (no buffer) |
| level → buffer km table | species | small (≤ 7 levels per species) |
| dispersal rates | species × dispersal | a table (Carla's dispersal sheet) |
| state mask (native states + 20 km) | 221 plants | small; can fold into the range levels |

**The range levels.** For each species and mask, each cell within the species' largest buffer gets the level of the smallest buffer that reaches it: 1 = the 2010 range, 2 = the next buffer, …; cells beyond every buffer are not stored. A (dispersal, year) mask is `0 < level ≤ k`, with `k` the number of the species' buffer distances up to `rate × (year − 2010)`. One array serves every year, SSP and dispersal option. The Zonation pipeline's step 3 already builds exactly this, per taxon, as scipy CSR (species × cell, uint8).

**CSR or COO.** Either. As COO in xarray (dim `entry`; `species` int16, `cell` int32, `level` uint8, sorted by species) a species' entries are one slice found by `searchsorted`; the species column costs 2 bytes per entry in memory (7 bytes per entry against CSR's 5: cell int32 + level uint8) and almost nothing on disk, since zlib compresses its long runs. CSR in xarray is the same plus a `start` variable on a `species` dim (the `indptr`).

### Plan

1. **`W` in dataprep.** Build the sparse bilinear matrix from the 5 km raster's transform and the cell centres (`COORD_LON_LAT_2D_FULLRES`). Linear interpolation on a regular grid is bilinear, so `W @ layer` reproduces `xr.interp(..., method='linear')`; match its edge handling once, then check against the RES5 cache cell by cell.
2. **Replace the cache.** `get_GBF8_bio_layers_by_yr` reads a block of species' 5 km layers for the two years around `yr`, multiplies by `W[MASK]` (the rows of the run's cells; RESFACTOR > 1 takes its representative cells), blends the years as now. `match_GBF8_bio_layers` and the `_cache` files go.
3. **Range levels as an input.** One file per mask type (EOO / AOO) with the level → km table; settings choose the mask (none / EOO / AOO) and dispersal (FLAT / SPECIES). Apply the mask after `W`, on the block.
4. **Stream species in blocks.** Row generation already builds GBF8 rows lazily in batches; a block is computed when its targets are due, never all species at once.
5. **Species list.** Move GBF8 to Carla's final native list (8,833: 1,314 vertebrates + 7,519 plants) with its targets; the 221 plant state masks follow it.

### Open points

- **Edges.** `xr.interp` gives NaN where a neighbour pixel is NaN; `W` must do the same, or renormalise over the valid neighbours. Decide and document which.
- **Nearest instead of bilinear** is a single index lookup (cell → pixel), cheaper still, but changes the values slightly from today's linear interpolation.
- **Plants not measured.** Their EOOs are not built yet. With no buffer, a plant's range levels are just its base range; if ranges are like reptiles' (~4.5 % of land each), 7,519 plants add ~2.4 G entries per mask.
- **AOO envelopes** are the record cells plus the buffer: tiny for plants, large for wide-ranging birds. Outlier records stretch both EOO and AOO.
- **Considered and set aside: the envelope design** (suitability interpolated in dataprep and stored sparse at 1 km over each species' envelope, so no interpolation at run time). Measured above at 40–47 GB per SSP for the vertebrates' two masks, ~8× the preferred plan; worth it only if the run-time `W @ layer` proves too slow, which a sparse multiply should not be.
- **Zonation is different.** Its inputs must be finished rasters (z5 reads files; a VRT cannot apply the mask formula), so a Zonation run table does store one layer per species × run. Its outputs are one rank map per run (~750 runs for 9 taxon sets: 1–3 GB as uint16 on the cells) and need no interpolation in LUTO.

---

## 20261102 — show uncertainty: an ensemble of perturbed solves, once grouping makes solves cheap

### TL;DR

An LP gives one sharp answer, and options that are almost equally good can swing on a small nudge. Cell grouping could make many solves affordable, so a run could report a range for each result instead of one number.

### Why

The first grouped test (RES1, 2045 → 2050, with GHG off) came within 0.0154 % of the full objective, and most land uses moved under 0.2 %. Yet dry Winter cereals under Biochar fell 11.2 % (−50,731 ha). The cause is not established. A near-tie is one explanation, and that is what this work would test.

### Plan

1. **Small pilot first.** One year, about 10 solves, with the objective and yields perturbed by about 1 %. See which results move: land use, ag-management, or both.
2. **Perturb what is actually uncertain, in a correlated way:** commodity prices, yields by region, costs, climate and demand scenarios. Independent noise per cell averages out over a region and shows little.
3. **Group once per scenario, on the unperturbed model.** Perturbing the grouped tables directly (for example, scaling objective coefficients by column type) avoids rebuilding the tables each time. Check that the blobs stay valid under the perturbation.
4. **Report ranges** (for example 5–95 %) for each land use by region, and flag results that swing.

### Open points

- **Separate grouping error from input uncertainty.** Run the same perturbations on a few full solves, or compare against a tighter tolerance. Otherwise grouping's own error reads as uncertainty.
- **Cost.** A trajectory is about 7 steps, and each still needs the full tables built once. At the first test's speed, about 30 min per solve on Gadi-equivalent CPUs, a 50-member ensemble is about 175 h of solve time before table builds, so members must run in parallel.
- **Multi-year paths.** A perturbation in one year changes the next year's base, and so its blobs. Perturb one fixed set of factors along each path.
- **Alternative for near-ties:** near-optimal search, which maximises a land use while holding the objective within a small margin of the optimum. It shows how much can swing at almost no cost, without assuming any input distribution.
- **Depends on** grouping holding up on harder scenarios, such as binding GHG, and over several years.

---

## 20261102 — review Nick's merged PRs: walk every commit, leave no unknown function

### TL;DR

Nick van Schoten's PRs were merged into `jinzhu` on 2026-10-19 and 2026-10-22, but too many conflicts meant they were merged **without a code review**. Only #202's code was read closely; the others were judged from their PR descriptions, reference checks and test builds. That is **36 commits and about 3,400 added lines** (validation scripts included), now running in every study.

The goal is to walk through all of them and understand them, so that no function, setting or check in the model is unknown to its owner.

**Finding the right commits.** There are two Nicks, and `--author=Nick` mostly finds Nick Williams (Biarri, 2024–25), who is out of scope. Use:

```bash
git log --no-merges --author='van Schoten\|nickavs\|nicholas.vanschoten'
```

This gives 44 commits: the 36 merged in October, plus 8 earlier ones as `nickavs` (2025-11-27 to 2026-02-10, the first renewable-energy implementation). Their review state is unknown, so walk them last. Five of them also add `raise` / `assert`.

**PR numbers changed.** #203–#206 and #222 were reopened as #227–#231. Start from the merge commits, not the old numbers: `3ee56aa6`, `9552f57e`, `205c4442`, `0e57fb08`, `56a62ddf`, `8af70036`, `cf9886b1`, `b1d21434`, `fdbfcef2`, `a9568fae`, `948d88b0`.

**Where to look first.** Files changed in the most of these commits: `data.py` (25), `settings.py` (12), `economics/agricultural/quantity.py` (10), `economics/agricultural/ghg.py` (10), `economics/agricultural/revenue.py` (8), `economics/agricultural/cost.py` (7), `solvers/row_inputs.py` (6).

### What prompted this

On 2026-11-01 two RES1 write jobs failed after about 4 h, costing about 390 SU each, with `Transition GHG 2020: output total != GHG row term` (T150: 36840.9 vs 36831.1). This check had been merged unreviewed. Nick added it inside a fix commit, `e377dd16` (#217, 2026-10-09, "charge land clearing its full stock loss"): `write_ghg` compares its total with the `GHG_TRANSITION` value stored by `simulation.store_solution`.

- **Cause: float32 drift, not `get_base_held`.** `simulation.py:351` sums with `np.dot` over float32 arrays, while the writer sums in float64. A check job reproduced the stored value exactly in float32, and recomputing it in float64 matched the writer's total to 1e-8 in every year, which leaves no gap for anything else to explain. The drift reached 2.7e-4 relative, against a 1e-5 tolerance. RES5 passes, with 25× fewer entries.
- **`get_base_held` was suspected at first, and the evidence clears it.** It was already in the code before the check was added (moved to `tools` in `5581ff31`, 2026-09-16). It and `SOLUTION_SHARE_FLOOR` do deliberately change small values, so a tight check elsewhere could still trip on them, and the review should test for that.
- **What it left behind.** `6d4891ca` widened the tolerance to 1e-3, and `store_solution` stays in float32 by decision. The check can no longer see a real mismatch under 0.1 %, and it still runs only hours into a write.
- **Doc mismatch.** `CLAUDE.md` says `store_solution` computes GHG "in float64", but the code uses float32 `np.dot`. Correct that line.

**The lesson for the review:** a check can pass on every run its author tried and still fail in a later study. The dangerous ones compare two totals tightly, stop a run late, or sit inside a commit about something else. This one was hidden because the drift exceeds the tolerance only at RES1.

### Rules for the walk

- **One commit at a time, in the order below,** reading the commit's own diff with `git show <hash>`. Read the current code as well, because the merge changed it.
- For each commit, answer and record:
  1. What does it change in the model's numbers? Is it on by default?
  2. What new functions, settings and input files does it add? Who calls each one? Is it still needed?
  3. What can it stop? For every `raise` / `assert`: when does it fire, how long into a run, and is its tolerance safe against float32, `get_base_held` and `SOLUTION_SHARE_FLOOR`?
  4. For anything comparing two totals: was it only ever run at coarse resolution?
  5. Do I agree with it? Keep, change, or remove.
- **Review the merges too.** Conflict resolutions are changes as well, so read `git show --cc <merge>` alongside Nick's commits. `948d88b0` (Nick's stack + S2 / S6) resolved 27 conflict hunks across 9 files, and that merge's diff touches 29 files. Each resolution is new code that neither side wrote or reviewed as it stands.
- Fix wrong numbers in separate commits, and rerun the same small case before and after.
- **Local only:** no pushes, comments or merges on GitHub until Jinzhu says so.
- **Dead code:** report it with evidence, and delete only on Jinzhu's decision.
- **Validation scripts:** flag any of Nick's test or check scripts found in `luto/` for removal. `check_nesting.py` and `check_nan_guard.py` are already out (`cbb946f2`).
- **Gadi:** no data work on the login node. Copy data back and test locally.

### Checks that can stop a run

Found by searching the 36 October commits for added `raise` / `assert` in `luto/`. Checks that only print are not in it, and the 8 earlier commits are still to add. To regenerate the list:

```bash
git log --author='van Schoten\|nickavs' --no-merges -p --format='COMMIT %h' -- luto \
  | grep -E '^COMMIT|^\+\s*(raise |assert )'
```

| When it fires | Where | Added by | Review question |
|---|---|---|---|
| **During write, hours after the solve** | `write_ghg`, transition GHG total vs stored row term | `e377dd16` | Should it warn instead, run at store time, or go? It costs the most when it fires |
| Data build | `Data.check_eligible_nan` | `5797d518`, `408933d3`, `1724c4b6` | Conflicts with the rule that a NaN input means "not allowed" (zero upper bound), not an error. Is the coarse build safe without `coarsen_guarded_arrays`? |
| Each solve year's row inputs | `Data.check_ag_man_nan` | `725f2a16` | Same; it also fires later than the data build |
| Data build | `load_ghg_targets`, target series coverage and shape | `cdc90a0d` | Do the messages still name the right directory? The series now sit in `input/Nick_build/ghg_targets/` |
| Data build / solve year | Observed adoption caps | `97b42747` | Fires when a cap starts after the year, relevant to `SIM_YEARS` choices |
| Settings | `GHG_BENCHMARK_ROWS` | `669ad140` | Low risk |
| Data build | Water yield file years | `1b14e523` | Low risk; confirm with a changed base year |
| Data build | `coarsen_guarded_arrays` weight class; land-cover type | `1f858af0` | A new input field stops the coarse build |
| `dataprep.py` only | `ghg_targets.py`, `ag_mgt_caps.py`: sha256 pins, sum checks | `05878103`, `67de3ed2`, `c671c96d` | Do not affect a run; they affect rebuilding the inputs |

### The commits, in reading order

Start with the small independent fixes, then the two that change the model most.

| PR | Commit | What | New functions to understand |
|---|---|---|---|
| #201 | `a43f0ee2` | Coarse eligibility counts land-use cells only | |
| #219 | `201928c5` | Credit Savanna Burning abatement at the carbon price | |
| #215 | `76fc0804` | Asparagopsis credit goes to the land management it was computed for | |
| #228 | `0d699a26` | Coarse stream length is the block total, density over the block | |
| #217 | `e377dd16` | **Charge land clearing its full stock loss, spread over the step; adds the write check** | |
| #217 | `3bf7506b` | Comment rewording | |
| #202 | `1f858af0` | **Coarse cells aggregate economics, GHG, pasture and climate inputs** | `coarsen_guarded_arrays`, `block_mean`, `weight_class`, livestock accessors |
| #202 | `5dc1db27` | `check_nesting` validation script | Moved out of `luto/` by `cbb946f2` |
| #231 | `74a8a68c` | Coarse cells average allocated entries over their base-year cells | `block_mean`, `cell_set` |
| #231 | `76a27956`, `8d5c7248`, `43a56c94`, `e25850bd` | `check_nesting` extensions | Moved out of `luto/` |
| #231 | `01a66c81` | HIR baseline counts project area on the option's own cells | |
| #231 | `1724c4b6` | NaN guard checks `FEED_REQ` only without a per-type k file | |
| #227 | `5797d518` | NaN guard on the arrays the ag economics read | `check_eligible_nan` |
| #227 | `725f2a16` | NaN guard on the ag-management effect matrices | `check_ag_man_nan`, `raise_nan_report` |
| #227 | `493a7912` | `check_nan_guard` injection tests | Moved out of `luto/` |
| #229 | `05878103` | **Build the split GHG target series from public sources (612 lines)** | `tools/ghg_targets.py` |
| #229 | `1b14e523` | Read every base-year-dependent input by year label, not by offset (8 files) | `get_water_yield_file_row` |
| #229 | `cdc90a0d` | **Split the GHG constraint into agriculture and net LULUCF rows (9 files, +476)** | `load_ghg_targets`, `get_ghg_matrices_parts`, `get_irrpast_energy_ghg_matrices`, `sum_parts`, `side_of_parts`, ag-mgt effect parts |
| #229 | `67de3ed2` | Unmodelled agriculture series for the agriculture row | |
| #229 | `623a479b` | Move direct clearing from modelled to exogenous LULUCF | |
| #229 | `91408d9b` | Plantings baseline rate from NIR FY2016-21 | |
| #229 | `c671c96d` | Build observed ag-mgt adoption caps and the existing HIR project register | `tools/ag_mgt_caps.py` |
| #229 | `97b42747` | Cap ag-management adoption at observed adoption | `AG_MANAGEMENT_OBSERVED_CAPS` |
| #229 | `7dbbd338` | Count LUTO's HIR on both GHG rows above the existing HIR projects | `load_hir_baseline_area`, `get_hir_baseline_t`, `HIR_BASELINE` |
| #229 | `669ad140` | Hold either GHG row as a benchmark in projection years | `GHG_BENCHMARK_ROWS` |
| #229 | `edddf600` | Irrigated pasture energy sub-term reads `agghg_irrpast` per (…) | |
| #230 | `3f05eb5f` | **Per-type stocking calibration k in place of `FEED_REQ`** | `LVSTK_K_FILE` |
| #230 | `f03a0b67` | **Sheep grazing cereal stubble as a co-product of the cereal land use (8 files)** | `get_stubble_yield_pot`, `get_quantity_stubble`, `get_cost_stubble`, `get_ghg_stubble`, `get_stubble_ghg_matrices`, `STUBBLE_DSE_FILE`, `STUBBLE_LAND_USES` |
| #230 | `81b20963` | One set of stubble sheep products per stubble land use | |
| #230 | `4cfea2f8` | Coarse aggregation of k and the stubble rate | `lvstk_k`, `stubble` |
| #230 | `408933d3` | NaN guard covers k and the stubble rate | |
| #230 | `24984b54` | Validation scripts cover k and stubble | Moved out of `luto/` |
| #230 | `8e0f1e9e` | No sheep per-head data means no stubble sheep | `get_stubble_effective_rate` |
| merge | `948d88b0` | **Conflict resolutions: Nick's stack + S2 / S6** | |

### Status 2026-11-19

- `coarsen_guarded_arrays` and the livestock / stubble accessors are **removed**. At `RESFACTOR > 1` every per-ha / per-head input is the unweighted mean over the block's land-use cells (`Data.get_resfactored_average`, cached in `input/_cache`), `REAL_AREA` is the block's land-use area, shares are means over the same cells (`Data.block_mean`). Measured at RES5 against RES1 (base year): area exact; revenue -0.3 %, cost -0.9 %, production 0.7 % mean per commodity (the chains got the agricultural economics to ~0, the plain mean is the price of treating every input alike). Details: `docs/FINDINGS.md`, 20261119.
- The NaN guards (`check_eligible_nan`, `check_ag_man_nan`, `raise_nan_report`) are **removed**; no NaN in an input is a data-processing rule.
- `ghg_targets.py` and `ag_mgt_caps.py` **moved out of `luto/`** (they build inputs); their output lives in `input/Nick_build/`, `dataprep.py` only points there. `ag_mgt_caps` is not built locally: the CER register no longer matches its sha256 pin.
- The NaN-fill audit below is partly answered: the fills to remove once inputs are dense, and the ones that stay, are listed in the 20261119 entry "inputs: no NaN upstream of dataprep", step 5.

### Open questions carried over

- Is `coarsen_guarded_arrays` needed at all? The options are sampling plus marking NaN entries ineligible, simple block averaging, or chained weights. It costs build time: the RES10 `Data` build went from 79 s to 346 s by Nick's figures. #227 passes at coarse resolution only with this aggregation, and #230 depends on it too.
- Replace the livestock accessors with plain data attributes (proposed, not done).
- Refactor `coarsen_guarded_arrays` into plain sections (only partly done).
- Audit every model-path NaN fill (`fillna` / `nan_to_num`): where the NaN comes from, what the fill means, and a verdict. Not started.
- `GHG_EMISSIONS_LIMITS` is `'low'` in `settings.py`, so the two-row GHG model is the default. Confirm this is intended for the studies.
- **Results are not comparable across the merges.** Coarse-resolution runs before and after `47decf3e` differ, and the planned RES1 A/B check on Gadi was not done before the 2026-10-22 push. Decide whether it is still worth running.

### Done when

- Every row above is marked keep / changed / removed, with a one-line note on what it does.
- Every check that can stop a run has a decision on whether it stays, and its tolerance is justified against the small-value changes above.
- The GHG target series and stubble logic can be explained without opening the PRs.
- Findings that change results are recorded in `FINDINGS.md`.

---

## 20261102 — report dashboard: readability and interactivity

### TL;DR

The report's numbers and wording have had a round of fixes, but it still does not explain itself. Three things are wanted:

1. A help button that explains the model's terminology.
2. An assumptions page that explains what LUTO assumes.
3. The year slider, the main-page Australia map and the selection buttons brought together, so the user sees how the choices nest.

### Where it stands

- **Done:** review fixes to card numbers, units, the GHG sign, target lines and map loading; GBF3 / GBF4 % over each item's own pre-1750 total; per-year target lines (`7712bf9a`, `65d7e9ee`).
- **Tried and reverted:** a broad visual redesign driven by Claude's design skills. The result was not satisfactory, so none of it was kept.
  - **What this means for the next attempt:** make one change at a time, starting with a mock-up of one page (GHG suits) that is agreed before any template changes. Do not restyle all views in one pass.
- **Code today:**
  - Views are in `luto/tools/report/VUE_modules/views/`, and every page repeats its own selector markup.
  - No view or component mentions a glossary, terminology or assumptions.
  - The year has its own card, apart from the Category / Ag Mgt / Irrigation / Land use card (`GHG.js:291`, similar on the other map pages).
  - The year drives only the map. The chart always shows every year, does not mark the selected one, and has no click events (`components/chart_container.js`).

### 1. Terminology help button

- One always-visible help button in the app shell, so every page gets it without per-view code. It opens a searchable side panel that does not cover the selectors.
- One data file, for example `resources/glossary.js`, holds each entry: term, plain-language definition, unit, and the page(s) it appears on. The panel and any later inline tooltips read this one file.
- Start with one vocabulary used everywhere: agricultural commodities, ag-management solutions, non-agricultural land uses, net economic returns, net emissions, net water yield. Also cover the terms a returning reader trips over: GBF2 / 3 / 4 / 8, SNES, ECNES, NVIS, NRM, HIR, dvar / "proportion of cell", simulated versus interpolated years.
- A modeller reviews the definitions. They are claims about the model, not UI text.

### 2. Assumptions page

- A new route and sidebar entry, separate from Settings. Settings lists raw parameters; this page says what they mean for the results.
- One section per theme. Each states the assumption in plain language, then the value **this run** used, read from `Supporting_info.model_run_settings` (already loaded by `Settings.js`), so the page cannot disagree with the run:

| Theme | Settings to explain |
|---|---|
| Climate change | `SSP` (scenario, RCP), `CO2_FERT`, `WATER_CLIMATE_CHANGE_IMPACT` |
| Demand | `DIET_DOM`, `DIET_GLOB`, `CONVERGENCE`, `IMPORT_TREND`, `WASTE`, `FEED_EFFICIENCY`, `DYNAMIC_PRICE` |
| Water | `WATER_LIMITS`, and how net yield inside and outside the study area is counted |
| GHG and carbon | `GHG_EMISSIONS_LIMITS`, `CARBON_EFFECTS_WINDOW`, `RISK_OF_REVERSAL` |
| Biodiversity | `GBF2_TARGET`, `GBF3_NVIS_TARGET`, `GBF4_TARGET_SNES`, `GBF4_TARGET_ECNES`, `GBF8_TARGET` |
| Renewables | `RENEWABLES_OPTIONS`, the target and spatial-layer scenarios |
| Economics | `DISCOUNT_RATE`, `AMORTISE_UPFRONT_COSTS`, `AMORTISATION_PERIOD` |

- The prose is written and checked by the modellers. Claude can draft from the code, but a draft is not a source for what the model assumes.

### 3. Link the year, the map and the selections

The controls should read as one sentence, from the broadest choice to the finest, and the chart and map should visibly respond to the same state:

```
Region     [State | NRM]  [▾ Victoria]
Year       ◀ 2030 ▶   ○───○───●
──────────────────────────────────
Category   [Sum | Ag | Ag Mgt | Non-Ag]
Ag Mgt     [▾ ...]
Irrigation [All | Dryland | Irrigated]
Land use   [▾ ALL]
```

- **One query panel:** merge the year card and the category card. Where and when come first because they apply to everything below; what comes after the divider. A row that does not apply disappears without the panel jumping.
- **Year joins chart and map:** the selected year is highlighted on the chart (a Highcharts `xAxis.plotBands` band), and clicking a column sets the year (`point.events.click`). This is the cheapest fix and needs no data change.
- **One summary line above the map:** `GHG › Ag Mgt › All irrigation › All land uses — Victoria, 2030`. It also becomes the chart and export title.
- **Home page:** region, year and theme sit in one bar above the content, and the map's job is to pick the region.
- **Later:** year stepper and play button, selection kept in the URL, region click on every map page.

### Order of work

1. Year ↔ chart link. It is small and can ship alone.
2. Mock-up of the query panel on the GHG page, agreed first, then the other views.
3. Help button and glossary.
4. Assumptions page, once the modellers have supplied the text.

---

## 20261102 — cell clustering: merge similar cells into one giant column before the solve

*Design discussion of 2026-10-27, against `jinzhu` at commit `8ae24e5`. Nothing is implemented, and every performance figure below is an estimate, not a measurement.*

### TL;DR

Merge RES1 cells with similar coefficients into clusters after the row and column tables are built. The aim is to **solve at RES3–RES5 size (about 10–25× fewer cells) with all of the RES1 information**, and eventually retire `RESFACTOR` sampling and its corrections.

| Compression | Equivalent solve size |
|---|---|
| ~9–10× | RES3 |
| 25× | RES5 (the usual debug scale) |

### Core idea: aggregation as an exact matrix transform

Clustering happens after the tables exist: `get_rows` → `row_bounds` → **cluster** → solver.

```
A_agg = R · A · P      obj_agg = Pᵀ · obj      rhs_agg = R · rhs      x = P · x_agg
```

- **P** (cols × new cols, 0/1): merges the columns of one cluster that share a column *type*, meaning every column field except `cell` (`block, m, j, k, am_idx, j_idx, from_m, from_j, from_k`).
- **R** (new rows × rows, 0/1): sums each cluster's per-cell structural rows (node balance, source cap, ag-mgt link, renewable ceiling). Wide rows (demand, GHG, water, renewable, regional adoption, GBF) stay as they are.
- **Bounds:** share lb / ub are unchanged; `base` is summed through the node-balance rows.
- **Why it is exact:** the inputs are already per-cell totals (cost etc. × `REAL_AREA`) and the variables are shares. With equal shares in a cluster, Σ aᵣ·x = (Σ aᵣ)·x, so summing columns is exact and no area-weighted averaging is needed.

**Guarantee.** Aggregation is the same as adding the constraint "all cells in a cluster take equal shares":

- Any aggregated solution, mapped back, is **feasible** for the full problem.
- Under maxprofit, the aggregated objective is a **lower bound** on the full optimum.
- The only error is lost optimality from differences within a cluster. It never affects feasibility.

This is stronger than the 2023 Biarri `Clustering` branch, which hashed per-cell inputs and used one representative cell per cluster. That is wrong when cell areas differ.

**Rejected for now:** defining cluster variables as *area* rather than share. That gives a relaxation instead of a restriction: no forced equal shares, but no feasibility guarantee once mapped back to cells.

### What must be identical within a cluster

**A. Structurally required.** Without these, aggregation is invalid.

1. **Same base-year state**, in practice the same `(from_m, from_j)` or `from_k` source. Otherwise equal shares and node balance contradict each other and the arcs cannot be aligned. LUTO already provides the split: `transitions.get_base_dvar_mj_cell_map` → `{(m, j): cells}`.
   - Use only **pure** cells (cells under exactly one source). Mixed or fractional cells each form their own cluster. At 2010 RES1 nearly every cell is pure.
   - Non-ag sources are grouped separately by `k`.
2. **Same column set:** same `EXCLUDE` / no-go pattern (`get_ag_allowed_mrj`, which varies by SA2), GBF2 / MNES renewable exclusions, savanna eligibility, existing ag-mgt state (especially irreversible renewables).

**B. Quality only.** These never break correctness; mixing them costs optimality.

- **Region labels** (state, NRM, water region, IBRA, regional-adoption cell sets). Mixing them is still exact, because R·A·P splits each cluster's contribution across the regional rows correctly. They are cheap to add to the key, so including them is a sensible default.
- **Species** (see below).

**Transitions need no special handling.** Within one source stratum all cells share the same arc types, so arc columns (`flow_obj_*`, `trans_ghg_ag2ag`) are summed like any other column, and P already carries `from_*` in the column type. The per-source arrays are indexed by `local_r` in `src_map[src]` order, so they can also be aggregated in place with `np.add.reduceat` if aggregation is later pushed down into the inputs.

### Clustering features and method

**Features.** Take each cell's signature from the coefficients in A that the solver actually sees, divided by `real_area`. Rows are already rescaled around `RESCALE_FACTOR`, which largely removes the unit and scale problem.

**Options considered:**

- **Cosine similarity: rejected.** It ignores magnitude, and magnitude matters to the objective.
- **Global k-means on standardised features.** Works, but is slow at large k.
- **Per-input quantisation + exact intersection (preferred start).** Bin each input separately (0 as its own bin), concatenate the bin labels with the strata key, then `np.unique`. There is no distance computation and no scale problem, and the error is controlled per input. The risk is combinatorial growth with many inputs; use fewer bins for unimportant inputs and merge tiny groups into their nearest neighbour inside the stratum.
- **Per-coefficient ±1 % tolerance: too strict.** High-dimensional signatures rarely match on every dimension (estimated 1.5–3× compression only). Use absolute tolerances on scaled coefficients, PCA to the true dimension, and weight dimensions by their effect on the objective.

**Speed (estimates).** Everything except naive k-means takes seconds to minutes at RES1. Avoid sklearn k-means with k in the hundreds of thousands.

| Step | Approach | Estimated time |
|---|---|---|
| Signature from A | sparse slicing | tens of seconds |
| PCA | randomised, fit on ~1M sample | 1–2 min |
| Strata | int64 key + `np.unique` | seconds |
| Clustering | quantise + `np.unique` / recursive bisection / faiss-GPU k-means | seconds–minutes |
| P, R | `np.ravel_multi_index` → `pd.factorize` (avoid `np.unique(axis=0)` on huge arrays) | ~10 s |
| R·A·P | two sparse products, ~86M nnz | tens of seconds |

### The averaging problem and how to fix it

**Problem.** If a cluster of 10 cells should convert one cell's worth, the aggregated solution converts 0.1 of every cell. Then:

- each cell gains an extra source next year, so columns and arcs grow;
- fractional base states prevent re-clustering, so clusters lock up;
- irreversible options get spread thinly across many cells.

**Why it is limited.** An LP vertex solution has at most as many fractional variables as binding wide rows, so only a few thousand clusters are fractional and the rest are whole 0/1, which maps back to 0/1 cells. **Crossover or simplex is required:** a barrier solution without crossover is interior, and nearly every cluster would be fractional.

**Step 1: numpy greedy de-averaging (default).** For each fractional cluster, keep the converted area fixed (share × cluster area) and assign it to whole cells in descending order of reduced cost `d = obj − Aᵀπ`, using the aggregated LP's duals. This needs only sort + cumsum. Each cluster ends with at most one fractional cell, and area is conserved exactly.

- Side effect: wide rows can shift slightly, because coefficients differ within a cluster. Check with `viol = A_wide @ x_new − rhs`, and accept within tolerance (for example 1e-4 relative).

**Step 2: polishing LP (fallback, only if the violation exceeds tolerance).** This is **one** LP, not thousands.

- Free all columns of every cell in a fractional cluster (whole cells, so their structural rows are self-contained). Fix all other cells at the aggregated solution.
- Slice it straight from the existing RES1 tables, with no rebuild through `row_inputs` or the builders:
  ```python
  rhs_p = rhs - A[:, ~free] @ x0[~free]      # fixed contribution moved to the rhs
  LutoSolver(cols_p, rows_p, A_p, obj_p, inputs)   # same solver, unchanged
  ```
- **Objective:** the original objective on the free columns (the fixed part is a constant).
- **GHG and every other wide row:** the free cells get the remaining budget. Example: global cap 100 Mt, fixed cells emit 99.5 Mt, so the free cells' row is ≤ 0.5 Mt. All fractional clusters share this one row, so budget can move between them. Do **not** set a separate target per cluster.
- It is always feasible (the averaged solution satisfies it) and never worse. It needs a vertex solution.

After de-averaging, nearly all cells are 0/1 again, so the next year can **re-stratify and re-cluster from scratch**. Clusters may also only be split (never merged across strata) in later years.

### Species (GBF4 / GBF8)

GBF8 has ~10k species, ~3k after prescreen. Suitability is 0–100, and most species' pixel values are similar.

- Species never affect correctness. A GBF row is a linear sum over cells, so splitting a species range across land-use strata is fine (finer clusters can only improve the objective).
- The real danger is the opposite: **mixing cells with and without a species** in one cluster, which forces restoring cells that do not help.
- Making all 3k species a hard key may explode the number of strata, depending on how much the ranges overlap. **Measure, don't assume.**

Options, in increasing cost:

1. **Continuous feature.** Suitability (divide out area and `bio_S`; no per-species standardisation, since all are 0–100), PCA, or quantise with 0 as its own bin.
2. **Dual-weighted 1-D feature.** v_r = Σ π_s · a_{s,r}, with π from the previous year or a coarse solve. Non-binding species drop out automatically.
3. **Hard key only for binding or rare species.** Use rows with π ≠ 0, or `tight` / `straddle` rows from bound propagation, **after prescreen**: only rows that reach the solver (`*_MIN_AREA_HA` filtered, `active`, not dropped as redundant).
4. **Hashing for the hard key.** Two random int64 projections of each cell's 0/1 presence pattern → `pd.factorize`. This takes seconds.

Suitability changes by `target_year`, which fits the per-year re-clustering anyway.

### Error measurement

**A-posteriori bound (Zipkin).** From the aggregated LP's duals π, compute reduced costs on the original columns:

```
optimality loss ≤ Σ max(0, dᵢ) · (ubᵢ − xᵢ),   d = obj − Aᵀπ
```

This is one sparse product. It also says **which clusters to split**: columns with positive reduced cost want to leave the cluster's shared share.

**Adaptive refinement.** Coarse cluster (50–100×) → solve → bound → split the worst clusters → repeat until the bound is < 1 % (typically 3–5 rounds). Target *objective* error, not per-coefficient tolerance. This connects naturally with the existing `column_generation` branch.

**Expectations (unmeasured):** objective likely < 1 % loss at ~10× compression. Spatial pattern error is larger than the totals error; de-averaging recovers most of it.

### Relation to RESFACTOR

`RESFACTOR` is a fixed, data-blind clustering: spatial blocks, one representative cell, area × `RESMULT`. Its sampling bias needs ~110 corrections across the code (74 in `data.py`):

- `REAL_AREA × RESMULT` (with a TODO on actual area);
- `get_resfactored_lumap` / `LU_RESFACTOR_CELLS` (land-use proportions);
- stream length and density block sums, block-averaged eligibility;
- GBF3 targets pre-computed per `resfactor`;
- lost regional-adoption zones;
- raster transform rescaling.

Data-driven exact aggregation makes all of these unnecessary in principle.

**Caveat.** Table-level R·A·P saves **only the solve**. RES1 data loading, economics (~7 GB), `cell2col`, writing and reporting still run at RES1. To replace RESFACTOR for fast debugging, push the cell→cluster map down into `Data` as a `CLUSTER` mode: aggregate inputs once, treat clusters as cells downstream, and map outputs back with P. The hard part is that `Data` assumes a fixed cell set over the run, while clusters are re-formed each year.

### Added after the first test: keep blobs through the whole run

The first grouped solve (RES1, 2045 → 2050, one scenario) was about 10× faster on equal CPUs, with 0.0154 % objective loss. Grouping the tables saves only the solve, though: `Data` holds about 150 GB and the tables build to 211 GB. Two ideas extend the saving, neither tested.

**1. Decide blobs in table space, apply them on the data side.**

- The signature needs the tables, because exclusions, bounds, base and arcs do not exist yet in `Data`, and cells × (column type, row) is a matrix SVD handles directly. The memory, however, sits in `Data`.
- So: one offline RES1 table build per scenario, ideally signing cells across several years, saves `blob_of_cell`. At run time, `Data` reads the RES1 inputs, aggregates them to blobs and frees the cell arrays, so everything downstream treats a blob as a cell.
- **Blobs can stay fixed over the years, if they are never de-averaged:** cells with the same base taking the same shares have the same base next year. This removes the conflict between `Data`'s fixed cell set and yearly re-clustering.
- **Main risk:** blobs chosen for one year may fit worse later, as yields, climate and prices shift.
- **Cheapest test:** group another year's tables with the saved 2045 blobs, and solve it.
- **To measure first:** what makes up `Data`'s 150 GB.

**2. Keep blobs through write, and expand to RES1 only for maps.**

- Reassigning blobs to cells adds pressure on write, so write would work on blobs. A RES1 layer is then a lookup, `blob_values[blob_of_cell]`, at the point a map is needed.
- **Exact:** area, totals and every sum over a blob's cells, including state, NRM and water-region tables, since those regions are in the blob key.
- **Not exact:**
  - A per-hectare map (profit, yield, GHG, species) would show the blob's area-weighted average, so a cell's own value is lost. Share maps are exact.
  - Tables by a region outside the key (IBRA, CMA, or a new overlay) need the cell map, or those regions added to the key.
  - A blob spans all its cells, so a map can show the same value over cells far apart. Worth saying so in the report.
- **Decide:** write or report as the place to expand. The later it happens, the less write holds. Check which report layers are read cell by cell.

**3. The blob as the unit that holds every value.** Taken together, these make a blob the run's unit and a cell only a pointer to it:

```
blob_of_cell:  4.2M cells → blob id     (the only thing kept at RES1)
values:        one number per blob      (shares, cost, GHG, water, ...)
a cell's value = values[blob_of_cell[cell]]
```

- **In the code:** the `cell` dimension holds blobs, and its name can stay `cell`, so `write.py`'s dense multiplying and grouping run unchanged on arrays about 24× shorter (177,373 blobs against 4,218,733 cells at SVD 1.0). `data.NCELLS` becomes the blob count.
- **How `Data` aggregates:** totals and areas sum; per-hectare inputs are area-weighted averages. Each input needs the right rule. Check whatever assumes a real location (`COORD_LON_LAT`, the raster transform) and whatever is read directly at RES1 (the GBF8 layers).
- **Unlike RESFACTOR:** cells go together by similar coefficients, not as neighbours, and a value is the sum of all its cells, not one centre cell scaled.
- **What a blob holds:** totals and shares are exact, and per-hectare values are averages. An individual cell's own value cannot be recovered from the blob alone.
- **Splitting a blob's value back to cells.** All of these keep the blob's total. For example, 120 t GHG over 1,000 ha:
  - **By area (the default):** 0.12 t/ha, so a 150 ha cell gets 18 t. The report already stores per-hectare values, so it needs no extra step.
  - **Each cell's own coefficient × the blob's share (exact):** for overlay work and other cell-level questions. It needs the RES1 inputs read once, but no solve.
  - **Not an equal split:** 120 / 10 = 12 t per cell overstates small cells and understates large ones.
- **For results shared with others:** keep the greedy reassignment of fractional blobs (no solve). A fractional blob spreads a small change thinly over all its cells, where the full solve would pick the best ones, and an overlay would read that spread as real. Measure overlay accuracy on zones outside the blob key (IBRA, SA2) before quoting it.
- **Sparse arrays do not replace this.** They help the dvars (2045: 4.24 M nonzero land entries against 236 M dense), but the coefficients are mostly filled and xarray's sparse support is limited. Use blobs first, and add sparse only if needed.

**4. The dashboard map from blobs.** The report and the dashboard can use the same lookup.

- **Report:** `create_report_layers.py` places values through `index_merc` (pixel → cell). `blob_of_cell[index_merc]` makes it pixel → blob, so nothing expands to 4.2 M cells, and pixels still line up with real cells at RES1. The colour-bar limits, now scaled by `RESFACTOR`, need real areas instead.
- **Browser:** `regions_map.js` already decodes each layer to pixels and colours them in a loop. So a layer can be a small array of blob values, with one `blobIndex` raster loaded once per run: `values[blobIndex[pixel]]`.
- **Size:** a dense layer falls from about 20 MB per year to about 0.95 MB before compression, about 20×. A RES1 report's `map_layers` reached 59 GB across 6,819 files. Sparse layers are already about 0.9 MB through deflate, so blob values must be deflated too (`DecompressionStream`, built into browsers). `blobIndex` size is to be measured.
- **The download button still works:** it already builds its TIFF in the browser with `buildGeoTiff`, so it would fill the pixels from `values[blobIndex]`.
- **Label the output:** a per-hectare TIFF holds blob averages, and it gets used outside the dashboard, where a pixel could be read as that cell's own value. State it in the file name or metadata, and in the dashboard.
- **Look at one first:** render a per-hectare map from real blobs. Scattered blobs may look speckled.

**Order:** fixed blobs must hold up across years first; all of the above depends on them.

**5. GBF8 with many species: keep blobs reasonable at RES1.** For example, 1,000 species targets. Nothing here is tested.

- **Blobs alone do not solve it; the rows are the problem.** The model without species has 331 wide rows and about 21.8 M nonzeros at about 118,000 blobs. 1,000 more rows, each touching a large share of about 5.5 M columns, could reach billions of nonzeros at the rough upper limit. So pair blobs with `BIO_ROW_GENERATION`: blobs shrink the columns, and row generation adds rows only for species that fall short.
- **Options for grouping:**
  - **Species count per cell, in buckets:** one new key level, so few extra blobs. It loses which species a cell holds: two cells with 50 species can differ in the rare one. The blob must then restore both to reach that species' target, and one does nothing for it. Rows stay exact, so this costs accuracy, not validity. Simple, so use it as the baseline.
  - **Species in the SVD signature (start here):** GBF8 rows join the signature automatically, as SNES and ECNES do, and cells with similar species mixes group. Rare species may get lost.
  - **Dual-weighted value:** v_r = Σ π_s · a_{s,r}, one number per cell. Non-binding species drop out. Needs duals from an earlier solve.
  - **Exact key for rare or binding species:** added to any of the above, only where the error asks for it.
- **Test:**
  1. Count blobs for 1,000 species under count buckets and under SVD, with no solve.
  2. Measure mixed presence: how often a blob holds cells with and without a given species.
  3. Run a grouped solve with row generation. A full RES1 reference with GBF8 may not exist, so a smaller region may have to serve.
- **Layers change by year,** so blobs chosen for one year may not fit another. This bears on fixed blobs.

### Open checks

- Structural rows: confirm none are row-scaled before summing them in R (or restore `scale` first).
- Any future spatial-adjacency constraint (for example connectivity) would break the "linear sum over cells" assumption.
- Barrier runs must use crossover for both the aggregated LP and the polishing LP.

### Roadmap

| Step | Work | Effort | Decision it informs |
|---|---|---|---|
| 1 | **Compression-rate curves** on existing RES1 tables (no solve): clusters vs tolerance (0.5–5 %, before / after PCA); strata count with species hashing (all 3k / tight-straddle / π ≠ 0); quantisation levels (1–3 bins) | ~½ day | Is it worth it? Can 3k species be a hard key? |
| 2 | **Single-year prototype** `aggregate.py`: strata, P / R, R·A·P, map-back, Zipkin bound, numpy de-averaging, polishing fallback; hook into `step.py`. Compare **full RES1 vs RES1-clustered (~25×) vs RES5** on one state (or the NECMA / GBCMA area): objective, land-use areas, maps, `bound_report` | days | Does clustering beat RESFACTOR at equal size? |
| 3 | **Multi-year** 2010–2050 with yearly re-stratification | — | Recursion stability |
| 4 | **`CLUSTER` mode in `Data`**, run alongside RESFACTOR | — | Build-time savings |
| 5 | Remove RESFACTOR corrections and the per-`resfactor` GBF3 target table | — | Only after 4 is validated (RESFACTOR is still the fastest debug path and may be in use at CSIRO) |

**Suggested first version:** leave species out (or use GBF2 / GBF3 only). Hard strata = base (m, lu) + masks + regions. Features = profit, GHG, water, yield per ha, quantised. Then add GBF8 as a dual-weighted feature, and promote species to hard keys only where the error bound says so.

**Possible publication:** data-driven exact aggregation for large-scale land-use LPs, with vertex-based de-averaging and multi-year recursion. It is methodologically novel relative to uniform resolution coarsening.

---

## 20261102 — `write.py` refactor: obey the memory cap, survive a failed year, remove remnants, read flat

*Line numbers are for `luto/tools/write.py` at commit `2b7a96f5`. The review was read-only: nothing below has been changed.*

### TL;DR

- The memory cap is a prediction, not a limit, and runs exceed it.
- `max_cell_magnitudes.json` is written only after every task succeeds, so one failed year loses all of it.
- The review also found outdated docstrings, dead code, and bugs that put wrong numbers in the outputs (listed at the end).

### 1. Make write obey the memory cap

**Problem.** Workers are sized from RES5 per-function peaks scaled to the run's resolution. With a 250 GB cap, write still exceeds the cap, so the design cannot be relied on. An older data point: the June RES1 G0005 redo-write used 865 GB under PBS with `WRITE_REPORT_MAX_MEM_MB` at 456 GB in its settings. That figure covers write and report together on older code, so it is an indication, not a measurement of the current design.

**How it works now.** `n_jobs = min(32, budget // (peak_mb + 500))`, with `budget = max(4096, WRITE_REPORT_MAX_MEM_MB − parent RSS)` and `peak_mb = peak_mb_RES5 × (5 / RESFACTOR)²` (lines 71–99, 461–469).

**Why it cannot hold:**

- **The profile is stale.** It dates from 2026-05-30 (line 72), before the later refactors.
- **Some entries look measured with the feature off.** Both GBF8 functions show 1 MB and 1 s (lines 90–91), and `GBF8_TARGET` defaults to `'off'`. They would get the most workers, yet `write_biodiversity_GBF8_scores_species` builds species × NCELLS eagerly (line 5103).
- **Peak is not proportional to cells alone.** It also grows with:
  - species and layers (the GBF3 / GBF4 frames and batches);
  - biodiversity backends (`write_biodiversity_quality_scores`);
  - simulated periods (`period_flows` in `write_area_transition_start_end`).
- **Thread count is uncontrolled.** `write.py` sets no dask scheduler, so each worker runs dask's default thread pool, and peak depends on threads × chunk size.
- **Nothing enforces the cap.**
  - The estimate is made once per tier and never checked against actual use.
  - The `max(4096, ...)` floor and `max(1, ...)` still run a task when the budget is already gone.
  - A single task larger than the budget just runs.
- **The report stage is outside the budget.** `create_report` runs after `write_data` with no such sizing.

**Plan.**

1. Replace the prediction with **admission control**. The parent starts the next task only when the process tree's measured memory plus that task's estimate fits under the cap. Otherwise it waits for a task to finish.
2. Learn the estimates during the run. Record each task's observed peak, so the first year calibrates the later ones. Start conservatively, with one task at a time for an unknown function.
3. Bound the working set inside the heavy functions: set the dask scheduler and thread count explicitly, and batch the species and layer loops by bytes rather than by a fixed count. A cap cannot help if one task alone exceeds it.
4. Free what the parent holds where possible. Workers already share `data` through joblib's memmap.
5. Decide whether the cap also covers `create_report`.

**Done when:** a RES1 write under a 250 GB cap peaks at or below 250 GB by PBS accounting, and a RES5 write with a deliberately low cap stays under it by running slower rather than being killed.

**Also fix:**

- The comment on `WRITE_REPORT_MAX_MEM_MB` in `settings.py` still describes the old "RESFACTOR = 13" estimate.
- `CLAUDE.md` still calls the setting `WRITE_REPORT_MAX_MEM_GB`.

### 2. Keep magnitudes when a year fails

**Problem.** Tasks return their magnitudes to the parent, which accumulates them in the module-level `MAX_CELL_MAGNITUDE` and writes `max_cell_magnitudes.json` only at the end of `write_data` (line 508). `create_report_layers.py:589` needs that file, so one failed task means rerunning every write.

**Proposed idea:** start the maximum at 0 and replace it as each larger value arrives, so a usable file exists at all times.

**Recommended form: one small file per finished task**, `out_<year>/magnitudes/<write_function>.json`. The worker writes it atomically (temp file, then `os.replace`) as its last step, and `save_report_layer` merges all of them at the start. Compared with one running max:

- A rerun replaces that task's own numbers. A running max cannot shrink after a wrong value from a failed or changed run.
- Parallel workers never contend for one file.
- The file doubles as a "this task finished" marker, so a resumed write can skip finished tasks, which is what actually avoids the rerun.
- The parent stops accumulating lists in memory.

**Details to keep:**

- Store both ends, `[min, max]`. An initial 0 would change the colour bar: all-positive layers would start from 0 instead of their real minimum, and all-negative layers would end at 0. Start from empty, not 0.
- `get_mag` takes quantiles, while water and the start-to-end transition take true min / max. The merge's min-of-mins and max-of-maxes matches what `create_report_layers.py` does now.
- Keep the NaN → 0 cleaning, which `write_data` applies at line 507.
- Update `docs/CLAUDE_OUTPUT.md` § "Colorbar Range: MAX_CELL_MAGNITUDE Design".

### 3. Remove the temp-dir remnants

The design that saved species layers to a temp dir and concatenated them has been replaced by per-batch chunk directories.

| Item | State | Action |
|---|---|---|
| `concat_tmp2nc` (line 181) | No callers in `luto/` | Remove |
| `import glob` | Used only by `concat_tmp2nc` | Remove with it |
| Mention of `concat_tmp2nc` in the `save2chunk` docstring (line 165) | Stale | Reword |
| `tmp_dir` parameter of `_save_fullsize_layers` (lines 4222, 4254) | Stale name; it is the chunk dir | Rename |
| "Set up region levels and tmp dirs" comments (lines 4115, 4582) | Stale | Reword |
| `*_chunks` dirs, `manifest.json`, `save2chunk` | **Live**: read by `create_report_layers.py` and `create_report_data.py` | Keep |

### 4. Update docstrings to the current design

Each of these contradicts what the code does now:

| Line | Says | Code does |
|---|---|---|
| 551 | `n_jobs = floor(WRITE_MEM_BUDGET_MB / peak_delta_mb)` | That setting does not exist; the formula is at 468–469 |
| 168 | Magnitude "computed before writing" | `get_mag` runs after the write (176) |
| 248–250 | Chunks "stay near target_mb" | Sized before later broadcasts multiply them |
| 48 | `ag_quantity` "imported but skip" | It is used |
| 598 | Mosaic "reflects LP allocation, not existing installations" | Argmax (631) runs after the injection (615) |
| 812 | "No dvar file exists" | Line 665 writes it every year |
| 867, 3633, 4055, 4524 | `-> np.ndarray` / `-> None` | They return tuples |
| 1133, 1136 | "Can be freed"; "never builds full 4D" | The lazy graph keeps it alive; 1143–1146 build it eagerly |
| 1039 | "None values" | It filters NaN |
| 1674–1676 | "(am, lm, lu, cell)" | (am, cell) |
| 1882 | "1 t CO2e" | The threshold is 1e-3 |
| 3558 | Writes "to VUE_modules" | Writes to `data.path` |
| 3605 | Mentions a mosaic | There is none |
| 3671, 4079 | "No chunking"; "Unify chunk" | 3671 calls `chunk_unify_size`; SNES has no chunking |
| 4504, 4869 | "Magnitudes from chunk dirs" | They accumulate in the loop |
| 5037–5038, 5235–5236 | "Skip writing" | The am branch writes an ALL fallback (5057, 5255) |

`write_data`, `write_settings`, `create_report` and `save_csv` have no docstring.

### 5. Readability: keep functions flat

**Principle:** long plain top-to-bottom sections, few extracted helpers. A helper stays only if it is truly shared and its name saves reading.

**Inline:**

- `_save_layers` (both transition writers)
- `_make_exist_cost_da`, `_expand_exist`
- `_minmax`
- ECNES's `_score_df` and `_valid_layers`, which are redefined on every loop pass (lines 4645, 4677)

**Keep:** `_flow_report`, `_chained_blocks`, and the shared top-level `save2nc`, `save2chunk`, `get_mag`, `add_all`.

**Make consistent:**

- `to_region_and_aus_df` and `bio_to_region_and_aus_df` are the same loop (lines 264, 300). One function is enough.
- The GBF3 / SNES / ECNES tails (lines 3889–4033, 4370–4502, 4736–4867) are nearly line-for-line copies. This is the one new shared helper that looks justified.
- SNES differs from the others without an evident reason: it keeps `Type='ALL'` in its sum chunks (4342 vs 3877, 4722) and uses layer order `lm, lu, species` rather than `species, lm, lu`. NVIS keeps `Target_by_Percent` where the others rename it.
- `write_transition_nonag2ag` follows a different design from the two ag writers: NRM only, no `region_level`, its own chunking. Cost thresholds also differ (1e4 at 1859, 1000 at 2087).
- Five identical blocks at 1482–1506; a branch that differs only by arguments at 2875–2900; repeated blocks at 2913–2933 and 3024–3044.
- `combinations` is imported locally three times.
- Rename single-letter variables (`D, q, g, c, v, n, A, s, e, t, l, P, f`). Only `m, r, j, k` stay, with `x` for the LP solution.

**Dead code, for the owner to decide on deletion:**

- `process_chunks` (338): no callers
- `nonag2ag_cost_jms_AUS` (1187)
- `nonag_as_dry` (3075)
- `ghg_df_AUS` alias (2662)
- `non_ag_quantity` import (56)
- `yr_cal_sim_pre=` parameters (1703, 1930, 2149): no caller passes them
- `add_all` at 2961, 2978: ALL is dropped by the inner join
- `.replace` at 3030, 3037, 3044: no-op on names
- Renames with no matching column at 2546, 3048, 3523
- Empty Bio section (1921–1925)

### Bugs found during the review (not fixed)

Fix these first, or separately from the refactor, so that output changes are not mixed with code moves. None has been confirmed against a run's output files yet.

**Confirmed by reading the code:**

| Line | Output affected | Cause |
|---|---|---|
| 2992–2995 | `Water yield inside LUTO` and `Water Net Yield` in the watershed table ×2 | The filter removes `lm` and `am` ALL rows but not `lu` ALL rows, from frames built with `add_all`. This can make a missed water limit look met in the report; the solver is not affected |
| 3612–3614 | `xr_biodiversity_GBF2_priority_sum` map inflated: ag ×4, non-ag ×2, am ×8 | Sums over `lm` / `lu` / `am` after `add_all` (3455–3457) already added ALL slices |
| 1262, 1533 | Sum Profit omits renewables | `raw_profit_am_pre` uses the matrices zeroed at 1258–1260 and is never updated, while `xr_profit_am` includes renewables |
| 3475–3511 | GBF2 pseudo rows lack `region_level` | The same defect `a05cd4c6` fixed for quality. The report groups on this column; no crash has been reproduced |

**From the review only, still to check:**

- **Outside-LUTO climate-change impact (2950, 2962):** always zero when `WATER_CLIMATE_CHANGE_IMPACT = 'on'`. Both lines select the base year, while `water.py:532` uses `yr_cal`. The intent is unverified.
- **Switch crosstab (2563):** subtraction without `fill_value` turns a land use present on only one side into NaN, and the query then removes it.
- **National totals (283→288, 322→328, 1794→1833):** AUS rows sum regions already filtered at |v| > 1, so they are slightly low and later 1e-3 GHG filters have no effect.
- **Signed filters (3830, 3846, 3862, 4217, 4681):** a signed `> 1` drops negative-score layers, while `to_region_and_aus_df` uses `abs`.
- **Mask file (3535):** check-then-write across workers on the same file.

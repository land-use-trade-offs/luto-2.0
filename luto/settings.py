# Copyright 2025 Bryan, B.A., Williams, N., Archibald, C.L., de Haan, F., Wang, J., 
# van Schoten, N., Hadjikakou, M., Sanson, J.,  Zyngier, R., Marcos-Martinez, R.,  
# Navarro, J.,  Gao, L., Aghighi, H., Armstrong, T., Bohl, H., Jaffe, P., Khan, M.S., 
# Moallemi, E.A., Nazari, A., Pan, X., Steyl, D., and Thiruvady, D.R.
#
# This file is part of LUTO2 - Version 2 of the Australian Land-Use Trade-Offs model
#
# LUTO2 is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# LUTO2 is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# LUTO2. If not, see <https://www.gnu.org/licenses/>.



""" LUTO model settings. """



# ---------------------------------------------------------------------------- #
# LUTO model version.                                                          #
# ---------------------------------------------------------------------------- #

VERSION = '2.4'  # The version of the LUTO model that made this run.


# ---------------------------------------------------------------------------- #
# Directories.                                                                 #
# ---------------------------------------------------------------------------- #

INPUT_DIR = 'input'  # Folder of the model-ready input data, relative to the repository (written by dataprep.py, read by data.py).
OUTPUT_DIR = 'output'  # Folder the runs are written to, one timestamped sub-folder per run.
RAW_DATA = '../raw_data'  # Folder of the raw source data that dataprep.py turns into INPUT_DIR; not read during a run.

# A relative directory is relative to the repository (the folder that holds luto/), never to the working directory
import pathlib
_repository = pathlib.Path(__file__).resolve().parents[1]
INPUT_DIR = (_repository / INPUT_DIR).resolve().as_posix()
OUTPUT_DIR = (_repository / OUTPUT_DIR).resolve().as_posix()
RAW_DATA = (_repository / RAW_DATA).resolve().as_posix()

# ---------------------------------------------------------------------------- #
# Scenario parameters.                                                         #
# ---------------------------------------------------------------------------- #

# Climate change assumptions. Options include '126', '245', '370', '585'
SSP = '245'
# The Representative Concentration Pathway of the climate change impact on yield, e.g. 'rcp4p5': it picks the yield
# impact file (FAO GAEZ v4) and nothing else. The water yield and GBF8 inputs are read by SSP
# (water_yield_ssp370_..., bio_GBF8_ssp370_...). GAEZ v4 has RCP 2.6, 4.5, 6.0 and 8.5 and no RCP 7.0, so SSP '370'
# reads the RCP 6.0 yield impacts, the nearest pathway GAEZ offers (somewhat cooler than 7.0: its yield impacts are a
# little understated). (Named RCP until 2026-11-17.)
YIELD_RCP = 'rcp' + SSP[1] + 'p' + SSP[2]
if YIELD_RCP == 'rcp7p0':
    YIELD_RCP = 'rcp6p0'

# Set demand parameters which define requirements for Australian production of agricultural commodities
SCENARIO        = 'SSP' + SSP[0]     # SSP1, SSP2, SSP3, SSP4, SSP5
DIET_DOM        = 'BAU'              # 'BAU', 'FLX', 'VEG', 'VGN' - domestic diets in Australia
DIET_GLOB       = 'BAU'              # 'BAU', 'FLX', 'VEG', 'VGN' - global diets
CONVERGENCE     = 2050               # 2050 or 2100 - date at which dietary transformation is completed (velocity of transformation)
IMPORT_TREND    = 'Trend'            # 'Static' (assumes 2010 shares of imports for each commodity) or 'Trend' (follows historical rate of change in shares of imports for each commodity)
WASTE           = 1                  # 1 for full waste, 0.5 for half waste
FEED_EFFICIENCY = 'BAU'              # 'BAU' or 'High'

# Whether the demand of sugar, winter cereals and winter oilseeds is multiplied by the AusTIMES pathway of the GHG limit
# (INPUT_DIR/AusTIMES_demand_multiplier.xlsx: 1 up to 2025, then rising, e.g. sugar x 1.34 by 2050 on 'low').
# TEMPORARY, for the 2010 base only: set False with YR_CAL_BASE = 2021; removed once the base is flipped to 2020-21
# (docs/FUTURES.md, 20261127).
APPLY_DEMAND_MULTIPLIERS = True

# TEMPORARY, for the 2020-21 base (docs/FUTURES.md, 20261126). Whether each on-land commodity's demand path is
# multiplied by base-year production / the demand file's base-year value: demand then equals production in the base
# year and keeps the file's growth after it. Needed while the demand file is built on the 2010 base; with it on, the
# demand depends on everything the base-year production depends on (RESFACTOR, STUBBLE_GRAZING, the yield settings).
# Off-land commodities keep the file's path. Why: docs/FINDINGS.md, 20261126 ('the demand file does not fit').
DEMAND_REANCHOR_TO_BASE_YEAR = False

# Demand source for the on-land commodities. 'food demand model' (default): demand_projections.nc for every commodity, as before.
# ABARES requires YR_CAL_BASE = 2021, DEMAND_REANCHOR_TO_BASE_YEAR = True and APPLY_DEMAND_MULTIPLIERS = False.
# 'ABARES': the commodities in DEMAND_ABARES_MAP_FILE follow the ABARES Agricultural Commodities series built by
# input/Nick_build/scripts/abares_demand.py; the rest keep the projections above. Each mapped path is base-year production x the series / its mean
# over DEMAND_ABARES_ANCHOR, on one of three bases:
#   'production' (crops): from DEMAND_ABARES_FIRST_YEAR to DEMAND_ABARES_LAST_YEAR; after it, demand_projections.nc's own growth
#                (PRODUCTION, without the demand multipliers);
#   'herd'       (beef and sheep meat, beef live export, wool, dairy): x the per-head output index pi(y) (LUTO's productivity trend,
#                weighted by base-year production) in every year; after the last year the herd follows DEMAND_ABARES_HERD_AFTER_LAST;
#   'exports'    (live sheep): ABARES's live export numbers, held at the last year's value after it.
# The years between the base year and the first year are interpolated geometrically.
DEMAND_SOURCE = 'food demand model'            # 'ABARES' or 'food demand model'
DEMAND_ABARES_FILE = 'Nick_build/abares_demand/demand_abares.csv'  # relative to INPUT_DIR, or an absolute path
DEMAND_ABARES_MAP_FILE = 'Nick_build/abares_demand/demand_abares_map.csv'
DEMAND_ABARES_ANCHOR = (2017, 2025)            # financial years, inclusive: the production calibration window
DEMAND_ABARES_FIRST_YEAR = 2028                # first year on the ABARES series (FY2027-28); the years before it are interpolated
DEMAND_ABARES_LAST_YEAR = 2031                 # last year of the ABARES outlook
DEMAND_ABARES_HERD_AFTER_LAST = 'HOLD'         # 'HOLD': the herd stays at its DEMAND_ABARES_LAST_YEAR level;
                                               # 'FILE': the herd follows DEMAND_ABARES_HERD_FILE's growth from DEMAND_ABARES_LAST_YEAR
DEMAND_ABARES_HERD_FILE = None                 # 'FILE' only: csv, 'series' column (the herd series names of DEMAND_ABARES_FILE), one column per year

# Productivity trend; 
PRODUCTIVITY_TREND = 'BAU'           # 'BAU', 'LOW', 'MEDIUM', 'HIGH', 'VERY_HIGH'


# Add CO2 fertilisation effects on agricultural production from GAEZ v4
CO2_FERT = 'off'   # 'on' or 'off'

# Number of years over which to spread (average) soil carbon accumulation (from Mosnier et al. 2022 and Johnson et al. 2021)
CARBON_EFFECTS_WINDOW = 60 # 50, 60, 70, 80, or 90
'''
Available options are  50, 60, 70, 80, 90 years. This is the number of years over which to spread (average) 
soil carbon accumulation. 

The logic is that carbon accumulation after tree planting over time follows an S-shaped curve,
with rapid accumulation in the first few decades, then slowing down as it approaches a new equilibrium.

For example, by setting the CARBON_EFFECTS_WINDOW to 50 years, LUTO will take the total co2 sequestration
for the first 50 years after planting and then use the average as the annual sequestration rate in the model.

It annualises regrowth (plantings, soil carbon, HIR, Destocked) and is not applied to clearing.
'''


# Fire impacts on carbon sequestration
RISK_OF_REVERSAL = 0  # Risk of reversal buffer under ERF (reasonable values range from 0.05 [100 years] to 0.25 [25 years]) https://www.cleanenergyregulator.gov.au/ERF/Choosing-a-project-type/Opportunities-for-the-land-sector/Risk-of-reversal-buffer
'''
As of 20260318, RISK_OF_REVERSAL is set to 0 and just use the 5% ERF risk of reversal, as per Brett's comment in 
the LUF 2026 scenario runs document: "I suggested that we drop the fire risk and just use the 5% ERF risk of reversal. 
Doubling up is very conservative and leads to more area reqd to meet targets. You still want both on?"
'''


FIRE_RISK = 'med'   # Options are 'low', 'med', 'high'. Determines whether to take the 5th, 50th, or 95th percentile of modelled fire impacts.
""" 
Mean FIRE_RISK cell values (%)
- FD_RISK_PERC_5TH    80.3967
- FD_RISK_MEDIAN      89.2485
- FD_RISK_PERC_95TH   93.2735 

"""


# ---------------------------------------------------------------------------- #
# Economic parameters
# ---------------------------------------------------------------------------- #

# Amortise upfront (i.e., establishment and transitions) costs
AMORTISE_UPFRONT_COSTS = False


# Discount rate for amortisation
DISCOUNT_RATE = 0.07     # 0.05 = 5% pa.

# Set amortisation period
AMORTISATION_PERIOD = 30 # years

# Scenario multiplier for land-use transition costs (establishment + water license + carbon penalty).
# 1 = baseline; <1 cheaper switching; >1 higher barrier. Applied on top of data.TRANS_COST_MULTS.
TRANSITION_COST_MULT = 1

# Scenario multiplier for technical-adoption ceilings (Asparagopsis, Precision Ag, AgTech EI, Biochar).
# 1 = baseline; <1 tighter ceilings; >1 relaxed ceilings (capped at 1.0 to stay a valid proportion).
TECH_ADOPT_MULT = 1

# Observed ag-management adoption caps (DCCEEW baseline calibration run). None = off (no caps).
# Otherwise a path under INPUT_DIR to the caps file built outside LUTO (e.g. 'Nick_build/ag_mgt_caps/caps.csv').
# Each (option, land use) with rows is limited to min(current limit, observed cap); the cap is held flat after the
# file's last year, and an (option, land use) with no rows keeps its current limit.
AG_MANAGEMENT_OBSERVED_CAPS = None

# Whether ag-management adoption may rise above its base-year level. True (default): the usual limits apply.
# False (calibration and gate runs): each option is held at most at its base-year adoption on every cell, in every
# year: 0 for every option, since nothing is adopted in the base year (the base-year emission factors, calibrated to
# the national inventory, already embody the adoption of that year).
AG_MANAGEMENT_ADOPTION_ABOVE_BASE = True

# Set whether to use demand elasticity when calculating commodity prices
DYNAMIC_PRICE = True



# ---------------------------------------------------------------------------- #
# Model parameters
# ---------------------------------------------------------------------------- #

# Optionally coarse-grain spatial domain (faster runs useful for testing). E.g. RESFACTOR 5: a model cell is the land-use
# cells of a 5 x 5 block (docs/FINDINGS.md, 20261119 'coarse inputs'); its gaps to RES1: 20261120 ('a coarse run'), 20261125
RESFACTOR = 5        # set to 1 to run at full spatial resolution, > 1 to run at reduced resolution.

YR_CAL_BASE = 2010
'''
The base year: the year the input maps, economics and factors describe (year index 0). Years are labelled by the financial
year they end (LUTO year Y = FY ending Y). Every year of SIM_YEARS is after it.
TEMPORARY: a choice of two while the bases are compared; one base year once it is flipped to 2020-21.
- 2010: every input from INPUT_DIR (the NLUM 2010-11 base).
- 2021: the inputs that describe the base year are read from INPUT_DIR/Nick_build/<dataset>/ instead: 22 files (land use and
  land management maps, eligibility, crop and livestock economics, emission factors, pasture productivity, the filled climate
  change impact multipliers, water delivery and licence prices, the productivity trend, domestic water use), the per-type
  stocking k (in place of LVSTK_K_FILE) and the feed per head it was calibrated with. Every other input is read from
  INPUT_DIR as for 2010. Each is chosen at its own read line in luto/data.py, {base year: file}[YR_CAL_BASE]; their
  block-mean caches carry '_2021' (input/_cache).
  A 2020-21 run sets seven settings together:
    YR_CAL_BASE = 2021
    SIM_YEARS after 2021, e.g. [2022, 2023, 2024] + list(range(2025, 2051, 5)) (a year before the base year stops the run)
    STUBBLE_GRAZING = True                 (the 2020-21 livestock map is calibrated with sheep grazing cereal stubble)
    DEMAND_REANCHOR_TO_BASE_YEAR = True    (the demand file is built on the 2010 base)
    APPLY_DEMAND_MULTIPLIERS = False       (the AusTIMES demand multipliers are not carried to the 2020-21 base)
    HIR_EXISTING_PROJECTS = True           (the registered HIR projects close their land to new HIR)
    CROP_GHG_INVENTORY_FIELDS = True       (crop residues, field burning and rice CH4 counted from the model's own crops)
  A 2010 run sets none of them: it takes the old inputs and every default.
Any other year has no inputs: Data fails at the first of those read lines.
'''

# The step size for the temporal domain (years). For a 2021 base: [2022, 2023, 2024] + list(range(2025, 2051, 5)),
# FY2022-24 annually (historical years, where the GHG rows are benchmarks), then every five years to 2050.
SIM_YEARS = list(range(2020, 2051, 5))

# Whether the base year's outputs (out_<YR_CAL_BASE>) are written alongside the solved years. A run that solves no
# year then writes the base year only.
WRITE_BASE_YEAR = False

# Define the objective function
OBJECTIVE = 'maxprofit'   # maximise profit (revenue - costs); over-production is capped by the hard demand bounds (DEMAND_BOUNDS)
# OBJECTIVE = 'mincost'  # minimise cost (transitions costs + annual production costs)

DEMAND_BOUNDS = {
    # Commodities need relaxation
    'sheep lexp':               [1.0, 1.0],     # Food demand model only. ABARES uses a zero floor, no cap and zero export revenue from 2029.
    'sheep meat':               [1.0, 1.0],     # Meat and wool are co-produced in biologically fixed ratios, so either overproduce meat (~2.5 times), or
    'sheep wool':               [0.1, 1.5],     # underproduce wool (0.8 times).
    
    # Commodities with no relaxation (one-to-one land-use to commodity)
    'apples':                   [1.0, 1.0],
    'beef lexp':                [1.0, 1.0],
    'beef meat':                [1.0, 1.0],
    'citrus':                   [1.0, 1.0],
    'cotton':                   [1.0, 1.0],
    'dairy':                    [1.0, 1.0],
    'grapes':                   [1.0, 1.0],
    'hay':                      [1.0, 1.0],
    'nuts':                     [1.0, 1.0],
    'other non-cereal crops':   [1.0, 1.0],
    'pears':                    [1.0, 1.0],
    'plantation fruit':         [1.0, 1.0],
    'rice':                     [1.0, 1.0],
    'stone fruit':              [1.0, 1.0],
    'sugar':                    [1.0, 1.0],
    'summer cereals':           [1.0, 1.0],
    'summer legumes':           [1.0, 1.0],
    'summer oilseeds':          [1.0, 1.0],
    'tropical stone fruit':     [1.0, 1.0],
    'vegetables':               [1.0, 1.0],
    'winter cereals':           [1.0, 1.0],
    'winter legumes':           [1.0, 1.0],
    'winter oilseeds':          [1.0, 1.0],
}
'''
Dictionary of [lb, ub] bound multipliers for hard demand constraints. [lb, ub] = [1.0, 1.0] means the model must
hit the demand target exactly. Values > 1.0 allow overproduction; values < 1.0 allow underproduction.

Livestock co-production note: sheep (and beef) land-use cells simultaneously produce multiple commodities
(sheep: meat + wool + live exports) in biologically fixed ratios that differ from demand ratios.
The anchor commodity is wool (tight [1.0, 1.0]); meat must be given a wide UB because:
  - biological median meat/wool ratio = 1.856, but demand meat/wool = 1.60-1.75 (and declining)
  - soft-demand run shows sheep meat overshoots up to 2.23x by 2050 when wool demand is met
  - setting UB=2.34 (= 2.23 * 1.05 safety margin) avoids infeasibility across all years 2010-2050
Crops are one-to-one land-use to commodity — keep at [1.0, 1.0].
See docs/FINDINGS.md, 20260519 ('Hard vs Soft Demand Constraints').
'''

RESCALE_FACTOR = 1e3
'''
All input data before feeding into the solver is rescaled in the range between 0 and this factor.
This is to avoid numerical issues with the solver when dealing with very small/large numbers. 
E.g., the water yield for some cells is 10t but the Biodiversity-score is 1e-7, making the 
the model sensitive to variations in input data. 
'''

BOUND_PROP_REL_TOL = 1e-6
'''
Relative margin of the pre-solve bound propagation (solvers/row_bounds.py). Every row's activity interval [lo, hi]
over the column box is compared with its rhs within a per-row margin
    max(10 * FEASIBILITY_TOLERANCE, BOUND_PROP_REL_TOL * max(|rhs|, sum |a| * |bound|))
— relative to the magnitude of the row's terms, because the rounding of the sum grows with them, and never under the
solver's own tolerance, so a row called IMPOSSIBLE is beyond anything the engine could accept. A row inside the margin
is TIGHT or NEAR_REDUNDANT and always kept.
'''

BOUND_PROP_DROP_FAMILIES = []
'''
The row families whose REDUNDANT rows are dropped before the model is built, e.g.
['GBF3_NVIS', 'GBF4_SNES', 'GBF4_ECNES', 'GBF8']. A redundant row is satisfied by every point of the column box, so
dropping it is exact: the solution does not change, and the dropped rows appear in shadow_prices_<year>.csv priced 0
with dropped = True. Every row is classified and reported (bound_report_<year>.csv) whatever this list holds;
impossible and tight rows are never dropped. Worth listing only families with many rows.
'''

BOUND_PROP_ON_IMPOSSIBLE = 'stop'
'''
What a year does when some row is IMPOSSIBLE over the column box (bound_report_<year>.csv names each with its shortfall):
 - 'stop'  : stop before building the model — no solve can succeed — the way an infeasible year stops the run
 - 'solve' : report it and solve anyway
'''

ELASTIC_FAMILIES = []
'''
Row families solved elastic: each row gets a shortfall column at ELASTIC_PENALTY (tables.relax) instead of
making the year infeasible; the rows that fall short are listed in out_<year>/shortfall_<year>.csv. Empty = every row
hard. ONE mechanism for every policy family, so listing them all with ELASTIC_PASS1_COST_SCALE = 0 is an infeasibility
diagnosis: pass 1 names the rows, family by family, that cannot hold together. An equality row (demand) gets a column
each way (production short of, or over, the demand). The structural rows — node balance, source cap, ag-mgt link — are
not families here and are never relaxed: a cell cannot hold more than its area.
Available: 'GBF2', 'GBF3_NVIS', 'GBF4_SNES', 'GBF4_ECNES', 'GBF8', 'ghg', 'water', 'demand', 'renewable',
           'ag_mgt_adoption', 'regional_adoption_ag', 'regional_adoption_nonag', 'regional_adoption_nonag_sum',
           'renewable_ceiling'
Design of the elastic rows and the two-pass step: docs/FINDINGS.md, 20261008.
'''

ELASTIC_DROP_SHORT = False
'''
True: the elastic solve is PASS 1 of two (the two-pass step). The rows it leaves short are removed (their targets
cannot be met together with the rest of the year — still scored by the writers), every other elastic row is made hard
(its shortfall column fixed at 0), and the year is solved again; that solution is the one stored. Never infeasible:
pass 1's solution meets every row kept. out_<year>/shortfall_<year>.csv keeps pass 1's shortfall, with `dropped`.
False: the elastic solve is stored as it is (the rows short at the penalty's price). The same for every row that may
fall short, built up front or generated (BIO_ROW_GENERATION): one drop point.
'''

ELASTIC_DROP_TOL = 1e-4
'''
The drop of the two-pass step (ELASTIC_DROP_SHORT, step.solve_step): after pass 1 a relaxed row — built up front or
generated — is switched off when its shortfall is over this fraction of its target. Pass 1 is an interior point
(ELASTIC_PASS1_PARAMS: barrier without crossover), whose residue is ~1e-6: a shortfall under this is residue, not a miss.
(ROWGEN_SHORT_TOL, in the row-generation block, only says whether a target is short at a solution, for the rounds.)
'''

ELASTIC_PASS1_PARAMS = [(0, 2, 0, -1, -1)]
'''
The solve attempts of PASS 1 of the two-pass step (as RETRY_PARAMS: NumericFocus, Method, Crossover, Presolve,
BarHomogeneous). Barrier WITHOUT crossover: pass 1 only has to say which rows fall short, an interior point says it,
and crossover on a 7 M-column model has run for hours; no simplex fallback (a failed barrier stops the year rather than
running 20 h of simplex). A shortfall under ELASTIC_DROP_TOL of the target is barrier residue, not a miss. Pass 2 uses
RETRY_PARAMS.
'''

ELASTIC_PASS1_COST_SCALE = 1.0
'''
The economic part of the objective in PASS 1 of the two-pass step (ELASTIC_DROP_SHORT, and GBF8 row generation's own
pass 1), as a factor on it; the shortfall penalty (ELASTIC_PENALTY) is untouched. 1.0: pass 1 trades cost against
shortfall, so a row left short is one whose target costs more than the penalty to meet — an ECONOMIC verdict, not a
proof of infeasibility. A small factor (e.g. 1e-4): FEASIBILITY-FIRST — the penalty outweighs the cost by ~1/factor,
so pass 1 minimises the shortfall with the cost only breaking ties, and the rows it leaves short are the ones that
cannot be met together with the rest of the year. Pass 2 then restores the full cost (and runs even when nothing is
short, so the stored solution and objective are the full-cost ones): every row kept is met at least cost.
'''

ELASTIC_PENALTY = 1e10
'''AUD per unit of shortfall (1e10 = 10 bn AUD for a target missed in full): large enough that a target is missed only
where it cannot be met, not merely where meeting it is expensive; larger widens the objective's range (conditioning).'''





# ---------------------------------------------------------------------------- #
# Geographical raster writing parameters
# ---------------------------------------------------------------------------- #
WRITE_OUTPUTS = True                        # Whether to write outputs (e.g., GeoTIFFs) at the end of the run. Set to False to skip output writing (e.g. when doing a quick test run or debugging an infeasible year).
WRITE_DEBUG_MPS = False                     # True: every year's first Gurobi model is written to <run>/debug_model_<base>_<year>.mps BEFORE the solve (solvers/reports.save_model_to_disk),
                                            #   for the post-mortem of a year that never finishes. ~5 GB and ~1 min per year at RES5, on the run's own disk — a debugging
                                            #   mode, off for a study wave (the file is kept unless the job deletes it).

WRITE_REPORT_MAX_MEM_MB = 64 * 1024         # The maximum memory (in MB) to use for writing report layers.
                                            #   Estimated based on the 0.5 GB MEM usage when RESFACTOR = 13
                                            #   (for example, for RESFACTOR = 5, the MEM usage will be 0.5 * (13/5)^2 = 3.4 GB).
                                            #   Peak memory of the write: docs/FINDINGS.md, 20260521, 20260722.

WRITE_CHUNK_SIZE = 4096                     # The processing size of each chunk during writeing process.
                                            #   E.g., layer of ~200 k cells (under chunk size of 1024) will create ~200 chunks.
                                            #   This makes memory usage to be ~1/200 of the original size.

                                            # ---- Biodiversity score/layer writing -------------------------------
                                            # 'off'      : skip entirely.
                                            # 'all'      : every species/community/vegetation group in the input CSV.
                                            # 'selected' : only the entries the model actually constrained, i.e. the
                                            #              same set the solver uses (region mode, selected regions,
                                            #              exclude lists and target dicts all applied). Independent of
                                            #              whether the matching GBF*_TARGET is on.
                                            # 'on' is accepted as a legacy alias for 'all'.
WRITE_GBF3_NVIS  = 'off'                    # 'off' | 'all' | 'selected'. Biodiversity GBF3 NVIS scores and map layers.
WRITE_GBF4_SNES  = 'off'                    # 'off' | 'all' | 'selected'. 'all' writes ~2000 species and takes ~5 hours.
WRITE_GBF4_ECNES = 'off'                    # 'off' | 'all' | 'selected'. Biodiversity GBF4 ECNES scores and map layers.


# ---------------------------------------------------------------------------- #
# Gurobi parameters
# ---------------------------------------------------------------------------- #

# Print detailed output to screen
VERBOSE = 1

# Number of threads to use in parallel algorithms (e.g., barrier). PBS_NCPUS is the requested CPUs on GADI hpc.
THREADS = 32

# Threads for the get_* calls of a solve step (solvers/row_inputs.py: get_row_inputs, get_economics), in two waves.
LOADING_THREADS = 4
'''
The calls read the one large Data and return large arrays (GBs at RES1), so threads, not processes: threads share
them, processes would have to pickle them. Measured 2026-11-19 (RES1, one step): 222 s one after another, 124 s with 4
threads, 128 s with 8, every result identical; nothing gained past 4 (part of each call holds the GIL, and the array
work competes for memory bandwidth). 1 = one after another. See docs/FINDINGS.md, 20261123 ('a RES1 step's work').
'''

# Primal feasibility tolerance — defines the solver precision granule.
# ROUND_DECIMALS is derived from this: floor-truncation keeps digits down to
# this precision, so lb values are exact multiples of FEASIBILITY_TOLERANCE.
# Snap threshold for near-zero bounds and near-degenerate windows = FEASIBILITY_TOLERANCE * 10.
FEASIBILITY_TOLERANCE = 1e-6
''' Primal feasibility tolerance - Default: 1e-6, Min: 1e-9, Max: 1e-2'''

OPTIMALITY_TOLERANCE = 1e-6
''' Dual feasibility tolerance - Gurobi default: 1e-6, Min: 1e-9, Max: 1e-2.
How much improvement a solve may leave on the table: the objective is million AUD and a column a share (0-1), so
1e-2 let Gurobi stop with a column still worth up to $10,000. 1e-2 until 2026-11-20; 1e-6 since: on the cached RES1
grouped 2010 -> 2050 step, barrier unchanged (212 iterations), crossover 89 s -> 30 s, objective unchanged.
See docs/FINDINGS.md, 20261120.'''

BARRIER_CONVERGENCE_TOLERANCE = 1e-5
'''
Barrier stops when the RELATIVE duality gap falls below this tolerance:
  |dual_obj - primal_obj| / (1 + |primal_obj|) < BarConvTol
 - Primal obj: objective at the current interior feasible point — a LOWER bound on the true
   maximum (the model has achieved at least this much; the true optimum could be higher).
 - Dual obj: derived from dual variables — an UPPER bound on the true maximum (the model
   cannot exceed this; ideally converges down toward the primal as the gap closes).
Range from 1e-2 (fast, loose) to 1e-8 (slow, tight; Gurobi default).
 - 20260606: relaxed to 1e-3 for a while, back at 1e-5 once the real cause (a non-ag -> ag transition-cost bug) was
   fixed (docs/FINDINGS.md, 20260606).
'''

SCALE_FLAG = 2
''' 
Scales the rows and columns of the model to improve the numerical properties of 
the constraint matrix. -1: Auto, 0: No scaling, 1: equilibrium scaling (First scale each 
row to make its largest nonzero entry to be magnitude one, then scale each column to 
max-norm 1), 2: geometric scaling, 3: multi-pass equilibrium scaling. Testing revealed 
that 1 tripled solve time, 3 led to numerical problems.
 - 20261118: 0 -> 2. It works on top of the row rescale of row_builder.contract, which evens out the ROWS; cell
   grouping then sums a column over its blob's cells, so the COLUMNS differ by the blob's size (1 to tens of thousands
   of cells) and the matrix range grows from 7 to 11-12 orders of magnitude. On the grouped RES1 model (2045 -> 2050):
   159 barrier iterations against 246, the solve 536 s against 837 s, the same objective. Not yet measured on a model
   without cell grouping. See docs/FINDINGS.md, 20261118.
 - 20261123: 3 is a setting to retry a failed year with, not a default. It got three RES1 solves through that fail
   with 2 (2021 twice, 2042), and took 39 % more work on a year that solves with 2 (2022: 669 against 456 barrier
   iterations, the same answer). The "numerical problems" above were on an earlier formulation. See docs/FINDINGS.md,
   20261123 ('RES1 years that fail in barrier').
'''

RETRY_PARAMS = [
    (0, 2, -1, -1,  1),   # NF, Method, Crossover, Presolve, BarHomogeneous: the homogeneous barrier (2026-11-18)
    # (0, 1,  0, -1, 0 ), # Fallback to dual simplex, which is VERY SLOW !!
]
'''
List of solve attempts to try in order, per year. Each entry MUST be a
(NumericFocus, Method, Crossover, Presolve, BarHomogeneous) tuple.

NumericFocus:
    0 = automatic (slight preference for speed); 1-3 = increasingly careful.
    NF=0 is safe for all attempts since geometry mean rescaling (2026-05)
    keeps LHS/RHS coefficients well within Gurobi's recommended range.

Method:
    -1 = automatic, 0 = primal simplex, 1 = dual simplex, 2 = barrier,
     3 = concurrent, 4 = deterministic concurrent, 5 = det. concurrent simplex.

Crossover:
    -1 = automatic, 0 = off, 1/2/3 = forced variants.
    Converts a barrier interior-point solution to a vertex; can be slow on
    large models. Use -1 (auto) as a fallback if barrier stagnates.

Presolve:
    -1 = automatic, 0 = off, 1 = conservative, 2 = aggressive.
    The default barrier attempt leaves it automatic (-1). Presolve was observed
    to introduce numerical errors that can make the homogeneous barrier declare
    false infeasibility; 0 (off) avoids that, at the cost of the barrier
    factorising the raw, degenerate flow equalities (docs/FINDINGS.md, 20260606).
    Safe to enable for simplex (Method=0 or 1).

BarHomogeneous:
    -1 = automatic, 0 = off, 1 = on.
    ON since 2026-11-18. At RES1 with cell grouping and the GHG rows the plain barrier diverged twice on the 2025
    model (converging to about iteration 300, then a jump back and "Numerical trouble" at 507 - 545 iterations, 28 min
    each); the homogeneous barrier solved the same model in 261 iterations (5.0 s an iteration against 3.4 s), and
    every year of the RES1 run 2020-2050 at the first attempt. See docs/FINDINGS.md, 20261118.
    Its known failure, recorded here earlier: in a highly degenerate problem its tau parameter can drift toward zero
    and give a false INFEASIBLE (status 3), even with NumericFocus=3 (docs/FINDINGS.md, 20260603 'Barrier false
    infeasibility'). With one attempt there is no fallback: such a
    year stops (only OPTIMAL is accepted).

Default sequence: ONE attempt.
  (0, 2, -1, -1,  1) barrier, auto crossover, auto presolve, homogeneous ON
  No simplex attempt: (0, 1, 0, -1, 0), dual simplex, is left commented out — VERY SLOW on a model this size. Note that
  with crossover on, a barrier that ends in "Numerical trouble" is carried on by Gurobi in simplex from the failed
  point, which can run for hours.
'''





# ---------------------------------------------------------------------------- #
# No-Go areas; Regional adoption constraints
# ---------------------------------------------------------------------------- #

EXCLUDE_NO_GO_LU = False        # True or False
'''
The exclude no-go land-uses option.
- True: exclude land-uses from no-go areas. User must provide the `NO_GO_VECTORS` dictionary, with land-use names as keys and shapefile paths as values.
- False: do not exclude land-uses from no-go areas.
'''
NO_GO_VECTORS = {
    'Winter cereals':           'no_go_areas/no_go_Winter_cereals.shp',
    'Environmental Plantings':  'no_go_areas/no_go_Enviornmental_Plantings.shp'
}
'''
Land-use and vector file pairs to exclude land-use from being utilised in that area. 
- The key is the land-use name. 
- The value is the path to the ESRI shapefile.
'''

REGIONAL_ADOPTION_CONSTRAINTS = 'off'
'''
Regional adoption caps, one mode:
- 'off': no regional adoption constraints
- 'individual_cap': a cap per (region, land use), ag and non-ag alike; the user sets the percentage targets in
  'input/regional_adoption_zones.xlsx' (sheet REGIONAL_ADOPTION_ZONE; a row with a blank or negative target is no cap)
- 'non_ag_sum_cap': the SUM of all non-ag land uses can not exceed a percentage (REGIONAL_ADOPTION_NON_AG_CAP) of
  each region (REGIONAL_ADOPTION_NON_AG_REGION); no xlsx involved
'''

REGIONAL_ADOPTION_ZONE = 'NRM_CODE'              # 'ABARES_AAGIS', 'LGA_CODE', 'NRM_CODE', 'IBRA_ID', 'SLA_5DIGIT'
'''
The regional adoption zone is the spatial unit of the 'individual_cap' mode (the sheet read from the xlsx).
The options are:
  - 'ABARES_AAGIS': Australian Bureau of Agricultural and Resource Economics and Sciences (ABARES) Agricultural and Agribusiness Geographic Information System (AAGIS) regions.
  - 'LGA_CODE': Local Government Area code.
  - 'NRM_CODE': Natural Resource Management code.
  - 'IBRA_ID': Interim Biogeographic Regionalisation of Australia (IBRA) region code.
  - 'SLA_5DIGIT': Statistical Local Area (SLA) 5-digit code.
'''


REGIONAL_ADOPTION_NON_AG_REGION = 'NRM'
'''
The regional adoption zone for non-agricultural land uses when using the 'non_ag_sum_cap' mode.
The options are the same as REGIONAL_ADOPTION_ZONE:
- 'NRM': Natural Resource Management code.
- 'State': Australian state regions.
'''


REGIONAL_ADOPTION_NON_AG_CAP = 15
'''
None or numbers between 0-100 (both inclusive);
 Only work under 'REGIONAL_ADOPTION_CONSTRAINTS = non_ag_sum_cap'.
 E.g., 15 means the combined area of all non-ag land uses can not exceed 15% of each region's area.
'''

REGIONAL_ADOPTION_NON_AG_CAP_REGIONS = []
'''
Scope of the non_ag_sum_cap: which regions (names from REGIONAL_ADOPTION_NON_AG_REGION, e.g. NRM names like
'North East', 'Goulburn Broken') the SUM-of-non-ag cap is applied to.
- []  (empty)  -> cap ALL regions (default / original behaviour).
- ['North East', 'Goulburn Broken'] -> cap ONLY these regions; everywhere else is uncapped.
Only used under 'REGIONAL_ADOPTION_CONSTRAINTS = non_ag_sum_cap'.
'''

REGIONAL_ADOPTION_NON_AG_CAP_OVERRIDE = {}
'''
Per-region cap percentages that OVERRIDE the uniform REGIONAL_ADOPTION_NON_AG_CAP for named regions.
Maps region name -> percentage (0-100), e.g. {'Goulburn Broken': 10, 'North East': 20}. A region not in
this dict uses REGIONAL_ADOPTION_NON_AG_CAP. Applied within the REGIONAL_ADOPTION_NON_AG_CAP_REGIONS scope
(or all regions if that list is empty). Only used under 'REGIONAL_ADOPTION_CONSTRAINTS = non_ag_sum_cap'.
'''
                                        



# ---------------------------------------------------------------------------- #
# Non-agricultural land usage parameters
# ---------------------------------------------------------------------------- #

NON_AG_LAND_USES = {
    'Environmental Plantings': True,
    'Riparian Plantings': True,
    'Sheep Agroforestry': True,    
    'Beef Agroforestry': True,
    'Carbon Plantings (Block)': True,
    'Sheep Carbon Plantings (Belt)': True,
    'Beef Carbon Plantings (Belt)': True,
    'BECCS': False,
    'Destocked - natural land': True,
}
"""
The dictionary here is the master list of all of the non agricultural land uses
and whether they are currently enabled in the solver (True/False).

To disable a non-agricultural land use, change the correpsonding value of the
NON_AG_LAND_USES dictionary to false.
"""


NON_AG_LAND_USES_REVERSIBLE = {
    'Environmental Plantings': False,
    'Riparian Plantings': False,
    'Sheep Agroforestry': False,
    'Beef Agroforestry': False,
    'Carbon Plantings (Block)': False,
    'Sheep Carbon Plantings (Belt)': False,
    'Beef Carbon Plantings (Belt)': False,
    'BECCS': False,
    'Destocked - natural land': True,
}
"""
The values of the below dictionary determine whether the model is allowed to abandon non-agr.
land uses on cells in the years after it chooses to utilise them. For example, if a cell has is using 'Environmental Plantings'
and the corresponding value in this dictionary is False, all cells using EP must also utilise this land use in all subsequent
years. See docs/FINDINGS.md, 20260601 (Riparian Plantings) and 20261126 ('cuOpt's barrier slowed': no arcs out of an
irreversible source).

CAUTION: Setting reversibility == True can cause infeasibility issues in timeseries runs due to not being able to meet the water constraints.
With the net water yield limit set to say 80%, some catchments could be close to that yield then they experience some land use change to meet
GHG and biodiversity targets. This pushes the catchment close to the net yield constraint. Over time, climate change may reduce the amount of
water yield and if non-ag land uses are not reversible then a catchment may not be able to meet the net yield constraint.
This is expected behaviour and the user must choose how to deal with it.
"""

# The cost constants of this file are in 2010 dollars: the code multiplies them by Data.DOLLAR_FACTOR where it uses them.

# Cost of fencing per linear metre
FENCING_COST_PER_M = 2

# Environmental Plantings Parameters
EP_ANNUAL_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain environmental plantings: their yearly cost in the objective.
EP_ANNUAL_ECOSYSTEM_SERVICES_BENEFIT_PER_HA_PER_YEAR = 0  # AUD per ha and year of ecosystem services credited to environmental plantings, subtracted from their yearly cost. 0 = none counted.

# Carbon Plantings Block Parameters
CP_BLOCK_ANNUAL_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain carbon plantings (block): their yearly cost in the objective.
CP_BLOCK_ANNUAL_ECOSYSTEM_SERVICES_BENEFIT_PER_HA_PER_YEAR = 0  # AUD per ha and year of ecosystem services credited to carbon plantings (block), subtracted from their yearly cost. 0 = none counted.

# Carbon Plantings Belt Parameters
CP_BELT_ANNUAL_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain the tree belts of farm forestry (carbon plantings, belt), on the tree share of the hectare.
CP_BELT_ANNUAL_ECOSYSTEM_SERVICES_BENEFIT_PER_HA_PER_YEAR = 0  # AUD per ha and year of ecosystem services credited to the tree belts of farm forestry, subtracted from their yearly cost. 0 = none counted.

CP_BELT_ROW_WIDTH = 20  # Width in metres of a tree belt of farm forestry (carbon plantings, belt).
CP_BELT_ROW_SPACING = 40  # Width in metres of the alley of pasture between two tree belts of farm forestry.
CP_BELT_PROPORTION = CP_BELT_ROW_WIDTH / (CP_BELT_ROW_WIDTH + CP_BELT_ROW_SPACING)  # Share of a farm forestry hectare under trees: belt width / (belt width + alley). The rest stays sheep or beef; cost, revenue, carbon, water and biodiversity are mixed by this share.
cp_no_alleys_per_ha = 100 / (CP_BELT_ROW_WIDTH + CP_BELT_ROW_SPACING)
CP_BELT_FENCING_LENGTH = 100 * cp_no_alleys_per_ha * 2     # Length (average) of fencing required per ha in metres

# Riparian Planting Parameters
RP_ANNUAL_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain riparian plantings: their yearly cost in the objective.
RP_ANNUAL_ECOSYSTEM_SERVICES_BENEFIT_PER_HA_PER_YEAR = 0  # AUD per ha and year of ecosystem services credited to riparian plantings, subtracted from their yearly cost. 0 = none counted.

RIPARIAN_PLANTING_BUFFER_WIDTH = 30  # Width in metres of the strip planted on each side of a stream. With the stream length of a cell it gives the share of the cell riparian plantings may take.
RIPARIAN_PLANTING_TORTUOSITY_FACTOR = 0.5  # Scales the stream length of a cell into the length of fence riparian plantings need (2 sides x factor x stream length), which sets their fencing cost.

# Agroforestry Parameters
AF_ANNUAL_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain the tree belts of agroforestry, on the tree share of the hectare.
AF_ANNUAL_ECOSYSTEM_SERVICES_BENEFIT_PER_HA_PER_YEAR = 0  # AUD per ha and year of ecosystem services credited to the tree belts of agroforestry, subtracted from their yearly cost. 0 = none counted.

AGROFORESTRY_ROW_WIDTH = 20  # Width in metres of a tree belt of agroforestry (environmental plantings, belt).
AGROFORESTRY_ROW_SPACING = 40  # Width in metres of the alley of pasture between two tree belts of agroforestry.
AF_PROPORTION = AGROFORESTRY_ROW_WIDTH / (AGROFORESTRY_ROW_WIDTH + AGROFORESTRY_ROW_SPACING)  # Share of an agroforestry hectare under trees: belt width / (belt width + alley). The rest stays sheep or beef; cost, revenue, carbon, water and biodiversity are mixed by this share.
no_belts_per_ha = 100 / (AGROFORESTRY_ROW_WIDTH + AGROFORESTRY_ROW_SPACING)
AF_FENCING_LENGTH_HA = 100 * no_belts_per_ha * 2 # Length of fencing required per ha in metres


# ---------------------------------------------------------------------------- #
# Renewable energy parameters
# ---------------------------------------------------------------------------- #
RENEWABLES_OPTIONS = {
    'Utility Solar PV': False,
    'Onshore Wind': False,
}


EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS = True
'''
Whether to exclude renewable energy installation on cells inside the GBF2 masked layer (i.e., cells with very high biodiversity value).
 - True: The model cannot install renewable energy on GBF2-masked cells.
 - False: The model can install renewable energy on GBF2-masked cells.
With a national GBF2 cut this can leave a state no renewable land (Tasmania at cut >= 40): docs/FINDINGS.md, 20260518.
'''

RENEWABLE_GBF2_CUT_WIND = 20
RENEWABLE_GBF2_CUT_SOLAR = 20
'''
Independent biodiversity area coverage percentage thresholds (same scale as GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT)
for determining which cells to exclude from renewable energy installation.
Cells with biodiversity quality >= the conservation performance curve value at this cut are excluded.
Lower values = fewer cells excluded, higher values = more cells excluded.
'''

EXCLUDE_RENEWABLES_IN_EPBC_MNES_MASK = True
'''
Whether to exclude renewable energy installation on cells inside the EPBC MNES prioritization layer
(i.e., cells with high MNES priority rank).
 - True: The model cannot install renewable energy on MNES high-priority cells.
 - False: The model can install renewable energy on MNES high-priority cells.
'''

RENEWABLE_EPBC_MNES_CUT_SOLAR = 10
RENEWABLE_EPBC_MNES_CUT_WIND = 10
'''
Independent MNES area coverage percentage thresholds for determining which cells to exclude from
renewable energy installation. Cells with MNES priority rank >= the performance curve value at this
cut are excluded.
Lower values = fewer cells excluded, higher values = more cells excluded.
'''


RENEWABLE_TARGET_SCENARIO_TARGETS = 'Gladstone - Core'
'''
The renewable energy target scenario to use when `RENEWABLES_OPTIONS` is set to True. One of
 - 'AEMO 2026 ISP - Accelerated Transition'
 - 'AEMO 2026 ISP - Slower Growth'
 - 'AEMO 2026 ISP - Step Change'
 - 'Gladstone - BESS Sensitivity'
 - 'Gladstone - Core'
'''


RENEWABLE_TARGET_SCENARIO_INPUT_LAYERS = 'step_change'
'''
The renewable energy target scenario for input spatial layersto use when `RENEWABLES_OPTIONS`
is set to True. One of
 - 'step_change',
 - 'accelerated_transition',
 - 'ANU_transmission_T3',
 - 'ANU_transmission_T5',
 - 'ANU_transmission_T10'.
'''

RE_TARGET_LEVEL = "STATE"  # options: "STATE", "NRM"; TODO: currently (20260205) only support STATE, will add NRM in the future.
'''
The spatial level at which to apply the renewable energy targets when `RENEWABLES_OPTIONS` is set to True.
Options include "STATE" or "NRM". Currently (20260205) only support STATE.
'''

INSTALL_CAPACITY_MW_HA = {
    "Utility Solar PV": 0.45,
    "Onshore Wind": 0.04,
}
'''
The per/ha capacity (Mw/ha) for each renewable energy management type.
'''


RENEWABLES_ADOPTION_LIMITS = {
    'Utility Solar PV': 1.0,        # Maximum proportion of land that can be used for Utility Solar PV
    'Onshore Wind': 1.0,            # Maximum proportion of land that can be used for Onshore Wind
}
'''
The maximum proportion of land that can be used for each renewable energy management type.
For example, if RENEWABLES_ADOPTION_LIMITS['Utility Solar PV'] = 0.5, then at most 50% of
the land can be used for Utility Solar PV.
'''



# ---------------------------------------------------------------------------- #
# Land use type groupings (used by AgTech bundles)
# ---------------------------------------------------------------------------- #

LUS_CROPPING     = ['Hay', 'Summer cereals', 'Summer legumes', 'Summer oilseeds', 'Winter cereals', 'Winter legumes', 'Winter oilseeds']  # The land uses of the 'cropping' type (broadacre crops and hay).
LUS_INT_CROPPING = ['Cotton', 'Other non-cereal crops', 'Rice', 'Sugar', 'Vegetables']  # The land uses of the 'int_cropping' type (intensive crops).
LUS_HORTICULTURE = ['Apples', 'Citrus', 'Grapes', 'Nuts', 'Pears', 'Plantation fruit', 'Stone fruit', 'Tropical stone fruit']  # The land uses of the 'horticulture' type (orchards, vines and nuts).

# {land use: type}, built from the three lists above. An AgTech bundle (precision agriculture, AgTech EI, biochar)
# reads its effect on a land use from the table of that type.
LU2TYPE = (
    {lu: "cropping"     for lu in LUS_CROPPING}
  | {lu: "int_cropping" for lu in LUS_INT_CROPPING}
  | {lu: "horticulture" for lu in LUS_HORTICULTURE}
)


# ---------------------------------------------------------------------------- #
# Agricultural Management parameters
# ---------------------------------------------------------------------------- #

# {agricultural management: the land uses it may be applied to}. It decides which (management, land use) pairs get a
# variable in the model; the order of the keys fixes the index of each management.
AG_MANAGEMENTS_TO_LAND_USES = {
    'Asparagopsis taxiformis':  ['Beef - modified land', 'Sheep - modified land', 'Dairy - natural land', 'Dairy - modified land'],
    'Precision Agriculture':    LUS_CROPPING + LUS_INT_CROPPING + LUS_HORTICULTURE,
    'Ecological Grazing':       ['Beef - modified land', 'Sheep - modified land', 'Dairy - modified land'],
    'Savanna Burning':          ['Beef - natural land', 'Dairy - natural land', 'Sheep - natural land', 'Unallocated - natural land'],
    'AgTech EI':                LUS_CROPPING + LUS_INT_CROPPING + LUS_HORTICULTURE,
    'Biochar':                  LUS_CROPPING + LUS_HORTICULTURE,
    'HIR - Beef':               ['Beef - natural land'],
    'HIR - Sheep':              ['Sheep - natural land'],
    'Utility Solar PV':         ['Unallocated - modified land',
                                 'Beef - modified land', 'Sheep - modified land', 'Dairy - modified land',
                                 *[lu for lu in LUS_CROPPING if lu != 'Hay']],  # 'Hay' is missing in the PV raw bundle data.
    'Onshore Wind':             ['Unallocated - modified land',
                                 'Beef - modified land', 'Sheep - modified land', 'Dairy - modified land',
                                 *LUS_CROPPING,
                                 *LUS_INT_CROPPING]
}                                


AG_MANAGEMENTS = {
    'Asparagopsis taxiformis': True,
    'Precision Agriculture': True,
    'Ecological Grazing': False,
    'Savanna Burning': True,
    'AgTech EI': True,
    'Biochar': True,
    'HIR - Beef': True,
    'HIR - Sheep': True,
    'Utility Solar PV': RENEWABLES_OPTIONS['Utility Solar PV'],
    'Onshore Wind': RENEWABLES_OPTIONS['Onshore Wind'],
}
"""
The dictionary below contains a master list of all agricultural management options and
which land uses they correspond to.

To disable an ag-mangement option, change the corresponding value in the AG_MANAGEMENTS dictionary to False.
"""

AG_MANAGEMENTS_REVERSIBLE = {
    'Asparagopsis taxiformis': True,
    'Precision Agriculture': True,
    'Ecological Grazing': True,
    'Savanna Burning': True,
    'AgTech EI': True,
    'Biochar': True,
    'HIR - Beef': False,        # Can not abandon HIR - Beef once adopted (irreversible)
    'HIR - Sheep': False,       # Can not abandon HIR - Sheep once adopted (irreversible)
    'Utility Solar PV': False,  # Can not abandon Utility Solar PV once adopted due to the long lifespan and high transition costs
    'Onshore Wind': False,      # Can not abandon Onshore Wind once adopted due to the long lifespan and high transition costs
}
"""
The values of the below dictionary determine whether the model is allowed to abandon agricultural
management options on cells in the years after it chooses to utilise them. For example, if a cell has is using 'Asparagopsis taxiformis',
and the corresponding value in this dictionary is False, all cells using Asparagopsis taxiformis must also utilise this land use
and agricultural management combination in all subsequent years.

WARNING: changing to False will result in 'locking in' land uses on cells that utilise the agricultural management option for
the rest of the simulation. This may be an unintended side effect.
An ag source held whole by an irreversible option builds no arcs: docs/FINDINGS.md, 20261205 ('one sliver ag source').
"""


# The cost for removing and establishing irrigation infrastructure ($ per hectare)
REMOVE_IRRIG_COST = 5000
NEW_IRRIG_COST = 10000  # AUD per ha to set up irrigation when dryland becomes irrigated: part of the transition cost.

# Savanna burning cost per hectare per year ($/ha/yr)
SAVBURN_COST_HA_YR = 10

# The minimum value an agricultural management variable must take for the write_output function to consider it being used on a cell
AGRICULTURAL_MANAGEMENT_USE_THRESHOLD = 0.1

# Productivity contribution of HIR compared to not implementing HIR
HIR_PRODUCTIVITY_CONTRIBUTION = 0.5

# HIR celling factor, assuming HIR achienves x% of bio/GHG benefits of the Destocked - natural land land use
HIR_CEILING_PERCENTAGE = 0.8

HIR_REGROWTH_FROM_CREDIT_REGISTER = False
'''
Where the regrowth carbon of HIR - Beef, HIR - Sheep and Destocked natural land comes from.
False: the natural-land carbon stock over CARBON_EFFECTS_WINDOW; HIR earns HIR_CEILING_PERCENTAGE of what Destocked
       natural land does.
True:  the rate credited to registered HIR projects, one value per NRM region (t CO2e per ha per yr, gross), read from
       input/Nick_build/hir_layer/hir_rate_layer_gross.nc. Then HIR and Destocked natural land earn the same carbon,
       HIR_CEILING_PERCENTAGE applies to biodiversity only. A region without a registered project has a rate of 0,
       which means no estimate: HIR - Beef and HIR - Sheep cannot be adopted there (col_builder.am_space); Destocked
       natural land can, and earns no regrowth carbon.
Land clearing and the unallocated to livestock-natural conversion read the natural-land stock either way.
'''

# The share of the credit register's regrowth rate that HIR - Beef and HIR - Sheep earn, read only with
# HIR_REGROWTH_FROM_CREDIT_REGISTER = True; Destocked natural land always earns the full rate.
# 1.0: HIR earns the same as Destocked natural land (as the rate layer was first used).
# 0.5: HIR earns half, the share of the stock it removes (1 - HIR_PRODUCTIVITY_CONTRIBUTION), so it earns less than
#      land that is fully destocked. The same share applies to the credits HIR earns carbon revenue on.
HIR_SHARE_OF_REGISTER_RATE = 1.0

# Whether the registered HIR projects (carbon credit register, to FY2024) take room from the model's HIR. The model's
# HIR - Beef and HIR - Sheep are always NEW regeneration; existing projects are never part of the solution.
# False: the projects are ignored. True: on a cell with project area on Beef / Sheep - natural land, new HIR is at most
# the land use's base-year share of the cell less the share under projects. Read from
# input/Nick_build/ag_mgt_caps/hir_project_cells.csv. The 2020-21 stocking rates are built with no HIR in the base year.
HIR_EXISTING_PROJECTS = False

# Whether HIR - Beef, HIR - Sheep and Destocked natural land earn carbon revenue on their regrowth (tonnes x the year's
# carbon price, added to their revenue in the objective), as the plantings, BECCS and savanna burning do.
# False: no carbon revenue. True: the tonnes are, with HIR_REGROWTH_FROM_CREDIT_REGISTER = False, the regrowth the GHG
# row counts (the natural-land stock formula); with it True, the credits issued (HIR_RATE_ISSUANCE of the rate file:
# the gross rate less the scheme's buffer and permanence discount, 0.75 to 0.95 of it). No revenue at a carbon price of 0.
HIR_CARBON_REVENUE = False

# Maintainace cost for HIR
BEEF_HIR_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain human-induced regeneration on beef land.
SHEEP_HIR_MAINTENANCE_COST_PER_HA_PER_YEAR = 100  # AUD per ha and year to maintain human-induced regeneration on sheep land.







# ---------------------------------------------------------------------------- #
# Off-land commodity parameters
# ---------------------------------------------------------------------------- #

OFF_LAND_COMMODITIES = ['pork', 'chicken', 'eggs', 'aquaculture']  # Commodities produced off the land of the model (sheds and ponds): they get no land use and no demand row; their emissions are added to the agriculture GHG row.
EGGS_AVG_WEIGHT = 60  # Average weight of an egg in grams


# ---------------------------------------------------------------------------- #
# Livestock stocking calibration
# ---------------------------------------------------------------------------- #

LVSTK_K_FILE = None
'''
The per-type stocking calibration k, in place of FEED_REQ in the stocking rate (quantity.get_yield_pot).
- None: every livestock type takes FEED_REQ (feed_req.nc), as before.
- A file name (relative to INPUT_DIR, or an absolute path): a NetCDF file with float variables 'BEEF', 'SHEEP' and
  'DAIRY' over `cell` (every full-resolution land cell, the same cells as feed_req.nc): each cell's SA2 k per type.
'''

STUBBLE_GRAZING = False
'''
Sheep grazing cereal stubble, a co-product of the cereal land uses (STUBBLE_LAND_USES).
- False: no stubble sheep; the product list is as before.
- True: Data reads the stubble carrying rate (INPUT_DIR/Nick_build/stubble_dse/stubble_dse_ha.nc: DSE per ha, annualised,
  over every full-resolution land cell). Cereal cells then carry k_sheep x rate / (feed per head x grassfed factor) sheep
  per ha, whose meat, wool and live exports (products 'SHEEP - STUBBLE <WINTER|SUMMER> MEAT / WOOL / LEXP', one set per
  stubble land use) count toward the sheep demand rows and whose emissions sit on the agriculture row. Per-head economics
  and emission factors are the cell's sheep values (provisional).
The rate file is built on the 2020-21 inputs, and the 2020-21 livestock map is calibrated with its stubble sheep: set True
with YR_CAL_BASE = 2021.
'''
STUBBLE_LAND_USES = ['Winter cereals', 'Summer cereals']  # The cereal land uses whose stubble sheep graze when STUBBLE_GRAZING is True; unused when it is False.


# ---------------------------------------------------------------------------- #
# Environmental parameters
# ---------------------------------------------------------------------------- #

# The AusTIMES pathway each level names: it picks the demand multipliers (AusTIMES_demand_multiplier.xlsx) and the
# 'AS_GHG' carbon price. It no longer picks the GHG targets (GHG_targets.xlsx is retired).
GHG_TARGETS_DICT = {
    'off':     None,
    'low':    '1.8C 67%',
    'high':   '1.5C 50%',
}

# Greenhouse gas emissions limits and parameters *******************************
GHG_EMISSIONS_LIMITS = 'low'         # 'off', 'low', or 'high'
'''
Any level but 'off' adds two GHG rows in the years the target series bind: agriculture-sector emissions and net
LULUCF, each against its own series in input/Nick_build/ghg_targets/ (NIR 2024 history, DCCEEW 2025 baseline projections,
built outside LUTO). In the other years the series are benchmarks, reported in
GHG_emissions_split_<yr>.csv but not imposed. 'off' adds no GHG row.
The GHG rows are what fails the barrier on hard RES1 years, CPU and GPU: docs/FINDINGS.md, 20261123 ('RES1 years that
fail in barrier'), 20261204, 20261205 (the two GHG entries), 20261206, 20261207.

Historical `GHG_EMISSIONS_LIMITS` options (targets from the retired GHG_targets.xlsx):
- (deprecated) Assuming agriculture is responsible to sequester 100% of the carbon emissions
    - '1.5C (67%)', '1.5C (50%)', or '1.8C (67%)' 
- (deprecated) Assuming agriculture is responsible to sequester carbon emissions not including electricity emissions and  off-land emissions 
    - '1.5C (67%) excl. avoided emis', '1.5C (50%) excl. avoided emis', or '1.8C (67%) excl. avoided emis'
- (deprecated) Assuming agriculture is responsible to sequester carbon emissions only in the scope 1 emissions (i.e., direct emissions From-land-use and livestock types)
    - '1.5C (67%) excl. avoided emis SCOPE1', '1.5C (50%) excl. avoided emis SCOPE1', or '1.8C (67%) excl. avoided emis SCOPE1'
- Assuming agriculture is responsible to sequester carbon emissions only in the scope 1 emissions (i.e., direct emissions From-land-use and livestock types):
    - '1.5C 50%', '1.8C 67%'
'''

GHG_BENCHMARK_ROWS = []
'''
The GHG rows held as benchmarks in the years the target series bind: the row is computed and reported in
GHG_emissions_split_<yr>.csv with its deviation from its series, but not imposed. [] = both rows binding (default);
any of 'AG' (agriculture) and 'LULUCF' (net LULUCF), e.g. ['AG'] in calibration runs until activity is calibrated.
'''
  	  	  

# Carbon price scenario: either 'AS_GHG', 'Default', '100', or 'CONSTANT', or NONE.
# Setting to None falls back to the 'Default' scenario.
CARBON_PRICES_FIELD = 'CONSTANT'

# Automatically update the carbon price field if it is set to 'AS_GHG'
if CARBON_PRICES_FIELD == 'AS_GHG':
    if GHG_TARGETS_DICT[GHG_EMISSIONS_LIMITS] is None:
        raise ValueError(
            "CARBON_PRICES_FIELD='AS_GHG' requires GHG_EMISSIONS_LIMITS to name a GHG target "
            f"(got '{GHG_EMISSIONS_LIMITS}'); set an explicit carbon price scenario instead."
        )
    CARBON_PRICES_FIELD = GHG_TARGETS_DICT[GHG_EMISSIONS_LIMITS][:9].replace('(','')  # '1.5C (67%) excl. avoided emis' -> '1.5C 67%'

if CARBON_PRICES_FIELD == 'CONSTANT':
    CARBON_PRICE_COSTANT = 0.0  # The constant value to add to the carbon price (e.g., $10/tonne CO2e).
'''
Only works when CARBON_PRICES_FIELD is set to 'CONSTANT'.
'''


USE_GHG_SCOPE_1 = True
'''
Controls whether the solver uses only scope 1 (direct, on-farm) GHG emissions — as defined
by the Australian NGGI (National Greenhouse Gas Inventory) — or the full profile that also
includes scope 2 electricity and scope 3 indirect emissions (fertiliser/pesticide production).
See docs/FINDINGS.md, 20260619 (the missing scope-1 filter).

Rationale (Sanson, van Schoten et al., 2025):
  AusTIMES agriculture sector scope 1 baseline (2022, excl. off-land): ~81.3 MtCO2e
  LUTO2 on-land ag baseline (2022, full profile):                       ~95.1 MtCO2e
  LUTO2 on-land ag baseline (2022, after all scope 1 exclusions):       ~70-73 MtCO2e

  Because AusTIMES already models energy-system decarbonisation externally, including
  scope 2/3 emissions in LUTO2's solve causes double-counting of those reductions.
  The ~70-73 Mt revised LUTO2 baseline aligns with the NGGI scope 1 column used in
  the AusTIMES pathway targets (1.5C 50% excl. avoided emissions).

When True, the solver excludes:
  Crops     — energy-related CO2 from: chemical application (non-liming), crop management,
              cultivation, fodder production, harvesting, irrigation, pasture seed production,
              and sowing; plus fertiliser production and pesticide production.
              Only CROP_GHG_SCOPE_1 sources (soil N2O) enter the constraint.
  Livestock — electricity use (CO2E_KG_HEAD_ELEC), fuel use (CO2E_KG_HEAD_FUEL),
              fodder production (CO2E_KG_HEAD_FODDER), and seed (CO2E_KG_HEAD_SEED).
              Only LVSTK_GHG_SCOPE_1 sources (enteric, dung/urine, manure, leach/runoff)
              enter the constraint.
  Irrigated pasture — the crop filter (agGHG_irrpast.nc): only CROP_GHG_SCOPE_1 sources.
  Off-land  — only OFFLAND_GHG_SCOPE_1 emission types (enteric, manure); not the direct and
              embedded on-farm energy CO2.
  Ag management — the reductions Precision Agriculture, AgTech EI and Biochar make to the
              crop fields outside CROP_GHG_SCOPE_1.
  The irrigated pasture, off-land and ag management items left out are reported in
  GHG_emissions_split_<yr>.csv as 'Energy and lifecycle (not NIR 3)', on no constraint row.
  When False, every field counts on the agriculture row.

Note: BECCS should also be disabled when using AusTIMES pathway targets to maintain
inter-model consistency (energy-related CO2 displacement is handled by AusTIMES).
'''

CROP_GHG_SCOPE_1 = ['CO2E_KG_HA_SOIL']  # The emission sources of crops kept when USE_GHG_SCOPE_1 is True (columns of the crop emissions table): soil N2O only.
LVSTK_GHG_SCOPE_1 = ['CO2E_KG_HEAD_DUNG_URINE', 'CO2E_KG_HEAD_ENTERIC', 'CO2E_KG_HEAD_IND_LEACH_RUNOFF', 'CO2E_KG_HEAD_MANURE_MGT']  # The emission sources of livestock kept when USE_GHG_SCOPE_1 is True (columns of the livestock emissions table): dung and urine, enteric methane, indirect leaching and runoff, manure management.
OFFLAND_GHG_SCOPE_1 = ['Enteric fermentation', 'Manure']  # The off-land emission types kept when USE_GHG_SCOPE_1 is True ('Emission Type' in agGHG_lvstk_off_land.csv, the text before the gas): enteric fermentation and manure; energy and lifecycle fields are off the agriculture row.

CROP_GHG_INVENTORY_FIELDS = False
'''
Whether the crop fields of NIR category 3 beyond fertiliser N2O count as scope-1 crop emissions (USE_GHG_SCOPE_1 True).
The fields, CROP_GHG_INVENTORY_FIELD_NAMES, are in the 2020-21 crop emissions table (Nick_build/agGHG_crops.nc), whose
CO2E_KG_HA_SOIL is fertiliser N2O only (NIR 3.D.a.1, 3.D.b.1.i, 3.D.b.2.i); the 2010 table has none of them.
- CO2E_KG_HA_RESIDUES: crop residue N2O, direct and leaching (3.D.a.4, 3.D.b.2.v);
- CO2E_KG_HA_BURNING: field burning of agricultural residues, CH4 and N2O (3.F);
- CO2E_KG_HA_RICE_CH4: rice cultivation CH4 (3.C).
True: the three fields count with CROP_GHG_SCOPE_1, and Data stops if a crop column of the table lacks one. The
ag-management options scale CO2E_KG_HA_SOIL only (each by its own multiplier), not these fields. Urea (3.H), liming
(3.G) and pasture residues are not crop fields (NIR gives them no land-use split): they stay in the exogenous
agriculture series. With True, the NIR leaves the three fields model (the crop leaves of 3.C, 3.D.a.4, 3.D.b.2.v and 3.F)
leave the exogenous agriculture series: Data subtracts the crop_fields_t_co2e column of series_agriculture_exogenous.csv,
which input/Nick_build/scripts/ghg_targets.py builds with the series.
False (default): CROP_GHG_SCOPE_1 alone and the exogenous series as read, as before.
'''
CROP_GHG_INVENTORY_FIELD_NAMES = ['CO2E_KG_HA_RESIDUES', 'CO2E_KG_HA_BURNING', 'CO2E_KG_HA_RICE_CH4']




# Water use yield and parameters *******************************
WATER_LIMITS = 'on'                     # 'on' or 'off'. 'off' will turn off water net yield limit constraints in the solver.
                                        #   A row with a negative limit can stall the barrier: docs/FINDINGS.md, 20261127.
WATER_CLIMATE_CHANGE_IMPACT = 'on'      # 'on' or 'off'. 'off' will turn off climate change impact on water yields.
'''
    When 'on', model will consider water yield change driven by climate change.

    Note the cxtreme CCI target relaxation (see water.py:get_water_target_inside_LUTO_by_CCI):
    1. Compute extreme CCI delta per region: the minimum water yield change across all SIM_YEARS
       (via get_water_delta_by_extreme_CCI_for_whole_region), assuming land use stays constant,
       combining inside-LUTO Ag-land and outside-LUTO CCI deltas.
    2. Compute extreme scenario water availability per region:
           wny_extreme_CCI = wny_inside_LUTO + wny_outside_LUTO - wreq_domestic + CCI_extreme_stress
       where wreq_domestic is domestic/industrial water demand (positive), and CCI_extreme_stress
       is the worst-case yield reduction from step 1 (negative).
    3. Compare against historical target: wny_hist_target = hist_level * WATER_STRESS
    4. If wny_extreme_CCI < wny_hist_target, the target is relaxed to wny_extreme_CCI to avoid
       solver infeasibility. The inside-LUTO target = relaxed_target - wny_outside_LUTO.
       Otherwise, the standard target applies: wny_hist_target - wny_outside_LUTO.
'''

# Regionalisation to enforce water use limits by
WATER_REGION_DEF = 'Drainage Division'         # 'River Region' or 'Drainage Division' Bureau of Meteorology GeoFabric definition
"""
    Water net yield targets: the value represents the proportion of the historical water yields
    that the net yield must exceed in a given year. Base year (2010) uses base year net yields as targets.
    Everything past the latest year specified uses the target figure for the latest year.
    
    Safe and just Earth system boundaries suggests a water stress of 0.2 (yield of 0.8). This is inclusive of
    domestic/industrial: https://www.nature.com/articles/s41586-023-06083-8, Approximately 70% of the total water use
    is used for agricultural purposes. This includes water used for irrigation, livestock, and domestic purposes on farms,
    with the rest used for domestic/industrial  https://soe.dcceew.gov.au/inland-water/pressures/population
    Hence, assuming that this proportion is uniform over all catchments and remains constant over time then if water
    stress is 0.2 then agriculture can use up 70% of this, leaving 30% for domestic/industrial. The water yield target for ag
    should then be historical net yield * (1 - water stress * agricultural share)
    
    Aqueduct water stress levels:
    Low stress < 10% of the water available is withdrawn annually
    Low to medium stress 10-20% of the water available is withdrawn annually
    Medium to high stress 20-40% 10% of the water available is withdrawn annually
    High stress 40-80% of the water available is withdrawn annually
    Extremely high stress > 80% of the water available is withdrawn annually
    
    https://chinawaterrisk.org/resources/analysis-reviews/aqueduct-global-water-stress-rankings/ 
"""

WATER_STRESS = 0.6                                      
'''
    Aqueduct limit catchments, 0.6 means the water yield in a region must be >= 60% of the historical water yield.
    The safe and just Earth system boundaries suggests a water stress of. We tried but it would lead to infeasibility
    issues in the model (0.7 and 0.8 infeasible from 2020: docs/FINDINGS.md, 20260602).

    There are two notes for calculating the water yield targets at watershed regions level:
     - The domestic/industrial water use is subtracted from total available water when computing
       the extreme climate scenario yield: wny_extreme_CCI = inside + outside - domestic + CCI_extreme_stress
     - If the extreme climate change scenario makes a region's water yield fall below the historical
       target (hist_level * WATER_STRESS), the target is relaxed to the extreme scenario level to
       avoid infeasibility. The inside-LUTO target is then derived by subtracting the outside-LUTO
       contribution: wny_inside_LUTO_target = raw_target - wny_outside_LUTO
'''

# Consider livestock drinking water (0 [off] or 1 [on]) ***** Livestock drinking water can cause infeasibility issues with water constraint in Pilbara
LIVESTOCK_DRINKING_WATER = 1

# Consider water license costs (0 [off] or 1 [on]) of land-use transition ***** If on then there is a noticeable water sell-off by irrigators in the MDB when maximising profit
INCLUDE_WATER_LICENSE_COSTS = 1



# Biodiversity limits and parameters *******************************


# ------------------- Agricultural biodiversity parameters -------------------

# Global Biodiversity Framework Target 2: Restore 30% of all Degraded Ecosystems
GBF2_TARGET = 'high'              # 'off', 'low', 'medium', or 'high'
'''
Kunming-Montreal Global Biodiversity Framework Target 2: Restore 30% of all Degraded Ecosystems
Ensure that by 2030 at least 30 per cent of areas of degraded terrestrial, inland water, and coastal and marine ecosystems are under effective restoration,
in order to enhance biodiversity and ecosystem functions and services, ecological integrity and connectivity.
 - 'off' will turn off the GBF-3 target. 
 - 'low' is the low level of biodiversity target (i.e., restore 0% of degreaded biodiversity socore in the 'priority degraded land').
 - 'medium' is the medium level of biodiversity target (i.e., restore 15% of degreaded biodiversity socore in the 'priority degraded land').
 - 'high' is the high level of biodiversity target (i.e., restore 25% of degreaded biodiversity socore in the 'priority degraded land').
'''


# Set biodiversity target (0 - 1 e.g., 0.3 = 30% of total achievable Zonation biodiversity benefit)
GBF2_TARGETS_DICT = {
    'off':     None,
    'low':    {2030: 0,    2050: 0,    2100: 0},
    'medium': {2030: 0.30, 2050: 0.30, 2100: 0.30},
    'high':   {2030: 0.30, 2050: 0.50, 2100: 0.50},
}


'''
The constraint type for the biodiversity target.
- 'hard' adds biodiversity limits as a constraint in the solver (linear programming approach)
- 'soft' adds biodiversity usage as a type of slack variable in the solver (goal programming approach)
'''


GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT = 15
'''
Based on Zonation alogrithm, the biodiversity feature coverage (an indicator of overall biodiversity benifits) is 
more attached to high rank cells (rank is an indicator of importance/priority in biodiversity conservation). 
For example, cells with rank between 0.9-1.0 only cover 20% of the areas but contribute to 40% of the biodiversity benefits.

By sorting the rank values from high to low and plot the cumulative area and cumulative biodiversity benefits,
we can get the a curve that shows the relationship between the area and the biodiversity benefits. In LUTO, we normalise
the area and biodiversity benefits between 0-100, and use the `GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT` as the threshold
to identify the priority degraded areas that should be conserved to achieve the biodiversity target.

If set to 0, no cells will be considered as priority degraded areas, equal to not setting any GBF2 target.
If set to 100, all cells will be considered as priority degraded areas, equal to setting GBF2 target covering the whole LUTO study area.
The cut is national, so it can exclude whole states: docs/FINDINGS.md, 20260518.
'''


# Biodiversity quality options
BIO_QUALITY_LAYERS = ['Suitability', 'ECNES_likely_may', 'ECNES_likely', 'SNES_likely_may', 'SNES_likely', 'MNES_likely_may', 'MNES_likely', 'RHI']
BIO_QUALITY_LAYER = 'MNES_likely'
'''
One of 'Suitability', 'ECNES_likely_may', 'ECNES_likely', 'SNES_likely_may', 'SNES_likely', 'MNES_likely_may', 'MNES_likely', 'RHI'.
    - 'Suitability': use the Zonation algorith to compute quanlity score over 10k species.
    - '*NES_likely|may': use the Zonation algorith to compute quanlity score over the SNES/ECNES species community.
    - 'RHI': DCCEEW's published Relative Habitat Importance layer.

Essentially, the biodiversity quality layer determines how important (0-100) a cell is to the overall biodiversity value. 
    - By choosing 'Suitability' layer, you assume that the overal biodiversity is determined by considering all species (plants, 
      mammals, amphibians, birds, reptiles, etc). 
    - If choosing one of the 'SNES_likely|may' layers, you assume that the overal biodiversity is determined by species 
      related to the Environment Protection and Biodiversity Conservation Act 1999 (EPBC Act). 
    - If choosing one of the 'ECNES_likely|may' layers, you assume that the overal biodiversity is determined by ecological
      communities related to the Environment Protection and Biodiversity Conservation Act 1999 (EPBC Act).
    - If choosing one of the 'MNES_likely|may' layers, you assume that the overal biodiversity is determined by both SNES
      and ECNES species communities, where each community is treated as a species, and the Zonation algorith sees each
      community and species equally important.
    - If choosing 'RHI', you assume the overal biodiversity is determined by EPBC-listed threatened and migratory species,
      as ranked by DCCEEW themselves. Unlike the layers above this one is not produced in-house: DCCEEW ran Zonation 5
      (CAZMAX) over the SNES 'likely to occur' distributions and published the finished raster on a 0-100 scale. The
      input file holds it on 0-1, like the layers above (Data-Master script 5_3 divides by 100, since 20261117), and
      the 'RHI' sheet of Biodiversity_conserve_performance.xlsx is built from that file, so RHI's scores compare
      with theirs. Before that date the file was 0-100 and RHI scores read 100x larger; the GBF2 mask is the same.

To understand the 'Suitability' layer, refer to
    https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giae002/7619364
To understand the 'SNES_likely|may' and 'ECNES_likely|may' layers, refer to
    https://www.dcceew.gov.au/environment/environmental-information-data/databases-applications/snes
    https://www.dcceew.gov.au/environment/environmental-information-data/databases-applications/ecnes
To understand the 'RHI' layer, refer to
    https://fed.dcceew.gov.au/datasets/0732222780f84f9387975f26e0bc5af6/about

'''


# Connectivity source source
CONNECTIVITY_SOURCE = 'NCI'                 # 'DCCEEW_NCI', 'NATURAL_AREA_CONNECTIVITY' or 'NONE'
'''
The connectivity source is the source of the connectivity score used to weigh the raw biodiversity priority score.
This score is normalised between 0 (fartherst) and 1 (closest).
Can be either 'NCI' or 'DWI'.
- if 'NCI' is selected, the connectivity score is sourced from the DCCEEW's National Connectivity Index (v3.0).
- if 'DWI' is selected, the connectivity score is calculated as distance to the nearest area of natural land as mapped
        by the National Land Use Map of Australia.
- if 'NONE' is selected, the connectivity score is not used in the biodiversity calculation.
'''

# Connectivity score importance
CONNECTIVITY_LB = 0.7                       # Avaliable values are [0.5, 0.6, 0.7, 0.8, 0.9]
'''
The relative importance of the connectivity score in the biodiversity calculation. Used to scale the raw biodiversity score.
I.e., the lower bound of the connectivity score for weighting the raw biodiversity priority score is CONNECTIVITY_LB.
'''


# Habitat condition data source
HCAS_CONTRIBUTION_PERCENTILE = 'CSV_DEFINED'                  # One of ['10', '25', '50', '75', '90'], 'CSV_DEFINED', or 'AG_UNIFORM'
HCAS_AG_UNIFORM_CONTRIBUTION = 0.0                             # Only under 'AG_UNIFORM': the one habitat contribution (0-1) given to EVERY
                                                               # modified / cropped agricultural land use (data.LU_MODIFIED_LAND). Natural land
                                                               # (Beef/Dairy/Sheep - natural land, Unallocated - natural land) keeps the CSV's
                                                               # AG_UNIFORM column values (0.7 / 1.0). 0.0 = only non-ag and native land count.
'''
Different land-use types have different biodiversity degradation impacts. We calculated the percentiles values of HCAS (indicating the
suitability for wild animals ranging between 0-1) for each land-use type.Avaliable percentiles is one of ['10', '25', '50', '75', '90'].

For example, the 50th percentile for 'Beef - Modified land' is 0.22, meaning this land retains 22% biodiversity score compared
to undisturbed natural land.
'''


# Biodiversity value under default late dry season savanna fire regime
BIO_CONTRIBUTION_LDS = 0.75
''' For example, 0.8 means that all areas in the area eligible for savanna burning have a biodiversity value of 0.8 * the raw biodiv value
    (due to hot fires etc). When EDS sav burning is implemented the area is attributed the full biodiversity value (i.e., 1.0).
'''

# Non-agricultural biodiversity parameters 
BIO_CONTRIBUTION_ENV_PLANTING = 0.8         # 0.8->0.6 20260831; we think environmental planting should be higher than 0.7.
BIO_CONTRIBUTION_CARBON_PLANTING_BLOCK = 0.12  # Habitat contribution of carbon plantings (block), 0-1: the share of the cell's biodiversity value a monoculture planting provides.
BIO_CONTRIBUTION_CARBON_PLANTING_BELT = 0.12  # Habitat contribution of the tree belts of farm forestry (carbon plantings, belt), 0-1.
BIO_CONTRIBUTION_RIPARIAN_PLANTING = 1.0  # Habitat contribution of riparian plantings, 0-1: 1 = the full biodiversity value of the cell.
BIO_CONTRIBUTION_AGROFORESTRY = 0.6         # 0.7->0.6 20260831; we think agroforestry should not be as high as EP.
BIO_CONTRIBUTION_BECCS = 0  # Habitat contribution of BECCS, 0-1: 0 = bioenergy crops provide no biodiversity value.
BIO_CONTRIBUTION_DESTOCKING = 1.0           # Habitat contribution of destocked natural land (0-1); destocking's removal cost scales with this minus the grazing land's HCAS score
'''
The benefit of each non-agricultural land use to biodiversity is set as a proportion to the raw biodiversity priority value.
For example, if the raw biodiversity priority value is 0.6 and the benefit is 0.8, then the biodiversity value
will be 0.6 * 0.8 = 0.48.
'''




# ---------------------- GBF3 parameters ----------------------

GBF3_NVIS_TARGET = 'off'           # 'off', 'medium', 'high', 'SPECIFIED', or 'CSV_DEFINED'
'''
Target 3 of the Kunming-Montreal Global Biodiversity Framework (NVIS):
protect and manage vegetation groups using the National Vegetation Information System.

- if 'off' is selected, turn off the GBF-3 NVIS target for biodiversity.
- if 'medium' is selected, the conservation target is set to 30% by 2030 and 30% by 2050 for each vegetation group.
- if 'high' is selected, the conservation target is set to 30% by 2030 and 50% by 2050 for each vegetation group.
- if 'CSV_DEFINED' is selected, targets are kept from the input CSV; only groups with all year targets > 0 are constrained.
- if 'SPECIFIED' is selected, GBF3_NVIS_SEL_REGION_TARGETS is a dict {region: {year: pct}} and every group in a region
  gets that region's level (region-specific uniform targets; in AUSTRALIA mode key it 'AUSTRALIA').
Level presets apply to ALL vegetation groups at the configured region mode (no CSV-target filter).
(No 'low' level — a 0% target only makes sense for GBF2's degraded-areas logic.)
'''


# Uniform target presets (percent of the pre-1750 extent of each vegetation group to reach by 2030, 2050 and 2100),
# keyed by GBF3_NVIS_TARGET. Only read when that setting is 'medium' or 'high'.
GBF3_TARGETS_DICT = {
    'off':     None,
    'medium':  {2030: 30, 2050: 30},
    'high':    {2030: 30, 2050: 50},
    'SPECIFIED':    None,                    # levels come from GBF3_NVIS_SEL_REGION_TARGETS (a dict in this mode)
    'CSV_DEFINED': None
}


# Per-(region, vegetation group) GBF3 NVIS target overrides — the NVIS counterpart of
# GBF4_SNES_TARGETS_OVERRIDE / GBF4_ECNES_TARGETS_OVERRIDE. Applied AFTER the uniform
# GBF3_TARGETS_DICT and independent of GBF3_NVIS_TARGET mode, so it works with 'medium', 'high' and
# 'CSV_DEFINED' alike. Maps (region, group) -> {year: pct}. Empty = no override (a byte-identical
# no-op, so every run that does not set it is unaffected).
#
# Lets the vegetation floor carry a target level that GBF3_TARGETS_DICT has no preset for — there is
# no 15/25 option, so halving NVIS alongside SNES/ECNES is only expressible this way short of the
# CSV_DEFINED Excel route.
#
# NOTE ON KEYS: in AUSTRALIA region mode the rows are relabelled 'AUSTRALIA' BEFORE this is applied,
# so keys must use ('AUSTRALIA', group) there, not the NRM region name. In NRM mode use the NRM
# region name, exactly as GBF3_NVIS_SEL_REGION_TARGETS does.
GBF3_NVIS_TARGETS_OVERRIDE = {}


GBF3_NVIS_TARGET_CLASS  = 'NVIS_MVG'             # 'NVIS_MVG', 'NVIS_MVS'
'''
The National Vegetation Information System (NVIS) provides the 100m resolution information on
the distribution of vegetation (~30 primary group layers, or ~90 subgroup layers) across Australia.
Also used as the class selector for IBRA bioregion layers when GBF3_NVIS_REGION_MODE = 'IBRA_REG'.
'''


GBF3_NVIS_REGION_MODE = 'NRM'                    # 'AUSTRALIA', 'NRM', or 'IBRA_REG'
'''
Controls the spatial resolution of GBF3 NVIS constraints.
 - 'AUSTRALIA' → nationwide NVIS vegetation-group targets (existing behaviour, default)
 - 'NRM'       → per-NRM-region NVIS targets (masked to selected NRM regions)
 - 'IBRA_REG'  → IBRA bioregion targets (bio_GBF3_NVIS_MVG/MVS.nc + IBRA Excel file)
'''

GBF3_NVIS_SEL_REGION_TARGETS = {
    'North East':      {2030: 30, 2050: 50, 2100: 50},
    'Goulburn Broken': {2030: 30, 2050: 50, 2100: 50},
}
'''
The NRM regions to enforce GBF3 NVIS constraints for (keys must match REGION_NRM_NAME; used when
GBF3_NVIS_REGION_MODE = 'NRM') and, under GBF3_NVIS_TARGET = 'SPECIFIED', each region's uniform target
{year: pct} (all three years required). In the preset / CSV_DEFINED modes only the keys are used, so a
plain list of region names is also accepted there. In AUSTRALIA region mode key it 'AUSTRALIA'.
'''

GBF3_NVIS_MIN_AREA_HA = 100
'''
Drop every (region, group) whose IN_LUTO_HA (restorable habitat inside the LUTO study area) is below this
many hectares: a constraint with LHS ≈ 0 is structurally infeasible (docs/FINDINGS.md, 20260502). Applies in every mode and region mode.
'''



# ------------------------------- GBF4 Parameters -------------------------------
'''
Target 4 of the Kunming-Montreal Global Biodiversity Framework (GBF) aims to 
halt the extinction of known threatened species, protect genetic diversity, 
and manage human-wildlife interactions
'''


GBF4_TARGET_SNES  = 'off'           # 'off', 'medium', 'high', 'SPECIFIED', or 'CSV_DEFINED'
GBF4_TARGET_ECNES = 'off'           # 'off', 'medium', 'high', 'SPECIFIED', or 'CSV_DEFINED'
'''
'off'               — GBF4 SNES/ECNES constraints disabled.
'CSV_DEFINED'      — targets read from the input CSV as-is; only species/communities with a
                      defined TARGET_LEVEL_2030 > 0 in the CSV are selected.
'SPECIFIED'              — same species/communities as 'CSV_DEFINED', with REGION-SPECIFIC uniform levels:
                      GBF4_{SNES,ECNES}_SEL_REGION_TARGETS is then a dict {region: {year: pct}} whose keys
                      are the selected regions (in AUSTRALIA mode: {'AUSTRALIA': {...}}). Makes automated
                      task runs easy, e.g. a sensitivity sweep over target levels per CMA.
'medium'/'high'     — ALL species/communities at the configured presence/region are selected
                      (no CSV-target filter), and every TARGET_LEVEL_{year} column is set to the
                      uniform level preset in GBF4_{SNES,ECNES}_TARGETS_DICT
                      (same convention as GBF2_TARGETS_DICT; no 'low' level — a 0% target
                      only makes sense for GBF2's degraded-areas logic).
'''

GBF4_SNES_PRESENCE_CLASS  = 'LIKELY'  # 'LIKELY', 'LIKELY_AND_MAYBE'
GBF4_ECNES_PRESENCE_CLASS = 'LIKELY'  # 'LIKELY', 'LIKELY_AND_MAYBE'

# Uniform target presets (percent) keyed by GBF4_TARGET_{SNES,ECNES} mode.
# Only consulted when the target setting is 'medium'/'high' ('SPECIFIED' levels live in *_SEL_REGION_TARGETS).
GBF4_SNES_TARGETS_DICT  = {
    'medium': {2030: 30, 2050: 30, 2100: 30},
    'high':   {2030: 30, 2050: 50, 2100: 50},
}
GBF4_ECNES_TARGETS_DICT = {
    'medium': {2030: 30, 2050: 30, 2100: 30},
    'high':   {2030: 30, 2050: 50, 2100: 50},
}

# Per-(region, SCIENTIFIC_NAME) SNES target overrides, applied AFTER the uniform dict
# (and independent of GBF4_TARGET_SNES mode). Maps (region, species) -> {year: pct}.
# Lets a few species carry a different target from the rest. Empty = no override.
GBF4_SNES_TARGETS_OVERRIDE = {}

# Per-(region, COMMUNITY) ECNES target overrides — the ECNES counterpart of
# GBF4_SNES_TARGETS_OVERRIDE, applied AFTER the uniform dict and independent of
# GBF4_TARGET_ECNES mode. Maps (region, community) -> {year: pct}. Empty = no override.
# Targets above a community's ATTAINABLE_LEVEL are clamped to it in
# get_GBF4_ECNES_target_inside_LUTO_by_year() (note ECNES clamps at attainable exactly,
# with no safety margin — there is no ECNES analogue of GBF4_SNES_CAP_MARGIN).
GBF4_ECNES_TARGETS_OVERRIDE = {}

# Safety margin (percentage points) subtracted from each species' ATTAINABLE_LEVEL when the
# interpolated SNES target is clamped in data.get_GBF4_SNES_target_inside_LUTO_by_year(). A target
# pinned exactly at attainable gives zero slack (razor-thin feasible space); this keeps a small
# buffer. Effective cap per species = ATTAINABLE_LEVEL - GBF4_SNES_CAP_MARGIN.
GBF4_SNES_CAP_MARGIN = 2.0

GBF4_SNES_REGION_MODE       = 'AUSTRALIA'                    # 'AUSTRALIA' or 'NRM'
GBF4_SNES_SEL_REGION_TARGETS  = {
    'North East':      {2030: 30, 2050: 50, 2100: 50},
    'Goulburn Broken': {2030: 30, 2050: 50, 2100: 50},
}
'''
Controls the spatial resolution of GBF4 SNES constraints.
 - 'AUSTRALIA' → nationwide targets (existing behaviour, default)
 - 'NRM'       → per-NRM-region targets from NRM target files
GBF4_SNES_SEL_REGION_TARGETS: {region: {year: pct}} — the keys select the NRM regions (mode = 'NRM') and,
under GBF4_TARGET_SNES = 'SPECIFIED', the values are each region's uniform level (all three years required).
The preset / CSV_DEFINED modes use only the keys, so a plain list of names is also accepted there.
AUSTRALIA mode: {'AUSTRALIA': {...}}.
'''
GBF4_SNES_MIN_AREA_HA = 100     # drop (region, species) pairs with IN_LUTO_HA below this (LHS ≈ 0 → infeasible; docs/FINDINGS.md, 20260502)

GBF4_ECNES_REGION_MODE      = 'AUSTRALIA'                   # 'AUSTRALIA' or 'NRM'
GBF4_ECNES_SEL_REGION_TARGETS = {
    'North East':      {2030: 30, 2050: 50, 2100: 50},
    'Goulburn Broken': {2030: 30, 2050: 50, 2100: 50},
}
'''
Controls the spatial resolution of GBF4 ECNES constraints.
 - 'AUSTRALIA' → nationwide targets (existing behaviour, default)
 - 'NRM'       → per-NRM-region targets from NRM target files
GBF4_ECNES_SEL_REGION_TARGETS: {region: {year: pct}} — the keys select the NRM regions (mode = 'NRM') and,
under GBF4_TARGET_ECNES = 'SPECIFIED', the values are each region's uniform level (all three years required).
The preset / CSV_DEFINED modes use only the keys, so a plain list of names is also accepted there.
AUSTRALIA mode: {'AUSTRALIA': {...}}.
'''
GBF4_ECNES_MIN_AREA_HA = 100    # drop (region, community) pairs with IN_LUTO_HA below this (LHS ≈ 0 → infeasible; docs/FINDINGS.md, 20260502)



# -------------------------------- Climate change impacts on biodiversity -------------------------------
GBF8_TARGET = 'off'           # 'off', 'medium', 'high', or 'CSV_DEFINED'
'''
Target 8 of the Kunming-Montreal Global Biodiversity Framework (GBF) aims to
reduce the impacts of climate change on biodiversity and ecosystems.

'off'               — GBF8 constraints disabled.
'CSV_DEFINED'       — targets read from the hand-filled USER_DEFINED_TARGET_PERCENT_{year}
                      columns of BIODIVERSITY_GBF8_TARGET.csv; only species with all three
                      year targets defined and > 0 are selected.
'medium'/'high'     — ALL species in the CSV are selected and given the uniform level preset
                      from GBF8_TARGETS_DICT (same convention as GBF2_TARGETS_DICT; no 'low'
                      level — a 0% target only makes sense for GBF2's degraded-areas logic).
                      NOTE: that is every species in the file (~10,600) — a far larger
                      constraint set than any historical GBF8 run.
'''

# Uniform target presets (percent) keyed by GBF8_TARGET level.
# Only consulted when GBF8_TARGET is 'medium'/'high'.
GBF8_TARGETS_DICT = {
    'medium': {2030: 30, 2050: 30, 2100: 30},
    'high':   {2030: 30, 2050: 50, 2100: 50},
}

BIO_ROW_GENERATION = False
'''
True: the rows of EVERY biodiversity target (GBF2, GBF3 NVIS, GBF4 SNES / ECNES, GBF8) are not built up front but
generated per step (luto/solvers/rowgen.py): a screen proves a target safe or unattainable before the solve; the
rounds add, from the targets without a row, the ones short at the current solution until none is. A family in
ELASTIC_FAMILIES may fall short (its generated rows are relaxed as the up-front ones are); under ELASTIC_DROP_SHORT
pass 1 then finds, for every relaxed row at once, the targets that cannot be met together with the step, and pass 2
re-solves with those dropped and every other row hard (step.solve_step — one drop point for every family). A
hard family's target proven unattainable stops the year (BOUND_PROP_ON_IMPOSSIBLE). A family whose open rows would
take at most ROWGEN_EAGER_MAX_ENTRIES entries goes in whole in round 0 (one solve, as built up front); GBF8 (all ~10.6 k
species are ~5 × 10⁹ entries at RES5) is batched. Per year: out_<year>/rowgen_<year>.csv and rowgen_rounds_<year>.csv.
Design: docs/FINDINGS.md, 20261008.
'''
ROWGEN_EAGER_MAX_ENTRIES = 1e8      # a family whose open rows fit in this many entries is added whole in round 0
ROWGEN_BATCH_MIN = 20               # a lazy family's rows added per round: ROWGEN_BATCH_SHARE of its targets short,
ROWGEN_BATCH_SHARE = 0.05           # at least ROWGEN_BATCH_MIN and at most ROWGEN_BATCH_MAX (the hardest first);
ROWGEN_BATCH_MAX = 100              # a round costs one full solve, and the hardest few lift most of the rest
ROWGEN_MAX_ROUNDS = 30              # per pass: a pass that reaches it stops NOT converged (said in the log)
ROWGEN_SHORT_TOL = 1e-4             # relative: a target is short when its score is under its target by more than this
ROWGEN_SCREEN_TOL = 1e-6            # relative: the screen must clear a target by more than this to call it safe / unattainable

CELL_GROUPING = False
'''
True: cells that are alike share one decision, so the model the solver sees is smaller (luto/solvers/aggregate.py).
A blob is the cells with the same key (the column types they hold with their base, their regions, Riparian Plantings'
upper bound in CELL_GROUPING_RIPARIAN_BINS natural-break bins, the footprints of the GBF rows: exact) and the same SVD bin (their coefficients per
hectare on CELL_GROUPING_SVD_DIMS directions, binned at CELL_GROUPING_TOLERANCE: close). The grouped solution is
mapped back to every cell before it is stored, and is feasible for the full model; the cost is optimality (RES1,
2045 -> 2050, no GBF8: 0.016 % of the objective for 12x fewer nonzeros, solved before the GBF footprints joined the
key; with them the model is 4 % larger, not yet solved). It saves the solve only: the full tables are
still built. Not with BIO_ROW_GENERATION or ELASTIC_FAMILIES; needs crossover (RETRY_PARAMS); with GBF8 targets the
species footprints leave little of the grouping. Per year: out_<year>/grouping_<year>.csv and grouping_rows_<year>.csv.
See docs/FINDINGS.md, 20261118.
'''
CELL_GROUPING_SVD_DIMS = 16         # the SVD directions a cell's coefficients are compared on
CELL_GROUPING_TOLERANCE = 1.0       # the bin width on each direction, in the scaled signature's own units: ONE value for every run
CELL_GROUPING_RIPARIAN_BINS = 5     # Riparian Plantings' ub joins the key in this many natural-break bins (a blob takes its smallest ub)

CELL_GROUPING_RESCALE = True
'''
Rescale the grouped model's wide rows again (only with CELL_GROUPING). True (default) or False.
True: after grouping, every wide row (demand, GHG, water, renewables, regional adoption, the GBF targets) goes through
row_builder.contract once more, as the full model's rows did before grouping: the row and its rhs are divided by one
factor so its numbers sit around RESCALE_FACTOR. The row's `scale` takes the new factor, so shadow prices still come
out in real units. An exact change of the row's unit: no coefficient is dropped. The per-cell rows are left as they
are.
Why: a grouped column sums its blob's cells, so one grouped row can hold coefficients from 3e-7 to 4e5 (RES1).

No small coefficient is dropped anywhere since 2026-11-23: SOLVER_COEFF_MIN (1e-4, every row and the objective) and
CELL_GROUPING_DROP_REL (1e-6 of a grouped row's largest entry) were retired (docs/FINDINGS.md, 20261123 'RES1 years
that fail in barrier').
'''




# ---------------------------------------------------------------------------- #
# Other parameters
# ---------------------------------------------------------------------------- #

# Non-ag output coding. Non-agricultural land uses will appear on the land use map offset by this amount (e.g. land use 0 will appear as 100)
NON_AGRICULTURAL_LU_BASE_CODE = 100

# Number of decimals to round any value; designed to remove insignificant decimals
ROUND_DECIMALS = 6

# Shares of a cell at or below this are cleared from every solution before it is stored (post_solve.clear_specks),
# their amount moved to the largest share of the same kind (ag / non-ag) in the cell, so the cell's total is kept.
# A barrier solution without crossover leaves millions of shares just above zero (RES1 2020: 3.2 M ag shares in
# (1e-6, 1e-5], ~570 ha in all), and every share above the ROUND_DECIMALS floor is a source of the next year with
# arcs of its own (RES1 2025: 1.7x the columns of 2020). None = off: the solution is stored as solved.
# Needed only for a solve WITHOUT crossover: with crossover (the default RETRY_PARAMS) the solution is a vertex and leaves
# almost none (RES5, 2050: 144 of 331,410 ag shares at or below 1e-4), so leave it at None. Set 1e-4 for a barrier-only run.
# See docs/FINDINGS.md, 20261030 ('barrier specks') and 20261124 (a 1 % floor on a crossover solution).
SOLUTION_SHARE_FLOOR = None


""" NON-AGRICULTURAL LAND USES (indexed by k)
0: 'Environmental Plantings'
1: 'Riparian Plantings'
2: 'Sheep Agroforestry'
3: 'Beef Agroforestry'
4: 'Carbon Plantings (Block)'
5: 'Sheep Carbon Plantings (Belt)'
6: 'Beef Carbon Plantings (Belt)'
7: 'BECCS'
8: 'Destocked - natural land'


DRAINAGE DIVISIONS
 1: 'Tanami-Timor Sea Coast',
 2: 'South Western Plateau',
 3: 'South West Coast',
 4: 'Tasmania',
 5: 'South East Coast (Victoria)',
 6: 'South Australian Gulf',
 7: 'Murray-Darling Basin',
 8: 'Pilbara-Gascoyne',
 9: 'North Western Plateau',
 10: 'South East Coast (NSW)',
 11: 'Carpentaria Coast',
 12: 'Lake Eyre Basin',
 13: 'North East Coast'


RIVER REGIONS
 1: 'ADELAIDE RIVER',
 2: 'ALBANY COAST',
 3: 'ARCHER-WATSON RIVERS',
 4: 'ARTHUR RIVER',
 5: 'ASHBURTON RIVER',
 6: 'AVOCA RIVER',
 7: 'AVON RIVER-TYRELL LAKE',
 8: 'BAFFLE CREEK',
 9: 'BARRON RIVER',
 10: 'BARWON RIVER-LAKE CORANGAMITE',
 11: 'BATHURST-MELVILLE ISLANDS',
 12: 'BEGA RIVER',
 13: 'BELLINGER RIVER',
 14: 'BENANEE-WILLANDRA CREEK',
 15: 'BILLABONG-YANCO CREEKS',
 16: 'BLACK RIVER',
 17: 'BLACKWOOD RIVER',
 18: 'BLYTH RIVER',
 19: 'BORDER RIVERS',
 20: 'BOYNE RIVER',
 21: 'BRISBANE RIVER',
 22: 'BROKEN RIVER',
 23: 'BROUGHTON RIVER',
 24: 'BRUNSWICK RIVER',
 25: 'BUCKINGHAM RIVER',
 26: 'BULLO RIVER-LAKE BANCANNIA',
 27: 'BUNYIP RIVER',
 28: 'BURDEKIN RIVER',
 29: 'BURNETT RIVER',
 30: 'BURRUM RIVER',
 31: 'BUSSELTON COAST',
 32: 'CALLIOPE RIVER',
 33: 'CALVERT RIVER',
 34: 'CAMPASPE RIVER',
 35: 'CAPE LEVEQUE COAST',
 36: 'CARDWELL COAST',
 37: 'CASTLEREAGH RIVER',
 38: 'CLARENCE RIVER',
 39: 'CLYDE RIVER-JERVIS BAY',
 40: 'COAL RIVER',
 41: 'COLLIE-PRESTON RIVERS',
 42: 'CONDAMINE-CULGOA RIVERS',
 43: 'COOPER CREEK',
 44: 'CURTIS ISLAND',
 45: 'DAINTREE RIVER',
 46: 'DALY RIVER',
 47: 'DARLING RIVER',
 48: 'DE GREY RIVER',
 49: 'DENMARK RIVER',
 50: 'DERWENT RIVER',
 51: 'DIAMANTINA-GEORGINA RIVERS',
 52: 'DON RIVER',
 53: 'DONNELLY RIVER',
 54: 'DRYSDALE RIVER',
 55: 'DUCIE RIVER',
 56: 'EAST ALLIGATOR RIVER',
 57: 'EAST COAST',
 58: 'EAST GIPPSLAND',
 59: 'EMBLEY RIVER',
 60: 'ENDEAVOUR RIVER',
 61: 'ESPERANCE COAST',
 62: 'EYRE PENINSULA',
 63: 'FINNISS RIVER',
 64: 'FITZMAURICE RIVER',
 65: 'FITZROY RIVER (QLD)',
 66: 'FITZROY RIVER (WA)',
 67: 'FLEURIEU PENINSULA',
 68: 'FLINDERS-CAPE BARREN ISLANDS',
 69: 'FLINDERS-NORMAN RIVERS',
 70: 'FORTESCUE RIVER',
 71: 'FORTH RIVER',
 72: 'FRANKLAND-DEEP RIVERS',
 73: 'FRASER ISLAND',
 74: 'GAIRDNER',
 75: 'GASCOYNE RIVER',
 76: 'GAWLER RIVER',
 77: 'GLENELG RIVER',
 78: 'GOOMADEER RIVER',
 79: 'GORDON RIVER',
 80: 'GOULBURN RIVER',
 81: 'GOYDER RIVER',
 82: 'GREENOUGH RIVER',
 83: 'GROOTE EYLANDT',
 84: 'GWYDIR RIVER',
 85: 'HASTINGS RIVER',
 86: 'HAUGHTON RIVER',
 87: 'HAWKESBURY RIVER',
 88: 'HERBERT RIVER',
 89: 'HINCHINBROOK ISLAND',
 90: 'HOLROYD RIVER',
 91: 'HOPKINS RIVER',
 92: 'HUNTER RIVER',
 93: 'HUON RIVER',
 94: 'ISDELL RIVER',
 95: 'JARDINE RIVER',
 96: 'JEANNIE RIVER',
 97: 'JOHNSTONE RIVER',
 98: 'KANGAROO ISLAND',
 99: 'KARUAH RIVER',
 100: 'KEEP RIVER',
 101: 'KENT RIVER',
 102: 'KIEWA RIVER',
 103: 'KING EDWARD RIVER',
 104: 'KING ISAND',
 105: 'KING-HENTY RIVERS',
 106: 'KINGSTON COAST',
 107: 'KOLAN RIVER',
 108: 'KOOLATONG RIVER',
 109: 'LACHLAN RIVER',
 110: 'LAKE EYRE',
 111: 'LAKE TORRENS-MAMBRAY COAST',
 112: 'LENNARD RIVER',
 113: 'LIMMEN BIGHT RIVER',
 114: 'LITTLE RIVER',
 115: 'LIVERPOOL RIVER',
 116: 'LOCKHART RIVER',
 117: 'LODDON RIVER',
 118: 'LOGAN-ALBERT RIVERS',
 119: 'LOWER MALLEE',
 120: 'LOWER MURRAY RIVER',
 121: 'MACLEAY RIVER',
 122: 'MACQUARIE-BOGAN RIVERS',
 123: 'MACQUARIE-TUGGERAH LAKES',
 124: 'MANNING RIVER',
 125: 'MAROOCHY RIVER',
 126: 'MARY RIVER (NT)',
 127: 'MARY RIVER (QLD)',
 128: 'MERSEY RIVER',
 129: 'MILLICENT COAST',
 130: 'MITCHELL-COLEMAN RIVERS (QLD)',
 131: 'MITCHELL-THOMSON RIVERS',
 132: 'MOONIE RIVER',
 133: 'MOORE-HILL RIVERS',
 134: 'MORNING INLET',
 135: 'MORNINGTON ISLAND',
 136: 'MORUYA RIVER',
 137: 'MOSSMAN RIVER',
 138: 'MOYLE RIVER',
 139: 'MULGRAVE-RUSSELL RIVERS',
 140: 'MURCHISON RIVER',
 141: 'MURRAY RIVER (WA)',
 142: 'MURRAY RIVERINA',
 143: 'MURRUMBIDGEE RIVER',
 144: 'MYPONGA RIVER',
 145: 'McARTHUR RIVER',
 146: 'NAMOI RIVER',
 147: 'NICHOLSON-LEICHHARDT RIVERS',
 148: 'NOOSA RIVER',
 149: 'NORMANBY RIVER',
 150: 'NULLARBOR',
 151: "O'CONNELL RIVER",
 152: 'OLIVE-PASCOE RIVERS',
 153: 'ONKAPARINGA RIVER',
 154: 'ONSLOW COAST',
 155: 'ORD-PENTECOST RIVERS',
 156: 'OTWAY COAST',
 157: 'OVENS RIVER',
 158: 'PAROO RIVER',
 159: 'PIEMAN RIVER',
 160: 'PINE RIVER',
 161: 'PIONEER RIVER',
 162: 'PIPER-RINGAROOMA RIVERS',
 163: 'PLANE CREEK',
 164: 'PORT HEDLAND COAST',
 165: 'PORTLAND COAST',
 166: 'PRINCE REGENT RIVER',
 167: 'PROSERPINE RIVER',
 168: 'RICHMOND RIVER',
 169: 'ROBINSON RIVER',
 170: 'ROPER RIVER',
 171: 'ROSIE RIVER',
 172: 'ROSS RIVER',
 173: 'RUBICON RIVER',
 174: 'SALT LAKE',
 175: 'SANDY CAPE COAST',
 176: 'SANDY DESERT',
 177: 'SETTLEMENT CREEK',
 178: 'SHANNON RIVER',
 179: 'SHOALHAVEN RIVER',
 180: 'SHOALWATER CREEK',
 181: 'SMITHTON-BURNIE COAST',
 182: 'SNOWY RIVER',
 183: 'SOUTH ALLIGATOR RIVER',
 184: 'SOUTH COAST',
 185: 'SOUTH GIPPSLAND',
 186: 'SOUTH-WEST COAST',
 187: 'SPENCER GULF',
 188: 'STEWART RIVER',
 189: 'STRADBROKE ISLAND',
 190: 'STYX RIVER',
 191: 'SWAN COAST-AVON RIVER',
 192: 'SYDNEY COAST-GEORGES RIVER',
 193: 'TAMAR RIVER',
 194: 'TORRENS RIVER',
 195: 'TORRES STRAIT ISLANDS',
 196: 'TOWAMBA RIVER',
 197: 'TOWNS RIVER',
 198: 'TULLY-MURRAY RIVERS',
 199: 'TUROSS RIVER',
 200: 'TWEED RIVER',
 201: 'UPPER MALLEE',
 202: 'UPPER MURRAY RIVER',
 203: 'VICTORIA RIVER-WISO',
 204: 'WAKEFIELD RIVER',
 205: 'WALKER RIVER',
 206: 'WARD RIVER',
 207: 'WARREGO RIVER',
 208: 'WARREN RIVER',
 209: 'WATER PARK CREEK',
 210: 'WENLOCK RIVER',
 211: 'WERRIBEE RIVER',
 212: 'WHITSUNDAY ISLANDS',
 213: 'WILDMAN RIVER',
 214: 'WIMMERA RIVER',
 215: 'WOLLONGONG COAST',
 216: 'WOORAMEL RIVER',
 217: 'YANNARIE RIVER',
 218: 'YARRA RIVER'}
"""

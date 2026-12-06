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


import numpy as np
import xarray as xr
from joblib import Parallel, delayed

from dataclasses import dataclass
from typing import Any

from luto.data import Data
from luto import settings

import luto.economics.agricultural.cost as ag_cost
import luto.economics.agricultural.ghg as ag_ghg
import luto.economics.agricultural.quantity as ag_quantity
import luto.economics.agricultural.revenue as ag_revenue
import luto.economics.agricultural.transitions as ag_transition
import luto.economics.agricultural.water as ag_water
import luto.economics.agricultural.biodiversity as ag_biodiversity

import luto.economics.non_agricultural.water as non_ag_water
import luto.economics.non_agricultural.biodiversity as non_ag_biodiversity
import luto.economics.non_agricultural.cost as non_ag_cost
import luto.economics.non_agricultural.ghg as non_ag_ghg
import luto.economics.non_agricultural.quantity as non_ag_quantity
import luto.economics.non_agricultural.transitions as non_ag_transition
import luto.economics.non_agricultural.revenue as non_ag_revenue


# ═══════════════════════════ RowInputs: what one step hands to the row families ═══════════════════════════

@dataclass
class RowInputs:
    base_year: int                                                      # base year of this solve step
    target_year: int                                                    # target year of this solve step

    landmans: list                                                      # the land-management names in m order ('dry', 'irr'): how a row's name spells m
    nlms: int                                                           # the extents the dense inputs are laid out on: land managements ...
    n_ag_lus: int                                                       # ... ag land uses ...
    n_nonag_lus: int                                                    # ... non-ag land uses ...
    ncells: int                                                         # ... and cells
    agman2lu: dict                                                      # {option: [land-use codes]} — the (option, lu) slots of the ag-mgt inputs, in slot order (enabled options only)
    am_options: list                                                    # every ag-mgt option, enabled or not, in settings.AG_MANAGEMENTS order: am_idx is a position in it, fixed across runs
    savanna_eligible_r: np.ndarray                                      # cells eligible for savanna burning: the read-back zeroes irr savanna columns outside them
    
    mask_gbf2_solar: np.ndarray                                         # cells solar is kept out of by the GBF2 mask: no am column there, and the renewable row leaves them out
    mask_gbf2_wind: np.ndarray                                          # the same for wind
    mask_mnes_solar: np.ndarray                                         # cells solar is kept out of by the EPBC MNES mask: the column exists, the renewable row leaves them out
    mask_mnes_wind: np.ndarray                                          # the same for wind

    # The GHG streams by the row they sit on: agriculture ('ag') or net LULUCF ('lulucf'). Every sub-term is on one
    # side (ag_ghg.AG_MAN_GHG_SUBTERMS, non_ag_ghg.NON_AG_GHG_SUBTERMS); the energy and lifecycle sub-terms the
    # scope-1 filter reports on no row (ag_ghg.subterm_row) are in neither stream.
    ag_g_mrj: np.ndarray                                                # agricultural GHG emissions [m, r, j]: all on the ag row
    ag_w_mrj: np.ndarray                                                # agricultural water net yield [m, r, j]
    ag_q_mrp: np.ndarray                                                # agricultural production quantity [m, r, p] (p = product, not land use)

    non_ag_g_rk_ag: np.ndarray                                          # non-agricultural GHG emissions [r, k] on the ag row (the belts' livestock share)
    non_ag_g_rk_lulucf: np.ndarray                                      # non-agricultural GHG emissions [r, k] on the LULUCF row
    non_ag_w_rk: np.ndarray                                             # non-agricultural water net yield [r, k]
    non_ag_q_crk: np.ndarray                                            # non-agricultural production quantity [c, r, k]

    ag_man_g_mrj_ag: dict                                               # {am: GHG emission effect [m, r, j_idx]} on the ag row (a zero view where the option has none)
    ag_man_g_mrj_lulucf: dict                                           # {am: GHG emission effect [m, r, j_idx]} on the LULUCF row (a zero view where the option has none)
    # The sub-terms the two GHG streams above are summed from, kept for simulation.get_ghg_split (the year's GHG report
    # by sub-term) so that it reads them here instead of computing them again after the solve (~30 s a year at RES1)
    ag_man_g_parts: dict                                                # {am: {sub-term: [m, r, j_idx]}} (ag_ghg.get_agricultural_management_ghg_matrices, separate=True)
    non_ag_g_parts: dict                                                # {non-ag land use: {sub-term: [r]}} (non_ag_ghg.get_ghg_matrix, separate=True)
    ag_man_w_mrj: dict                                                  # {am: water net-yield effect [m, r, j_idx]}
    ag_man_q_mrp: dict                                                  # {am: production quantity effect [m, r, p]}
    ag_man_limits: dict                                                 # {am: {j: adoption limit}}

    renewable_solar_r: np.ndarray                                       # renewable energy - solar yield matrix
    renewable_wind_r: np.ndarray                                        # renewable energy - wind yield matrix
    exist_renewable_solar_r: np.ndarray                                 # existing solar capacity converted to annual MWh per cell
    exist_renewable_wind_r: np.ndarray                                  # existing wind capacity converted to annual MWh per cell

    water_region_names: dict[int, str]                                  # {region id: name} — the water regions with a target (the name labels the cells on col_support.region2cell)

    biodiv_contr_ag_j: np.ndarray                                       # biodiversity contribution scale per agricultural land use (j)
    biodiv_contr_non_ag_k: dict[int, float]                             # biodiversity contribution scale per non-agricultural land use (k)
    biodiv_contr_ag_man: dict[str, dict[int, np.ndarray]]               # biodiversity contribution scale per ag-management option and land use, per cell

    GBF2_mask_area_r: np.ndarray                                        # GBF2 priority-degraded-area mask × real area, per cell (r)
    GBF3_NVIS_pre_1750_area_vr: np.ndarray                              # GBF3 pre-1750 NVIS vegetation area, per group (v) and cell (r)
    GBF3_NVIS_region_group: list                                        # GBF3 constraint pairs - list[(region, group)]
    GBF4_SNES_pre_1750_area_sr: xr.DataArray                            # GBF4 SNES pre-1750 area [layer=(species, presence), cell]; region masking happens in the solver
    GBF4_SNES_region_species: list                                      # GBF4 SNES constraint triplets - list[(region, species, presence)]
    GBF4_ECNES_pre_1750_area_sr: xr.DataArray                           # GBF4 ECNES pre-1750 area [layer=(community, presence), cell]; region masking happens in the solver
    GBF4_ECNES_region_species: list                                     # GBF4 ECNES constraint triplets - list[(region, community, presence)]
    GBF8_pre_1750_area_sr: xr.DataArray                                 # GBF8 pre-1750 species area [species, cell]
    GBF8_region_species: list                                           # GBF8 constraint pairs - list[(region, species)]

    commodity_names: list[str]                                          # commodity names (data.COMMODITIES order)
    offland_ghg: float                                                  # target-year GHG emissions from off-land commodities (tCO2e), all types; 0.0 when GHG limits are off
    offland_ghg_energy: float                                           # ... the part of it outside OFFLAND_GHG_SCOPE_1: on-farm energy CO2 (direct and embedded; not NIR 3)
    offland_ghg_on_ag: float                                            # ... the part of it on the ag row: all of it, less the energy CO2 when the scope-1 filter reports that on no row
    lu2pr_pj: np.ndarray                                                # conversion matrix: product (p) × land use (j)
    pr2cm_cp: np.ndarray                                                # conversion matrix: commodity (c) × product (p)
    limits: dict                                                        # raw constraint targets for the target year (see get_limits)
    real_area: np.ndarray                                               # area of each cell (ha), per cell (r)
    ag_mask_proportion_r: np.ndarray                                    # base-year (2010) agricultural proportion of each cell (r)

    trans_ghg_ag2ag: dict                                               # {(from_m, from_j): ndarray[to_m, local_r, to_j]} transition emissions, raw tCO2e, float32; on the LULUCF row

    @property
    def ncms(self):
        return len(self.commodity_names)


def get_ghg_side(parts: dict, subterms: dict, side: str) -> np.ndarray:
    """The float32 sum of the sub-terms of `parts` on `side` ('AG', 'LULUCF' or 'REPORTED'); a zero view when none are."""
    on_side = [name for name in parts if ag_ghg.subterm_row(subterms[name]) == side]
    if not on_side:
        shape = next(iter(parts.values())).shape
        return np.broadcast_to(np.float32(0.0), shape)
    return ag_ghg.sum_parts({name: parts[name] for name in on_side}).astype(np.float32, copy=False)


# ═══════════════════════════ the year's targets ═══════════════════════════

def run_in_threads(calls: dict) -> dict:
    """Run every call of ``calls`` ({what: function of no argument}) in settings.LOADING_THREADS threads; {what: result}.
    A call that raises raises here. The calls of one wave must not read each other's results.
    See docs/FINDINGS.md, 20261123 ('a RES1 step's work').
    """
    print(f"Getting {', '.join(calls)} ({settings.LOADING_THREADS} threads)...", flush=True)
    results = Parallel(n_jobs=settings.LOADING_THREADS, prefer='threads')(delayed(call)() for call in calls.values())
    return dict(zip(calls, results))


def get_limits(data: Data, yr_cal: int) -> dict[str, Any]:
    """The raw (unscaled) constraint targets of one calendar year — which keys are present depends on the
    active settings. The solver rescales each row together with its target (``row_builder.contract``)."""
    print('Getting environmental limits...', flush=True)

    limits = {}

    # Clamped again here, not only in Data.__init__: a resumed run loads a pickled Data and never
    # re-runs __init__, so a checkpoint written before the clamp existed would still carry negatives.
    limits['demand'] = data.DEMAND_C.sel(year=yr_cal).clip(min=0)            # over Commodity

    if settings.WATER_LIMITS == 'on':
        limits['water'] = data.WATER_YIELD_TARGETS

    if settings.GHG_EMISSIONS_LIMITS != 'off':
        limits['ghg'] = data.GHG_TARGETS.loc[yr_cal].to_dict()                 # the year's series (t CO2e) and role: see Data.load_ghg_targets

    if any(settings.RENEWABLES_OPTIONS.values()):
        renewable_targets = data.RENEWABLE_TARGETS.query('Year == @yr_cal').set_index('state')
        limits['renewable_Utility Solar PV'] = renewable_targets.query('tech == "Utility Solar"')['Renewable_Target_MWh'].to_dict()
        limits['renewable_Onshore Wind'] = renewable_targets.query('tech == "Wind"')['Renewable_Target_MWh'].to_dict()

        print('Getting existing renewable capacity by state...', flush=True)
        renewable_existing_capacity = ag_quantity.get_exist_renewable_capacity_by_state(data, yr_cal)
        limits['renewable_Utility Solar PV_exist'] = {state: vals['Utility Solar PV'] for state, vals in renewable_existing_capacity.items()}
        limits['renewable_Onshore Wind_exist']     = {state: vals['Onshore Wind']     for state, vals in renewable_existing_capacity.items()}

    if settings.GBF2_TARGET != 'off':
        limits["GBF2"] = data.get_GBF2_target_for_yr_cal(yr_cal)

    if settings.GBF3_NVIS_TARGET != 'off':
        limits["GBF3_NVIS"] = data.get_GBF3_NVIS_limit_score_inside_LUTO_by_yr(yr_cal)

    if settings.GBF4_TARGET_SNES != 'off':
        limits["GBF4_SNES"] = data.get_GBF4_SNES_target_inside_LUTO_by_year(yr_cal)

    if settings.GBF4_TARGET_ECNES != 'off':
        limits["GBF4_ECNES"] = data.get_GBF4_ECNES_target_inside_LUTO_by_year(yr_cal)

    if settings.GBF8_TARGET != "off":
        limits["GBF8"] = data.get_GBF8_target_inside_LUTO_by_yr(yr_cal)

    if settings.REGIONAL_ADOPTION_CONSTRAINTS != 'off':
        ag_reg_adoption, non_ag_reg_adoption, non_ag_reg_adoption_sum = ag_transition.get_regional_adoption_limits(data, yr_cal)
        limits["ag_regional_adoption"] = ag_reg_adoption
        limits["non_ag_regional_adoption"] = non_ag_reg_adoption
        limits["non_ag_regional_adoption_sum"] = non_ag_reg_adoption_sum

    return limits


# ═══════════════════════════ the renewable cell sets: where solar and wind are kept out ═══════════════════════════

def get_mask_gbf2_solar(data: Data) -> np.ndarray:
    """Cell indices where solar is excluded by the GBF2 mask (empty when renewables or the exclusion are off).

    See docs/FINDINGS.md, 20260518.
    """
    if not any(settings.RENEWABLES_OPTIONS.values()) or not settings.EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS:
        return np.empty(0, dtype=int)
    return np.where(data.RENEWABLE_GBF2_MASK_SOLAR)[0]

def get_mask_gbf2_wind(data: Data) -> np.ndarray:
    """Cell indices where wind is excluded by the GBF2 mask (empty when renewables or the exclusion are off).

    See docs/FINDINGS.md, 20260518.
    """
    if not any(settings.RENEWABLES_OPTIONS.values()) or not settings.EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS:
        return np.empty(0, dtype=int)
    return np.where(data.RENEWABLE_GBF2_MASK_WIND)[0]

def get_mask_mnes_solar(data: Data) -> np.ndarray:
    """Cell indices where solar is excluded by the EPBC MNES mask (empty when renewables or the exclusion are off)."""
    if not any(settings.RENEWABLES_OPTIONS.values()) or not settings.EXCLUDE_RENEWABLES_IN_EPBC_MNES_MASK:
        return np.empty(0, dtype=int)
    return np.where(data.RENEWABLE_MNES_MASK_SOLAR)[0]

def get_mask_mnes_wind(data: Data) -> np.ndarray:
    """Cell indices where wind is excluded by the EPBC MNES mask (empty when renewables or the exclusion are off)."""
    if not any(settings.RENEWABLES_OPTIONS.values()) or not settings.EXCLUDE_RENEWABLES_IN_EPBC_MNES_MASK:
        return np.empty(0, dtype=int)
    return np.where(data.RENEWABLE_MNES_MASK_WIND)[0]


# ═══════════════════════════ get_row_inputs: the row side's input data of one step ═══════════════════════════

def get_row_inputs(data: Data, base_year: int, target_year: int) -> RowInputs:
    """Every coefficient stream and target the row families read, loaded as one ``RowInputs`` — purely
    downstream of the economics modules and ``Data``; the column space is never seen here."""

    target_index = target_year - data.YR_CAL_BASE
    hist_water_yield = () if settings.WATER_CLIMATE_CHANGE_IMPACT == 'on' else (data.WATER_YIELD_HIST_DR, data.WATER_YIELD_HIST_SR)

    # ── the get_* calls, in two waves of threads (settings.LOADING_THREADS): wave 1 reads Data only, wave 2 reads a
    #    wave-1 result (as before, a wave-1 array is cast to float32 before wave 2 reads it) ──
    first = run_in_threads({
        'transition GHG':          lambda: ag_ghg.get_ghg_transition_emissions_from_base_year(data, base_year),
        'ag GHG':                  lambda: ag_ghg.get_ghg_matrices(data, target_index).astype(np.float32),
        'ag water net yield':      lambda: ag_water.get_water_net_yield_matrices(data, target_index, *hist_water_yield).astype(np.float32),
        'ag quantity':             lambda: ag_quantity.get_quantity_matrices(data, target_index).astype(np.float32),
        'ag-mgt GHG':              lambda: ag_ghg.get_agricultural_management_ghg_matrices(data, target_index, separate=True),
        'ag-mgt water':            lambda: ag_water.get_agricultural_management_water_matrices(data, target_index),
        'ag-mgt adoption limits':  lambda: ag_transition.get_agricultural_management_adoption_limits(data, target_index),
        'solar yield':             lambda: ag_quantity.get_quantity_renewable(data, 'Utility Solar PV', target_index).astype(np.float32),
        'wind yield':              lambda: ag_quantity.get_quantity_renewable(data, 'Onshore Wind', target_index).astype(np.float32),
        'existing solar':          lambda: ag_quantity.get_existing_renewable_dvar_fraction(data, 'Utility Solar PV', 99999),
        'existing wind':           lambda: ag_quantity.get_existing_renewable_dvar_fraction(data, 'Onshore Wind', 99999),
        'biodiversity ag':         lambda: ag_biodiversity.get_ag_biodiversity_contribution(data),
        'biodiversity non-ag':     lambda: non_ag_biodiversity.get_non_ag_lu_biodiv_contribution(data),
        'biodiversity ag-mgt':     lambda: ag_biodiversity.get_ag_management_biodiversity_contribution(data, target_year),
        'GBF2 mask area':          lambda: ag_biodiversity.get_GBF2_MASK_area(data),           # each GBF getter owns the setting that turns
        'GBF3 NVIS':               lambda: ag_biodiversity.get_GBF3_NVIS_matrices_vr(data),    # its family off, and returns an empty layer when it is
        'GBF4 SNES':               lambda: ag_biodiversity.get_GBF4_SNES_matrix_sr(data),
        'GBF4 ECNES':              lambda: ag_biodiversity.get_GBF4_ECNES_matrix_sr(data),
        'GBF8':                    lambda: ag_biodiversity.get_GBF8_matrix_sr(data, target_year),
    })
    second = run_in_threads({
        'non-ag GHG':              lambda: non_ag_ghg.get_ghg_matrix(data, first['ag GHG'], separate=True),
        'non-ag water':            lambda: non_ag_water.get_w_net_yield_matrix(data, first['ag water net yield'], target_index, *hist_water_yield).astype(np.float32),
        'non-ag quantity':         lambda: non_ag_quantity.get_quantity_matrix(data, first['ag quantity']).astype(np.float32),
        'ag-mgt quantity':         lambda: ag_quantity.get_agricultural_management_quantity_matrices(data, first['ag quantity'], target_index),
    })

    # ── 1. transition GHG emissions, SOURCE-KEYED over each source's base-year cells: the physical
    #       parallel of the per-arc transition cost, so the emissions of a move are charged against
    #       its own source. The GHG row sums Σ flow_ghg·D; an arc's ``local_r`` indexes this cell axis.
    #       The leaves are the full stock loss of each move; the row takes the step's clearing spread
    #       over the step's years, so each solve year carries one year of it. step_years equals
    #       tools.write_output.get_year_gap(data, target_year) once the year is stored.
    step_years = target_year - base_year
    trans_ghg_ag2ag = {src: (arr / step_years).astype(np.float32) for src, arr in first['transition GHG'].items()}

    # ── 2. the physical streams the policy rows weight: GHG, water net yield, production quantity ──
    ag_g_mrj = first['ag GHG']
    ag_w_mrj = first['ag water net yield']
    ag_q_mrp = first['ag quantity']
    non_ag_g_parts = second['non-ag GHG']
    non_ag_g_rk_ag, non_ag_g_rk_lulucf = (
        np.stack([ag_ghg.side_of_parts(non_ag_g_parts[lu], non_ag_ghg.NON_AG_GHG_SUBTERMS[lu], side)
                  for lu in data.NON_AGRICULTURAL_LANDUSES], axis=1).astype(np.float32)
        for side in ('AG', 'LULUCF')
    )
    non_ag_w_rk = second['non-ag water']
    non_ag_q_crk = second['non-ag quantity']
    ag_man_g_mrj_ag, ag_man_g_mrj_lulucf = (
        {am: get_ghg_side(parts, ag_ghg.AG_MAN_GHG_SUBTERMS[am], side) for am, parts in first['ag-mgt GHG'].items()}
        for side in ('AG', 'LULUCF')
    )
    ag_man_w_mrj = {am: arr.astype(np.float32) for am, arr in first['ag-mgt water'].items()}
    ag_man_q_mrp = {am: arr.astype(np.float32) for am, arr in second['ag-mgt quantity'].items()}
    ag_man_limits = first['ag-mgt adoption limits']

    # ── 3. renewable energy: the yields the state targets are met with, and the capacity already in the ground ──
    #       Existing real-world capacity and LUTO-simulated capacity compete for the same cell space [0, 1]. The
    #       maximum existing fraction (cumulative over ALL data years, hence yr_cal=99999) is locked in advance, so the
    #       ceiling never decreases between periods and simulated + existing never exceeds 1.
    renewable_solar_r = first['solar yield']
    renewable_wind_r = first['wind yield']
    exist_renewable_solar_r = first['existing solar']
    exist_renewable_wind_r = first['existing wind']

    # ── 4. regions: the names the water rows are written for (the state and NRM codes are the region pair on the column support) ──
    water_region_names = data.WATER_REGION_NAMES if settings.WATER_LIMITS != 'off' else {}

    # ── 5. biodiversity: the contribution scales every GBF family shares, then each family's layer and selection ──
    biodiv_contr_ag_j = first['biodiversity ag']
    biodiv_contr_non_ag_k = first['biodiversity non-ag']
    biodiv_contr_ag_man = first['biodiversity ag-mgt']
    GBF2_mask_area_r = first['GBF2 mask area']
    GBF3_NVIS_pre_1750_area_vr = first['GBF3 NVIS']
    GBF4_SNES_pre_1750_area_sr = first['GBF4 SNES']
    GBF4_ECNES_pre_1750_area_sr = first['GBF4 ECNES']
    GBF8_pre_1750_area_sr = first['GBF8']

    # the (region, item) each family constrains — a Data attribute that only exists while the family is on
    GBF3_NVIS_region_group    = data.BIO_GBF3_NVIS_SEL  if settings.GBF3_NVIS_TARGET  != 'off' else {}
    GBF4_SNES_region_species  = data.BIO_GBF4_SNES_SEL  if settings.GBF4_TARGET_SNES  != 'off' else []
    GBF4_ECNES_region_species = data.BIO_GBF4_ECNES_SEL if settings.GBF4_TARGET_ECNES != 'off' else []
    GBF8_region_species       = data.BIO_GBF8_SEL       if settings.GBF8_TARGET       != 'off' else []

    # ── 6. the year's targets, and the off-land emissions the GHG cap must leave room for ──
    limits = get_limits(data, target_year)
    offland_ghg = (
        float(data.OFF_LAND_GHG_EMISSION_C.sel(year=target_year))         # raw tCO2e (row-rescaled in the solver)
        if settings.GHG_EMISSIONS_LIMITS != 'off'
        else 0.0
    )
    offland_emission = data.OFF_LAND_GHG_EMISSION.sel(year=target_year)
    offland_ghg_energy = (
        float(offland_emission.isel(emission=~np.isin(offland_emission['Emission Type'].values, settings.OFFLAND_GHG_SCOPE_1)).sum())
        if settings.GHG_EMISSIONS_LIMITS != 'off'
        else 0.0
    )
    # under the scope-1 filter the energy CO2 is reported on no row (ag_ghg.subterm_row), so it is not on the ag row
    offland_ghg_on_ag = offland_ghg - offland_ghg_energy if ag_ghg.subterm_row(ag_ghg.ENERGY) == ag_ghg.REPORTED else offland_ghg

    return RowInputs(
        base_year=base_year,
        target_year=target_year,
        landmans=data.LANDMANS,
        nlms=data.NLMS,
        n_ag_lus=data.N_AG_LUS,
        n_nonag_lus=data.N_NON_AG_LUS,
        ncells=data.NCELLS,
        agman2lu=data.AGMAN2LU,
        am_options=list(data.AGMAN2IDX),
        savanna_eligible_r=np.flatnonzero(data.SAVBURN_ELIGIBLE.values == 1),
        mask_gbf2_solar=get_mask_gbf2_solar(data),
        mask_gbf2_wind=get_mask_gbf2_wind(data),
        mask_mnes_solar=get_mask_mnes_solar(data),
        mask_mnes_wind=get_mask_mnes_wind(data),

        ag_g_mrj=ag_g_mrj,
        ag_w_mrj=ag_w_mrj,
        ag_q_mrp=ag_q_mrp,
        non_ag_g_rk_ag=non_ag_g_rk_ag,
        non_ag_g_rk_lulucf=non_ag_g_rk_lulucf,
        non_ag_w_rk=non_ag_w_rk,
        non_ag_q_crk=non_ag_q_crk,
        ag_man_g_mrj_ag=ag_man_g_mrj_ag,
        ag_man_g_mrj_lulucf=ag_man_g_mrj_lulucf,
        ag_man_g_parts=first['ag-mgt GHG'],
        non_ag_g_parts=non_ag_g_parts,
        ag_man_w_mrj=ag_man_w_mrj,
        ag_man_q_mrp=ag_man_q_mrp,
        ag_man_limits=ag_man_limits,

        renewable_solar_r=renewable_solar_r,
        renewable_wind_r=renewable_wind_r,
        exist_renewable_solar_r=exist_renewable_solar_r,
        exist_renewable_wind_r=exist_renewable_wind_r,

        water_region_names=water_region_names,

        biodiv_contr_ag_j=biodiv_contr_ag_j,
        biodiv_contr_non_ag_k=biodiv_contr_non_ag_k,
        biodiv_contr_ag_man=biodiv_contr_ag_man,

        GBF2_mask_area_r=GBF2_mask_area_r,
        GBF3_NVIS_pre_1750_area_vr=GBF3_NVIS_pre_1750_area_vr,
        GBF3_NVIS_region_group=GBF3_NVIS_region_group,
        GBF4_SNES_pre_1750_area_sr=GBF4_SNES_pre_1750_area_sr,
        GBF4_SNES_region_species=GBF4_SNES_region_species,
        GBF4_ECNES_pre_1750_area_sr=GBF4_ECNES_pre_1750_area_sr,
        GBF4_ECNES_region_species=GBF4_ECNES_region_species,
        GBF8_pre_1750_area_sr=GBF8_pre_1750_area_sr,
        GBF8_region_species=GBF8_region_species,

        commodity_names=data.COMMODITIES,
        offland_ghg=offland_ghg,
        offland_ghg_energy=offland_ghg_energy,
        offland_ghg_on_ag=offland_ghg_on_ag,
        lu2pr_pj=data.LU2PR,
        pr2cm_cp=data.PR2CM,
        limits=limits,
        real_area=data.REAL_AREA.values,
        ag_mask_proportion_r=data.AG_MASK_PROPORTION_R,
        trans_ghg_ag2ag=trans_ghg_ag2ag,
    )


# ═══════════════════════════ EconomicInputs: what the objective is built from ═══════════════════════════
#
# Raw AUD, float32: operating economics per column, and the transition cost of every arc keyed by its
# base-year source. ~300 MB at RES5, and wanted only while row_builder.get_obj turns it into the objective
# coefficient of every column — so it is loaded on its own and dropped, never carried on a RowInputs through the solve.

@dataclass
class EconomicInputs:
    ag_obj_mrj: np.ndarray                                              # operating economics per agricultural (m, r, j)
    non_ag_obj_rk: np.ndarray                                           # operating economics per non-agricultural (r, k)
    ag_man_objs: dict                                                   # {am: operating economics of the option [m, r, j_idx]}
    flow_obj_ag2ag: dict                                                # {(from_m, from_j): ndarray[to_m, local_r, to_j]} — the transition cost, signed for the objective
    flow_obj_ag2nonag: dict                                             # {(from_m, from_j): ndarray[local_r, to_k]} — the same; NaN where the land use has no transition cost
    flow_obj_nonag2ag: dict                                             # {from_k: ndarray[to_m, local_r, to_j]} — the same


def get_economic_mrj(
    ag_c_mrj: np.ndarray,
    ag_r_mrj: np.ndarray,
    non_ag_c_rk: np.ndarray,
    non_ag_r_rk: np.ndarray,
    non_ag_t_rk: np.ndarray,
    ag_man_c_mrj: dict[str, np.ndarray],
    ag_man_r_mrj: dict[str, np.ndarray],
    ag_man_t_mrj: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Operating economics per ag (m, r, j), non-ag (r, k) and ag-management option: revenue - production cost
    under maxprofit, production cost under mincost. The land-use transition cost is not here — it is charged per
    arc (``flow_obj_*``, signed for the objective); the two non-flow terms that are, are ``non_ag_t_rk`` and the ag-management adoption cost."""
    print('Getting base year economic matrix...', flush=True)

    if settings.OBJECTIVE == "maxprofit":
        # Pre-calculate profit (revenue minus cost) for each land use
        ag_obj_mrj = ag_r_mrj - ag_c_mrj
        non_ag_obj_rk = non_ag_r_rk - (non_ag_c_rk + non_ag_t_rk)

        # Get effects of alternative agr. management options (stored in a dict)
        ag_man_objs = {
            am: ag_man_r_mrj[am] - (ag_man_c_mrj[am] + ag_man_t_mrj[am])
            for am in settings.AG_MANAGEMENTS_TO_LAND_USES
        }

    elif settings.OBJECTIVE == "mincost":
        # Pre-calculate sum of production costs (land-use transition cost enters per arc, via flow_obj_*)
        ag_obj_mrj = ag_c_mrj
        non_ag_obj_rk = non_ag_c_rk + non_ag_t_rk

        # Store calculations for each agricultural management option in a dict
        ag_man_objs = {
            am: (ag_man_c_mrj[am] + ag_man_t_mrj[am])
            for am in settings.AG_MANAGEMENTS_TO_LAND_USES
        }

    else:
        raise ValueError("Unknown objective!")

    ag_obj_mrj = np.nan_to_num(ag_obj_mrj)
    non_ag_obj_rk = np.nan_to_num(non_ag_obj_rk)
    ag_man_objs = {am: np.nan_to_num(arr) for am, arr in ag_man_objs.items()}

    return ag_obj_mrj, non_ag_obj_rk, ag_man_objs


def get_economics(data: Data, base_year: int, target_year: int) -> EconomicInputs:
    """Cost, revenue and the per-arc transition cost of one step, as one ``EconomicInputs``."""

    target_index = target_year - data.YR_CAL_BASE

    # ── the get_* calls, in two waves of threads (settings.LOADING_THREADS): wave 1 reads Data only, wave 2 reads a
    #    wave-1 result (as before, a wave-1 array is cast to float32 before wave 2 reads it) ──
    first = run_in_threads({
        'ag cost':                 lambda: ag_cost.get_cost_matrices(data, target_index).astype(np.float32),
        'ag revenue':              lambda: ag_revenue.get_rev_matrices(data, target_index).astype(np.float32),
        # nonag→nonag transition cost. Currently a ZERO matrix — non-ag LUs are not allowed to transition to other
        # non-ag LUs. Kept as an explicit hook so the objective wiring is ready if they are ever priced.
        'non-ag transition cost':  lambda: non_ag_transition.get_nonag2nonag_transition_matrix(data),
        'ag-mgt transition cost':  lambda: ag_transition.get_agricultural_management_transition_matrices(data, target_index),
        'ag2ag transition cost':   lambda: {(from_m, from_j): ag_transition.get_transition_matrices_ag2ag(data, target_index, from_m, from_j, cell_idx).astype(np.float32)
                                            for (from_m, from_j), cell_idx in ag_transition.get_base_dvar_mj_cell_map(data, base_year).items()},
        'ag2nonag transition cost': lambda: non_ag_transition.get_transition_matrix_ag2nonag(data, base_year, target_year),
        'nonag2ag transition cost': lambda: non_ag_transition.get_transition_matrix_nonag2ag(data, base_year, target_year),
    })
    second = run_in_threads({
        'non-ag cost':             lambda: non_ag_cost.get_cost_matrix(data, first['ag cost'], target_year).astype(np.float32),
        'non-ag revenue':          lambda: non_ag_revenue.get_rev_matrix(data, target_year, first['ag revenue']).astype(np.float32),
        'ag-mgt cost':             lambda: ag_cost.get_agricultural_management_cost_matrices(data, first['ag cost'], target_year),
        'ag-mgt revenue':          lambda: ag_revenue.get_agricultural_management_revenue_matrices(data, first['ag revenue'], target_index),
    })
    ag_c_mrj, ag_r_mrj = first['ag cost'], first['ag revenue']
    non_ag_c_rk, non_ag_r_rk = second['non-ag cost'], second['non-ag revenue']
    non_ag_t_rk = first['non-ag transition cost']
    ag_man_c_mrj, ag_man_r_mrj = second['ag-mgt cost'], second['ag-mgt revenue']
    ag_man_t_mrj = first['ag-mgt transition cost']

    # operating economics only — revenue - production cost; the land-use transition cost is charged per arc
    ag_obj_mrj, non_ag_obj_rk, ag_man_objs = get_economic_mrj(
        ag_c_mrj, ag_r_mrj, non_ag_c_rk, non_ag_r_rk, non_ag_t_rk, ag_man_c_mrj, ag_man_r_mrj, ag_man_t_mrj)
    ag_obj_mrj = ag_obj_mrj.astype(np.float32)
    non_ag_obj_rk = non_ag_obj_rk.astype(np.float32)
    ag_man_objs = {am: arr.astype(np.float32) for am, arr in ag_man_objs.items()}

    # ── the per-arc transition cost, SOURCE-KEYED over each source's base-year cells ──
    # Keyed by the base-year source ("(from_m, from_j)" for ag, "k" for non-ag); the column space carries
    # a matching arc per (source, cell, target) and the objective charges Σ flow_cost·D. An arc's
    # ``local_r`` indexes the cell axis of its own source's array.

    # ag→ag: dict[(from_m, from_j)] → ndarray(NLMS, ncells_src, N_AG_LUS)
    flow_cost_ag2ag = first['ag2ag transition cost']

    # ag→nonag: the dispatcher gives dict[lu_name → dict[(from_m, from_j) → ndarray(ncells_src)]]; laid out per source
    # as ONE (local_r, to_k) array — the layout of the source's ag2nonag arc mask — NaN where a land use has no cost
    cost_by_src = {}
    for lu_name, per_src in first['ag2nonag transition cost'].items():
        k = data.NON_AGRICULTURAL_LANDUSES.index(lu_name)
        for src, arr in per_src.items():
            cost_by_src.setdefault(src, {})[k] = arr.astype(np.float32)
    flow_cost_ag2nonag = {}
    for src, by_k in cost_by_src.items():
        cost_rk = np.full((next(iter(by_k.values())).size, data.N_NON_AG_LUS), np.nan, dtype=np.float32)
        for k, arr in by_k.items():
            cost_rk[:, k] = arr
        flow_cost_ag2nonag[src] = cost_rk

    # nonag→ag: the dispatcher gives dict[lu_name → dict[k]]; take the diagonal (cells in non-ag
    # land use k pay only k's own nonag→ag cost).
    flow_cost_nonag2ag = {}
    for lu_name, per_k in first['nonag2ag transition cost'].items():
        k = data.NON_AGRICULTURAL_LANDUSES.index(lu_name)
        if k in per_k:
            flow_cost_nonag2ag[k] = per_k[k].astype(np.float32)

    # ── the transition cost signed for the objective, as get_economic_mrj signs the operating terms ──
    # maxprofit: a cost lowers the profit (-cost); mincost: a cost is added to the cost minimised (+cost)
    sign = np.float32(-1.0 if settings.OBJECTIVE == "maxprofit" else 1.0)
    return EconomicInputs(
        ag_obj_mrj=ag_obj_mrj,
        non_ag_obj_rk=non_ag_obj_rk,
        ag_man_objs=ag_man_objs,
        flow_obj_ag2ag={src: sign * cost for src, cost in flow_cost_ag2ag.items()},
        flow_obj_ag2nonag={src: sign * cost for src, cost in flow_cost_ag2nonag.items()},
        flow_obj_nonag2ag={src: sign * cost for src, cost in flow_cost_nonag2ag.items()},
    )

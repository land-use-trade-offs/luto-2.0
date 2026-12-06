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
import pandas as pd
import xarray as xr

from dataclasses import dataclass
from scipy import sparse

import luto.settings as settings
import luto.tools as tools
import luto.economics.agricultural.transitions as ag_transition
import luto.economics.non_agricultural.transitions as non_ag_transition

from luto.data import Data
from luto.solvers.row_inputs import get_mask_gbf2_solar, get_mask_gbf2_wind

# ═══════════════════════════ get_cols: the column space of one step ═══════════════════════════

@dataclass
class ColSupport:
    valid_ag_mrj: np.ndarray      # (lm, cell, lu) bool: the ag entries that have a column
    valid_nonag_rk: np.ndarray    # (cell, nonag_lu) bool: the non-ag entries that have a column
    valid_ag2ag: dict             # {source: bool (to_m, local_r, to_j)}: the ag→ag arcs a source has a column for — the shape of its solved deltas
    valid_ag2nonag: dict          # {source: bool (local_r, to_k)}: the ag→non-ag arcs a source has a column for
    valid_nonag2ag: dict          # {source: bool (to_m, local_r, to_j)}: the non-ag→ag arcs a source has a column for
    region2cell: xr.Dataset       # the region of every cell, one variable per layer: a region's cells are region2cell[layer].values == region
    # the three below are read by get_rows only; simulation frees them before the solve
    cell2col: sparse.csr_matrix   # (cell x col), 1 where a variable (ag/nonag/am/ag2ag/ag2nonag/nonag2ag) sits in the cell: for each cell, the variables in it
    ag_mrj2col: np.ndarray        # (lm, cell, lu) int32: for each ag position, the column index of its variable, -1 where it has none (no arcs, no am)
    nonag_rk2col: np.ndarray      # (cell, nonag_lu) int32: for each non-ag position, the column index of its variable, -1 where it has none


def get_cols(data: Data, base_year: int) -> tuple[xr.Dataset, ColSupport]:

    # ── 1. the cell index for each (from_m, from_j) for ag, or (from_k) for non-ag ──
    """
    Each source, (from_m, from_j) for ag or (from_k) for non-ag, maps to the global indices of the cells that hold it in the base year.
    These indices are used to scatter the transition variables back onto the cells.
    E.g., if Dry-Apples exists only in cells [1000, 11001, 25302], its ag2ag arcs need to be created for these three cells only,
    so no full-size (water x NCELLS x LUs) array is needed to represent the arcs of a source.
    """
    trans_source_ag         = ag_transition.get_base_dvar_mj_cell_map(data, base_year)          # (from_m, from_j): global cell indices
    trans_source_nonag      = non_ag_transition.get_base_nonag_dvar_k_cell_map(data, base_year) # from_k: global cell indices

    # ── 2. the upper and lower bounds of each target: (to_m, to_j) for ag, or (to_k) for non-ag ──
    """
    These mrj/rk arrays are full-size (water x NCELLS x LUs for ag and ag-mgt, NCELLS x LUs for non-ag).
    They give how much of a cell each target may hold, summed over every source that can reach it.
    E.g., if a cell holds 0.6 Dry-Beef and 0.4 Dry-Sheep, and both can move to Dry-Apples, the ub of Dry-Apples in that cell is 1.0.
    """
    trans_ub_ag_mrj         = get_trans_ub_ag_mrj(data, base_year)                              # upper bound of every ag target (ag2ag + nonag2ag), raised to the base; ag has no lower bound
    trans_ub_nonag_rk       = get_trans_ub_nonag_rk(data, base_year)                            # upper bound of every non-ag target, raised to the base
    trans_lb_nonag_rk       = get_trans_lb_nonag_rk(data, base_year)                            # lower bound of every non-ag target: irreversible non-ag land uses lock in their base-year holding
    trans_lb_ag_man_mrj     = ag_transition.get_trans_lb_ag_man(data, base_year)   # lower bound of every ag-mgt entry: non-reversible options lock in last step's adoption

    # A lock-in within the tolerance of its upper bound IS the upper bound. A cell full of an irreversible non-ag land
    # use has ub = its base and lb = the base floor-truncated (get_non_ag_lb_matrices): a slot narrower than the
    # feasibility tolerance, so the column is fixed in effect but not in form, and no presolve removes it. 78,554 such
    # columns made cuOpt's barrier 5 times slower by 2046 (3,117 -> 611 iterations with them fixed; FINDINGS 20261126).
    near_fixed = (trans_lb_nonag_rk > 0) & (trans_ub_nonag_rk - trans_lb_nonag_rk < settings.FEASIBILITY_TOLERANCE)
    trans_lb_nonag_rk       = np.where(near_fixed, trans_ub_nonag_rk, trans_lb_nonag_rk)
    print(f'└── NonAg lb within {settings.FEASIBILITY_TOLERANCE:g} of its ub set to the ub: {int(near_fixed.sum()):,} entries', flush=True)

    # ── 3. clamp base dvars to avoid errors during presolve ──
    """
    A base-year dvar can fall outside [lb, ub] by a solver tolerance, which presolve does not accept.
    So the base dvars are compared with their bounds, clamped to [lb, ub], and the clipping is logged.
    """
    dvar_base_ag_mrj        = tools.clamp_dvar_bound(data.ag_dvars[base_year], 0.0, trans_ub_ag_mrj, 'Ag base clipped to [0,ub]')
    dvar_base_nonag_rk      = tools.clamp_dvar_bound(data.non_ag_dvars[base_year], trans_lb_nonag_rk, trans_ub_nonag_rk, 'NonAg base clipped to [lb,ub]')

    # ── 4. feasibility: an entry gets a column exactly where its upper bound is above zero ──
    """
    An entry is feasible, and gets a column, wherever its ub is greater than zero.
    The masks are full-size, like the bounds (water x NCELLS x LUs for ag, NCELLS x LUs for non-ag), and are False where there is no column.
    """
    feasible_ag_mrj         = trans_ub_ag_mrj > 0                                               # which ag (m, j) a cell may hold: reachable from a source here, or already held (the ub is raised to the base)
    feasible_nonag_rk       = trans_ub_nonag_rk > 0                                             # which non-ag k a cell may hold (a disabled land use none: its ub is 0)

    # ── 5. the arcs: each source's own upper bound, above zero, on its own cells ──
    """
    Staying in the same (m, j) is not a transition, so a source's ag2ag arc onto itself is dropped.
    These masks are not full-size (water x NCELLS x LUs): each covers only the cells that hold its source in the base year (local_r).
    """
    valid_ag2ag             = get_arc_ag2ag_src(data, base_year, trans_source_ag)               # {source: bool (to_m, local_r, to_j)}
    valid_nonag2ag          = get_arc_nonag2ag_src(data, base_year, trans_source_nonag)         # {source: bool (to_m, local_r, to_j)}
    valid_ag2nonag          = get_arc_ag2nonag_src(data, trans_source_ag, trans_ub_nonag_rk)    # {source: bool (local_r, to_k)}

    # ── 6. masks: the cells the renewable options get no column in (the row side reads the same cell sets off its inputs) ──
    mask_gbf2_solar         = get_mask_gbf2_solar(data)
    mask_gbf2_wind          = get_mask_gbf2_wind(data)

    # ── 7. the blocks and the column space: every block's columns laid back to back in Var.index order, each block enumerated from its mask ──
    """
    The mrj/rk masks are full-size (water x NCELLS x LUs for ag, NCELLS x LUs for non-ag), False where the block has no column.
    Why full-size? All input data comes full-size, so with full-size masks the inputs of each block are a simple extraction.
    Otherwise, complex index references would be needed to map the inputs onto the column space.

    Each "_cols" holds the attribute arrays of its block's columns (from_m, from_j, lb, ub, ...), which are used to create the Gurobi variable vector.
    """
    valid_ag_mrj,   ag_cols      = ag_space(feasible_ag_mrj, trans_ub_ag_mrj, dvar_base_ag_mrj)
    valid_nonag_rk, nonag_cols   = nonag_space(feasible_nonag_rk, trans_lb_nonag_rk, trans_ub_nonag_rk, dvar_base_nonag_rk)
    am_cols                      = am_space(data, feasible_ag_mrj, mask_gbf2_solar, mask_gbf2_wind, trans_lb_ag_man_mrj)

    # an ag source held whole by a non-reversible ag management builds no arcs (its sliver room stalls cuOpt's barrier;
    # FINDINGS 20261205, 'one sliver ag source')
    drop_arcs_of_pinned_sources(valid_ag2ag, valid_ag2nonag, trans_source_ag, am_cols, dvar_base_ag_mrj)

    ag2ag_cols                   = ag2ag_space(valid_ag2ag, trans_source_ag)              # each source carries its own cells: local_r -> the global cell
    ag2nonag_cols                = ag2nonag_space(valid_ag2nonag, trans_source_ag)
    nonag2ag_cols                = nonag2ag_space(valid_nonag2ag, trans_source_nonag)
    
    # ── 8. summarise all columns into an xr.Dataset container. ──
    col_space = column_space(ag_cols, nonag_cols, am_cols, ag2ag_cols, ag2nonag_cols, nonag2ag_cols)   # every column labelled with its block; prints the blocks' sizes

    # ── 9. the support of the SUM families: the region of every cell, and the cell → column incidence ──
    """
    region2cell: for each cell, the region it sits in, one layer per region type (state, nrm, water_region; ibra in
    IBRA mode), None where a cell has none. A column's region is the layer read at its cell. Used by the regional
    rows: water, renewable targets, and the GBF targets set per region.

    cell2col: a 2-D array (cell x col), mapping for each cell which unknown variables are attached to it. This helps
    regional gathering: adding a regional limit, or a species target that only exists in certain cells, is a product
    with it. Used by the GBF families and the renewable ceiling; freed before the solve (GBs at RES1).
    """
    region2cell = cell_regions(data)

    cell2col = sparse.csr_matrix(
        (
            np.ones(col_space.sizes['col'], dtype=np.float32),
            (col_space['cell'].values, np.arange(col_space.sizes['col'], dtype=np.int32))
        ),
        shape=(data.NCELLS, col_space.sizes['col'])
    )

    # ── 10. the support of the JOIN families: the position → column grids ──
    """
    ag_mrj2col (lm, cell, lu) and nonag_rk2col (cell, nonag_lu): for each input position, the column index of its ag /
    non-ag variable, -1 where it has none. 
    
    This helps looking a specific variable up by where it is: the demand rows(a commodity's columns), the ag-mgt link
    (the host of an am column), source cap and node balance (the node an arcleaves or lands on), and the screen. Freed 
    with cell2col before the solve.
    """
    ag           = np.flatnonzero(col_space['block'].values == 'ag')
    ag_mrj2col   = np.full(valid_ag_mrj.shape, -1, dtype=np.int32)
    ag_mrj2col[col_space['m'].values[ag], col_space['cell'].values[ag], col_space['j'].values[ag]] = ag

    nonag        = np.flatnonzero(col_space['block'].values == 'nonag')
    nonag_rk2col = np.full(valid_nonag_rk.shape, -1, dtype=np.int32)
    nonag_rk2col[col_space['cell'].values[nonag], col_space['k'].values[nonag]] = nonag

    # ── 11. every arc's upper bound: its source's base ──
    # The source-cap row (row_builder.get_source_cap_ag / _nonag: Σ out ≤ the source column's base) already bounds every
    # arc by that base, so this changes no feasible point; it only puts the bound on the column instead of leaving it
    # at inf. cuOpt's barrier does not derive it from the row (2046: 611 -> 556-561 iterations; the whole LP with the
    # GHG row in it converged only with the arcs bounded; FINDINGS 20261126).
    block, ub = col_space['block'].values, col_space['ub'].values
    from_ag = np.flatnonzero((block == 'ag2ag') | (block == 'ag2nonag'))
    source = ag_mrj2col[col_space['from_m'].values[from_ag], col_space['cell'].values[from_ag], col_space['from_j'].values[from_ag]]
    assert (source >= 0).all(), 'an arc from an ag source without an ag column'
    ub[from_ag] = col_space['base'].values[source]
    from_nonag = np.flatnonzero(block == 'nonag2ag')
    source = nonag_rk2col[col_space['cell'].values[from_nonag], col_space['from_k'].values[from_nonag]]
    assert (source >= 0).all(), 'an arc from a non-ag source without a non-ag column'
    ub[from_nonag] = col_space['base'].values[source]
    print(f'└── Arc ub set to its source\'s base: {from_ag.size + from_nonag.size:,} arcs', flush=True)

    return col_space, ColSupport(
        valid_ag_mrj=valid_ag_mrj,
        valid_nonag_rk=valid_nonag_rk,
        valid_ag2ag=valid_ag2ag,
        valid_ag2nonag=valid_ag2nonag,
        valid_nonag2ag=valid_nonag2ag,
        region2cell=region2cell,
        cell2col=cell2col,
        ag_mrj2col=ag_mrj2col,
        nonag_rk2col=nonag_rk2col,
    )


# ═══════════════════════════ data: what decides existence, bounds and base (from the base-year state) ═══════════════════════════

# ── transition bounds: the ub / lb of every target entry (TO-view) ──

def get_base_nonag_rk(data: Data, base_year: int) -> np.ndarray:
    """The base-year non-ag holding (cell, nonag_lu): nothing is held in the base year itself, so all zeros there."""
    if base_year == data.YR_CAL_BASE:
        return np.zeros((data.NCELLS, data.N_NON_AG_LUS), dtype=np.float32)
    return data.non_ag_dvars[base_year]

def get_trans_ub_ag_mrj(data: Data, base_year: int) -> np.ndarray:
    """Ag target upper bound: what can reach (lm, lu) from the ag and the non-ag sources together (ag2ag + nonag2ag), capped
    by the cell's eligible share (data.EXCLUDE_FRAC: a cell holds no more of (lm, lu) than its eligible fine cells), then
    raised to the base so a cell can always keep its base land use. The cap is on the total, so it sits here, where the
    two parts are first added. At RESFACTOR 1 the share is 0 or 1 and the cap changes nothing.
    See docs/FINDINGS.md, 20261125 ('eligible-share cap').
    """
    print('Getting agricultural target upper bounds...', flush=True)
    ub = (ag_transition.get_ag2ag_ub(data, base_year) + non_ag_transition.get_nonag2ag_ub(data, base_year))
    ub = np.minimum(ub, data.EXCLUDE_FRAC)
    return tools.clamp_dvar_bound(ub, tools.get_base_held(data.ag_dvars[base_year]), np.inf, 'Ag ub raised to base')

def get_trans_ub_nonag_rk(data: Data, base_year: int) -> np.ndarray:
    """Non-ag target upper bound, raised to the base so a cell can always keep its base land use.

    See docs/FINDINGS.md, 20261030 ('barrier specks'), 20261204 section 10 (fixed columns).
    """
    print('Getting non-agricultural target upper bounds...', flush=True)
    base_nonag_rk = get_base_nonag_rk(data, base_year)
    # the reach is read off the base as held (as the ag ub's is): a share at or below the noise floor is no source,
    # so it must not open a non-ag column (and a node-balance row) of its own
    ub = non_ag_transition.get_non_ag_ub_matrices(
        data,
        base_dvar_nonag_rk=tools.get_base_held(base_nonag_rk),
        base_dvar_ag_mrj=tools.get_base_held(data.ag_dvars[base_year]),
    )
    ub = tools.clamp_dvar_bound(ub, tools.get_base_held(base_nonag_rk), np.inf, 'NonAg ub raised to base')
    # a disabled land use: ub 0, so no column (a fixed column stalls cuOpt's barrier; FINDINGS 20261204 §10); held in the base = error
    disabled = ~np.array([settings.NON_AG_LAND_USES[lu_name] for lu_name in data.NON_AGRICULTURAL_LANDUSES], dtype=bool)
    held = tools.get_base_held(base_nonag_rk)[:, disabled] > 0
    if held.any():
        raise ValueError(f'disabled non-ag land uses held in {base_year}: '
                         f'{[lu for lu, on in zip(np.array(data.NON_AGRICULTURAL_LANDUSES)[disabled], held.any(axis=0)) if on]}')
    ub[:, disabled] = 0
    return ub

def get_trans_lb_nonag_rk(data: Data, base_year: int) -> np.ndarray:
    """Non-ag target lower bound, clamped to [0, base]."""
    print('Getting non-agricultural lower bound matrices...', flush=True)
    base_nonag_rk = get_base_nonag_rk(data, base_year)
    lb = non_ag_transition.get_non_ag_lb_matrices(data, base_year)
    # capped by the base as held (get_base_held, the deadband the ub is read off and raised to): a lock-in can never
    # ask for more than the cell holds, a share at or below the noise floor locks nothing in (its ub is 0), and the
    # cap only ever lowers a lb
    return tools.clamp_dvar_bound(lb, 0.0, tools.get_base_held(base_nonag_rk), 'NonAg lb clamped to [0,base]')

# ── the arcs: each source's own upper bound, above zero, on its own cells ──

def get_arc_ag2ag_src(data: Data, base_year: int, trans_source_ag: dict) -> dict:
    """{(from_m, from_j): bool (to_m, local_r, to_j)} — where ONE ag source's own upper bound is above zero: its base
    share × its T_MAT reach row × EXCLUDE × no-go, its own entry dropped because staying is not a transition;
    ``local_r`` indexes the source's cells in ``trans_source_ag``."""
    print('Getting ag2ag arc upper bounds...', flush=True)
    base_dvar_mrj = data.ag_dvars[base_year]                                              # read once for every source (a sparse store: each read rebuilds it)
    arcs = {}
    for (from_m, from_j), src_cells in trans_source_ag.items():
        ub = ag_transition.get_ag2ag_ub_src(data, base_dvar_mrj, from_m, from_j, src_cells)   # (NLMS, ncells_src, N_AG)
        ub[from_m, :, from_j] = 0                                                         # staying is not a transition
        arcs[(from_m, from_j)] = ub > 0
    return arcs

def get_arc_nonag2ag_src(data: Data, base_year: int, trans_source_nonag: dict) -> dict:
    """{from_k: bool (to_m, local_r, to_j)} — where ONE non-ag source's own upper bound is above zero; ``local_r``
    indexes the source's cells in ``trans_source_nonag``."""
    print('Getting nonag2ag arc upper bounds...', flush=True)
    base_dvar_rk = data.non_ag_dvars[base_year]                                           # read once for every source (a sparse store: each read rebuilds it)
    return {
        from_k: non_ag_transition.get_nonag2ag_ub_src(data, base_dvar_rk, from_k, src_cells) > 0   # (NLMS, ncells_k, N_AG)
        for from_k, src_cells in trans_source_nonag.items()
    }

def get_arc_ag2nonag_src(data: Data, trans_source_ag: dict, trans_ub_nonag_rk: np.ndarray) -> dict:
    """{(from_m, from_j): bool (local_r, to_k)} — where the non-ag target upper bound survives an ag source's own
    T_MAT reach row on its cells; ``local_r`` indexes the source's cells in ``trans_source_ag``."""
    print('Getting ag2nonag arc upper bounds...', flush=True)
    reach_jk = ~np.isnan(data.T_MAT.sel(from_lu=data.AGRICULTURAL_LANDUSES, to_lu=data.NON_AGRICULTURAL_LANDUSES).values)   # (from_j, to_k): finite = the transition is allowed
    return {
        (from_m, from_j): (trans_ub_nonag_rk[src_cells, :] * reach_jk[from_j][None, :]) > 0   # (ncells_src, N_NONAG)
        for (from_m, from_j), src_cells in trans_source_ag.items()
    }

# ═══════════════════════════ the column blocks: every builder returns its block's COLUMNS as a field dict (column_space lays them back to back) ═══════════════════════════

def ag_space(feasible_ag_mrj: np.ndarray, trans_ub_ag_mrj: np.ndarray, dvar_base_ag_mrj: np.ndarray) -> tuple[np.ndarray, dict]:
    """The ag columns: the mask (lm, cell, lu) the block is enumerated from — the layout of every ag input, so ``x_mrj[mask]`` is the block's vector — and the block's columns — its (lm, lu), cell, ub and base; lb = 0 — in (lm, cell, lu) order."""
    valid = feasible_ag_mrj

    # the column (gp.Var) view: where the ag exists, in the inputs' own order
    m, r, j = np.nonzero(valid)                                                  # the block's columns: mask order = column order
    cols = dict(
        m=m,
        j=j,
        cell=r,
        ub=trans_ub_ag_mrj[m, r, j],                                               # attribute: the transition upper bound (lb = 0 by default in gurobi)
        base=dvar_base_ag_mrj[m, r, j]                                             # attribute: the node-balance constant (X = base + flow-in - flow-out)
    )
    return valid, cols


def nonag_space(feasible_nonag_rk: np.ndarray, trans_lb_nonag_rk: np.ndarray, trans_ub_nonag_rk: np.ndarray, dvar_base_nonag_rk: np.ndarray) -> tuple[np.ndarray, dict]:
    """The non-ag columns: the mask (cell, nonag_lu) the block is enumerated from — the layout of every non-ag input, so ``x_rk[mask]`` is the block's vector — and the block's columns — its land use, cell, lb, ub and base — in (cell, lu) order."""
    valid = feasible_nonag_rk

    # the column (gp.Var) view: where the non-ag land use is feasible, in the inputs' own order (a disabled land use is
    # never feasible: its ub is 0, get_trans_ub_nonag_rk)
    r, k = np.nonzero(valid)                                                     # the block's columns: mask order = column order
    cols = dict(
        k=k,
        cell=r,
        lb=trans_lb_nonag_rk[r, k],                                                # attribute: the transition lower bound
        ub=trans_ub_nonag_rk[r, k],                                                # attribute: the transition upper bound
        base=dvar_base_nonag_rk[r, k]                                              # attribute: the node-balance constant (X = base + flow-in - flow-out)
    )
    return valid, cols


def am_space(data: Data, feasible_ag_mrj: np.ndarray, mask_gbf2_solar: np.ndarray, mask_gbf2_wind: np.ndarray, trans_lb_ag_man_mrj: dict) -> dict:
    """The ag-management columns — its slot, option, land use, the ag (lm, lu) it sits on, cell, lb and ub (1, or the base-year adoption when adoption above the base is off) — in (slot = (am, lu), lm, cell) order."""
    slots = [(am, lu_code) for am, lu_codes in data.AGMAN2LU.items() for lu_code in lu_codes]   # the (option, land use) slots, in slot order

    valid = np.zeros((len(slots), data.NLMS, data.NCELLS), dtype=bool)
    lb_smr = np.zeros((len(slots), data.NLMS, data.NCELLS), dtype=np.float32)
    ub_smr = np.ones((len(slots), data.NLMS, data.NCELLS), dtype=np.float32)
    savanna_mask = data.SAVBURN_ELIGIBLE.values == 1                                          # cells eligible for savanna burning
    # no adoption above the base year (calibration and gate runs): every option at most at its base-year adoption,
    # clamped and truncated as the lock-in floor is
    base_am = (None if settings.AG_MANAGEMENT_ADOPTION_ABOVE_BASE
               else ag_transition.get_trans_lb_ag_man(data, data.YR_CAL_BASE))

    for slot, (am, j) in enumerate(slots):
        slot_valid = feasible_ag_mrj[:, :, j].copy()                                 # (lm, cell): where the ag column exists
        # exclude cells for renewable options
        if am in settings.RENEWABLES_OPTIONS:
            excluded_cells = mask_gbf2_solar if am == "Utility Solar PV" else mask_gbf2_wind
            slot_valid[:, excluded_cells] = False
        # exclude cells for savanna burning
        elif am == "Savanna Burning":
            slot_valid[0] &= savanna_mask                                            # dry only
        # set lower bounds for non-reversible options
        if not settings.AG_MANAGEMENTS_REVERSIBLE[am]:
            lb_smr[slot] = trans_lb_ag_man_mrj[am][:, :, j]                            # (lm, cell) of land use j
        # registered HIR projects take room from new HIR (settings.HIR_EXISTING_PROJECTS): on a cell with project area,
        # at most the land use's base-year share less the share under projects
        if settings.HIR_EXISTING_PROJECTS and am in data.HIR_EXISTING_SHARE:
            existing = data.HIR_EXISTING_SHARE[am]                                    # (lm, cell)
            ub_smr[slot] = np.where(existing > 0, np.maximum(data.AG_L_MRJ[:, :, j] - existing, 0), ub_smr[slot])
        # with the credit register's regrowth rate, a rate of 0 is a region with no estimate: no HIR there
        if settings.HIR_REGROWTH_FROM_CREDIT_REGISTER and am in ('HIR - Beef', 'HIR - Sheep'):
            ub_smr[slot][:, data.HIR_REGROWTH_T_CO2E_HA_PER_YR == 0] = 0
        if base_am is not None:
            ub_smr[slot] = base_am[am][:, :, j]
            lb_smr[slot] = np.minimum(lb_smr[slot], ub_smr[slot])                     # never above the ub
        # a column where the host exists and the ub is above 0 (a fixed column stalls cuOpt's barrier; FINDINGS 20261204 §10)
        closed = slot_valid & (ub_smr[slot] <= 0)
        if (lb_smr[slot][closed] > 0).any():
            raise ValueError(f'{am} on land use {j}: {int((lb_smr[slot][closed] > 0).sum()):,} entries lock in adoption '
                             f'(lb > 0) where the ub is 0')
        valid[slot] = slot_valid & ~closed

    j_of_slot      = np.array([j for _, j in slots], dtype=np.int32)                   # the land-use code of each (am, lu) slot
    am_idx_of_slot = np.array([data.AGMAN2IDX[option] for option, lu_codes in data.AGMAN2LU.items() for _ in lu_codes], dtype=np.int32)  # the slot's option, as its fixed index (its position in settings.AG_MANAGEMENTS)
    j_idx_of_slot  = np.array([position for lu_codes in data.AGMAN2LU.values() for position in range(len(lu_codes))], dtype=np.int32)   # the land use's position within its option: the last axis of the per-option effect arrays [m, r, j_idx]

    # the column (gp.Var) view: where the ag-mgt slot exists; nothing reads an am column by grid position
    slot, m, r = np.nonzero(valid)                                                   # the block's columns: mask order = column order
    return dict(
        slot=slot,
        am_idx=am_idx_of_slot[slot],
        j_idx=j_idx_of_slot[slot],
        m=m,
        j=j_of_slot[slot],
        cell=r,
        lb=lb_smr[slot, m, r],                                                         # attribute: the base-year adoption for non-reversible options, else 0
        ub=ub_smr[slot, m, r],                                                         # 1, or the base-year adoption when settings.AG_MANAGEMENT_ADOPTION_ABOVE_BASE is False
    )


def drop_arcs_of_pinned_sources(valid_ag2ag: dict, valid_ag2nonag: dict, trans_source_ag: dict, am_cols: dict, dvar_base_ag_mrj: np.ndarray) -> None:
    """Switch off, in place, the arcs out of every ag source whose largest am lb is within ``FEASIBILITY_TOLERANCE * 10``
    of its base (FINDINGS 20261205, 'one sliver ag source', section 4)."""
    locked_ag_mrj = np.zeros_like(dvar_base_ag_mrj)                                    # (lm, cell, lu): the share of each ag entry its am columns lock in
    np.maximum.at(locked_ag_mrj, (am_cols['m'], am_cols['cell'], am_cols['j']), am_cols['lb'])
    pinned_ag_mrj = (locked_ag_mrj > 0) & (dvar_base_ag_mrj - locked_ag_mrj < settings.FEASIBILITY_TOLERANCE * 10)

    sources, arcs = 0, 0
    for (from_m, from_j), src_cells in trans_source_ag.items():
        pinned = pinned_ag_mrj[from_m, src_cells, from_j]                             # the source's cells where it is held whole
        to_ag, to_nonag = valid_ag2ag[(from_m, from_j)], valid_ag2nonag[(from_m, from_j)]
        sources += int((to_ag[:, pinned, :].any(axis=(0, 2)) | to_nonag[pinned, :].any(axis=1)).sum())
        arcs += int(to_ag[:, pinned, :].sum()) + int(to_nonag[pinned, :].sum())
        to_ag[:, pinned, :] = False
        to_nonag[pinned, :] = False
    print(f'└── Ag sources held whole by an ag-management lower bound: {sources:,} sources, {arcs:,} arcs not built', flush=True)


def ag2ag_space(valid_ag2ag: dict, trans_source_ag: dict) -> dict:
    """The ag → ag arc columns: one per (from_m, from_j) → (to_m, to_j) arc at a cell, sorted by source in source-map order."""
    print('Building the ag2ag arc block...', flush=True)
    arc_chunks = []                                            # one chunk of arcs per source
    for (from_m, from_j), valid in valid_ag2ag.items():
        to_m, local_r, to_j = np.nonzero(valid)            # the source's run: mask order = column order
        cell = trans_source_ag[(from_m, from_j)][local_r]    # index of the cell in the global cell list
        arc_chunks.append(np.column_stack([
            np.full(cell.size, from_m),
            np.full(cell.size, from_j),
            to_m,
            to_j,
            local_r,
            cell
        ]))

    arcs = np.concatenate(arc_chunks).astype(np.int32) if arc_chunks else np.empty((0, 6), dtype=np.int32)   # one arc per row; the fields are its columns

    # the column (gp.Var) view: one arc per positive upper bound; no row view, nothing looks an arc up by its coordinates
    cols = dict(
        from_m =arcs[:, 0],
        from_j =arcs[:, 1],
        m      =arcs[:, 2],                                  # the ag (lm, lu) the arc lands on
        j      =arcs[:, 3],
        local_r=arcs[:, 4],                                  # the arc's cell in its SOURCE's frame: the per-source cost / GHG arrays are only ncells_src tall, and solve() scatters the arc's value back at [to_m, local_r, to_j]
        cell   =arcs[:, 5],                                  # the same cell in the global frame, which the demand / GHG / water / biodiversity rows weight by
        ub     =np.inf
    )
    return cols


def ag2nonag_space(valid_ag2nonag: dict, trans_source_ag: dict) -> dict:
    """The ag → non-ag arc columns: one per (from_m, from_j) → to_k arc at a cell, sorted by source in source-map order."""
    print('Building the ag2nonag arc block...', flush=True)
    arc_chunks = []                                            # one chunk of arcs per source
    for (from_m, from_j), valid in valid_ag2nonag.items():
        local_r, to_k = np.nonzero(valid)                  # the source's run: mask order = column order
        cell = trans_source_ag[(from_m, from_j)][local_r]    # index of the cell in the global cell list
        arc_chunks.append(np.column_stack([
            np.full(cell.size, from_m),
            np.full(cell.size, from_j),
            to_k,
            local_r,
            cell
        ]))

    arcs = np.concatenate(arc_chunks).astype(np.int32) if arc_chunks else np.empty((0, 5), dtype=np.int32)   # one arc per row; the fields are its columns

    # the column (gp.Var) view: one arc per positive upper bound; no row view, nothing looks an arc up by its coordinates
    cols = dict(
        from_m =arcs[:, 0],
        from_j =arcs[:, 1],
        k      =arcs[:, 2],                                  # the non-ag land use the arc lands on
        local_r=arcs[:, 3],                                  # the arc's cell in its SOURCE's frame: the per-source cost arrays are only ncells_src tall, and solve() scatters the arc's value back at [local_r, to_k]
        cell   =arcs[:, 4],                                  # the same cell in the global frame, which the demand / GHG / water / biodiversity rows weight by
        ub     =np.inf
    )
    return cols


def nonag2ag_space(valid_nonag2ag: dict, trans_source_nonag: dict) -> dict:
    """The non-ag → ag arc columns: one per from_k → (to_m, to_j) arc at a cell, sorted by source in source-map order."""
    print('Building the nonag2ag arc block...', flush=True)
    arc_chunks = []                                            # one chunk of arcs per source
    for from_k, valid in valid_nonag2ag.items():
        to_m, local_r, to_j = np.nonzero(valid)            # the source's run: mask order = column order
        cell = trans_source_nonag[from_k][local_r]           # index of the cell in the global cell list
        arc_chunks.append(np.column_stack([
            np.full(cell.size, from_k),
            to_m,
            to_j,
            local_r,
            cell
        ]))

    arcs = np.concatenate(arc_chunks).astype(np.int32) if arc_chunks else np.empty((0, 5), dtype=np.int32)   # one arc per row; the fields are its columns

    # the column (gp.Var) view: one arc per positive upper bound; no row view, nothing looks an arc up by its coordinates
    cols = dict(
        from_k =arcs[:, 0],
        m      =arcs[:, 1],                                  # the ag (lm, lu) the arc lands on
        j      =arcs[:, 2],
        local_r=arcs[:, 3],                                  # the arc's cell in its SOURCE's frame: the per-source cost arrays are only ncells_k tall, and solve() scatters the arc's value back at [to_m, local_r, to_j]
        cell   =arcs[:, 4],                                  # the same cell in the global frame, which the demand / GHG / water / biodiversity rows weight by
        ub     =np.inf
    )
    return cols


def column_space(ag_cols: dict, nonag_cols: dict, am_cols: dict, ag2ag_cols: dict, ag2nonag_cols: dict, nonag2ag_cols: dict) -> xr.Dataset:
    """The whole space as ONE long table on (col = Var.index): the blocks' columns back to back in the order of the arguments, each column labelled with its ``block`` and carrying its fields (-1 where n/a), its lb / ub / base."""

    # the blocks, in the table's order: the three a per-cell coefficient accounts over (ag, nonag, am), then the arcs
    # (charged per arc: transition cost in the objective, transition emissions in the GHG row)
    blocks = dict(ag=ag_cols, nonag=nonag_cols, am=am_cols, ag2ag=ag2ag_cols, ag2nonag=ag2nonag_cols, nonag2ag=nonag2ag_cols)
    widths = [cols['cell'].size for cols in blocks.values()]
    print(f"Column space: {sum(widths):,} columns", flush=True)
    sizes = pd.DataFrame({'block': list(blocks), 'columns': widths}).to_markdown(index=False, tablefmt='psql', intfmt=',')
    for line in sizes.split('\n'):
        print(f"│   {line}", flush=True)

    # a field over the whole table: -1 (or the fill) on the blocks that have no such field, e.g. slot / am_idx / j_idx off the am block
    def field(field_name, dtype, fill):
        """One field over the whole table: each block's array for it, or the fill where the block has no such field."""
        per_block = []
        for cols, width in zip(blocks.values(), widths):
            value = cols.get(field_name, fill)                   # the block's own array, or the fill where the field does not apply to it
            value = np.asarray(value, dtype=dtype)               # one dtype for the whole field, whatever each block happened to store
            per_block.append(np.broadcast_to(value, width))      # a scalar stretches to the block's width (the fill, or a constant like ub = 1.0)
        return np.concatenate(per_block)                         # the blocks back to back: one value per column of the table

    return xr.Dataset(
        # the block the column belongs to — ag, nonag, am, ag2ag, ag2nonag, nonag2ag — as fixed-width strings ('<U8'), not
        # Python str objects: xarray hands an object array to pandas, which converts it (13 s at RES1, 100 M columns), and
        # a block mask (cols['block'].values == 'ag') is 2.5 times faster on them (0.36 s at RES1); 3.2 GB against 0.8 GB
        dict(block  =(('col',), np.repeat(np.array(list(blocks)), widths)),
             m      =(('col',), field('m', np.int32, -1)),                                   # the ag (lm, lu) the column lands on: own (ag), host (am), TO fields (ag2ag, nonag2ag)
             j      =(('col',), field('j', np.int32, -1)),
             k      =(('col',), field('k', np.int32, -1)),                                   # the non-ag land use it lands on: own (nonag), TO field (ag2nonag)
             slot   =(('col',), field('slot', np.int32, -1)),                                # the (am, lu) slot of an ag-mgt column ...
             am_idx =(('col',), field('am_idx', np.int32, -1)),                              # ... its option, as its fixed index: its position in settings.AG_MANAGEMENTS (RowInputs.am_options) ...
             j_idx  =(('col',), field('j_idx', np.int32, -1)),                               # ... and its land use's position within the option (the last axis of the per-option effect arrays)
             from_m =(('col',), field('from_m', np.int32, -1)),                              # where an arc comes from
             from_j =(('col',), field('from_j', np.int32, -1)),
             from_k =(('col',), field('from_k', np.int32, -1)),
             local_r=(('col',), field('local_r', np.int32, -1)),                             # ... and the arc's cell in that SOURCE's frame (-1 off the arc blocks: only an arc lives in a source frame), where its cost / GHG coefficients are stored and its solved value is scattered back
             cell   =(('col',), field('cell', np.int32, -1)),                                # the cell in the GLOBAL frame — every column has one, and the demand / GHG / water / biodiversity / renewable rows weight by it
             lb     =(('col',), field('lb', np.float32, 0.0)),                               # the bounds of the column (float32, as every input is; gurobi reads them as doubles)
             ub     =(('col',), field('ub', np.float32, np.inf)),
             base   =(('col',), field('base', np.float32, 0.0))                              # the node-balance constant of an ag / non-ag column
        )
    )


def cell_regions(data: Data) -> xr.Dataset:
    """Every cell labelled with the region it sits in."""
    state_of_code = {code: name for name, code in data.REGION_STATE_NAME2CODE.items()}   # 'Other Territories' has no name: None
    ibra = {}
    if settings.GBF3_NVIS_TARGET != 'off' and settings.GBF3_NVIS_REGION_MODE == 'IBRA_REG':
        ibra_names = np.array([*data.REGION_IBRA_NAMES, None], dtype=object)               # code -1 (no bioregion) reads the last: None
        ibra = dict(ibra=(('cell',), ibra_names[np.asarray(data.REGION_IBRA_CODE)]))
    return xr.Dataset(
        dict(state        =(('cell',), np.array([state_of_code.get(code) for code in data.REGION_STATE_CODE.values.tolist()], dtype=object)),
             nrm          =(('cell',), np.asarray(data.REGION_NRM_NAME, dtype=object)),
             water_region =(('cell',), np.array([data.WATER_REGION_NAMES.get(region_id) for region_id in np.asarray(data.WATER_REGION_ID).tolist()], dtype=object)),
             **ibra),
    )

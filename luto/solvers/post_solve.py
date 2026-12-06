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


"""
The solution in the LUTO format: the raw x over the column table scattered back into the (m, r, j) / (r, k)
cubes and the source-keyed transition deltas, the maps, and the production data the writers read.
"""

import numpy as np
import xarray as xr

from dataclasses import dataclass

import luto.settings as settings
from luto.settings import AG_MANAGEMENTS
from luto.solvers.col_builder import ColSupport
from luto.solvers.row_inputs import RowInputs


@dataclass
class SolverSolution:
    lumap: np.ndarray                               # the land use of every cell (non-ag codes offset by NON_AGRICULTURAL_LU_BASE_CODE)
    lmmap: np.ndarray                               # the land management of every cell (0 = dry, 1 = irr; non-ag cells are dry)
    ammaps: dict[str, np.ndarray]                   # {option: 0/1 per cell} — 1 where the cell's chosen (lm, lu) carries the option at or above AGRICULTURAL_MANAGEMENT_USE_THRESHOLD
    ag_X_mrj: np.ndarray                            # the ag shares, float32 (NLMS, NCELLS, N_AG_LUS), fractional values as solved
    non_ag_X_rk: np.ndarray                         # the non-ag shares, float32 (NCELLS, N_NON_AG_LUS); a disabled land use stays at zero
    ag_man_X_mrj: dict[str, np.ndarray]             # {option: the ag-mgt shares, float32 (NLMS, NCELLS, N_AG_LUS)}
    dvar_D_ag2ag_mrj: dict                          # Solved ag->ag deltas, SOURCE-KEYED: {(from_m, from_j): ndarray(NLMS, ncells_src, N_AG_LUS) [to_m, local_r, to_j]} over the source's cells (get_base_dvar_mj_cell_map)
    dvar_D_ag2nonag_rk: dict                        # Solved ag->nonag deltas, SOURCE-KEYED: {(from_m, from_j): ndarray(ncells_src, N_NON_AG_LUS) [local_r, k]}
    dvar_D_nonag2ag_mrj: dict                       # Solved nonag->ag deltas, SOURCE-KEYED: {from_k: ndarray(NLMS, ncells_k, N_AG_LUS) [to_m, local_r, to_j]} (e.g. reversible Destocked back to ag; cells via get_base_nonag_dvar_k_cell_map)


def post_solve(x: np.ndarray, cols: xr.Dataset, col_support: ColSupport, inputs: RowInputs) -> SolverSolution:
    """The LUTO-format solution of one step from the raw ``x`` (``LutoSolver.solve``): the column table says what every
    entry of x is, the column support which source each arc belongs to. Nothing is read off the model here: Production
    and GHG are computed by ``simulation.store_solution`` from the stored dvars."""
    print("Collecting results...\n", flush=True)
    n_ag_lus    = inputs.n_ag_lus
    n_nonag_lus = inputs.n_nonag_lus
    ncells      = inputs.ncells
    agman2lu    = inputs.agman2lu

    # ── 1. the decision variables: x scattered back through the table's fields (float64 -> float32) ──
    block   = cols['block'].values
    m       = cols['m'].values
    j       = cols['j'].values
    k       = cols['k'].values
    am_idx  = cols['am_idx'].values
    cell    = cols['cell'].values

    X_dry_sol_rj = np.zeros((ncells, n_ag_lus), dtype=np.float32)
    X_irr_sol_rj = np.zeros((ncells, n_ag_lus), dtype=np.float32)
    non_ag_X_sol_rk = np.zeros((ncells, n_nonag_lus), dtype=np.float32)
    am_X_dry_sol_rj = {am: np.zeros((ncells, n_ag_lus), dtype=np.float32) for am in agman2lu}
    am_X_irr_sol_rj = {am: np.zeros((ncells, n_ag_lus), dtype=np.float32) for am in agman2lu}

    # agricultural
    ag = block == 'ag'
    is_dry = m[ag] == 0
    X_dry_sol_rj[cell[ag][is_dry],  j[ag][is_dry]]  = x[ag][is_dry]
    X_irr_sol_rj[cell[ag][~is_dry], j[ag][~is_dry]] = x[ag][~is_dry]

    # non-agricultural (a disabled land use has no column: it stays at zero)
    nonag = block == 'nonag'
    non_ag_X_sol_rk[cell[nonag], k[nonag]] = x[nonag]

    # ag-management. Savanna eligibility is applied to BOTH lm here, while variable creation applied
    # it to dry only: irr savanna vars outside the eligible cells report 0.
    am = block == 'am'
    am_of_col = np.asarray(inputs.am_options, dtype=object)[am_idx[am]]    # the am_idx field's names
    reported = ~((am_of_col == "Savanna Burning") & (m[am] == 1) & ~np.isin(cell[am], inputs.savanna_eligible_r))
    for option in agman2lu:
        dry_cols = reported & (am_of_col == option) & (m[am] == 0)
        irr_cols = reported & (am_of_col == option) & (m[am] == 1)
        am_X_dry_sol_rj[option][cell[am][dry_cols], j[am][dry_cols]] = x[am][dry_cols]
        am_X_irr_sol_rj[option][cell[am][irr_cols], j[am][irr_cols]] = x[am][irr_cols]

    ag_X_mrj = np.stack((X_dry_sol_rj, X_irr_sol_rj))                    # fractional values preserved as-is
    ag_man_X_mrj = {am: np.stack((am_X_dry_sol_rj[am], am_X_irr_sol_rj[am])) for am in agman2lu}
    if settings.SOLUTION_SHARE_FLOOR is not None:
        clear_specks(ag_X_mrj, non_ag_X_sol_rk, ag_man_X_mrj, settings.SOLUTION_SHARE_FLOOR)

    # ── 2. the transition deltas: the gross flows the objective charged, SOURCE-KEYED so reporting can
    #       attribute the true from → to flows. Leaf axes mirror the flow_obj dicts ([to_m, local_r, to_j]
    #       for ag targets, [local_r, k] for non-ag targets); local_r indexes the source's cell list.
    #       Every arc is written at its own fields in its source's array, shaped like the source's arc mask (the column side).
    from_m  = cols['from_m'].values
    from_j  = cols['from_j'].values
    from_k  = cols['from_k'].values
    local_r = cols['local_r'].values
    x_arcs  = x.astype(np.float32)

    dvar_D_ag2ag_mrj = {}      # (from_m, from_j) -> (NLMS, ncells_src, N_AG_LUS)
    arcs = np.flatnonzero(block == 'ag2ag')
    for (src_m, src_j), mask in col_support.valid_ag2ag.items():
        on = arcs[(from_m[arcs] == src_m) & (from_j[arcs] == src_j)]
        deltas = np.zeros(mask.shape, dtype=np.float32)
        deltas[m[on], local_r[on], j[on]] = x_arcs[on]
        dvar_D_ag2ag_mrj[(src_m, src_j)] = deltas

    dvar_D_ag2nonag_rk = {}    # (from_m, from_j) -> (ncells_src, N_NON_AG_LUS)
    arcs = np.flatnonzero(block == 'ag2nonag')
    for (src_m, src_j), mask in col_support.valid_ag2nonag.items():
        on = arcs[(from_m[arcs] == src_m) & (from_j[arcs] == src_j)]
        deltas = np.zeros(mask.shape, dtype=np.float32)
        deltas[local_r[on], k[on]] = x_arcs[on]
        dvar_D_ag2nonag_rk[(src_m, src_j)] = deltas

    dvar_D_nonag2ag_mrj = {}   # from_k -> (NLMS, ncells_k, N_AG_LUS)
    arcs = np.flatnonzero(block == 'nonag2ag')
    for src_k, mask in col_support.valid_nonag2ag.items():
        on = arcs[from_k[arcs] == src_k]
        deltas = np.zeros(mask.shape, dtype=np.float32)
        deltas[m[on], local_r[on], j[on]] = x_arcs[on]
        dvar_D_nonag2ag_mrj[src_k] = deltas

    # ── 3. the maps: land use, land management, ag-management options ──
    non_ag_dominates_r = non_ag_X_sol_rk.max(axis=1) > ag_X_mrj.max(axis=(0, 2))   # used for lumap/lmmap only
    lumap = ag_X_mrj.sum(axis=0).argmax(axis=1).astype("int8")
    lmmap = ag_X_mrj.sum(axis=2).argmax(axis=0).astype("int8")
    lumap[non_ag_dominates_r] = (
        non_ag_X_sol_rk[non_ag_dominates_r, :].argmax(axis=1)
        + settings.NON_AGRICULTURAL_LU_BASE_CODE
    )
    lmmap[non_ag_dominates_r] = 0                                        # all non-agricultural land uses are dryland
    # one map per option (options can stack): 1 where the cell's chosen (lm, lu) carries the option at or
    # above AGRICULTURAL_MANAGEMENT_USE_THRESHOLD; non-ag cells carry no option
    ammaps = {am: np.zeros(ncells, dtype=np.int8) for am in AG_MANAGEMENTS}
    ag_cells = np.flatnonzero(lumap < settings.NON_AGRICULTURAL_LU_BASE_CODE)
    chosen_j = lumap[ag_cells].astype(np.int64)
    chosen_m = lmmap[ag_cells].astype(np.int64)
    for am, lu_codes in agman2lu.items():
        adoption = ag_man_X_mrj[am][chosen_m, ag_cells, chosen_j]
        adopted = (adoption >= settings.AGRICULTURAL_MANAGEMENT_USE_THRESHOLD) & np.isin(chosen_j, lu_codes)
        ammaps[am][ag_cells[adopted]] = 1

    return SolverSolution(
        lumap=lumap,
        lmmap=lmmap,
        ammaps=ammaps,
        ag_X_mrj=ag_X_mrj,
        non_ag_X_rk=non_ag_X_sol_rk,
        ag_man_X_mrj=ag_man_X_mrj,
        dvar_D_ag2ag_mrj=dvar_D_ag2ag_mrj,
        dvar_D_ag2nonag_rk=dvar_D_ag2nonag_rk,
        dvar_D_nonag2ag_mrj=dvar_D_nonag2ag_mrj,
    )


def clear_specks(ag_X_mrj: np.ndarray, non_ag_X_rk: np.ndarray, ag_man_X_mrj: dict, floor: float) -> None:
    """Clear, in place, every ag (m, j) and non-ag k share of a cell at or below `floor` (settings.SOLUTION_SHARE_FLOOR),
    and add the cleared amount to the largest share of the same kind in the cell — ag to ag, non-ag to non-ag; to the
    largest share of the other kind where the cell holds none above the floor — so every cell's total is kept (summed in
    float64). An ag-mgt share is cleared where its host ag share was, and where it is itself at or below the floor.

    Run before the solution is stored, so the next year reads ONE array for everything it builds from the base: the
    sources and their arcs, the node constant `base`, the source caps, the upper bounds raised to the base, the
    non-ag and ag-mgt lower bounds — they agree as they did before. The source-keyed transition deltas are left as solved
    (the flows the objective charged): a cleared share's arcs no longer match its stored share, by at most `floor`.
    See docs/FINDINGS.md, 20261030 ('barrier specks'), 20261124.
    """
    nlms, ncells, n_ag_lus = ag_X_mrj.shape
    ag_rx = ag_X_mrj.transpose(1, 0, 2).reshape(ncells, nlms * n_ag_lus)          # (cell, m·j), a copy
    speck_ag = (ag_rx != 0) & (ag_rx <= floor)
    speck_nonag = (non_ag_X_rk != 0) & (non_ag_X_rk <= floor)
    cleared_ag_r = np.where(speck_ag, ag_rx, 0).sum(axis=1, dtype=np.float64)
    cleared_nonag_r = np.where(speck_nonag, non_ag_X_rk, 0).sum(axis=1, dtype=np.float64)
    ag_rx[speck_ag] = 0
    non_ag_X_rk[speck_nonag] = 0

    # the receiving share of every cell: its largest ag / non-ag share after the clearing
    top_ag_r = ag_rx.argmax(axis=1)
    top_nonag_r = non_ag_X_rk.argmax(axis=1)
    cells = np.arange(ncells)
    has_ag_r = ag_rx[cells, top_ag_r] > floor
    has_nonag_r = non_ag_X_rk[cells, top_nonag_r] > floor
    to_ag_r = np.where(has_ag_r, cleared_ag_r, 0) + np.where(has_nonag_r, 0, cleared_nonag_r)
    to_nonag_r = np.where(has_nonag_r, cleared_nonag_r, 0) + np.where(has_ag_r, 0, cleared_ag_r)
    if (~has_ag_r & ~has_nonag_r & ((cleared_ag_r != 0) | (cleared_nonag_r != 0))).any():
        raise ValueError("clear_specks: a cell holds nothing above SOLUTION_SHARE_FLOOR — the floor is too high")
    ag_rx[cells, top_ag_r] = (ag_rx[cells, top_ag_r].astype(np.float64) + to_ag_r).astype(np.float32)
    non_ag_X_rk[cells, top_nonag_r] = (non_ag_X_rk[cells, top_nonag_r].astype(np.float64) + to_nonag_r).astype(np.float32)
    ag_X_mrj[:] = ag_rx.reshape(ncells, nlms, n_ag_lus).transpose(1, 0, 2)

    am_cleared = 0
    for am_X_mrj in ag_man_X_mrj.values():
        clear = (am_X_mrj != 0) & ((ag_X_mrj == 0) | (am_X_mrj <= floor))
        am_cleared += int(clear.sum())
        am_X_mrj[clear] = 0

    print(f"Cleared shares at or below {floor:g}: {int(speck_ag.sum()):,} ag ({cleared_ag_r.sum():.4g} cell-fractions), "
          f"{int(speck_nonag.sum()):,} non-ag ({cleared_nonag_r.sum():.4g}), {am_cleared:,} ag-mgt; "
          f"{int(((cleared_ag_r != 0) | (cleared_nonag_r != 0)).sum()):,} cells changed\n", flush=True)

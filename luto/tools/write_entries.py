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

"""The non-zero values of a year's solution as ENTRIES, and what the writers do with them.

Most of a solution's shares are zero: a cell holds one or two land uses of the 28, and a handful of management options.
An `Entries` keeps only the non-zero values, one row per value (COO): its position along each named dim, its cell and
its value. The path of a writer's data:

1. Dense -> sparse, once, when the solution is read. The solution in `Data` is dense numpy, mostly zeros
   (`data.ag_dvars[yr]`: (lm, cell, lu)). `ag_shares`, `non_ag_shares`, `am_shares` and `existing_capacity` take
   `np.nonzero` of it: the position of every non-zero value along each dim, which with the values is the Entries.
   Nothing is lost: the dense array can be rebuilt from the entries exactly.
2. Sparse, while computing. A writer scales the entries to what it writes (a share x a coefficient read at the
   entries' cells, e.g. x real_area[cell] for area), then asks for
   - a table: `region_table`, Σ value per (region, dims), with 'ALL' rows, both region levels and AUSTRALIA;
   - per-cell results: `sum_over`, `cell_total`, `dominant` (the mosaics);
   - production: `by_product` (a share once per product its land use makes).
   The zeros are never touched.
3. Sparse -> dense, one layer at a time, when a map is written. `layers` builds each map layer over every cell
   ('ALL' = every label of that dim); the output NetCDFs are dense (cell, layer). The whole output array the dense
   writers built (e.g. ag-management area, (am, lm, cell, lu)) never exists, only its entries and one layer.

Memory and time follow the number of non-zero values, not cells x dims.

Step 1 is itself a detour: the solver's solution is sparse (x over the column table), `post_solve` spreads it into the
dense dvars, and `np.nonzero` gathers it back. Reading the entries from the columns and x directly would skip both
(a later step, not done here).
"""
import numpy as np
import pandas as pd

import luto.economics.agricultural.quantity as ag_quantity

from typing import Iterator, NamedTuple
from luto import settings
from luto import tools
from luto.data import Data


EXISTING_CAPACITY = 'Existing Capacity'      # the lu label of existing renewable capacity in the ag-management outputs

REGION_LEVELS = {                            # the region levels of every table: {level name: the Data attribute naming each cell's region}
    'region_state': 'REGION_STATE_NAME',
    'region_NRM':   'REGION_NRM_NAME',
}


class Entries(NamedTuple):
    """A sparse container of one output array: the array a dense writer builds, e.g. area (lm, cell, lu) or
    ag-management area (am, lm, cell, lu), kept as its non-zero values only (COO: one entry per non-zero value, with
    its position along each dim and its cell). The dense array is never built: tables and map layers are summed
    straight from the entries, so memory and time follow the number of non-zero values, not cells x dims.

    Entry i is the dense array's value at [codes[dim][i] for each dim, cell[i]]; a position not listed is 0, and two
    entries at one position add up (as after `concat`).

    labels: {dim: [label, ...]}, the dims in order
    codes:  {dim: int array}, each entry's position in labels[dim]
    cell:   each entry's cell
    value:  each entry's value (float32)
    """
    labels: dict
    codes: dict
    cell: np.ndarray
    value: np.ndarray


# ── The shares of a year's solution ──────────────────────────────────────────
@tools.cache_last_call
def ag_shares(data: Data, yr_cal: int) -> Entries:
    """Every non-zero agricultural share (lm, lu) of the solution, as stored: no clean-up threshold (a crossover
    solution leaves no dust, and a barrier-only one has it cleared by SOLUTION_SHARE_FLOOR before it is stored)."""
    lm, cell, lu = np.nonzero(data.ag_dvars[yr_cal])                          # ag_dvars: (lm, cell, lu)
    return Entries(
        labels={
            'lm': data.LANDMANS,
            'lu': data.AGRICULTURAL_LANDUSES,
        },
        codes={
            'lm': lm,
            'lu': lu,
        },
        cell=cell,
        value=data.ag_dvars[yr_cal][lm, cell, lu].astype(np.float32),
    )


@tools.cache_last_call
def non_ag_shares(data: Data, yr_cal: int) -> Entries:
    """Every non-zero non-agricultural share (lu) of the solution, as stored (no threshold: see `ag_shares`)."""
    cell, lu = np.nonzero(data.non_ag_dvars[yr_cal])                          # non_ag_dvars: (cell, k)
    return Entries(
        labels={
            'lu': data.NON_AGRICULTURAL_LANDUSES,
        },
        codes={
            'lu': lu,
        },
        cell=cell,
        value=data.non_ag_dvars[yr_cal][cell, lu].astype(np.float32),
    )


@tools.cache_last_call
def am_shares(data: Data, yr_cal: int) -> Entries:
    """Every non-zero ag-management share (am, lm, lu) of the solution, as stored (no threshold: see `ag_shares`).
    An option's dvar holds its own land uses in the order of `data.AG_MAN_LU_DESC[option]`,
    or every ag land use (then its columns are read at those land uses)."""
    parts = [(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))]   # every option off: no entries
    ag_man_dvars = data.ag_man_dvars[yr_cal]                                  # read once: every read of a SparseYears builds the year's dense arrays
    for am_idx, (option, lu_names) in enumerate(data.AG_MAN_LU_DESC.items()):
        lu_codes = np.array([data.DESC2AGLU[lu] for lu in lu_names])
        dvar = ag_man_dvars[option]                                           # (lm, cell, the option's columns)
        if dvar.shape[-1] != len(lu_names):                                   # every ag land use: the option's columns
            dvar = dvar[:, :, lu_codes]
        lm, cell, column = np.nonzero(dvar)
        parts.append((np.full(cell.size, am_idx), lm, cell, lu_codes[column], dvar[lm, cell, column].astype(np.float32)))
    am, lm, cell, lu, value = (np.concatenate(field) for field in zip(*parts))
    return Entries(
        labels={
            'am': data.AG_MAN_DESC,
            'lm': data.LANDMANS,
            'lu': data.AGRICULTURAL_LANDUSES,
        },
        codes={
            'am': am,
            'lm': lm,
            'lu': lu,
        },
        cell=cell,
        value=value,
    )


@tools.cache_last_call
def existing_capacity(data: Data, yr_cal: int) -> Entries:
    """The existing renewable capacity as ag-management shares: each renewable option's existing share of a cell, at
    lu = 'Existing Capacity' and lm = 'dry' (all of it: none at 'irr', so a sum over lm counts it once). Empty when
    renewables are off."""
    am, cell, value = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.float32)]
    for option, enabled in settings.RENEWABLES_OPTIONS.items():
        if not enabled:
            continue
        share = ag_quantity.get_existing_renewable_dvar_fraction(data, option, yr_cal)
        option_cells = np.nonzero(share)[0]
        am.append(np.full(option_cells.size, data.AG_MAN_DESC.index(option)))
        cell.append(option_cells)
        value.append(share[option_cells].astype(np.float32))
    cell = np.concatenate(cell)
    return Entries(
        labels={
            'am': data.AG_MAN_DESC,
            'lm': data.LANDMANS,
            'lu': [EXISTING_CAPACITY],
        },
        codes={
            'am': np.concatenate(am),
            'lm': np.full(cell.size, data.LANDMANS.index('dry')),            # all of it 'dry'
            'lu': np.zeros(cell.size, np.int64),                        # EXISTING_CAPACITY, the one label
        },
        cell=cell,
        value=np.concatenate(value),
    )


# ── Operations on entries ────────────────────────────────────────────────────

def at_am_shares(data: Data, shares: Entries, matrices: dict) -> np.ndarray:
    """Each ag-management share's coefficient, float32, read from {option: (lm, cell, the option's land uses in
    data.AG_MAN_LU_DESC order)}, the layout of the economics modules' ag-management matrices; 0 for an option not in
    `matrices`."""
    coefficient = np.zeros(shares.cell.size, np.float32)
    for am_idx, option in enumerate(shares.labels['am']):
        if option not in matrices:
            continue
        column_of_lu = np.full(data.N_AG_LUS, -1)
        column_of_lu[[data.DESC2AGLU[lu] for lu in data.AG_MAN_LU_DESC[option]]] = np.arange(len(data.AG_MAN_LU_DESC[option]))
        on = shares.codes['am'] == am_idx
        coefficient[on] = matrices[option][shares.codes['lm'][on], shares.cell[on], column_of_lu[shares.codes['lu'][on]]]
    return coefficient


def nonzero(entries: Entries) -> Entries:
    """The entries whose value is not 0."""
    on = entries.value != 0
    return entries._replace(
        codes={dim: code[on] for dim, code in entries.codes.items()},
        cell=entries.cell[on],
        value=entries.value[on],
    )


def cell_index(entries: Entries, n_cells: int) -> tuple:
    """The entries ordered by cell, for at_cells: (order, starts), order the positions of the entries sorted by cell,
    starts[c] : starts[c + 1] the sorted positions of cell c's entries."""
    order = np.argsort(entries.cell, kind='stable')
    starts = np.searchsorted(entries.cell[order], np.arange(n_cells + 1))
    return order, starts


def at_cells(entries: Entries, index: tuple, cells: np.ndarray) -> Entries:
    """The entries in `cells` (each cell once), from cell_index(entries): an item's few cells read without a pass over
    every entry."""
    order, starts = index
    counts = starts[cells + 1] - starts[cells]
    first = np.repeat(starts[cells], counts)
    within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    picked = order[first + within]
    return entries._replace(
        codes={dim: code[picked] for dim, code in entries.codes.items()},
        cell=entries.cell[picked],
        value=entries.value[picked],
    )


def concat(*parts: Entries) -> Entries:
    """One Entries from several. A dim's labels are the first part's, then each later part's new labels in their order.

    What the parts must share (the caller's to ensure):
    - the same dims, in the same order (checked: a part with other dims raises);
    - the same cells: `cell` indexes the same cell list (data.NCELLS) in every part;
    - the same unit in `value` (shares with shares, ha with ha);
    - within a part, every label of a dim once.
    Nothing is merged: an entry (labels, cell) held by two parts stays twice, and a sum over the result adds both
    (existing capacity joins the ag-man shares under its own lu, 'Existing Capacity', so it is never such a pair)."""
    dims = list(parts[0].labels)
    for part in parts[1:]:
        if list(part.labels) != dims:
            raise ValueError(f'concat: parts over different dims, {dims} and {list(part.labels)}')
    labels = {dim: list(parts[0].labels[dim]) for dim in dims}
    for part in parts[1:]:
        for dim in dims:
            labels[dim] += [label for label in part.labels[dim] if label not in labels[dim]]
    codes = {dim: [] for dim in dims}
    for part in parts:
        for dim in dims:
            position = np.array([labels[dim].index(label) for label in part.labels[dim]], dtype=np.int64)
            codes[dim].append(position[part.codes[dim]] if part.cell.size else np.zeros(0, np.int64))
    return Entries(
        labels=labels,
        codes={dim: np.concatenate(codes[dim]) for dim in dims},
        cell=np.concatenate([part.cell for part in parts]),
        value=np.concatenate([part.value for part in parts]),
    )


def sum_over(entries: Entries, *dims: str) -> Entries:
    """The entries with `dims` summed out: entries at the same cell and the same labels of the other dims added
    (in float64, stored float32)."""
    kept_dims = [dim for dim in entries.labels if dim not in dims]
    shape = [len(entries.labels[dim]) for dim in kept_dims] + [int(entries.cell.max(initial=-1)) + 1]
    key = np.ravel_multi_index([entries.codes[dim] for dim in kept_dims] + [entries.cell], shape)
    unique_keys, at = np.unique(key, return_inverse=True)
    value = np.bincount(at, weights=entries.value, minlength=unique_keys.size).astype(np.float32)
    *codes, cell = np.unravel_index(unique_keys, shape)
    return Entries(
        labels={dim: entries.labels[dim] for dim in kept_dims},
        codes=dict(zip(kept_dims, codes)),
        cell=cell,
        value=value,
    )


def by_product(shares: Entries, data: Data) -> tuple[Entries, np.ndarray]:
    """The shares once per product their land use makes, beside each entry's product code; the caller multiplies by
    the quantity of that product at the entry's (lm, cell). Dim 'lu' (the last) becomes 'Commodity': the product's
    commodity.

    What it relies on (checked on the RES1 data, 2026-12-07): data.LU2PR (product, lu) and data.PR2CM (Commodity,
    product) hold 0 / 1, and every product belongs to exactly one commodity. A land use that makes no product
    (unallocated land) drops out."""
    lu_of_pair, product_of_pair = np.nonzero(data.LU2PR.T)                    # every (lu, product) pair, by lu
    first_pair = np.searchsorted(lu_of_pair, np.arange(len(data.AGRICULTURAL_LANDUSES) + 1))
    n_products = np.diff(first_pair)[shares.codes['lu']]                      # products of each entry's land use
    entry = np.repeat(np.arange(shares.cell.size), n_products)
    nth = np.arange(entry.size) - np.repeat(np.cumsum(n_products) - n_products, n_products)
    product = product_of_pair[first_pair[shares.codes['lu'][entry]] + nth]
    other_dims = [dim for dim in shares.labels if dim != 'lu']
    production = Entries(
        labels={
            **{dim: shares.labels[dim] for dim in other_dims},
            'Commodity': data.COMMODITIES,
        },
        codes={
            **{dim: shares.codes[dim][entry] for dim in other_dims},
            'Commodity': data.PR2CM.argmax(axis=0)[product],                   # the one commodity of each product
        },
        cell=shares.cell[entry],
        value=shares.value[entry],
    )
    return production, product


def flow_entries(flows: list, labels: dict, value_of, gap: int) -> Entries:
    """The solved transition flows of a period as Entries, one entry per flow and value type.

    flows: one tuple per source, (from_m, from_j, cells, to_m, r, to_j, share): the source's land management and land
    use codes, its cells, and each flow out of it, from the solved deltas' non-zero positions — the target's land
    management and land use codes, the flow's position r in `cells`, the share moved.
    labels: {dim: labels} of the Entries, the dims in order, among 'From-water-supply' (from_m), 'To-water-supply'
    (to_m), 'From-land-use' (from_j), 'To-land-use' (to_j) and one '<what>-type' dim, whose labels are left None: they
    are the types value_of returns, in the order they first appear.
    value_of(from_m, from_j, cells, to_m, r, to_j): {type (None without a type dim): each flow's value per unit share}.

    An entry's value is value per unit share x the share / gap (an annual rate over the period); a flow whose value is
    0 has no entry."""
    type_dim = next((dim for dim in labels if dim.endswith('-type')), None)
    type_names = []
    code_of = {
        'From-water-supply': [np.zeros(0, np.int64)],
        'To-water-supply': [np.zeros(0, np.int64)],
        'From-land-use': [np.zeros(0, np.int64)],
        'To-land-use': [np.zeros(0, np.int64)],
        type_dim: [np.zeros(0, np.int64)],
    }
    cell, value = [np.zeros(0, np.int64)], [np.zeros(0, np.float32)]
    for from_m, from_j, cells, to_m, r, to_j, share in flows:
        for type_name, per_share in value_of(from_m, from_j, cells, to_m, r, to_j).items():
            if type_name not in type_names:
                type_names.append(type_name)
            flow_value = (per_share * share / gap).astype(np.float32)
            on = flow_value != 0
            code_of['From-water-supply'].append(np.full(on.sum(), from_m))
            code_of['To-water-supply'].append(to_m[on])
            code_of['From-land-use'].append(np.full(on.sum(), from_j))
            code_of['To-land-use'].append(to_j[on])
            code_of[type_dim].append(np.full(on.sum(), type_names.index(type_name)))
            cell.append(cells[r[on]])
            value.append(flow_value[on])
    return Entries(
        labels={dim: type_names if dim == type_dim else list(dim_labels) for dim, dim_labels in labels.items()},
        codes={dim: np.concatenate(code_of[dim]) for dim in labels},
        cell=np.concatenate(cell),
        value=np.concatenate(value),
    )


def cell_total(entries: Entries, n_cells: int) -> np.ndarray:
    """Σ value per cell (float64), every cell."""
    return np.bincount(entries.cell, weights=entries.value, minlength=n_cells)


def dominant(entries: Entries, dim: str, n_cells: int) -> np.ndarray:
    """Per cell, the position along `dim` of the label with the largest value; ties go to the first label, as an
    argmax does. −1 where the cell has no entry. The entries must have `dim` as their only dim (see `sum_over`)."""
    code = entries.codes[dim]
    order = np.lexsort((code, -entries.value, entries.cell))                 # by cell, then largest value, then first label
    cell = entries.cell[order]
    first = np.ones(cell.size, dtype=bool)                                    # a cell's first entry: its largest
    first[1:] = cell[1:] != cell[:-1]                                          # (no entry at all: an empty mask)
    out = np.full(n_cells, -1, dtype=np.int64)
    out[cell[first]] = code[order][first]
    return out


# ── Tables ───────────────────────────────────────────────────────────────────

def region_table(
    entries: Entries,
    data: Data,
    yr_cal: int,
    all_dims: list,
    levels: dict | None = None,
    australia: bool = True,
    zero_rows: bool = True,
) -> pd.DataFrame:
    """The rows of a region CSV: Σ value per (region, dims) for every region level, with an 'ALL' row over each dim
    of `all_dims` (and every combination of them), the AUSTRALIA rows first in each level when `australia`; a row is
    kept when Value != 0. AUSTRALIA sums the region rows. Columns: the dims, Year, region, Value, region_level.

    zero_rows: a level with no row (the base year: no transition, no non-ag; a year without a flow) gets two zero
    rows, at AUSTRALIA (water: its first region): every dim of `all_dims` 'ALL' and the others at their first label,
    and every dim at its first label ('ALL' for a dim without labels: the type dim of a flow set without a flow).
    The report's readers need a row to group and pivot (the dense writers wrote such rows). False for a table built per
    item (GBF3 / GBF4 batches, GBF8 items): an item without a score has no row, the CSV holding every item has the
    others', and zero rows would put a zero layer per item into the map files.

    levels: {level name: each cell's region name}; not given, the two levels of REGION_LEVELS (state, NRM) that every
    table but water's carries (water's tables are per watershed region, or per NRM, and have no AUSTRALIA rows).

    No groupby: every cell gets its region's id (pd.factorize of the cells' region names, sorted), each entry reads
    the id at its cell, and one bincount sums every (region, dims) at once."""
    dims = list(entries.labels)
    sizes = [len(entries.labels[dim]) for dim in dims]
    frames = []
    if levels is None:
        levels = {level: getattr(data, attribute) for level, attribute in REGION_LEVELS.items()}
    for level, region_name_of_cell in levels.items():
        region_of_cell, region_names = pd.factorize(np.asarray(region_name_of_cell), sort=True)        # each cell's region id
        key = np.ravel_multi_index([region_of_cell[entries.cell]] + [entries.codes[dim] for dim in dims], [len(region_names)] + sizes)
        total = np.bincount(key, weights=entries.value, minlength=len(region_names) * int(np.prod(sizes)))
        total = total.reshape([len(region_names)] + sizes)
        labels = dict(entries.labels)                                         # 'ALL' prepended below makes new lists
        for dim in all_dims:                                                 # 'ALL' first along the dim
            axis = 1 + dims.index(dim)
            total = np.concatenate([total.sum(axis=axis, keepdims=True), total], axis=axis)
            labels[dim] = ['ALL'] + labels[dim]
        index = pd.MultiIndex.from_product([region_names] + [labels[dim] for dim in dims], names=['region'] + dims)
        region_rows = (
            pd.DataFrame({'Value': total.ravel()}, index=index)
            .reset_index()
            .sort_values(['region'] + dims, kind='stable')                   # the dense writer's groupby order
            .assign(Year=yr_cal)
            .query('Value != 0')
            .assign(region_level=level)
        )
        australia_rows = (
            region_rows
            .groupby(dims + ['Year'])['Value'].sum()
            .reset_index()
            .assign(region='AUSTRALIA', region_level=level)
            .query('Value != 0')
        )
        columns = dims + ['Year', 'region', 'Value', 'region_level']
        if region_rows.empty and zero_rows:
            first_label = {dim: entries.labels[dim][0] if entries.labels[dim] else 'ALL' for dim in dims}   # no label: a flow set's type dim without a flow
            zero = pd.DataFrame([
                {dim: 'ALL' if dim in all_dims else first_label[dim] for dim in dims},
                first_label,
            ]).drop_duplicates().assign(                                     # no dim in all_dims: the two rows are one
                Year=yr_cal,
                region='AUSTRALIA' if australia else region_names[0],
                Value=0.0,
                region_level=level,
            )
            frames.append(zero[columns])
            continue
        if australia:
            frames.append(australia_rows[columns])
        frames.append(region_rows[columns])
    return pd.concat(frames, ignore_index=True)


def australia_layers(table: pd.DataFrame, dims: list) -> pd.MultiIndex:
    """The layers a map file keeps: the (dims) of the table's AUSTRALIA rows of its first region level, sorted. A row
    of 0 is region_table's zero row of an empty table (every other row is non-zero): no layer."""
    first_level = next(iter(REGION_LEVELS))
    rows = table[(table['region'] == 'AUSTRALIA') & (table['region_level'] == first_level) & (table['Value'] != 0)]
    return pd.MultiIndex.from_frame(rows[dims]).sort_values()


# ── Map layers ───────────────────────────────────────────────────────────────

def layer_entries(entries: Entries, layer_index: pd.MultiIndex) -> Iterator[np.ndarray]:
    """For each layer of `layer_index` (a MultiIndex over the entries' dims; 'ALL' = every label of that dim), the
    positions of its entries. The entries are sorted once by their labels, so a layer takes them as contiguous runs."""
    dims = list(layer_index.names)
    sizes = [len(entries.labels[dim]) for dim in dims]
    position = {dim: {label: idx for idx, label in enumerate(entries.labels[dim])} for dim in dims}
    key = np.ravel_multi_index([entries.codes[dim] for dim in dims], sizes)
    order = np.argsort(key, kind='stable')
    bounds = np.searchsorted(key[order], np.arange(int(np.prod(sizes)) + 1))
    for layer in layer_index:
        per_dim = [range(size) if label == 'ALL' else [position[dim][label]] for dim, label, size in zip(dims, layer, sizes)]
        keys = np.ravel_multi_index(np.array(np.meshgrid(*per_dim, indexing='ij')).reshape(len(dims), -1), sizes)
        yield np.concatenate([order[bounds[key_code]:bounds[key_code + 1]] for key_code in keys])


def layers(entries: Entries, layer_index: pd.MultiIndex, n_cells: int) -> Iterator[np.ndarray]:
    """Each layer of `layer_index` as Σ value per cell, float32, one at a time."""
    for at in layer_entries(entries, layer_index):
        yield np.bincount(entries.cell[at], weights=entries.value[at], minlength=n_cells).astype(np.float32)

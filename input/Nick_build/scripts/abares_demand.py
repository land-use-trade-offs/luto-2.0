#!/usr/bin/env python
"""Build the ABARES demand series LUTO's demand source reads when settings.DEMAND_SOURCE == 'ABARES'.

Sources (public, downloaded at run time, sha256-checked against pinned values):
  - ABARES Agricultural Commodities, March quarter 2026: the Tables workbook (outlook, 2023-24 to 2030-31; f = forecast,
    z = projection) and the Statistical tables workbook (history from 1970-71 or 1985-86; actuals to 2024-25).
  - ABARES Agricultural Commodities, December quarter 2026, Statistical tables workbook: Table 8 'Canola' for FY2023 to FY2025 only
    (HIST_OVERRIDE). March's Table 8 carries the marketing-year values (1 November to 31 October) for those years; December's are
    the crop-year revision.

Method. One series per LUTO demand line, by financial year (FY2021 = 2020-21):
  1. History from the Statistical tables to FY2025: Table 8 production (crops, kt) and Table 10 livestock numbers (beef cattle,
     sheep, dairy cows in milk and dry; million, at 30 June).
  2. Outlook from the Tables workbook for FY2026 to FY2031. Where the outlook covers only part of a crop aggregate (winter cereals:
     wheat and barley of wheat, barley, oats and triticale; summer cereals: sorghum of sorghum and maize), the aggregate takes the
     outlook's growth from FY2025. Where the outlook's FY2025 differs from the history's by more than 1 per cent (a definition or
     unit difference, e.g. dairy cows in thousands), the outlook is rescaled to the history at FY2025.
  3. Every row is located by its label, asserted at run time, so a changed workbook layout stops the build.
Outputs in --out: demand_abares.csv (series x FY), demand_abares_map.csv (commodity, basis, series) and provenance.csv.
Live sheep use the 'exports' basis. Unmapped commodities keep the food demand model projections.

Run as a plain script from the repo root (no luto imports):

    python input/Nick_build/scripts/abares_demand.py [--offline]

Dependencies: pandas, openpyxl. Output values are deterministic.
"""
import argparse
import hashlib
import os
import re
import urllib.request
from pathlib import Path

import pandas as pd

ABARES = 'https://daff.ent.sirsidynix.net.au/client/en_AU/search/asset/1038003/'
SOURCES = {   # name: (url, sha256 of the raw file)
    'tables': (ABARES + '2/02_AgCommodities202603_Tables_v1.0.0.xlsx',
               '8c6ed0a2b1a7dcd8ea47f767cc9b45d10b3649ebf0b1c6964d0066cf258b7c10'),
    'stats': (ABARES + '3/03_AgCommodities202603_Stats_v1.0.0.xlsx',
              'f36dfecad0dc5b70102717a281a2fe761cba9c6f5d3830dd2f67df2a5ebc0970'),
    'stats_dec': ('https://daff.ent.sirsidynix.net.au/client/en_AU/search/asset/1038801/3',
                  '45322fac11bb77445942d6934d7e66b3f846ab3b6e1a1efb481422426f834381'),
}
NOTE = 'ABARES 2026, Agricultural commodities: March quarter 2026, CC BY 4.0'
NOTE_DEC = 'ABARES 2026, Agricultural commodities: December quarter 2026, statistical tables, CC BY 4.0'
LAST_ACTUAL = 2025

# (workbook, sheet, row, label prefix): history (stats) and outlook (tables) rows
HIST = {'wheat': ('Table 8', 16, 'Wheat'), 'barley': ('Table 8', 10, 'Barley'), 'oats': ('Table 8', 13, 'Oats'),
        'triticale': ('Table 8', 15, 'Triticale'), 'sorghum': ('Table 8', 12, 'Grain sorghum'), 'corn': ('Table 8', 11, 'Corn'),
        'canola': ('Table 8', 18, 'Canola'), 'cotton lint': ('Table 8', 30, 'Cotton lint'), 'sugar': ('Table 8', 32, 'Sugar (tonnes'),
        'wine grapes': ('Table 8', 33, 'Wine grapes'), 'beef cattle': ('Table 10', 32, 'Beef cattle'),
        'sheep': ('Table 10', 36, 'Sheep'), 'milking herd': ('Table 10', 34, 'Milking herd'),
        'live sheep': ('Table 8', 53, 'Sheep')}                       # Live exports: Sheep e ('000; e: includes breeding stock)
# History rows replaced from the December 2026 Statistical tables: key -> (sheet, row, label, financial years)
HIST_OVERRIDE = {'canola': ('Table 8', 18, 'Canola', [2023, 2024, 2025])}   # crop-year revision of FY2022-23 to FY2024-25
OUTLOOK = {'wheat': ('Wheat', 22, 'Production'), 'barley': ('Coarse grains', 36, 'Production'),
           'sorghum': ('Coarse grains', 27, 'Production'), 'canola': ('Oilseeds', 39, 'Production'),
           'cotton lint': ('Cotton', 17, 'Lint production'), 'sugar': ('Sugar', 18, 'Production'),
           'wine grapes': ('Wine', 10, 'Total crush'), 'beef cattle': ('Beef and cattle', 9, 'beef cattle'),
           'sheep': ('Lamb, sheep and wool', 8, 'Sheep'), 'milking herd': ('Dairy', 9, 'Cow numbers'),
           'live sheep': ('Lamb, sheep and wool', 20, 'number')}      # Live sheep: number e ('000); 15 from 2028-29 (sea exports end 1 May 2028)
# LUTO demand series: (history members, outlook members, unit)
SERIES = {'winter cereals': (['wheat', 'barley', 'oats', 'triticale'], ['wheat', 'barley'], 'kt'),
          'summer cereals': (['sorghum', 'corn'], ['sorghum'], 'kt'),
          'winter oilseeds': (['canola'], ['canola'], 'kt'), 'cotton': (['cotton lint'], ['cotton lint'], 'kt'),
          'sugar': (['sugar'], ['sugar'], 'kt'), 'grapes': (['wine grapes'], ['wine grapes'], 'kt'),
          'beef cattle': (['beef cattle'], ['beef cattle'], 'million head'), 'sheep': (['sheep'], ['sheep'], 'million head'),
          'milking herd': (['milking herd'], ['milking herd'], 'million head'),
          'live sheep': (['live sheep'], ['live sheep'], 'thousand head')}
# LUTO commodity -> (basis, series). Livestock: herd numbers, converted to production in the model through LUTO's per-head output;
# live sheep exports: ABARES's live sheep export numbers ('exports' basis, LUTO's export weight per head held).
COMMODITY_MAP = {'winter cereals': ('production', 'winter cereals'), 'summer cereals': ('production', 'summer cereals'),
                 'winter oilseeds': ('production', 'winter oilseeds'), 'cotton': ('production', 'cotton'),
                 'sugar': ('production', 'sugar'), 'grapes': ('production', 'grapes'),
                 'beef meat': ('herd', 'beef cattle'), 'beef lexp': ('herd', 'beef cattle'),
                 'sheep meat': ('herd', 'sheep'), 'sheep lexp': ('exports', 'live sheep'), 'sheep wool': ('herd', 'sheep'),
                 'dairy': ('herd', 'milking herd')}


def fetch(name, cache, offline):
    url, sha = SOURCES[name]
    path = os.path.join(cache, sha + '.xlsx')
    if not os.path.exists(path):
        if offline:
            raise FileNotFoundError(f'{name}: {path} not in the cache and --offline given')
        os.makedirs(cache, exist_ok=True)
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        data = urllib.request.urlopen(req, timeout=300).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise ValueError(f'{name}: sha256 {got} does not match the pinned {sha}')
        Path(path).write_bytes(data)
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != sha:
        raise ValueError(f'{name}: cached file sha256 {got} does not match the pinned {sha}')
    return path


def fy_of(v):
    s = str(v).strip()
    return int(s[:4]) + 1 if re.match(r'^\d{4}\D\d{2}', s) else None


def read_rows(path, spec):
    out, books = {}, {}
    for key, (sheet, row, label) in spec.items():
        if sheet not in books:
            books[sheet] = pd.read_excel(path, sheet_name=sheet, header=None)
        d = books[sheet]
        got = str(d.iat[row, 1]).strip()
        if not got.lower().startswith(label.lower()):
            raise ValueError(f'{sheet} row {row}: expected {label!r}, found {got!r}')
        cols = {c: fy_of(v) for c, v in d.iloc[7].items() if fy_of(v)}
        out[key] = pd.Series({y: pd.to_numeric(d.iat[row, c], errors='coerce') for c, y in cols.items()}, dtype=float)
    return out


def build(stats, tables, stats_dec):
    H, T = read_rows(stats, HIST), read_rows(tables, OUTLOOK)
    D = read_rows(stats_dec, {k: v[:3] for k, v in HIST_OVERRIDE.items()})
    for k, (_, _, _, years) in HIST_OVERRIDE.items():
        H[k] = H[k].copy()
        H[k][years] = D[k][years]
    rows, notes = {}, []
    for name, (hm, tm, unit) in SERIES.items():
        h = sum(H[k] for k in hm)
        t = sum(T[k] for k in tm)
        if tm != hm:                                  # the outlook covers part of the aggregate: apply its growth from FY2025
            t = t / sum(H[k] for k in tm)[LAST_ACTUAL] * h[LAST_ACTUAL]
        diff = t[LAST_ACTUAL] / h[LAST_ACTUAL] - 1
        if abs(diff) > 0.01:                          # definition or unit difference: rescale to the history at FY2025
            t = t * h[LAST_ACTUAL] / t[LAST_ACTUAL]
            notes.append(f'{name}: outlook rescaled to the history at FY{LAST_ACTUAL} ({100 * diff:+.2f} per cent)')
        s = pd.concat([h[h.index <= LAST_ACTUAL], t[t.index > LAST_ACTUAL]]).dropna()
        rows[name] = s
    out = pd.DataFrame(rows).T.sort_index(axis=1)
    out.index.name = 'series'
    out.insert(0, 'unit', [SERIES[n][2] for n in out.index])
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument('--out', type=Path, default=root / 'abares_demand')
    ap.add_argument('--cache', type=Path, default=root / '_cache')
    ap.add_argument('--offline', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = {n: fetch(n, a.cache, a.offline) for n in SOURCES}
    series, notes = build(paths['stats'], paths['tables'], paths['stats_dec'])
    series.to_csv(os.path.join(a.out, 'demand_abares.csv'))
    m = pd.DataFrame([dict(commodity=c, basis=b, series=s) for c, (b, s) in COMMODITY_MAP.items()])
    m.to_csv(os.path.join(a.out, 'demand_abares_map.csv'), index=False)
    prov = [dict(kind='script', item=Path(__file__).name, url='', sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 note='build script', source='')]
    prov += [dict(kind='source', item=n, url=SOURCES[n][0], sha256=SOURCES[n][1], note='sha256 of raw file',
                  source=NOTE_DEC if n == 'stats_dec' else NOTE) for n in SOURCES]
    prov += [dict(kind='override', item=f'{k}: {sh} row {r} ({lab}), FY{ys[0]}-FY{ys[-1]}', url='', sha256=SOURCES['stats_dec'][1],
                  note='history replaced from stats_dec', source=NOTE_DEC) for k, (sh, r, lab, ys) in HIST_OVERRIDE.items()]
    for f in ('demand_abares.csv', 'demand_abares_map.csv'):
        prov.append(dict(kind='output', item=f, url='', sha256=hashlib.sha256((a.out / f).read_bytes()).hexdigest(),
                         note='content sha256', source=''))
    prov += [dict(kind='note', item=n, url='', sha256='', note='', source='') for n in notes]
    pd.DataFrame(prov).to_csv(a.out / 'provenance.csv', index=False)
    print(f'demand_abares.csv: {len(series)} series, FY{series.columns[1]}-FY{series.columns[-1]}; map {len(m)} commodities')
    for n in notes:
        print(' ', n)


if __name__ == '__main__':
    main()

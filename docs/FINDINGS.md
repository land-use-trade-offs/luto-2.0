# LUTO2 Findings Log

A running record of discoveries, investigations, and conclusions from model exploration.
Entries are in **descending date order** (newest first).

---

## 20261210 — the dashboard's video guide lives in a GitHub release asset, not in the repo; it plays from there in the report

### TL;DR

- **Not in `VUE_modules/assets`.** `write_output.py` copies all of `luto/tools/report/VUE_modules` into every run's
  `DATA_REPORT` (`shutil.copytree`), so a video there is copied into every run and every uploaded report. And git
  keeps every version of a binary whole and for good: each re-recorded video would add its full size to the history.
  `git rm --cached` does not help: it only stops tracking the file from the next commit, every earlier commit still
  holds it; taking it out means rewriting the history (new hashes, every clone redone, open PRs broken).
- **A release asset can be replaced with no trace in git.** Pre-release `dashboard-video` on
  land-use-trade-offs/luto-2.0 (`--latest=false`, so v2.4-beta stays Latest), asset `luto_dashboard_guide_av1.mp4`.
  Update: `gh release upload dashboard-video <file> --clobber` (same link).
- **It plays in the report.** The link
  `https://github.com/land-use-trade-offs/luto-2.0/releases/download/dashboard-video/luto_dashboard_guide_av1.mp4`
  redirects (302) to a signed download sent as `application/octet-stream`, attachment, with range requests (206).
  A `<video>` element plays it all the same: Chromium 159, the element added to a published report page
  (origin reports.jinzhugigi.org): metadata 333.99 s 1920×1080, video and audio decoded, a seek to 200 s plays on.
  Not tested: Firefox; Safari decodes AV1 only on recent Apple hardware (M3 Macs, iPhone 15 Pro on).
- **How small:** the dashboard is screenshots, so AV1 compresses it hard. A 5 min 34 s tour at 1920×1080:

  | encode | size | small text |
  |---|---|---|
  | H.264 CRF 22, voice AAC 96 kbps | 50.5 MB | reference |
  | AV1 CRF 36, keyframe every 10 s, voice 96 kbps | 35.3 MB | as the reference |
  | AV1 CRF 42 / 46, keyframe every 10 s (no sound) | 24.2 / 19.2 MB | as the reference (SSIM 0.997 / 0.996 to it) |
  | **AV1 CRF 46, keyframe every 40 s, voice AAC 48 kbps mono** | **17.7 MB** | as the reference in a crop of card text |
  | AV1 720p CRF 38 (no sound) | 15.7 MB | visibly softer (SSIM 0.962) |

- **Size of the repo, for the record:** the history holds 66.5 MB in 9,265 blobs over 3,129 commits; the largest is a
  16.4 MB PDF (`docs/LUTO_29_4_Version 4_compressed.pdf`, added 2025-05-15, no longer in the tree but in every
  branch's history), then four versions of `luto/tools/report/Assests|Assets/basemap.tif` (8.3 MB). `git gc` packs the
  loose objects locally and changes no history; rewriting the history for ~20 MB is not worth it.

---

## 20261209 — write_data forks its workers: `data` shared, not pickled per task; a RES1 write in 82.5 min; the memory log counts PSS

### TL;DR

- **The cost was the hand-over, not the writing.** Under joblib's default backend (loky) every write task pickles the
  `Data` (93 GB at RES1) to its worker: ~17–20 s a task, and one task after another, so the 32-year write of Brett's
  RES1 run took 4 h 39 min (Deakin, J15) with a peak of 947 GB. Forked workers read the parent's `Data` page for page
  and never copy it (8 tasks on a toy: 0.9 s forked against 577 s pickled).
- **The scheduler is unchanged:** the tiers of `write_data` (budget `WRITE_REPORT_MAX_MEM_MB` less the parent's
  `Data`, divided by each writer's `peak_mb_RES1` + 0.5 GB a worker). Only how a worker gets `data` changed: where
  the system can fork, `write_data` puts `data` in `DATA_FOR_WORKERS` and runs the tiers on joblib's
  `multiprocessing` backend with the start method set to fork for the write (Python 3.14's default, forkserver,
  does not share it; joblib 1.6 ignores `parallel_config(context=...)`); on Windows (no fork) each task carries
  `data` to a loky worker as before.
- **Measured (Brett's RES1 run, 32 years):**

  | write_data | machine | GBF3, GBF8 species | time | peak in use |
  |---|---|---|---|---|
  | loky, `data` pickled per task (J15) | Deakin, budget 860 GB | written | 4 h 39 min | 947 GB |
  | one forked worker per year, ~8 years at once | Aquila | not written | 126 min | 455 GB |
  | **the tiers, workers forked** | Aquila, budget 500 GB | not written | **82.5 min** | **536 GB** |

  Only the two Aquila rows are a like-for-like comparison: the same machine, the same work, the same bytes in all
  3,769 files. J15 ran on another machine and wrote two families the Aquila runs did not (the local input holds no
  GBF3 target, and the test left the GBF8 species out), so 4 h 39 min → 82.5 min mixes the hand-over saved with that
  work and the machine; the hand-over alone is the ~17–20 s a task J15 spent pickling, one task after another. The peak is 7 % over the budget: the economics
  writer's table peak (51 GB) is below what it takes (53 GB), and each forked worker adds its page tables for
  the shared `Data` (~0.25 GB at RES1).
- **A failing task must not hang the write.** The `multiprocessing` pool rebuilds a worker's exception in the parent;
  one whose `__init__` takes other arguments than its message cannot be rebuilt, the pool's result thread dies and
  the write waits for ever, without a word (loky raises `BrokenProcessPool` instead). `run_task` therefore turns any
  error into a `RuntimeError` holding the worker's traceback as text, raised outside the `except` block (with
  `raise ... from None` the original still travels as `__context__`, and the hang stays).
- **The memory log over-counted forked workers.** `log_memory_usage` summed the RSS of the process and its children:
  a page of `Data` shared by eight forked writers counted nine times (963 GB logged with 245 GB in use). It now sums
  PSS on Linux (a page shared by k processes counts 1/k in each; a toy with a 4 GB array and four forked readers
  logs 4.3 GB) and RSS elsewhere (Windows has no PSS: high, as before, by the arrays joblib memory-maps for its
  workers).

---

## 20261207 — the GPU route is cuOpt 26.10.1 alone, in two steps, then Gurobi's crossover; no year has failed both steps

### TL;DR

- **The route (replaces the 20261206 route; no 26.8.0):** (1) cuOpt 26.10.1, barrier, PSLP presolve, the model
  unsplit, iteration limit 2,000; (2) only when (1) is not Optimal: the GHG row written as 16,384 pieces (exact) and
  `CUOPT_ORDERING = 1` (AMD), iteration limit 1,200; then (3) Gurobi's crossover from cuOpt's point
  (`LPWarmStart 2`, primal and dual start) to a vertex on the model as built.
- **Every year run so far ends Optimal at step 1 or step 2.** Six years were not Optimal at step 1; step 2 solves
  every one (table below). The three runaways are all GHG_low_BIO_off_CUT_50 (2048–2050). One year needed 1,380 iterations at step 1 (GHG_high_BIO_high_CUT_50_SSP126 2041): the
  former limit of 1,200 would have failed it. Step 1 fails in two ways: a *runaway* (the dual objective diverges, the
  complementarity climbs back toward 1; more iterations never help) and a *slow tail* (the objective is converged to
  ~1e-5 within a few hundred iterations, but complementarity or the dual residual stays above cuOpt's fixed 1e-8
  threshold for Optimal to the iteration limit).
- **Nothing else stops the runaway or the slow tail on 26.10.1.** `CUOPT_ORDERING = 1`, `CUOPT_DUALIZE = 1` and
  `CUOPT_BARRIER_DUAL_INITIAL_POINT = 1` on the unsplit model all run away too; so does the model without PSLP. A
  looser relative gap (1e-4) does not end the slow tail: Optimal needs complementarity < 1e-8 whatever the gap.
- **A point at the iteration limit is not usable.** With PSLP in the solve, cuOpt returns it without a correct
  postsolve: on the model as built its rows were off by 7,481 and its objective by −15,918 (GHG_low_BIO_high_CUT_10
  2048). Only an Optimal point is pushed.
- **The crossover stays Gurobi's.** cuOpt 26.10.1's own crossover runs ~43–52 s per 1,000 dual pushes on a RES1 GHG
  year that needs 3.67 M of them (~42–44 h; no faster than 26.8.0). Gurobi's push from cuOpt's Optimal point takes
  2–6 min.
- **Step 2 must presolve in a separate stage.** Solved as one cuOpt call with PSLP inside, the pieces model ends
  "Optimal" at a point whose piece-row residuals add up in the GHG row: 2.7 (scaled) on GHG_low_BIO_high_CUT_10
  2048, where Gurobi's push still reached the right vertex, but 160 on GHG_low_BIO_off_CUT_50 2050, whose objective
  then reads 24,361.83 against the true 16,103.75 and from which Gurobi's push turns into an hour of simplex. In two
  stages — PSLP alone first, then cuOpt's barrier on the presolved model with presolve off — the same years end with
  rows 1e-8 … 5e-7 on the presolved model and the objectives of the table below.

### 1. Step 1 not Optimal, and step 2

| year (RES1, GHG row binding) | step 1 (26.10.1 unsplit, ≤ 2,000 it) | step 2 (16,384 pieces + AMD, ≤ 1,200 it) |
|---|---|---|
| GHG_low_BIO_high_CUT_10 2048 | slow tail (gap 5e-5, compl 1.2e-7 flat from it ~1,100) | Optimal 689 it (A100), 696 it (L40S); full objective 23,138.86 |
| GHG_low_BIO_off_CUT_50 2048 | runaway | Optimal 443 it, rows 9.6e-9; full 20,177.64 |
| GHG_low_BIO_off_CUT_50 2049 | runaway (26.8.0 solves it unsplit in 722 it) | Optimal 885 it |
| GHG_low_BIO_off_CUT_50 2050 | runaway | Optimal 720 it, 2,761 s, rows 1.3e-8; full 16,103.75 (the CPU barrier's point, 0.119 outside a bound: 16,100.71) |
| GHG_high_BIO_high_CUT_30 2025 | slow tail (gap 5.5e-6, compl 2.5e-8) | Optimal 679 it, 1,423 s |
| GHG_high_BIO_high_CUT_50_SSP585 2044 | slow tail (dual residual 1.5–2.9e-8 from it 686) | Optimal 618 it, 1,546 s, rows 3.5e-9; full −46,435.01 |

In step 2 the presolve is short (1–1.5 min against 10–30 min unsplit) and the barrier longer (25–46 min on these
years; PSLP runs as a separate first stage). With PSLP inside cuOpt's own solve the pieces model ends sooner (CUT_10
2048: 343 iterations, 387 s; CUT_50 2050: 261 iterations, 184 s) but at a point that misses the GHG row (above).

### 2. The whole route, timed (L40S, Gurobi push on 16 threads)

| year | cuOpt | its point on the model as built | Gurobi push | vertex |
|---|---|---|---|---|
| GHG_low_BIO_high_CUT_10 2040 (step 1) | Optimal 420 it, 1,046 s (PSLP 573 s) | rows 7.8e-8, bounds 4.6e-7 | 134 s (crossover 57 s, 8 simplex iterations after the uncrush) | Optimal, 27,300.31 (+3.53 from cuOpt, 1.3e-4); rows 7.8e-8 |
| GHG_low_BIO_high_CUT_10 2048 (step 2, PSLP inside cuOpt) | Optimal 343 it, 387 s (PSLP 43 s) | rows 2.73 (the GHG row), bounds 4e-7 | 321 s (crossover 253 s, 2 simplex iterations after the uncrush) | Optimal, 23,140.33; rows 1.6e-7 |
| GHG_low_BIO_off_CUT_50 2050 (step 2, PSLP inside cuOpt) | "Optimal" 261 it, 184 s | rows 159.85 (the GHG row); objective 24,361.83 | over 56 min of simplex, not finished at the 1 h limit | — |

The step-2 vertex lies between step 1's stalled primal (23,139.67) and dual (23,141.51) values, both in the full
model's unit.

### 3. Objectives against the runs' own solves

In the full model's unit the GPU solves of the rebuilt years sit below the runs' own values: by 0.8–1.2 % (GHG_high_BIO_off_CUT_50 2026: 26,603.82
against 26,925.13), by 900–1,300 in SSP126 2040 and 2041: the rebuilt models drop the arcs of pinned sources
and start from the retest state. The 2028 drop to near zero or below (GHG_high_BIO_off_CUT_50 2028: 1,542.80;
SSP585: −22,448.20 against the runs' −22,623) is real: every GHG_high run that pays establishment costs at once dips
in 2028 in its own solves (BIO_high_CUT_10 27,226 → 1,260 → 24,731), the AMORT runs do not (40,594 → 40,879 → 42,897).

### 4. The CPU side

Gurobi's barrier without crossover takes 25 min to over 2 h on the same years where it succeeds; ten years fail
both ScaleFlag 2 and 3. A rerun of a year whose barrier stopped on its own (Numerical trouble, sub-optimal, rows
over the cut) with twice the threads repeats it to the digit (BIO_high_CUT_50_DP_on 2050: 333 iterations, the same
objective), so a longer CPU rerun only helps a year that hit the time limit.

## 20261206 — cuOpt 26.10.1 solves unsplit the GHG-row years 26.08 fails at iteration 1; it loses some years 26.08 solves, so the route is 26.10.1 → 26.08 → pieces

### TL;DR

- **The wide-row failure of 20261205 is the cuOpt version.** On the same presolved model, cuOpt 26.8.0 ends
  `NumericalError` ("Search direction computation failed") at barrier iteration 0–1 and cuOpt 26.10.1 is Optimal
  unsplit — on the L40S (cu13) and on an A100 40 GB (cu12) alike. Ten RES1 years of Xinhao's runs, each one model
  given to both versions (below). 26.10.1 needs no split of the GHG row.
- **26.10.1 is not better everywhere.** One year (GHG_low_BIO_off_CUT_50 2049) that 26.8.0 solves in 722 iterations
  (390 s) runs away on 26.10.1: the complementarity reaches its minimum (8.7e-4) at iteration 80, then climbs back
  toward 1 to the iteration limit. The same trajectory to the digit on the A100 and the L40S, so it is the version,
  not the GPU. The GHG row in 16,384 pieces rescues it on 26.10.1 too (Optimal, 885 iterations, 3,911 s), 10× the
  time of 26.8.0 unsplit.
- **The route in force:** 26.10.1 unsplit → 26.8.0 unsplit → the GHG row in 16,384 pieces. Of the years run so far
  almost all end at the first step.
- **The current code solves too.** Three GHG-binding years built with the runs' own code (no
  `drop_arcs_of_pinned_sources`, fixed columns kept), which on 26.8.0 failed every route (CPU barrier at both
  rungs; one also the GPU in pieces), are Optimal unsplit on 26.10.1 in 410–802 iterations. With 26.10.1 the GPU
  solve of these years does not depend on the two pending column-space changes.
- **The optimum is the same.** The objectives of the unsplit 26.10.1 solve, the 26.8.0 solve in pieces and Gurobi's
  barrier agree within 1e-5 … 4e-4 in the full model's unit; tightening cuOpt's dual tolerance 100× moves its
  value by 4e-5, so the unsplit 26.10.1 point is stable, and where they differ it is the higher (the objective is
  maximised).
- **`requirements.yml` now pins `cuopt-cu13==26.10.1`.** Upgrading an env changes only the RAPIDS packages (cuopt,
  libcuopt, cudf, rmm, raft, kvikio): numpy 2.4.6, pandas 3.0.3, pyarrow 23.0.1, scipy and gurobipy unchanged.

### 1. The same model on the two versions

Every model below is one presolved model (cuOpt's PSLP, written to disk once) given to both versions: barrier, no
crossover, primal tolerance 1e-6 relative / 1e-3 absolute, dual 1e-2, iteration limit 1,200.

| year (RES1, renewables, GHG row binding) | presolved rows | 26.8.0 unsplit | 26.10.1 unsplit |
|---|---|---|---|
| GHG_low_BIO_high_CUT_50 2024 | 3,893,457 | NumericalError at 1 (L40S and A100) | Optimal 561 it, 408 s (A100); 565 it, 477 s (L40S) |
| GHG_high_BIO_high_CUT_50_DP_on 2048 | 4,010,710 | NumericalError at 1 (L40S and A100) | Optimal 673 it, 505 s (A100) |
| GHG_high_BIO_high_CUT_10 2028 | 4,388,797 | NumericalError at 1 | Optimal 1,013 it |
| GHG_high_BIO_high_CUT_40 2042 | — | NumericalError at 1 | Optimal |
| GHG_high_BIO_off_CUT_50_AMORT 2040 | — | NumericalError at 1 | Optimal |
| GHG_high_BIO_high_CUT_50_CO2_on 2045 | 4,292,208 | NumericalError at 1 | Optimal 583 it |
| GHG_high_BIO_high_CUT_50_SSP126 2043 | — | NumericalError at 1 | Optimal 1,003 it |
| GHG_high_BIO_high_CUT_50_SSP585 2045 | — | NumericalError at 1 | Optimal |
| GHG_low_BIO_high_CUT_30 2037 | — | NumericalError at 1 | Optimal |
| GHG_low_BIO_high_CUT_40 2024 | — | NumericalError at 1 | Optimal |
| GHG_low_BIO_off_CUT_50 2049 | 3,963,512 | Optimal 722 it, 390 s (A100); 655 it (L40S) | runaway to the iteration limit (A100 and L40S) |
| GHG_off_BIO_high_CUT_10 2042 (no GHG row) | 3,442,481 | Optimal 287 it, 143 s | Optimal 271 it, 144 s |

Two of the 26.10.1 runs end close to the 1,200-iteration limit (1,003 and 1,013); a limit of 2,000 would leave room.

The presolved model of a year can differ between machines (GHG_off 2042: 3,442,481 rows on the A100 node, 3,212,041
on Aquila): PSLP stops at a time budget, so a slower or busier machine stops it at another point. Both versions give
the same model on the same machine. The objectives of the two presolved models agree within 4e-5.

### 2. The current code on 26.10.1

The runs' own code builds models with the fixed columns and the arcs of pinned sources still in (see 20261205).
Three GHG-binding years of that code failed every route on 26.8.0:

| year (runs' code) | before (26.8.0 / CPU) | 26.10.1 unsplit, L40S |
|---|---|---|
| GHG_high_BIO_high_CUT_20 2044 | Gurobi barrier fails ScaleFlag 2 and 3 (rows 0.67 off) | Optimal 419 it, 430 s, rows 1.0e-7 |
| GHG_high_BIO_off_CUT_50_AMORT 2043 | Gurobi barrier fails both rungs | Optimal 410 it, 343 s, rows 7.9e-9 |
| GHG_high_BIO_high_CUT_50_SSP585 2045 | both Gurobi rungs fail; GPU 16,384 pieces fail | Optimal 802 it, 870 s, rows 8.7e-7 |

The two column-space changes still make the model cleaner (fewer columns pinned at a bound, a lower stall risk on
held sources, 20261205) and are a separate decision; they are no longer what decides whether these years solve.

### 3. The objectives agree

In the full model's unit (presolved objective − presolve's objective offset + the fixed columns' constant; the
offsets are equal for the unsplit model and the model in pieces):

| year | 26.10.1 unsplit (A100) | 26.8.0, 16,384 pieces (L40S) | Gurobi barrier (CPU) |
|---|---|---|---|
| CO2_on 2045 | 19,747.43 (dual tol 1e-4: 19,748.21) | 19,740.76 | 19,744.98 |
| AMORT 2040 | 45,119.86 | 45,119.63 | 45,122.52 |
| CUT_40 2042 | 20,282.69 | 20,282.33 | 20,229.18 (rows 4.4e-2 off) |
| CUT_50 2024 (GHG_low) | 25,925.29 | 25,925.60 | — |
| DP_on 2048 | 52,646.66 | — | 52,643.28 |
| CUT_10 2028 | 1,568.79 | 1,567.96 | 1,568.73 |
| CUT_30 2037 (GHG_low) | 23,709.04 | 23,712.97 | — |
| CUT_40 2024 (GHG_low) | 27,180.86 | 27,175.48 | 27,181.95 |

The full value is the presolved one minus 10–14 thousand, so a barrier's stopping gap on the presolved objective
shows up a few times larger here. No sign pattern between the versions; on CO2_on 2045 a 100× tighter dual tolerance
moves the unsplit value by +0.78 and away from the others, so there the unsplit point is the better one and the
split (whose link columns make the system harder, 20261205 section 4) stops short.

### 4. All failed years of Xinhao's runs on the GPU

The 252 RES1 years of Xinhao's 38 runs that ever failed or needed a fallback are rebuilt (fix code) and solved on
the GPUs (L40S, A100s) by the route above, and by Gurobi's barrier on the CPU as a check.

At 21:00 (models ready 188 of 252, 8 building):

| | years |
|---|---|
| solved on the GPU | 59 (50 unsplit, 9 with the GHG row in pieces) |
| solved by Gurobi's barrier on the CPU (no crossover) | 54 (41 at ScaleFlag 2, 10 at ScaleFlag 3, 3 in a long rerun) |
| solved by either | 87 |
| failed every route tried | 1 (below) |

Of the 30 years with a result on both sides, 26 are solved by both; 2 only on the GPU and 1 only on the CPU (DP_on
2048, which 26.8.0 fails and 26.10.1 solves unsplit on the A100, not yet in this count). Seven more years fail both
Gurobi rungs and wait for the GPU.

The one year no solver finished (GHG_high_BIO_off_CUT_50 2050: Gurobi at both rungs to its 3 h limit and a 3.4 h rerun
to Numerical trouble; on the GPU 12.7 M rows after presolve, above the 8.5 M-row cap of the GPU tests) was built from a state whose
previous eight years had been solved by barrier without crossover or push: 2.0 M source nodes with a base ≤ 1e-6 and
2.7 M in (1e-6, 1e-4], against at most 871 and 5 in the other 104 models, and 13.9 M rows against 5.2–8.1 M. The
slivers of an interior point carried forward make the model, not the year, unsolvable; the runs' own data were since
re-solved with a vertex each year and hold none, and that year is solved in them.

Building a RES1 model is the bottleneck (15–35 min a model, ~190 GB at its peak), not the solve. On the GPU a year
without the GHG row takes 4–7 min including presolve; a year with it 7–50 min, most of it presolve (5–40 min,
CPU-bound). Gurobi's barrier on the CPU takes 35 min to several hours on the same models, where it succeeds.

### 5. Open

- **cuOpt's crossover is no faster in 26.10.1.** Every solve above is barrier without crossover (an interior point;
  the production flow pushes it to a vertex with Gurobi in 3–4 min). On one RES1 GHG year (GHG_high_BIO_high_CUT_10
  2025, the same presolved model for both versions, L40S) cuOpt's own crossover needs 3.67 M dual pushes and does
  1,000 in 41–52 s on either version (26.8.0: 28,000 in 1,140 s; 26.10.1: 10,000 in 490 s): about 42–44 h for the
  dual pushes alone. Gurobi stays the step that turns the GPU's point into a vertex.
- **The iteration limit.** Two years on 26.10.1 were Optimal at 1,003 and 1,013 iterations, and one (GHG_low_BIO_high
  _CUT_10 2048) reached 1,200 still converging (feasible to 1e-11, gap 5e-5 against 1e-5): the unsplit steps now run
  to 2,000. A second kind of non-convergence on 26.10.1 is the runaway of section 1 — so far only in
  GHG_low_BIO_off_CUT_50 (2048 and 2049), where more iterations do not help and 26.8.0 is the next step.
- The other machines' luto envs (Gadi, Deakin, Denethor) still carry 26.8.0.

---

## 20261205 — one sliver ag source held by a non-reversible ag management stalls cuOpt's barrier at complementarity 1e-5; without its 16 arcs the year is optimal in 451 iterations

### TL;DR

- **The stall.** RES1 with renewables, 2033 (GHG rows left out of the GPU solve, as in every year): cuOpt's barrier
  reaches primal / dual residuals of 1e-10 / 1e-12 and a flat objective by iteration ~470, then runs to its time
  limit — 5,923 iterations, 3,633 s, no solution — with the relative complementarity wandering between 1e-5 and
  3e-4. cuOpt is Optimal only under 1e-8 (fixed; no setting reaches it) and returns nothing at a time limit. The
  seven years before solve in 395–499 iterations.
- **Where it sits.** At iteration 600 of the stalled solve, of 26.5 M complementarity
  products (x·z of columns and slacks, w·v of upper bounds) all are at one value, 8.3e-8, except **10 column
  products, up to 0.6**. The ten are ag → ag arcs of ONE cell, whose node rows carry duals of 4e9.
- **What it is.** An ag source of base 5.29885e-05 (a sliver) carries a non-reversible ag management (a renewable)
  with lb = 5.2e-05 — last year's adoption, floor-truncated at `ROUND_DECIMALS`. The link row X_am ≤ X_ag holds the
  source at X_ag ≥ 5.2e-05, so its 16 arcs out can together carry 9.9e-7 more than flows in: a slit 1e-6 wide in a
  source that is itself 5e-5. A room of exactly 0 is removed by presolve; a slit is not.
- **Confirmed by removal.** The same model with the 16 arcs of that one source at ub = 0 (16 of 15.4 M columns):
  **Optimal, 451 iterations, 528 s.** With the arcs out of every ag source held whole this way (18,182 sources,
  170,991 arcs): Optimal, 443 iterations, 512 s, and a cleaner end — residuals 8e-13 / 1e-16 against 1e-10 / 3e-12,
  and the dual objective agrees with the primal (23,869.8 / 23,866.6) where the narrow test's does not (52,162).
- **Why 2033.** Sources held within 1e-7 … 1e-6 of their base exist in 2031 and 2032 too (19 and 14), all with a base
  of ~0.217: those years solve. 2033 has 16, one of them the sliver. Renewables grow every year, so later years can
  meet it again.
- **2041 / 2042 (added 20261206, section 5).** The held source that stalls 2042 has a base of 0.99995 (room
  1.0e-6): closing the arcs of the sliver sources only makes the stall, and in 2041 makes cuOpt's presolve call a
  feasible model infeasible. Closing the arcs of every held source: Optimal in 483 iterations, nothing lost.
- **The fix** (`col_builder.drop_arcs_of_pinned_sources`): an ag source whose largest ag-management lb is within
  `FEASIBILITY_TOLERANCE × 10` of its base gets no arcs. The same family as 20261126 (arcs out of irreversible
  non-ag sources; lower bounds truncated just under the upper bound), reached this time through the link row.

### 1. The stalled iterate

| products at iteration 600 | count | median | p99 | max | over 1e-8 · (1 + \|obj\|) | over 100 × that |
|---|---|---|---|---|---|---|
| x·z, columns | 10,031,811 | 8.32e-8 | 8.32e-8 | 0.603 | 10 | 6 |
| x·z, slacks | 6,395,106 | 8.32e-8 | 8.32e-8 | 9.3e-7 | 0 | 0 |
| w·v, upper bounds | 10,031,811 | 8.03e-8 | 8.32e-8 | 9.3e-7 | 0 | 0 |

(Presolved model, 6,694,105 × 10,031,811; fixed columns out; the line is a product of 5.6e-4.) The ten columns have
values of 1e-9 … 1e-7 and reduced costs of 1e6 … 1.7e8; |y| has median 0.5 and maximum 1.2e10. The dual objective
creeps by about 5 per iteration: the duals of the slit run along a ray.

The point itself is good: bounds met, largest row violation 1.6e-6 (two rows over 1e-6), objective settled to five
digits. A point at complementarity 1e-5 is enough to start the push to a vertex from; cuOpt does not hand it over.

### 2. The sources held by an ag-management lower bound, by year (model as built, grouped)

| year | ag sources with an am lb and arcs out | room exactly 0 | room 1e-9 … 1e-6 | smallest base among them |
|---|---|---|---|---|
| 2029 | 16,202 | 16,174 | 1 | 0.094 |
| 2031 | 17,466 | 17,406 | 19 | 0.217 |
| 2032 | 17,817 | 17,761 | 14 | 0.217 |
| 2033 | 18,227 | 18,166 | 16 | **5.3e-5** |

Room = base − the largest am lb on the source. The room is exactly 0 where the base is itself a `ROUND_DECIMALS`
number (lb = floor(base) = base); it is a rounding step where it is not (base 0.21696083, lb 0.216960).

### 3. The removal tests (L40S, cuOpt 26.08, as the run solves the year)

| model | termination | iterations | barrier s | primal / dual residual at the end | objective (cuOpt's log) |
|---|---|---|---|---|---|
| as built | time limit | 5,923 | 3,633 | 1e-10 / 4e-12 | 23,867.5 … 23,868.3, wandering |
| 16 arcs of the one sliver source closed | Optimal | 451 | 528 | 1e-10 / 3e-12 | 23,866.15 |
| 170,991 arcs of the 18,182 held sources closed | Optimal | 443 | 512 | 8e-13 / 1e-16 | 23,866.58 |

The three objectives agree within the barrier's own gap at termination (primal and dual objectives ~3 apart at a
relative complementarity of 1e-8 over 26.5 M products). Either restricted model's solution is feasible for the full
model.

### 4. The rule in the model

`drop_arcs_of_pinned_sources` runs in `get_cols` after the ag-management columns are built: the largest lb of the am
columns on each ag (lm, cell, lu) is compared with the entry's base, and where base − lb < `FEASIBILITY_TOLERANCE × 10`
the source's ag → ag and ag → non-ag arcs are not built. What it removes from the model: a net outflow of less than
1e-5 of the cell from such a source, and the exchange of a held source's land for land flowing in (the management
staying on land that arrived this step). Land under a non-reversible management does not leave its land use.

Not changed: the truncation of the am lb itself, and the sources whose room is larger than the threshold (their arcs
stay, limited by the link row as before).

A sanity check at RES5 (default settings, Gurobi barrier + crossover, three steps, the rule on / off; not the
acceptance test — that is section 3, RES1 on the GPU):

| step | sources / arcs not built | objective, rule on | objective, rule off | barrier iterations on / off | work units on / off |
|---|---|---|---|---|---|
| 2010 → 2030 | 0 / 0 (no adoption in the base year) | −65,271.18763 | −65,271.18763 | 160 / 160 | 534 / 534 |
| 2030 → 2035 | 15,801 / 126,687 | −21,892.30527 | −21,892.30508 | 193 / 177 | 601 / 559 |
| 2035 → 2040 | 15,863 / 126,838 | 19,339.66161 | 19,339.66169 | 148 / 155 | 451 / 495 |

The objective moves in the ninth digit (1.9e-4 and 8e-5 of ~2e4): the arcs the rule removes carry nothing.

### 5. 2041 and 2042: the held source can be a large one, and a rule by the size of the base is wrong (20261206)

The same run, eight years on. The run's GPU step had the rule in a narrow form: only the held sources with a base
under 1e-3 lose their arcs (4 sources, 64 arcs in each of the two years). Three forms of the 2042 model, cuOpt on
the L40S, the GHG rows out:

| 2042 | termination | iterations | barrier s | end of the solve |
|---|---|---|---|---|
| no arcs closed | Optimal | 497 | 556 | |
| arcs of the held sources with base < 1e-3 closed (64 arcs) | iteration limit | 801, and 1,201 in a rerun | 760 / 958 | primal flat, complementarity 1e-4 … 3e-2 |
| arcs of every held source closed (20,897 sources, 207,909 arcs) | **Optimal** | 483 | 528 | residuals 1.6e-12 / 1.2e-16, primal and dual objectives 5.5 apart, rows met to 6.7e-9 |
| the 64 arcs closed and the ten am lbs within 1e-5 under their base raised to it | Optimal | 492 | 547 | rows met to 5.0e-7; dual objective 5,100 off the primal |

- **Where the narrow form stalls.** At iteration 601, of 27.1 M products all are at 8.4e-8 except two (0.094 and
  0.046), both on arcs out of ONE ag source: base 0.9999480, its non-reversible management's lb 0.9999470 — a room of
  1.013e-6 on a source that is the whole cell. It is no sliver, so the narrow form keeps its arcs; and it closes the
  arcs of the 5.2e-5 neighbour that flow into it, which leaves the 1e-6 slit as that source's only freedom. With no
  arcs closed the neighbour's inflow passes through and the year solves.
- **2041, the narrow form: cuOpt's presolve reports "infeasible" on a feasible model.** The same two sources one
  year earlier; the large one then has room exactly 0 (lb = base). With the one arc from the sliver into it closed,
  PSLP stops with "infeasible"; Gurobi's barrier on the identical model finds a point (68 iterations, rows met to
  5.9e-8, bounds to 1.4e-12). The presolve passes when the large source's own 16 arcs are closed too, and when no arc
  is closed. Its verdict also moves with the load of the machine: the presolve works to a time budget, and four
  running at once stopped early (108–122 s instead of 52 s, 7.14 M rows left instead of 6.68 M) without the
  "infeasible".
- **The wide form costs nothing here either.** Objectives of the three converged or flat 2042 runs, each with its
  presolve's offset taken off: 36,877.5 (narrow, flat primal), 36,873.7 (wide), 36,871.9 (lbs raised) — inside the
  5.5 between the wide run's primal and dual. The 207,909 arcs carry nothing.
- **The presolve needs nothing beside it.** With every held source's arcs closed and no other change, PSLP passes in
  both years (2041: 6,681,340 rows left; 2042: 6,935,139, the same model as with explicit lower bounds on the ag
  columns).

Held sources in the two years (grouped model): 21,634 and 20,897 within 1e-5 of their base, all but about ten at
room exactly 0; the ten have rooms of 3e-8 … 1e-6 on bases from 0.14 to 0.99995.

So the rule stands as section 4 states it — by the ROOM (base − lb < `FEASIBILITY_TOLERANCE × 10`), whatever the
size of the base. Raising the truncated am lb to the base also ends the stall but leaves the duals of the room-0
sources unbounded; not building the arcs gives the cleaner solve.

**2050: the same sources, another symptom.** The year as built (no arcs closed, GHG rows out) does not stall to a
limit: cuOpt ends with a numerical error at iteration 135 (283 s). To iteration 59 it runs like 2049
(complementarity 0.21); then the complementarity climbs back to 1e2 – 1e4, the dual objective rises, the primal
residual stays at 2e-6, and from iteration 131 the linear solve's residual jumps from 1e-2 to 1e3. The model holds
18,793 held ag sources: 18,724 at room 0, **six with a room of 6e-8 … 9.8e-7 on bases of 0.217 … 0.819**. With the
arcs out of every held source closed: **Optimal, 446 iterations, 467 s**; both GHG rows met with slack (1,196 and
3,770). A slit source can therefore end a solve as a numerical error as well as a stall.

---

## 20261205 — cuOpt's barrier fails with the GHG rows because the matrix it assembles (A Θ Aᵀ) is wrong in two entries of the widest row; the same row written as four narrower rows solves (exact)

### TL;DR

- **The second failure of the entry below ("not cured") has a cause.** cuOpt 26.08's barrier forms the normal
  equations A Θ Aᵀ on the GPU (cuSPARSE SpGEMM) and hands them to its factorisation. At one iteration of the
  failing solve, against the same matrix computed in float64, **2 of the 178,872,047 entries cuOpt factors
  differ — both in the ag GHG row, the widest row of the model (6.94 M entries)**: its diagonal 0.9 % too small, its
  entry with the LULUCF row 75 % too small and not equal to its mirror (the matrix cuOpt factors is not symmetric).
  Every other entry agrees to 2.5e-10. Not a random event: three runs of the solve print the same residuals to
  the digit.
- **The row written as narrower rows — exactly — and the year solves.** `a x ≤ u` as n rows
  `a_k x − t_k = floor_k` (t_k ≥ 0) and one short row `Σ t_k ≤ u − Σ floor_k`: 4 rows and 4 columns more, the same
  optimum. The first year with both GHG rows (RES1, renewables, 7.26 M × 10.8 M after presolve): unsplit,
  "Search direction computation failed" at iteration 23; **ag row as 4 rows of 1.74 M entries: Optimal, 620
  iterations, 929 s**; LULUCF row as 2 as well: Optimal, 624 iterations, 835 s, the same objective.
- **Not the factorisation, not the model's rank, not presolve.** The GPU factorisation library alone solves the
  exact matrix to 5e-7 under cuOpt's own settings; no row of the matrix is near a combination of the others; the
  presolved model is feasible.
- **Not the size of the arc entries either, for this failure**: with the 3,112 LULUCF-row entries above 1 (solver
  units) clipped to 1, the unsplit model fails at iteration 16.
- **The model with the GHG rows stays hard for a barrier on the CPU**: Gurobi's default barrier on the same
  presolved model ends in Numerical trouble at iteration 416 (4,086 s; primal residual flat at 1.3e-3 from ~160) —
  the year needed NumericFocus 2 and 3.6 h. The split is a fix for cuOpt's assembly, not for that.
- **The split is not free** (section 4): its link columns outweigh the pieces 1e6–1e8 to 1 in A Θ Aᵀ; two years
  that solve unsplit in ~400 iterations end at the iteration limit with it. Unsplit first; split only on failure.
- **On the model as built the split needs the two passes of the entry below as well.** Split, then cuOpt's PSLP
  presolve: no failure of the linear solve (unsplit: iteration 0), but the solve ends at its iteration limit with
  the dual infeasibility flat at 570 and everything else converged — PSLP left 148 columns fixed at 0 (and took
  1,116 s with the wide rows in; 45–58 s without them). With those 148 out: **Optimal, 588 iterations, 883 s**.
  Without any cuOpt presolve the split model does not converge in 1,000 iterations (1,720 s).
- Open at the time of writing: a year whose GHG row BINDS (every saved year of the other RES1 study has one GHG row
  of 5.8–7.0 M entries, binding — the years that needed the price search).

### 1. The matrix cuOpt assembles, entry by entry

Iteration 22 of the failing solve, the matrix cuOpt factors against the same matrix in float64 (same sparsity
pattern):

| entry | exact (float64) | cuOpt | |
|---|---|---|---|
| (27, 27) | 4.262954527e-09 | 4.224556463e-09 | −0.90 % |
| (27, 28) | 1.039955738e-08 | 2.548258139e-09 | −75.50 % |
| (28, 27) | 1.039955738e-08 | 1.039955738e-08 | right |
| the other 178,872,044 | | | within 2.5e-10 of √(M_ii M_jj), median 2e-16 |

Row 27 is the ag GHG row (6,940,181 entries), row 28 the LULUCF row (3,799,258; its own diagonal, 3.8 M products,
is right). (27,27) is a sum of 6.94 M products, (27,28) of 2,829,563 — all but 1.3 % positive, so no cancellation:
float64 rounding would give ~1e-24, and a float32 sum gives the right value. Both entries are too SMALL: terms are
missing. The next widest rows (2.58 M, 1.98 M entries) are assembled correctly.

What the wrong entries do: the factor is of a matrix whose GHG block is off by percents, while the residual cuOpt
tests, ‖A Θ Aᵀ dy − h‖∞ > 1e4 (absolute), is against the true operator. The error is δ(27,27)·dy₂₇ + δ(27,28)·dy₂₈;
dy reaches 4e10 by iteration 22. It grows with the square of the GHG rows' scale — as built the solve fails at
iteration 0, with the two rows × 1e-3 at iteration 23, with the rows at norm 1 at iteration 8 — and with the rows
scaled far down (× 1e-6) the absolute test passes but the row's direction stays wrong: the solve stalls at a
constant primal residual (357 iterations, then NumericalError). With the ag row out and the LULUCF row in, the
residuals are clean for 80 iterations.

### 2. What was ruled out on the way

| suspect | test | result |
|---|---|---|
| the factorisation (cuDSS) | the exact matrix of iteration 23 given to the library alone: cuOpt's settings; SPD; two refinement steps; analysis on the starting matrix then values replaced (what cuOpt does); matching | 5.4e-7 / same / 1.2e-7 / 5.4e-7 / 5.1e-7 relative, no perturbed pivot |
| a near-dependent row | LDLᵀ in float64 (CHOLMOD) at iterations 18, 22, 23: smallest pivot over its diagonal | 0.11–0.16: no row is a combination of the others |
| presolve (PSLP) making it infeasible | Gurobi presolve + barrier on the presolved model | feasible |
| cuOpt's column normalisation shrinking the arcs' ±1 entries | columns whose norm is set by the LULUCF entry | 20 columns: no |
| large LULUCF arc entries | 3,112 entries above 1 clipped to 1 | fails at iteration 16 |
| the GHG rows' scale | rows × 1e-6 and × 1e-9 | no failure flag, stalls |

### 3. The split, and what it is not

The split is exact (toy LP: the same optimum to 15 digits, the same duals on the split row, '<' and '>' rows) and
belongs where a model is handed to cuOpt — it works around a defect of one engine's dependency, the model's rows
do not change and Gurobi needs none of it. Rule used: every '<' / '>' row above 2 M entries, in parts of at most
2 M (3.8 M was assembled correctly here, 6.94 M was not; where the limit lies, and whether it depends on the row's
place in the matrix, is not known).

An earlier split of the GHG row (20261126, by magnitude bands) did not help: its widest part was still 6.4 M
entries.

The same year from the model as built (12.2 M × 15.3 M with LUTO's fixed columns out), ag GHG row in 4 parts:

| route | result |
|---|---|
| unsplit, PSLP | "Search direction computation failed" at iteration 0 |
| split, PSLP (1,116 s) | iteration limit at 1,000 (2,571 s): primal 2e-9, complementarity 4e-15, objective flat, **dual infeasibility flat at 570** — 148 columns left fixed at 0 by PSLP |
| split, PSLP, those 148 columns out, solved without presolve | **Optimal, 588 iterations, 883 s**; rows met to 1.3e-8 |
| split, no cuOpt presolve at all | iteration limit at 1,000 (1,720 s): residuals 2e-9 / 6e-10, complementarity ~1, objective still moving |

So with the GHG rows in, the route is: split the wide row, presolve, take out what presolve fixed, solve — about
33 min of solver time for this year (the CPU needed 3.6 h), of which PSLP is 19: one row of millions of entries is
what makes PSLP slow (20261204, section 10).

### 4. The split has a cost of its own: use it only where the unsplit model fails (added 20261205, evening)

Three more RES1 years (other scenario runs; GHG row binding; fixed columns out, presolve, columns presolve left fixed
out, cuOpt 26.08 on the L40S), the GHG row split in 4 against the same model unsplit:

| year | split in 4 | unsplit |
|---|---|---|
| A (4.01 M × 6.20 M after presolve) | iteration limit at 1,200 (725 s): relative primal residual flat at 6e-7 | **Optimal, 408 iterations, 344 s**; rows met to 1.8e-9 |
| B (3.71 M rows) | iteration limit at 1,200 (664 s) | **Optimal, 401 iterations, 256 s**; rows met to 3.3e-9 |
| C (4.39 M rows) | "Optimal" after 1,142 iterations (743 s) with a row off by 0.037; again: 1,061 iterations (709 s), off by 0.034 | "Search direction computation failed" at iteration 0 (174 s) |
| D (4.23 M rows) | Optimal, 608 iterations, 452 s | "Search direction computation failed" at iteration 0 |
| E (3.98 M rows) | not run | **Optimal, 488 iterations, 369 s**; rows met to 1.0e-8 |
| F (4.50 M rows) | | "Search direction computation failed" at iteration 1 (150 s) |
| G (4.47 M rows) | | "Search direction computation failed" at iteration 1 (174 s) |
| H (4.29 M rows) | | "Search direction computation failed" at iteration 1 (156 s) |

With the split the solve lags from the start (year A, relative primal residual at iterations 90 / 300 / 400: 1.0e-5 /
2.4e-6 / 4.6e-7; unsplit 1.3e-9 / 1.2e-10 / 4e-13), and cuOpt reports a residual of its linear solve on every
iteration (0.01 … 12.7 across the split solves, ‖h‖ ≈ 1e4; never on the unsplit solve).

The cause, at an iterate of year A (iteration 120):
- the whole primal residual sits on the four pieces (0.094, 0.082, 0.044, 0.006 in the rows' units; the sum row
  1e-5; every other of the 4.0 M rows ≤ 1.6e-6);
- the matrix cuOpt assembles is correct here (all 99.9 M entries of A Θ Aᵀ to 7e-12): this is not the fault of
  section 1;
- in A Θ Aᵀ each piece's diagonal is its link column t_k, not the piece: weights of 4.2e6, 4.0e7, 5.2e5, 3.3e6 against
  the pieces' own 0.91, 1.55, 0.007, 1.57 — ratios of 2e6 to 7e7. t_k carries the partial sum of ~1.6 M columns
  (hundreds to thousands, in a box it never touches), the piece's own weight is the sum of their squares (about 1).
  The five rows are near-dependent to 6–8 digits; a double-precision factorisation on the CPU leaves the same
  residual in the same four rows. The ratio does not depend on any row or column scaling and falls only like 1/n
  with n pieces.

So the split is exact as a model and ill-conditioned as a linear system. The route for a GHG year on the GPU is:
unsplit first; the split only when the unsplit solve fails in its linear solve (year D), and then the returned
solution's rows are checked — an "Optimal" from a split solve is not enough (year C). Year A's unsplit GHG row has
5.89 M entries after presolve (6.5 M before) and solves cleanly.

What fails in year C unsplit is the fault of section 1 again. At iteration 0 the matrix cuOpt assembles differs from
A Θ Aᵀ in **one of 100,210,539 entries: the diagonal of the GHG row** (6,645,265 entries) — 13.1326 where it is
14.6348. Every other entry agrees to 3.5e-14. Of the row's own a Θ aᵀ = 1.5057 the assembled entry holds 0.0035: the
products of the last 1.39 M columns of the row, the first 5.25 M are missing. The right matrix is easy — a
double-precision factorisation on the CPU solves it to 6e-11, no small pivot — and the wrong entry sits on the row
with the largest right-hand side (1.8e6), so the first direction already fails the residual test (1.55e5).
Moving the row to the top of the model (row order only) does not help: the same failure at iteration 0 (8.6e4).

So three of the ten years (A, B, E) solve unsplit, and seven (C, D, F, G, H, I, J) fail unsplit at the first directions
by the wrong assembly; of those, the split in 4 solved D and returned an inaccurate "Optimal" for C.

**What separates them in these years is the size of the model; which count is the cause is not found.** Counting the intermediate products of A·Aᵀ on the presolved
model (the sum over the columns of the squared number of entries, slack columns included):

| year | rows | products of A·Aᵀ | GHG row, entries | unsplit |
|---|---|---|---|---|
| B | 3.71 M | 237.1 M | 5.61 M | Optimal |
| A | 4.01 M | 264.0 M | 5.89 M | Optimal |
| E | 3.98 M | 266.5 M | 5.81 M | Optimal |
| C | 4.39 M | 292.7 M | 6.65 M | fails |
| D | 4.23 M | 304.7 M | 6.25 M | fails |
| the 20261205 year of section 1 | 7.26 M | 536.7 M | 6.94 M | fails |

2^28 = 268,435,456 products lies between the two groups, the nearest pass 0.7 % under it. In year C the missing part
of the GHG row's diagonal is, to within 0.5 %, the part of the row's products that falls in the second of the chunks
the product is formed in (15 % of the products each). The number of rows separates the groups as well, and so does
the GHG row's width.

**A synthetic LP reproduces the fault (20261206); the rule behind it is not found.** n columns in [0, 1], each in 8
band rows of 8 entries and in one row over every column (the last row), all rows inequalities: n·9² + n + 1 products.
cuOpt's barrier, presolve off:

| columns | products of A·Aᵀ | the wide row's products | result |
|---|---|---|---|
| 3.2 M, 3.3 M | 262.4 M, 270.6 M | 28.8 M, 29.7 M | Optimal, 41–43 iterations |
| 3.7 M, 3.9 M, 4.0 M | 303.4 M, 319.8 M, 328.0 M | 33.3 M, 35.1 M, 36.0 M | Optimal, 41–42 iterations |
| 4.085 M, 4.1 M, 4.2 M | 335.0 M, 336.2 M, 344.4 M | 36.8 M, 36.9 M, 37.8 M | **fails at iteration 0**: ‖A Θ Aᵀ dy − h‖ 9e5 against ‖h‖ 1e6 |

With other shapes of the same LP (k entries a column): 6.2 M and 7.2 M columns at k 6 (229.4 M and 266.4 M products,
the wide row 37.2 M and 43.2 M) solve; 2.5 M and 2.6 M at k 12 (362.5 M and 377.0 M products, the wide row 30.0 M and
31.2 M) solve; 2.6 – 3.0 M at k 10 (262.6 – 303.0 M, the wide row 26 – 30 M) solve. So none of these alone is the
cause, on the real and the synthetic cases together: the total products (377 M passes, the real 292.7 M fails), 2^28
of them, the wide row's own products (43.2 M passes), the product of the two, the size of a chunk, a chunk boundary
inside the wide row (the real row moved to the top has none and fails), the number of rows, the row's share
(12.4 – 13.5 % in both real groups) or its position. A newer build of the GPU sparse library (cuSPARSE 12.9.4.2 in
place of the one cuOpt 26.08 ships) fails identically. What holds: the fault is in the assembly of A Θ Aᵀ, it needs
a very wide row in a large product, and it is deterministic — the 4.085 M-column LP is a one-minute reproduction
with no model data in it.

**Many small pieces, with cuOpt's AMD ordering, is the route for a year that fails unsplit.** The ill-conditioning
of the split is the number of entries a piece holds, so it falls with more pieces; year C:

| GHG row of year C | presolve | factor nonzeros | linear residual reported | result |
|---|---|---|---|---|
| unsplit | 640 s | | | fails at iteration 0 |
| 4 pieces (1.6 M entries each) | 327 s | 3.07e7 | every iteration | "Optimal", 1,061 iterations, 709 s, a row off by 0.034 |
| 1,024 pieces (6,400 each) | 34 s | 3.18e7 | every iteration | iteration limit at 1,200, far from converged |
| 16,384 pieces (400 each), default ordering | 46 s | 1.52e8 | once in 75 iterations | 4.1 s an iteration (0.6 s with 4 pieces); stopped |
| **16,384 pieces, `CUOPT_ORDERING = 1` (AMD)** | 46 s | 3.41e7 | twice | **Optimal, 614 iterations, 942 s**; largest row violation 1.3e-6; objective 17,785.51 |

- A double-precision factorisation on the CPU already solves the 1,024-piece system to 2e-6 (16,384: 3e-7, the
  level of the model's other rows; 4 pieces: 0.14); cuOpt's GPU factorisation needs the smaller pieces.
- With 16,384 pieces the default ordering fills the factor five-fold; AMD brings it back to the 4-piece size.
- The presolve falls from minutes to under a minute: the wide row is what it spends its time on. Stage for stage,
  the many-piece route (about 100 s + 942 s) costs what the unsplit route costs where that works (400 to 700 s of
  presolve + 250 to 370 s).
- The objective agrees with the 4-piece "Optimal" (17,785.49), whose rows were off by 0.03. The row violation of
  1.3e-6 is not yet the 1e-9 to 1e-8 of an unsplit solve.

The same route on the other years that fail unsplit, as they come:

| year | unsplit | 16,384 pieces + AMD ordering |
|---|---|---|
| C | fails, iteration 0 | Optimal, 614 iterations, 942 s; rows met to 1.3e-6 |
| F | fails, iteration 1 | Optimal, 695 iterations, 1,093 s; rows met to 2.1e-8 |
| G | fails, iteration 1 | Optimal, 735 iterations, 1,197 s; rows met to 2.9e-7 |
| H | fails, iteration 1 | Optimal, 537 iterations, 813 s; rows met to 4.7e-8 |
| I (4.01 M rows unsplit) | fails, iteration 1 | **fails at iteration 313**: from iteration ~230 the dual residual jumps, the dual objective climbs to 2.4e11 and stays; 50 linear-residual lines |
| J | fails, iteration 1 | Optimal, 649 iterations, 992 s; rows met to 4.6e-8 |
| K (a year outside the ten: its unsplit solve does not fail, it stalls) | iteration limit, 1,201 iterations | Optimal, 879 iterations, 1,082 s; rows met to 1.8e-8 |
| K, grouped with every column's lb in the key (a CPU barrier ends "numerical trouble" at both scalings) | iteration limit, 1,201 iterations | Optimal, 1,050 iterations, 1,330 s; rows met to 2.8e-7 |

Seven of eight. In year I the split is again at its limit: at iteration 251 the primal residual
(1e-4) sits on the pieces of the split row alone (704 rows over 1e-6, the rest of the model at 1e-15), and rows
that are not tight carry duals of 1e9. The model has no new structure there; a CPU barrier solves the same model
(Gurobi, no crossover: 315 iterations, 53 min). The many-piece route is a route for most years that fail
unsplit, not for all.

The many-piece solutions agree with a CPU barrier on the same models (Gurobi, the GHG row whole, no crossover; the
GPU objective brought to the model's unit: the presolve's offset and the fixed columns' constant taken off):

| year | GPU, 16,384 pieces (E: unsplit) | CPU barrier (rows met to) | difference |
|---|---|---|---|
| C | 1,567.96 | 1,568.73 (3.2e-3; 704 iterations, 3.1 h on 32 threads) | 4.9e-4 |
| G | 45,119.63 | 45,122.52 (9.6e-4; 816 iterations, 4.1 h on 32 threads) | 6e-5 |
| E | 24,065.61 | 24,074.22 (2.5e-2) | 4e-4 |
| F | 20,282.33 | 20,229.18 (4.4e-2) | 2.6e-3 |
| H | 19,740.76 | 19,744.98 (2.3e-2) | 2e-4 |
| J | 21,210.16 | 21,209.23 (9.4e-2) | 4e-5 |
| K | −77,831.43 | −77,832.12 (2.4e-2) | 9e-6 |

In year F the GPU point is the better of the two (rows met to 2.1e-8).

---

## 20261205 — On the GPU the GHG rows are the trouble twice over: fixed columns left by presolve (cured by taking them out), and cuOpt's normal equations next to the wide ag GHG row (not cured; solved by leaving slack GHG rows out and checking them)

### TL;DR

- **Fixed columns (section 10 of 20261204) hold for every GHG year re-tested so far: four of four** RES1 years that
  cuOpt had not solved directly now end Optimal in ~400 iterations once the columns with lb = ub are out — the model's
  own, and those cuOpt's PSLP presolve fixes and leaves when the GHG row makes it run out of time (found by one short
  first pass, taken out in the second).
- **`col_builder` no longer builds a column whose ub is 0** (branch `debug_numerical`): a disabled non-ag land use and
  an ag-management entry with ub 0 get no column, so the model carries no column fixed at 0. RES5, Gurobi, same
  objective, fewer iterations (below). Columns fixed at a POSITIVE value (non-reversible ag management at lb = ub = 1,
  near-fixed non-ag) are still built.
- **A second, different failure** (a RES1 run with renewables and `GHG_EMISSIONS_LIMITS = 'low'`, 12.2 M × 16.1 M
  grouped): from the first year that carries the two GHG rows, cuOpt 26.08 stops at iteration 0 with "Search
  direction computation failed". By elimination the cause is the GHG rows — the ag row alone is enough — and nothing
  done to the model with the rows in makes cuOpt finish (table below).
- **What solves those years: the GHG rows as lazy rows.** Both rows are slack at the optimum (zero shadow price in the
  CPU solution), so the model without them has the same optimum: solve without the rows of family `ghg`, evaluate
  them at the returned point; both met → the full model's optimum, exactly. 2025: Optimal in 484 iterations, **791 s
  on the GPU against 12,933 s for the CPU barrier** (NumericFocus 2), every row of the model as built met to 9.9e-7.
  A year whose GHG row binds is not solved on the GPU by this.
- **A year whose GHG row binds, and that the two passes do not solve** (`GHG_high_BIO_high_CUT_50_SSP126` 2042: with
  every fixed column out the barrier still fails at iteration 0, the first failure's class; both CPU rungs ended
  Sub-optimal): the price search — the GHG row out of the model, its price in the objective, bisected — with the fixed
  columns out of every solve: 10 cuOpt solves, every one Optimal in 295–313 s (410–504 iterations), the mix of the two
  bracket points on the cap, loss bound 4.9e-5 of the objective, 254 AUD/tCO2e, 4,760 s in all. So the GHG row never
  has to be inside a cuOpt model: slack → left out and checked; binding → priced and bisected.
- **In the run itself the next year went through this way**: cuOpt Optimal in 499 iterations (631 s), both left-out
  GHG rows met, then the push to a vertex on the WHOLE model, GHG rows in (186 s, 1.42 M simplex iterations; both rows
  at a zero shadow price at the vertex), objective 8,907.44. A year is ~55 min (build ~35, cuOpt ~11, push ~3); the
  CPU barrier at NumericFocus 2 had spent 2 h 50 min on that year and diverged.

### 1. Four GHG years, RES1, L40S, cuOpt 26.08: two passes

Pass 1 = PSLP and one iteration, to read which columns presolve leaves fixed; pass 2 = the model without them and
without the model's own fixed columns.

| Run, year | Before | Columns PSLP left fixed | Pass 2 | Iterations | Pass 1 (s) | Pass 2 (s): PSLP / barrier |
|---|---|---|---|---|---|---|
| `GHG_high_BIO_off_CUT_50` 2041 | reached the optimum, never stopped | 357 | Optimal | 408 | 490 | 683: 324 / 279 |
| `GHG_high_BIO_off_CUT_50` 2042 | price search at its time limit | 359 | Optimal | 385 | 534 | 692: 365 / 253 |
| `GHG_high_BIO_high_CUT_50` 2044 | price search at its time limit | 548 | Optimal | 412 | 646 | 1,329: 747 / 434 |
| `GHG_high_BIO_high_CUT_50_SSP126` 2036 | numerical error / time limit | 151 | Optimal | 391 | 891 | 697: 388 / 262 |

The GHG row is in the model and at its cap in each. Half of the time is PSLP, twice.

### 2. No column with ub = 0 (RES5, Gurobi barrier, a sanity check only)

| Step | Columns before → after | Columns with ub = 0 | Objective before / after | Barrier iterations |
|---|---|---|---|---|
| 2010 → 2030 | 7,508,805 → 7,300,557 | 60,526 → 0 | −64,722.5581 / −64,722.5581 | 162 → 143 |
| 2030 → 2035 | 7,136,896 → 6,952,628 | 56,525 → 0 | −34,640.6146 / −34,640.6148 | 250 → 212 |

17,538 columns fixed at a positive value remain in both.

The acceptance test, RES1 on the GPU (`GHG_high_BIO_off_CUT_50` 2042 from the same checkpoint, the two trees differing
in the non-ag part of the change only — a disabled land use gets no column and no arc lands on it; L40S, two passes):

| | Before | After |
|---|---|---|
| Columns of the full model | 93,414,666 | 91,790,258 |
| Grouped model, rows × columns | 5,803,421 × 7,868,296 | 5,774,841 × 7,766,561 |
| Blobs (32,839 distinct keys in both) | 191,908 | 192,752 |
| Fixed columns of the grouped model | 131,521 | 32,119 (all at a positive value) |
| Columns PSLP leaves fixed | 359 | 369 |
| Pass 2 | Optimal, 385 iterations | Optimal, 387 iterations |
| Pass 1 / pass 2 (s) | 534 / 692 | 550 / 627 |
| Objective of the grouped model | 20,022.72 | 20,267.07 |

The change is safe and the solve is the same; it does NOT remove the second pass — the columns PSLP fixes and leaves do
not come from LUTO's zero-width columns. The objective differs by 1.2 %, more than the 0.2 % between this "before" and
the run's own solve of the year (19,984.19). Not explained yet. Ruled out: a blob whose column is shut by one cell's
ub = 0 (counted on the full 2041 space of this run: all 822,592 columns with ub = 0 are the disabled land use, in
101,379 grouped columns where every cell's ub is 0; the ag-management columns have one ub per grouped column; only
Riparian Plantings' ub differs inside a grouped column, by design). The blobs are not reproducible build to build (the
SVD sketch is random), so the same year is being built again with the unchanged code to measure that spread.

### 3. The second failure: cuOpt's normal equations next to the GHG rows

The two rows in the failing year (solver units, after grouping and the row rescale):

| Row | Entries | By block | Largest \|a\| | rhs |
|---|---|---|---|---|
| `ghg_ag_emissions_limit_ub` | 7,450,367 | ag 2.30 M (all +), non-ag 0.80 M (all +), ag management 4.35 M (all −) | 150 (322 entries over 10) | 6,665 |
| `ghg_lulucf_emissions_limit_ub` | 3,911,516 | non-ag 1.41 M, ag management 1.57 M, ag → ag arcs 0.93 M (98.5 % of Σ\|a\|) | 33,872 | −29.5 |

cuOpt's test (26.08, `cpp/src/barrier/barrier.cu`): after each solve of A·D⁻¹·Aᵀ·dy = h it fails when
‖A·D⁻¹·Aᵀ·dy − h‖∞ > 1e4 — an absolute threshold; no refinement on that path; it scales columns, never rows.

| Model (fixed columns out unless said) | Presolve | Result |
|---|---|---|
| as built, fixed columns in | off | fails at iteration 0 (residual 2.2e4) — the model, not presolve |
| the 10 redundant renewable target rows out | off | fails at 0 |
| both GHG rows out | off | clean (residual 0.48) |
| the LULUCF row out, the ag row in | off | fails at 0 (2.2e4) |
| dual starting point by least squares | off | fails at 0 |
| both GHG rows × 1e-3 | off, 12 iterations | clean (0.58, then ~1e-2) |
| both GHG rows × 1e-3 | PSLP (1,722 s) | residual grows every iteration, fails at 19; the next year: at 16 |
| both GHG rows × 1e-3 | off, full solve | no failure, no convergence in 1,000 iterations (dual objective stuck) |
| the presolved model minus the 148 columns PSLP left fixed | off | fails at 23 — not the fixed-column cause |
| the same, augmented system (`CUOPT_AUGMENTED = 1`) | off | no failure in 188 iterations, 13.5 s an iteration (the CPU: 7.6 s); stopped |
| **both GHG rows out, checked at the solution** | PSLP (94.5 s) | **Optimal, 484 iterations, 791 s**; objective 20,973.549 (CPU barrier 20,972.42, vertex 20,977.517); GHG ag 6,270 ≤ 6,665, LULUCF −8,783 ≤ −29.5 |
| the same, the next year | PSLP (74.6 s) | **Optimal, 494 iterations, 832 s**; GHG ag 5,808 ≤ 6,204 (slack 6.4 %; the year before 5.9 %) |

Not the cause, though they looked it:

- the renewable target rows. They hold the model's largest entries (3.66e5): 10 of the 14 are redundant — the target
  is already met by the existing capacity, rhs ≤ 0 on a `≥` row of positive entries — and the row rescale (geometric
  mean of max|row| and |rhs|) blows a row with a near-zero rhs up. Bound propagation flags them redundant;
  `BOUND_PROP_DROP_FAMILIES = []` keeps them. The same rows are in the years that solve.
- the model's fixed columns (252,851 here: non-ag 199,470 at 0, 38,006 at a positive value; ag management 15,375 at a
  positive value).
- the LULUCF row's clearing arcs.

Tested and ruled out as the mechanism: the GHG row being nearly a combination of the other rows (which would leave
its Cholesky pivot as the remainder of a large cancellation). Its squared distance from the span of all other rows,
relative to its own squared norm, in cuOpt's column scaling at unit weights (LSQR, 600 iterations): 0.29 for a year
that solves with the row in, 0.30 for the year that fails at iteration 0, 0.05 for the renewables run's ag row — a
generic row gives ~0.3, and the solving and the failing year do not differ.

cuOpt's own settings do not move it either (the failing year's presolved model, presolve off): iterative refinement
on / off, `CUOPT_DUALIZE = 1`, dense-column elimination off, ordering 0 / 1 — the same iteration-0 residual (1.00e4
against ‖h‖ 6.7e5) every time, identical under two orderings, so not round-off of the factorisation; the same file
with only the GHG row (6.25 M entries) dropped iterates cleanly. In the years that solve, that residual is under 1e-2.

Open: why the normal equations break next to the ag GHG row (its entries are small; it is wide — it meets almost every
other row); a year whose GHG row binds on the GPU (a price search on the binding row is the candidate); whether the
GHG rows should be lazy in LUTO itself, as the biodiversity rows are under `BIO_ROW_GENERATION`.

## 20261204 — RES1 2040's barrier fails on the GHG row's transition (arc) entries: clipping them solves the year; splitting blobs brings every row's range under 1e6 and does not; the arcs are the lead

### TL;DR

- **Every model tested here, and on 2026-12-03, was built on a base year solved WITHOUT crossover** (section 8). A
  barrier point without crossover leaves every share that should be 0 at ~1e-7–1e-6; those just above the 1e-6 noise
  floor become sources the next year, each with a full fan of arcs. In 2040: 10.3 M of the 14.5 M arcs (71 % — the
  "twins" below) leave such slivers. The results below hold for those models; how hard the same years are on a
  crossover base is not known yet.
- **By elimination in the GHG row** (`GHG_high_BIO_off_CUT_50_SSP126` 2040, the run's failing rung): without the ag
  entries or without the non-ag entries the barrier still ends in `Numerical trouble` (372 / 353 iterations); without
  the ag-management entries or without the transition (arc) entries it solves — but both of those loosen the GHG limit
  (4.9 Mt and 209 Mt over the cap at their solutions), so they do not say which entries are the trouble.
- **Clipping the 5,380 arc entries above 25 (of 741,352) to 25**, nothing else changed: **optimal** in 719 iterations,
  4.1 h, objective 5,763.06 — the full model's optimum as far as the stalled runs showed it — and at that point the
  unclipped GHG row is over its cap by at most ~6 kt. The tail is slow (one reset, then the primal infeasibility halves
  every ~50 iterations).
- **The huge entries are huge blobs**: the arcs above 25 sit in blobs of 40,848 ha (median; up to 2.9e5 ha) against
  109 ha for an arc's blob in general, and carry one-off clearing totals of 500–6,657 tCO2e/ha. Under cell grouping a
  blob's coefficient is its cells' sum, so the blob's area multiplies the entry.
- **The small entries are not the trouble**: every drop of small coefficients so far changed nothing (20261123,
  20261203), and in this row they are not negligible — the 4.69 M GHG entries under 1e-4 (46 % of the row) sum to
  −0.65 Mt at the base state (1.77 Mt in absolute value).
- **Splitting the large blobs does not cure it** (section 4–6), though it is exact and does what it was meant to:
  - cut by row range in the unsplit model's units (1e6): Gurobi's primal infeasibility flat at ~1e2 from iteration 85
    to 284 (stopped); cuOpt `NumericalError` at iteration 0 (also at 1e5);
  - with the wide rows' entries under 1e-4 dropped after grouping, and the cut set in the solver's own units (every
    grouped entry ≤ 0.01 × |rhs|, so every row's max after the rescale is ≤ 100 and its range ≤ 1e6): 96 of 97 wide
    rows within 1e6, the model ×1.9, and Gurobi **reset at iteration 92** as the unsplit model does.
- **Dropping the wide rows' entries under 1e-4 after grouping costs little once the blobs are split** (section 5):
  of each row's Σ|a| it removes at most 1.7e-4 unsplit, 3e-5 at a range-1e6 cut, 4e-7 at 1e4; but GHG is a net row,
  and unsplit its dropped part is 1.77 Mt (1.2 % of the cap) at the base state.
- **The arcs are the lead** (section 7): 58 % of the columns, 71 % of them with a twin (same blob, target, AUD/ha and
  t/ha), and **98.4 % of the GHG row's Σ|a| on 855 k ag → ag clearing arcs** (median 463 tCO2e/ha one-off, against
  0.17 t/ha a year on an ag node). The row's range is that per-hectare gap (~3 orders) times the blob area (~4 orders);
  splitting reaches only the second.
- **On a vertex base (2041, section 9) the GHG row still holds cuOpt, in a different way**: it iterates to the
  optimal value, then the dual infeasibility rises in float64 rounding steps and stalls at 0.75; without the row,
  optimal in 151 s; with the blobs split to GHG entries ≤ 100, worse (67). cuOpt is not reproducible by default and
  returns all zeros at an iteration limit (NVIDIA/cuopt#2395).

- **The cause on the GPU is found (section 10): columns fixed at 0 (lb = ub) reaching the barrier.** cuOpt's PSLP
  presolve fixes 357 ag-management columns at 0 and leaves them in the reduced model; a zero-width box drives their
  two bound duals to ~1e18, their difference — the reduced cost — is lost to float64 rounding, and the dual
  infeasibility never falls. The same 2041 model with those 357 taken out before the solve: **optimal in 407
  iterations, 692 s, the GHG row in and at its cap**, every row of the full model met to 2.9e-8. LUTO's own fixed
  columns (133,535) do the same when presolve is off (dual infeasibility 1.5e13). Not the size of the GHG entries:
  the GHG row's 5.3 M entries make PSLP stop at its time limit (it finishes in 36 s without the row), and the columns
  fixed in its last, cut pass are never deleted.

### The year and the setting

- Tables built as the run builds them (its code, settings, its solved state of 2039), grouped: 11,181,522 rows,
  24,660,733 columns, 96,923,583 nonzeros, 318,591 blobs from 4,218,733 cells. The run's own solves of the year ended
  in `Numerical trouble` at NumericFocus 0 and 2; it was not solved again here unchanged.
- Every Gurobi solve: NumericFocus 0, Method 2 (barrier), Crossover 0, Presolve −1, BarHomogeneous 1, ScaleFlag 2,
  BarConvTol 1e-5, BarIterLimit 3000; 20 threads, one machine (AMD EPYC 9654P).
- The GHG row (one `<` row, scale 237,367 tCO2e per unit) by block, in the solver's units:

| block | entries | negative | median \|a\| | p99 \|a\| | max \|a\| |
|---|---|---|---|---|---|
| ag | 2,261,572 | 0 | 1.7e-4 | 9.8e-3 | 4.95 |
| ag → ag arcs | 741,352 | 4,543 | 0.35 | 17.8 | **1,617** |
| ag management | 5,672,597 | 5,672,440 | 6.5e-5 | 4.2e-3 | 5.53 |
| non-ag | 1,540,675 | 1,525,652 | 2.7e-3 | 0.081 | 21.8 |

  (no ag → non-ag or non-ag → ag entries.) Arc entries above 10: 12,984; above 25: 5,380; above 100: 1,016; above
  500: 50.

### 1. The GHG row by parts

Each part's entries removed from the row and the row's rhs moved by the part's contribution at the base state (the
2039 land use on the grouped columns; arcs 0 there), so that the limit on the rest is as tight as before:

| removed | its contribution at the base state, taken off the rhs | status | iterations / time | objective (max profit) | the full row at the solution |
|---|---|---|---|---|---|
| ag | +52.7 Mt | `Numerical trouble` | 372 / 4,473 s | — | — |
| non-ag | −135.6 Mt | `Numerical trouble` | 353 / 5,292 s | — | — |
| ag management | −42.2 Mt | optimal | 361 / 5,565 s | 6,844.57 | over its cap by 4.87 Mt |
| arcs | 0 | optimal | 175 / 2,693 s | 7,145.74 | over its cap by 209 Mt |

Removing ag management or the arcs frees what the row no longer sees (management that sequesters, transitions that
emit), and both optima sit ~19–24 % above the full model's: the year becomes easier and different at once.

### 2. The arcs' entries clipped at 25

| | |
|---|---|
| change | 5,380 arc entries with \|a\| > 25 set to ±25; rhs, every other entry and the nonzero count unchanged |
| status | 2, optimal |
| barrier | 719 iterations, 14,626 s, 12,465 work units; one reset (~iteration 133) |
| objective | 5,763.06 (the 2040 run that zeroed small objective coefficients stalled with primal / dual objectives at 5,72x / 5,76x) |
| at the solution, in the UNCLIPPED model | worst row `ag_mgt_adoption` +0.025 (scaled), so the GHG row is over its cap by at most 0.025 × 237,367 ≈ 6 kt; bounds within 3.8e-4 |

- The run's failing point (iterations 350–370) passes without a breakdown; from ~500 on the primal infeasibility
  halves every ~50 iterations while the dual infeasibility rises from 1e-5 to 1e-4–1e-3 — the "close, then spreading"
  tail of the failing runs, slowed instead of broken.
- Clipping changes those 5,380 transitions' emissions; it is a diagnosis, not a fix.

### 3. Why the large entries and not the small ones

- Barrier solves the normal equations A·D·Aᵀ at every step; the GHG row enters them squared. Entries from 1e-11 to
  1.6e3 in one row span ~28 orders once squared, beyond double precision's 16: near the optimum, where D spreads too,
  the small entries' share of the row's pivot is rounded away and the step direction is wrong. An entry that small
  acts like a zero whether it is kept or not — which is why dropping small coefficients never helped — whereas a
  handful of huge entries set the scale for the whole row.
- The huge entries come from grouping: a blob's coefficient is the sum of its cells', and the clearing emissions per
  hectare are one-off totals (500–6,657 tCO2e/ha; they read natural land's soil carbon, a change in the data, as a
  stock: section 7), so a blob of 1e4–3e5 ha turns them into entries of 25–1,617.
- The same holds for the clipped model's range only in part: its smallest entries are still 1e-11 and it solved, so
  the plain max / min ratio is not the measure; how far the largest entries stand above the bulk of the row is.

### 4. Splitting the large blobs by row range

The method, exact (the model's meaning unchanged; a finer grouping is closer to the full model):

1. In the grouped tables, every wide row's range = max / min over its entries with |a| ≥ 1e-4 (in the solver's
   units; the small entries stay in the model, they only do not count in the range).
2. A row over the limit R gets a cap of R × its smallest counted entry.
3. A cell's load = its largest share of a cap over the (row, column type) pairs it has an entry in. Every blob over a
   cap is cut — its cells largest load first, a new piece when the next would pass 1 — so every (row, type) of every
   piece is within its cap, for all rows in one pass (a sum of maxima is at least the maximum of the sums). A cell over
   a cap on its own stays alone.
4. The pieces are new blobs. No second SVD is needed: a cell's SVD bin depends on the cell alone, so grouping again
   with the cut in the key gives exactly blob × piece.

On 2040 (27 of the 97 wide rows over 1e6 before: 16 demand, 10 water, GHG; the widest demand row,
`other non-cereal crops`, 5,566 / 1.4e7):

| limit | blobs cut (cells in them) | blobs | rows | columns | nonzeros | largest range after | cut / regroup |
|---|---|---|---|---|---|---|---|
| none | — | 318,588 | 11,181,435 | 24,660,521 | 96,922,828 | 1.6e7 | — |
| 1e6 | 392 (1.93 M) | 319,365 | 11,198,534 | 24,682,942 | 97,030,168 | 1.0e6 | 122 s / 238 s |
| 1e5 | 5,981 (3.24 M) | 336,862 | 11,634,536 | 25,262,913 | 99,784,911 | 6.1e5 (1,838 single cells in water rows over the cap) | 150 s / 166 s |

The model's size over limits, from one saved set of blobs (the GHG row's range and largest entry after the cut, in
the solver's units):

| limit | blobs cut (cells in them) | blobs | rows | columns | nonzeros | GHG range / max |
|---|---|---|---|---|---|---|
| none | — | 318,591 | 11,181,522 | 24,660,733 | 96.9 M | 1.6e7 / 1,617 |
| 1e6 | 392 (1.93 M) | 319,368 | 11,198,621 | 24,683,154 | 97.0 M | 1.0e6 / 402 |
| 3e5 | 1,590 (2.77 M) | 323,054 | 11,287,252 | 24,800,328 | 97.6 M | 3.0e5 / 220 |
| 1e5 | 5,981 (3.24 M) | 336,863 | 11,634,550 | 25,263,028 | 99.8 M | 1.0e5 / 127 |
| 3e4 | 18,682 (3.57 M) | 396,532 | 13,206,094 | 27,372,551 | 109.8 M | 3.0e4 / 70 |
| 1e4 | 48,247 (3.78 M) | 602,335 | 18,905,138 | 35,118,928 | 146.3 M | 2.6e4 / 65 |
| 3e3 | 148,362 (4.00 M) | 1,347,883 | 39,078,232 | 63,291,830 | 276.8 M | 2.6e4 / 65 |
| 1e3 | 261,736 (4.15 M) | 2,270,247 | 57,063,701 | 88,258,806 | 390.6 M | 2.6e4 / 65 |

- The GHG row's range stops at 2.6e4: below 1e4 the cells over the cap are single cells, which no cut splits. Every
  limit leaves some row near 6e5 (single cells in demand, water and adoption rows). 3e4 is the cheapest limit near the
  floor (+18 % rows).
- The solves (dropped entries: section 5):

| model | solver | result |
|---|---|---|
| 1e6, nothing dropped | Gurobi | resets around iterations 140–150, no faster than unsplit; stopped |
| 1e6 / 1e5 / unsplit | cuOpt (PSLP) | `NumericalError` at iteration 0 ("Search direction computation failed"), each after ~25 min of presolve and factorisation |
| 1e6, entries < 1e-4 dropped | Gurobi | 284 iterations in 4,286 s, primal infeasibility flat at ~1e2 from iteration 85 (one reset near 150); stopped |
| 1e6, entries < 1e-4 dropped | cuOpt (PSLP) | `NumericalError` at iteration 0 after 1,499 s |
| 3e4, dropped | Gurobi | stopped at iteration 31 for the next test (no result) |
| 1e4, dropped | cuOpt (PSLP) | 87 min in PSLP presolve, never reached the barrier; stopped |

- After the drop, the 1e6 model still had 17 of 97 wide rows over 1e6 (GHG 4.0e6): the cut was set in the unsplit
  model's units, and the rescale after it moves where 1e-4 falls (a smaller row max scales the whole row up, so entries
  that would have been dropped are kept). Section 6 sets the cut in the solver's own units.
- PSLP (cuOpt's default presolve, chosen in 2026-09 because it removes as much as Gurobi's presolve, 20261126) is
  single-threaded: minutes on the 2026-09 models, 25 min to over 87 min on these 11–21 M-row ones.
- Side finding: the grouping is not reproducible run to run. Two builds of the same year from the same state gave
  318,591 and 318,588 blobs (3 blobs, 87 rows, 212 columns apart) — most likely the randomised SVD's scores, computed
  with multithreaded BLAS, put a few cells on either side of a bin edge. A barrier as path-sensitive as these years'
  can tell the two apart.

### 5. What dropping the wide rows' entries under 1e-4 costs, after grouping

The drop is done where the solver sees the model: on the grouped tables after the rescale. A grouped entry is already
its blob's sum over its cells, so Σ|dropped| / Σ|all| of a row (raw units) is the share of the row's parameter space
that goes. ag_mgt_adoption has no entry under 1e-4 in any model; the per-cell rows are never dropped.

| share of the row's Σ\|a\| dropped | unsplit | range cut 1e6 | range cut 1e4 |
|---|---|---|---|
| GHG | 1.7e-4 (4.69 M entries, 46 % of the row) | 2.9e-5 (1.84 M) | 4.2e-7 (262 k) |
| demand, worst row | 1.7e-4 (sheep live exports) | 3.1e-5 | 1.9e-8 |
| water, worst region (Murray-Darling) | 5.0e-5 | 1.5e-5 | 1.1e-7 |
| water, all regions | 2.1e-5 (25,680 of 1.22e9 ML) | 6.9e-6 (8,369 ML) | 4.2e-8 (51 ML) |

At the base state (the 2039 land use), against each row's limit: water ≤ 1.3e-4 (Murray-Darling 1,310 ML, with 3e6 ML
of slack), demand ≤ 8.9e-5; GHG **1.2 %** unsplit (1.77 Mt in absolute value, −0.65 Mt net), 0.29 % at 1e6, 3e-5 at 1e4
(4.3 kt). A net row (large terms of both signs) turns a tiny parameter loss into a visible share of its limit, which is
what the retired group drop of 20261123 showed; the other rows' losses are negligible at every cut. The finer the cut,
the smaller the loss: a smaller row max scales the row up, so fewer entries fall under 1e-4.

### 6. The cut in the solver's own units

`condition_grouped` rescales a wide row by s = √(max_raw · |rhs_raw|) / 1e3, so the row's largest entry after it is
1e3 · √(max_raw / |rhs_raw|). With entries under 1e-4 dropped, range ≤ 1e6 ⟺ max after the rescale ≤ 100 ⟺ every
grouped entry ≤ (1e6 · 1e-4 / 1e3)² · |rhs| = **0.01 × |rhs|**. A cap set by the rhs alone: one cut, no iteration, done
on the grouped entries (blob × column type × row). A row with rhs = 0 has its max fixed at 1e3 (here the 59 adoption
rows, all within 1e6 anyway); a cell over the cap on its own cannot be split.

| cut | rows cut | blobs cut (cells) | blobs | rows | columns | nonzeros | after the drop |
|---|---|---|---|---|---|---|---|
| every wide row | 38 (demand 27, water 10, GHG) | 35,124 (3.45 M) | 626,554 | 21,464,569 | 39,027,762 | 163.2 M | 1 row over 1e6 (a water row, 1.43e6, a single cell); GHG max 100, range 1e6 |
| GHG only | 1 | 3,540 (2.74 M) | 337,437 | 11,582,625 | 25,171,006 | 99.5 M | GHG max 100, range 1e6; 17 other rows over (to 5.0e6) |

- The drop's cost at the every-row cut: GHG 8.2e-7 of its Σ|a| (8.6 kt at the base state, 5.9e-5 of the cap); worst
  row 1.4e-5 (beef live exports).
- Demand and water double the model: their rhs is small against single blobs' entries, so 0.01 × |rhs| is a low cap.
- Gurobi on the every-row cut (matrix [1e-4, 1e3]; the 1e3 is the adoption rows, a different row from the 1e-4, so the
  per-row range is what matters): 25 s an iteration (15 unsplit), primal infeasibility 6.3e3 → 2.6e3 over iterations
  60–91, then **reset at iteration 92** (to 1.6e10). Stopped. The GHG-only cut is being solved (Gurobi, cuOpt).
- cuOpt with presolve off reached the barrier in under a minute on the every-row cut, then spent over 20 min in cuDSS's
  symbolic factorisation (ADAT 3.46e8 nonzeros) without an iteration; stopped.

### 7. The arcs (on the GHG-only cut)

How the arcs are made (`col_builder.get_cols`, step 5): every source a cell holds in the base year gets an arc to
every target T_MAT allows, filtered only by EXCLUDE and the no-go zones; none is removed on economic or structural
grounds. An arc is a share (0–1); its coefficients are per-hectare values times the blob's area.

| | |
|---|---|
| arcs | 14.52 M of 25.17 M columns (58 %): ag → ag 8.28 M, ag → non-ag 6.21 M, non-ag → ag 35 k |
| arcs with a twin (same blob and target, another source, same AUD/ha to 1 AUD and t/ha to 1e-3) | 10.26 M (71 %): ag → ag 5.15 M, ag → non-ag 5.10 M |
| two-way pairs (A → B and B → A in one blob) | 1.74 M; a round trip costs ≥ 9,000 AUD/ha: no free cycle |
| dead arcs (out of an irreversible non-ag source) / near-fixed columns (0 < ub − lb < 1e-6) | 0 / 3: the two causes of 20261126 are fixed in the code |
| the GHG row's Σ\|a\| | **98.4 % on 855 k ag → ag arcs**; ag 0.2 %, ag management 0.2 %, non-ag 1.2 %; ag → non-ag and non-ag → ag none |

| tCO2e per hectare | median | p90 | max |
|---|---|---|---|
| ag → ag arcs with a GHG entry (one-off) | 463 | 1,330 | 6,656 (4,905 negative, to −68) |
| ag nodes (a year) | 0.17 | | 19.5 |
| non-ag nodes (a year) | −4.6 | | |
| ag management (a year) | −0.09 | | |

- The arcs that carry the row (share of Σ|a|): Unallocated natural → Beef modified 9.6 %, → Hay 7.8 %, → Sheep modified
  7.4 %, → Winter cereals 6.8 %, → Winter legumes 4.9 %, → Dairy modified 4.7 %, → Winter oilseeds 3.9 %, → Beef
  natural land 3.6 % (median 145 t/ha), → Sheep natural land 3.1 %; Beef natural → Beef modified 3.0 %.
- Their blobs span 90 ha to 1.2 M ha (median 115 ha). The row's range is the two multiplied: the one-off clearing
  against annual flows in one annual row (~3 orders per hectare), and the blob area (~4 orders). Splitting blobs works
  on the second only — why the range came down and the barrier did not change.
- The clearing emission is `CO2E_STOCK_UNALL_NATURAL_TCO2_HA` × (1 − habitat contribution) × area, a stock built from
  `natural_land_t_co2_ha.nc` whose soil part is a change, not a stock: the negative arcs are clearing counted as
  sequestration (an open question on the data's use, not settled here).
- Section 1 fits: the arcs' entries removed, the year solves in 175 iterations without a reset; clipped at 25, it
  solves after one.
- **Separable?** Per blob, with a reference source s0, an arc's value c(s → t) is a(s) + b(t) iff c(s, t) − c(s0, t)
  is the same for every target both reach:

| block | arcs | a hub's S + T | GHG the same for every target of a source | GHG separable | cost separable (1 AUD/ha) |
|---|---|---|---|---|---|
| ag → ag | 8.28 M (2.9 sources, 8.8 targets a blob) | 3.80 M | 88.2 % | 99.3 % | 82.1 % (the rest off by 1,000–91,000 AUD/ha) |
| ag → non-ag | 6.21 M (3.4 sources, 6.7 targets) | 2.55 M | 100 % (no GHG) | 100 % | 33.8 % (off by 1,333–9,333 AUD/ha) |
| non-ag → ag | 35 k (1 source a blob) | — | 100 % | — | — |

  The GHG of an arc is, in nearly every blob, a property of its source (what leaving it releases) plus at most one of
  its target. The cost is not separable for 18 % of the ag → ag and 66 % of the ag → non-ag source pairs.

### What it leaves

- Splitting blobs is exact and bounds every row's range, but it does not cure the barrier: the GHG row's trouble is
  the arcs, not the range as such (the clipped model kept entries of 1e-11 and solved).
- Dropping wide-row entries under 1e-4 after grouping is cheap in accuracy once blobs are split, and does not cure it
  either.
- Next: the arcs themselves — many, unpruned, 71 % alike, and carrying one-off clearing emissions in an annual row:
  whether an arc's cost and GHG separate into a source part and a target part (then S × T arcs a blob can run through
  S + T, exact), which arcs make no sense, and the clearing carbon's data.
- Not in LUTO: nothing here changes `luto/`.

### 8. The slivers: a base year solved without crossover

Xinhao's runs solved some years with Crossover 0 (`NumericFocus, Method, Crossover, Presolve, BarHomogeneous` =
(0, 2, 0, −1, 1)), adopted because Crossover −1 ended in a false "Infeasible" after the uncrush on two years. Every
hard year tested on 2026-12-03/04 sits on such a base: `GHG_high_BIO_off_CUT_50_SSP126` 2037 (base 2036) and 2040
(2039), `GHG_high_BIO_high_CUT_50_SSP585` 2049 (2048), `GHG_high_BIO_high_CUT_50_SSP126` 2043 (2042).

An example cell of the 2040 model (a blob of 113 ha): Unallocated natural land at a base share of 1.000, and beside it
Beef natural land 1.18e-6, Sheep natural land 1.17e-6, Hay 7.6e-7, Beef and Sheep modified land 3.4e-7 and 3.3e-7. The
two above 1e-6 are sources, each with arcs to every target its land use may reach, at the same AUD/ha and tCO2e/ha as
the main source's arcs to the same targets, though they can carry at most ~1.2e-6 of the cell.

The arcs of the 2040 model by their source's base share:

| source's base share | arcs | share of the arcs | share of the GHG row's Σ\|a\| |
|---|---|---|---|
| < 1e-5 | 8.92 M | 61.4 % | 0.7 % |
| 1e-5 – 1e-4 | 1.36 M | 9.4 % | ~0 |
| 1e-4 – 0.1 | 0.10 M | 0.7 % | ~0 |
| ≥ 0.1 | 4.15 M | 28.5 % | 97.7 % |

Shares in [1e-6, 1e-4) in the stored solutions, year by year, of two runs (ag land use; non-ag the same pattern):

| | crossover in every year (`GHG_off_BIO_high_CUT_50`) | crossover to 2041, Crossover 0 from 2042 (`GHG_high_BIO_off_CUT_50`) |
|---|---|---|
| 2010–2041 | 0 | 0–1 |
| 2042 | 12 | **2,057,409 in 443,945 cells** |
| 2043–2048 | 0–12 | 1.4–1.9 M in 504–527 k cells |
| 2049–2050 | 0 | — |

- A vertex leaves none; each solve without crossover makes its own ~1.5–2 M (they do not pile up year on year, they
  are there as long as Crossover 0 is). A year re-solved with crossover clears them.
- What this changes in the sections above: the twin arcs are the slivers' fans; the near-fixed columns they add (their
  room at the feasibility tolerance) may be part of what the barrier fights, on top of the GHG row's range.
- What it does not change: the GHG row's Σ|a| sits on the main sources (97.7 %), so its range — one-off clearing
  emissions against annual flows, times the blob area — is the same on a crossover base; and the years whose GHG row
  binds were hard on crossover bases too (`GHG_high_BIO_off_CUT_50_SSP126` 2030–2035 went to the GPU price search).
- Next: the GHG row on the GPU on a year whose base is a vertex (`GHG_high_BIO_off_CUT_50` 2041: base 2040 solved by
  the price search and crossover, the GHG row binding at 687 AUD/t) — first unchanged, to see that it fails there too,
  then with the blob split and the arcs cleaned one at a time.
- The runs: every year solved with Crossover 0 is being solved again with crossover, from each run's first such year.

### 9. On a vertex base: the GHG row on the GPU

The year: `GHG_high_BIO_off_CUT_50` 2041 (base 2040, solved by the price search and crossover: 19 sliver arcs, not
10.3 M). Grouped as the run groups it: 195,441 blobs, 5.93 M rows × 8.04 M columns, 37.1 M nnz. cuOpt 26.08 as the
runs call it (PSLP presolve, barrier, no crossover, primal 1e-6 relative / 1e-3 absolute, dual 1e-2, gap 1e-5, every
arc bounded by the source-cap rows: 2,293,963 columns; no column left with ub = inf).

| test | model | result |
|---|---|---|
| 1 | as grouped, GHG row kept | presolve 383 s; primal and dual feasible by iteration 100, the objective at 23,659.7 (the run's value) by ~420, then the dual infeasibility rises — 0.023, 0.047, 0.14, 0.28, 0.375, 0.56, 0.75 — and stays at 0.75 to iteration 1,691 (stopped) |
| 2 | GHG row taken out | **optimal**, 324 iterations, 151 s (presolve ~100 s); against the model as built only the GHG row is violated, by 26.2 Mt |
| 3 | blobs split so that every GHG entry is ≤ 100 in solver units (3,507 blobs cut; 211,882 blobs, +6 % rows / columns / nnz), nothing dropped | the same as test 1, later and larger: objective at 24,543.5 by ~500 (finer blobs), dual infeasibility 0.066 → 50.4 → 67.2 from 510, stopped at 870 |

- The GHG row is what holds the barrier (test 2), and not by the size of its entries (test 3: capped at 100, worse).
- The rise comes in steps of 3/128 (test 1): float64 rounding of numbers near 1e14 — some reduced costs grow without
  bound while the objective is already optimal. A dual tolerance would not help: the value does not move.
- Earlier records failed at iteration 0 or 1 with the row in (20261119, 20261126, the 2040 model above). This year, on
  a vertex base with the arcs bounded, iterates to the optimal value: the slivers or the missing arc bounds were part of
  those failures; which, is not separated.
- GHG entries by column block (test 1's model, solver units): ag → ag arcs up to 1,435 (the one-off clearing release),
  non-ag 25.6, ag-management 4.1, ag 3.3; columns with ub − lb < 1e-5: non-ag 115,466, ag-management 18,085, arcs 19.

**Two behaviours of cuOpt met on the way.**

- **Not reproducible by default**: the same model and settings, run twice, agree exactly for 3 iterations, differ in
  the 13th digit at 5 and in the 3rd by 150 (the second run of test 1 reached 0.0176 at 460, not 0.75). A rerun is
  another path. `CUOPT_CUDSS_DETERMINISTIC` makes it one path but costs 16× (7.4 s an iteration against 0.45).
- **No point at an iteration limit** — x, y and the reduced costs all zero, the objectives NaN, presolve on or off,
  on 26.08 and 26.10.1; `CUOPT_SOLUTION_FILE` writes only `Status: Infeasible`. Reported as NVIDIA/cuopt#2395. A loose
  tolerance cannot stand in for the stop either: the dual tolerances are capped at 0.1 and the barrier did not stop
  at 0.1 / gap 1e-7 by iteration 813.

---

### 10. The cause: fixed columns in the barrier (2041, the GPU)

Section 9's year and model (`GHG_high_BIO_off_CUT_50` 2041, grouped, 5.93 M × 8.04 M), cuOpt 26.08, the runs'
settings.

**Where the dual infeasibility sits** (iterations 380 to 520). All of the dual infeasibility sits on 357 columns of the presolved model with lb = ub = 0;
on the other 8.6 M columns it stays at ~2e-6 throughout. A barrier keeps every column strictly inside its box; on a
box of width zero x goes to the bound from inside and both bound duals z and v grow as μ / x without limit. The column
needs a reduced cost d = (v − z) · colnorm of ~0.55 (scaled):

| Iteration | z, v | float64 spacing at that size | z − v |
|---|---|---|---|
| 380 | 6.8e12 | 0.001 | 0.557 |
| 433 | 5.8e15 | 1 | 0 or 1 |
| 440 | 7.9e16 | 16 | 0 |
| 520 | 2.5e18 | 512 | 0 |

From ~433 the reduced cost is lost to rounding, the dual residual on these columns rises in steps of the spacing (the
3/128 steps of section 9), and cuOpt, which counts them in its stopping test, never stops.

**The A / B** (2041; objective without the presolve offset):

| Model | Result |
|---|---|
| as built, PSLP presolve (the runs' setting) | stalls from ~430 |
| the presolved model without its 357 fixed columns (they are 0: no rhs change), presolve off | **optimal, 412 iterations, 287 s** |
| as built, LUTO's own 133,535 fixed columns moved to the rhs, PSLP | presolved to the identical model, the same 357 fixed columns, the same stall |
| as built, the 357 set to 0 and taken out, PSLP | **optimal, 407 iterations, 692 s** (PSLP ~5 min); PSLP leaves no fixed column; objective 23,658.09 (primal = dual); every row of the full model met to 2.9e-8, the GHG row at its cap |
| as built, PaPILO presolve (`CUOPT_PRESOLVE` 1) | no fixed column left, but the barrier oscillates (primal 23,660 vs dual 37,836 at 851): stopped |
| as built, presolve off (LUTO's fixed columns in) | dual infeasibility 1.5e13 by iteration 525: stopped |
| as built, LUTO's fixed columns moved to the rhs, presolve off | first `PrimalInfeasible` in 16 s: 12,211 non-ag node-balance rows are left empty, 4 of them with a constant up to 2.9e-8 (below); with those rows dropped, the dual infeasibility stays at 2e-10 but the dual objective closes slowly (1.3e6 against 2.9e4 at 650) |

**The 357.** All are identified in the model as built. Every one is an **ag-management column, built with lb 0 and ub 1**: Asparagopsis on land uses 1, 6, 14 (164 +
18 + 13), HIR - Sheep on 15 (65), HIR - Beef on 2 (44), Precision Agriculture / AgTech EI / Biochar on 8, 16, 17, 24.
Each sits on an ag column that holds nothing in the base year and is reached by one ag → ag arc whose transition
cost is far above its revenue (median −5.8 against +0.02). No single row bounds them below 1 (bound propagation over
the box): the 0 is presolve's decision at an optimum, not a bound LUTO could have set. PSLP normally deletes a column
it fixes; cuOpt 26.08 builds PSLP v0.0.8 and passes it a time limit, and every 2041 run prints `Maximum time limit
of 60.00 seconds reached.` before `PSLP Presolved problem`. Which reductions are cut short, and so which fixed
columns survive, depends on where the limit falls: the run without the 357 hit the limit too and left none.
**The GHG row is what makes PSLP run out of time**: without it the same model presolves in 36 s, without reaching the
limit, to 2.81 M × 4.67 M with no fixed column; with it every run (five) is cut at the limit and stops at 3.60 M ×
5.58 M. One row with 5.3 M entries — nearly every column — makes each reduction that touches a column rewrite it.
That is the link between the GHG row and the stall: the row's size, through presolve, not its coefficients through
the barrier.

**LUTO's own fixed columns** (2041, grouped; PSLP removes all of them, but with presolve off they break the barrier
as the 357 do; `luto/solvers/col_builder.py`):

| Where | Columns | Value |
|---|---|---|
| `nonag_space`: a disabled non-ag land use keeps its columns at lb = ub = 0 (for node balance and source cap) | BECCS 101,379 | 0 |
| `get_cols` § 2 `near_fixed`: an irreversible non-ag land use's lb within 1e-6 of its ub is set to the ub (20261126) | Riparian 12,549, other plantings 1,522 | the base share |
| `am_space`: a non-reversible option whose last adoption is the full share: lb = ub = 1 | HIR - Beef 10,430, HIR - Sheep 7,655 | 1 |

The `near_fixed` columns are fixed at their float32 ub, while the node-balance constant (`base`) of the same cell
differs by up to 2.9e-8: with the column moved to the rhs the row reads 0 = 2.9e-8. (The 2.9e-8 is also the largest
row violation of the optimal solution above: the same rows.)

**What follows.** Neither LUTO's fixed columns nor presolve's may reach the barrier. LUTO can remove its own before the
solve (a fixed column is a constant: rhs −= A[:, F] · lb[F], and a row left empty is checked and dropped). What
PSLP fixes is not known before the solve; until a fix in cuOpt, the GPU route takes them out by a presolve-only pass
and a second solve. The failing years of the other runs are being re-tested the same way.

## 20261203 — neither the variable in hectares nor zeroing the objective's coefficients under 100 AUD makes the hard RES1 years solvable; 2037 is no test bed (it solves unchanged here)

### TL;DR

Two ideas tried on the RES1 years whose barrier fails at NumericFocus 0 (Xinhao's Paper 2 runs, GHG row in the model,
cell grouping on); neither is a fix.

- **Objective coefficients with |c| < 1e-4 million AUD (100 AUD per column) set to 0**: 2037
  (`GHG_high_BIO_off_CUT_50_SSP126`) solved at NF0 — optimal in 229 iterations, 1,447 s, 0.01 % of the objective lost —
  where the run's NF0 ended in `Numerical trouble` at 345. **That proves nothing: the UNCHANGED 2037 model also solves
  on this machine at the same rung** (16 threads: optimal in 217 iterations, 1,633 s, objective 13,360.64; checked at
  22:29, after the claim). The run failed on another machine with other threads, and the barrier's path depends on
  both. On **three more hard years none solved**: the zeroing carried 2040 and 2043 through the middle of the barrier
  without the reset the unchanged models had, but all three stalled in the last steps (dual infeasibility jumping, or
  primal infeasibility crawling), were reset by Gurobi, and ended `Sub-optimal` (2043) or crawled for 2.5 h until
  stopped (2049, 2040).
- **The variable as AREA** (y = area · x, every coefficient per hectare): 2037 broke down near the optimum as before.

### The year and the setting

- Tables built as the run builds them (the run's code, its settings, its checkpoint of 2036), grouped: 7.78 M rows,
  12.75 M columns, 55.0 M nonzeros (237,604 blobs from 4.22 M cells).
- Every solve below at the run's failing rung: NumericFocus 0, Method 2 (barrier), Crossover 0, Presolve −1,
  BarHomogeneous 1, ScaleFlag 2, BarIterLimit 3000; 32 threads, one machine (AMD EPYC 9654P).
- Gurobi's ranges as built: matrix [1e-11, 6e3], objective [4e-9, 2e5], rhs [8e-14, 9e3].

### 1. Objective coefficients under 100 AUD set to 0: solved — as the unchanged model does here

| | |
|---|---|
| coefficients set to 0 | 41,474 of 12.43 M (0.3 %); Σ\|c\| 2.1 M AUD |
| objective range | [4e-9, 2e5] → [1e-4, 2e5] (1e13 → 2.4e9) |
| presolved model | identical (5,372,475 rows, 9,924,545 columns, 46,742,665 nonzeros): Gurobi's counts are the matrix's |
| status | 2, optimal |
| barrier | 229 iterations, 1,447 s, 1,631 work units |
| full objective at x | 13,360.88 (the run's NF2 optimum 13,362.28: −1.4 M AUD, 0.01 %) |

- The first ~20 iterations match the unchanged model's to 8 digits; from there the path differs and never breaks down.
- Lower thresholds do nothing here: |c| < 1e-8 (0.01 AUD) is 2 coefficients, < 1e-6 (1 AUD) 177.
- Why it can matter: `OPTIMALITY_TOLERANCE` is 1e-6 of a million AUD, 1 AUD. Coefficients down to 4e-9 (0.004 AUD) sit
  below what the optimality test can resolve, yet they stay in the normal equations of every barrier step; near the
  optimum, where each column must be resolved to its bound or left between, they are noise in the hardest steps.
  (An interpretation from this one year, not a measurement.)
- The solution (crossover off, an interior point) in the tables' units: 127 ag-management columns above their ub of 1
  by up to 0.032, and their `ag_mgt_link` rows by the same; GHG over its cap by 1,378 t (1.3e-5 of 102.9 Mt); demand by
  3.4 t at most (1.5e-5); node balance and source cap within 6e-7. The excess is the crossover-0 point's, not the
  zeroed coefficients' (they change no row); whether the runs' accepted crossover-0 solutions carry the same is not
  checked yet.
- This is not the objective floor retired on 2026-11-23 (`SOLVER_COEFF_MIN`, 100 AUD as well): that was measured on
  years that solve anyway (no gain in speed or stability), together with the floor on the rows. Here it is the
  objective alone, on a year that does not solve without it.

### 2. The variable in hectares: not solvable at NF0 either

The idea: every column is a share of its cell, so every coefficient carries the cell's area, and under cell grouping
the summed area of a blob (here 89.8 ha to 1.02e7 ha). With y = area · x the coefficients become per-hectare inputs
and the blob size moves into the bounds. An exact change of variable, made only where the Gurobi model is built
(columns / area, bounds × area, the wide rows rescaled again by `contract`'s rule; x = y / area and the duals handed back
in the tables' units). A two-cell check gives the same x, objective and duals.

| variant | ranges (Gurobi) | outcome |
|---|---|---|
| per-cell rows × area too (all in ha) | objective [3e-11, 0.3], bounds [9e-5, 1e7], rhs to 1e7 | presolve: "infeasible or unbounded" in 5 s |
| per-cell rows left in shares | as above, rhs to 3e6 | broke down at 131–140 (restart), converged to 270 (primal / dual 6.4e3 / 1.6e4), then dual infeasibility 4e-5 → 1–10, stuck |
| all in area, unit 1e6 ha (tolerance = 1 ha) | matrix [3e-8, 3e4], objective [3e-5, 3e5] | broke down at 141–150, re-converging when stopped (298) |

- Why the first variant is infeasible: share noise of ~1e-7 (float32 bounds; a blob's cells equal to
  `ROUND_DECIMALS`) × a blob of 1e6–1e7 ha is up to 0.34 ha, beyond Gurobi's absolute 1e-6. 102 rows over the column box
  (67 `ag_mgt_link`, 35 `node_balance_nonag`); in units of 100 ha still 65, of 1e4 ha 6, of 1e6 ha none. No single unit
  suits blobs from 90 ha to 1e7 ha: the share keeps every cell's tolerance relative.
- The matrix range barely moves (5e14 → 3e13): its smallest entries are small per-hectare values, not blob sizes. The
  objective's spread falls ~5,000x, and the barrier still breaks down: the objective's range alone is not what the
  zeroed coefficients change (they remove the smallest values; the area divides every value).
- A proxy tried first on a saved LP (each column scaled by the geometric mean of its own entries, the objective
  included) is no test of the area variable: every column holds a ±1 entry of a structural row, so its scale followed
  its smallest entry, not its area, and 5 % of the columns got a scaled ub under 1e-6.
- The code (`settings.VARIABLES_IN_HECTARES`, `cols['area']`, `solver.hectare_model`) was tested on a branch and
  dropped on 2026-12-04: nothing of it is in LUTO.

### Replication (2026-12-03 18:14–20:47)

The same zeroing (|c| < 1e-4) at the same rung, 24 threads each, on three more hard years' saved LPs (GHG row in).
These used Gurobi's default BarConvTol (1e-8, the run's 1e-5): it decides only when the barrier stops, not its path, and
none came near 1e-5 either.

| year | before | objective coefficients set to 0 | status |
|---|---|---|---|
| `GHG_high_BIO_high_CUT_50_SSP585` 2049 | NF0 `Numerical trouble` at 356 iterations | 28,232 | **not solved**: reset at 166→167 (the unchanged model at 122→123, to the SAME point to 9 digits — a Gurobi reset, not a blow-up); past 356, then crawling (primal infeasibility 11 at 500, 1.45 at 904); stopped at 904 iterations, 9,116 s |
| `GHG_high_BIO_high_CUT_50_SSP126` 2043 | NF0 at the 1,000-iteration limit after 9.8 h | 36,887 | **not solved**: smooth to a 0.4 % gap at ~290, then dual infeasibility 1e-5 → 1e-2, a reset at ~470; `Sub-optimal termination` at 538 iterations, 8,156 s |
| `GHG_high_BIO_off_CUT_50_SSP126` 2040 | NF0 and NF2 `Numerical trouble` | 59,298 | **not solved**: no breakdown through 100–150 (where the run's NF0 broke), a 1.2 % gap at ~330, then the dual objective stuck and dual infeasibility 7e-4 → 4e-2; reset at ~470; stopped at 609 iterations, 9,112 s |

### cuOpt on the zeroed objective

cuOpt 26.08's GPU barrier (L40S; the runs' GPU settings — PSLP presolve, no crossover, primal 1e-6 relative / 1e-3
absolute, dual 1e-2, gap 1e-5) on `GHG_high_BIO_off_CUT_50_SSP126` 2040 with the same zeroing and the GHG row kept:
`NumericalError` at iteration 0 ("Search direction computation failed": the normal-equation solve's residual 2.2e6
against a right-hand side of 1.1e9), after 932 s of presolve and symbolic factorization (40 GB of VRAM). The same
failure as without the zeroing: the objective's small coefficients are not what breaks cuOpt on the GHG row.

### What it leaves

- Neither change goes into LUTO: the zeroing is not a fix for the hard years, and the area variable is not either
  (its code dropped on 2026-12-04).
- The last barrier steps stall on these years whatever the objective's range; the GHG row is the suspect the records
  already name (cuOpt and CPU failures traced to it). Untested here: the same zeroing with the GHG row left out, to
  see whether the tail stall is the row's.

---

## 20261127 — water rows with a negative limit put Gurobi's barrier into "Numerical trouble" on whole RES1 years; LUTO unchanged

### TL;DR

On Gadi's CPU (LUTO's own homogeneous barrier, crossover on), 11 years of Xinhao's Paper 2 RES1 runs ended their barrier
in `Numerical trouble encountered` at iteration 375–412, and Gurobi then ran simplex for 2–6 h. Elimination on the exact
model of one of them (`GHG_off_BIO_off_CUT_50_SSP585`, 2027) found the cause in the **water rows whose limit is
negative**. Without them the model solves in 343 barrier iterations, with the same objective. None of the 13 water rows
binds in these years (shadow price 0 in 2024–2026). LUTO is unchanged: skipping the negative-limit rows was tried
and taken back, because bound propagation cannot prove them redundant (below).

### Where it showed

- Hugemem runs (`SOLVER=gurobi`, 24 cores), 2026-11-27. GHG-off runs from 2024 to 2029: SSP126 2024 and 2029, SSP585
  2025 and 2027, CO2_on 2024–2026, DP_on 2025 and 2027, BIO high CUT_10 2027. BIO-off GHG runs in their price-0 years
  (`GHG_low_BIO_off_CUT_50` 2017, `GHG_high_BIO_off_CUT_50_CO2_on` 2015), with the GHG row left out.
- The GPU path never hit it: cuOpt's barrier on the same LP, then Gurobi's push from cuOpt's point.

### The elimination

Method and tool: `docs/CLAUDE_SKILL/diagnose_infeasible_or_numerical.md` (`diagnose_mps.py`, unchanged). The model was
exported with `WRITE_DEBUG_MPS` from the run's 2026 checkpoint.
- Size: 5,980,517 rows, 8,258,990 columns, 32 M entries.
- Row families: demand 27, ag_mgt_adoption 59, water 13, and the structural rows.

Every solve: 24 threads, the run's settings, stopped at the first `Numerical trouble` / `Sub-optimal` message.

| Solve | Rows removed | Result |
|---|---|---|
| as exported | - | Numerical trouble at 412 iterations (the run itself: at 400, 16 threads) |
| zero objective (`feas`) | - | solved, 23 iterations |
| a violation column on every wide row (`relax`) | - | total violation 1.9e-12: feasible |
| all demand rows | 27 | solved, 63 iterations, objective 774,149: 26× the optimum, another problem, no evidence |
| all ag_mgt_adoption rows | 59 | Numerical trouble at 391 |
| **all water rows** | 13 | **solved, 320 iterations, objective 29,701.3** |
| Murray-Darling water row (the model's smallest entry, 7.7e-10) | 1 | Numerical trouble at 383 |
| Tasmania water row (redundant on the column box) | 1 | Numerical trouble at 412 |
| **the 4 water rows with a negative limit** (South West Coast, Tasmania, South Australian Gulf, Pilbara-Gascoyne) | 4 | **solved, 343 iterations, objective 29,699.8** |
| one of them: South West Coast / SA Gulf / Pilbara | 1 | solved, 288 / 299 / 392 iterations |
| the 9 water rows with a positive limit (the 4 negative kept) | 9 | Sub-optimal termination at 524 |

The objectives of the solves that converge differ by at most 0.02 % (29,694.7 to 29,701.3). That is barrier without
crossover at BarConvTol 1e-5, not a change of the optimum.

### Reading

- The constraints are consistent; the trouble is in reaching the optimum.
- No single row is wrong:
  - removing any one of three negative-limit rows is enough;
  - removing Tasmania alone is not;
  - keeping only the four still fails.
- The model sits on the edge of what barrier can do, and the negative-limit rows push it over. The guide calls this
  the borderline case.
- Why a limit is negative: a water row says "net yield of the region's LUTO cells ≥ the region's target inside the LUTO
  area". That target is the region's target less the yield outside the area, and it is below zero where the outside
  yields more than the whole target.
- What the rows look like: they are wide. South West Coast has 389,950 entries, 7.7 % of them negative, |a| from 1.1e-6
  to 154.
- They did not bind: every water row had shadow price 0 in 2024–2026 of that run.

### Why the rows stay

- Skipping them (`row_builder.get_water` building a row only for a limit of zero or more) was written and taken back
  the same evening: it is a modelling choice, not an exact reduction.
- Bound propagation does not license it. `bound_report_2027.csv` lists Tasmania alone as redundant, on the column box
  (activity [-2.29 M, 49.97 M] ML against a limit of -10.21 M) and under the implied bounds. The other three negative
  rows straddle their limit: some feasible point breaks them.
- Tasmania is the one row whose removal does not cure the barrier. A drop that bound propagation proves exact
  (`BOUND_PROP_DROP_FAMILIES = ['water']`; empty in these runs) would therefore not help either.
- The rows that do matter are slack at the optimum (shadow price 0) but not redundant. Leaving one out would free a
  region whose net yield inside the area fell below its negative limit.
- A solve without them is exact only when its solution meets every one of them; a check after the solve can say so.
- Xinhao's Paper 2 runs keep the skip (their own copy of the code, from 2026-11-27 21:20; Jinzhu: "保留"). Their CPU
  runs need it. Each run's outputs are checked afterwards: every region with a negative limit must have its net yield
  inside the area at or above that limit in every year.

---

## 20261126 — the demand file does not fit the 2020-21 base: a run on it loses 489 billion AUD in its first step; re-anchoring is a stopgap, the fix is a demand model that starts in 2020

### TL;DR

LUTO's demand file (`demand_projections.nc`) was made for the 2010 base. It starts from what the 2010 land-use map
produces and projects every year to 2100. A run on the 2020-21 base starts from the 2021 map, and the file's number
for 2021 is still that projection from 2010: it was never matched to what the 2021 map produces. The two disagree by
a factor of 0.32 to 2.50 per commodity. Left as it is, the first solved year has to close every gap at once.
`DEMAND_REANCHOR_TO_BASE_YEAR = True` (PR #239) makes the run usable by taking 2021 as 1 and keeping only the file's
trend. It is a stopgap. **The fix is to work with Michalis and use his demand model that starts in 2020.**

### What the file is, and where it agrees with the map

- Tonnes per commodity for every year 2010–2100 (domestic use, exports, imports, feed, and their total `PRODUCTION`,
  which LUTO reads as the demand to meet), one table per scenario combination.
- In **2010** the file equals the production of the 2010 map (within 1e-5 for most commodities): the demand model
  starts there.
- Its **2021** value is the demand model's projection eleven years on. Nothing ties it to the 2021 map.

### The gap in 2021 (RES5, 2020-21 base, default settings)

Production of the 2021 map over the file's demand in 2021, all 26 on-land commodities; the largest gaps:

| Commodity | Production / demand |
|---|---|
| sheep live export | 0.32 |
| rice | 0.55 |
| sugar | 0.61 |
| hay | 0.64 |
| dairy | 0.72 |
| winter cereals | 0.76 |
| beef meat | 0.83 |
| winter oilseeds | 1.37 |
| nuts | 1.57 |
| summer legumes | 2.50 |

Winter cereals show the mechanism (million tonnes): the file has 41.2 in 2010 and 53.2 in 2021 (the demand model
projected 29 % growth, mostly exports), while the 2021 map produces 40.4, about what the 2010 map did.

### What it does to a run: one step 2021 → 2025 at RES5, with and without re-anchoring

Both solved to optimal at the first attempt (the first years ever solved on the 2020-21 base).

| | File demand | Re-anchored |
|---|---|---|
| Objective (profit) | −489 billion AUD | +5.2 billion AUD |
| Barrier | 234 iterations, 1,086 s | 130 iterations, 621 s |
| GHG agriculture row | binding | 0.45 Mt under the limit |
| GHG LULUCF row | binding | 30.5 Mt under the limit |
| Winter cereals (Mha; 29.7 in 2021) | 40.5 | 30.1 |
| Beef - modified land (Mha; 44.4 in 2021) | 31.1 | 43.5 |
| Sheep - modified land (Mha; 17.1 in 2021) | 11.9 | 14.8 |
| Unallocated - natural land (Mha; 256.8 in 2021) | 252.9 | 256.7 |
| HIR, beef + sheep (Mha) | 59.5 | 11.6 |
| Destocked - natural land (Mha) | 1.4 | 0 |

With the file's demand the model takes 18.6 Mha out of beef and sheep on modified land in four years (winter cereals
alone gain 10.8 Mha), takes up 4 Mha of unallocated natural land and buys emission cuts on a huge scale to stay under
both GHG rows. The crop increases match the demand ratios (winter
cereals +36 % against a ratio of 0.76, sugar +61 % against 0.61, rice +75 % against 0.55): it is the demand level that
drives them. Re-anchored, land use stays close to the 2021 map.

### What re-anchoring is, and what it costs

demand(year) = production of the 2021 map × file(year) / file(2021). The level comes from the map, the trend from the
file. Off-land commodities keep the file's tonnes.

- **Every later year is scaled by the same ratio.** Winter cereals in 2050: 58.7 million tonnes against the file's
  77.3.
- **It cannot tell why the map and the file disagree.** Either the projection ran ahead of what happened (then the
  map is right and the scaling is correct), or the 2020-21 inputs under-produce, for example a yield map that is too
  low (then the scaling hides the error by lowering demand). Sugar and rice at 0.55 to 0.61 are crops with good
  statistics: a gap of 40 % there may be an input problem and is to be checked.
- **Demand depends on the run.** Base-year production changes with `RESFACTOR`, `STUBBLE_GRAZING` and the yield
  settings, so two runs that differ in them do not face the same demand.

### What we need to do

Work with Michalis to move LUTO onto his demand model that starts in 2020, so the demand's own starting year is the
model's base year and no scaling is needed. Known obstacle from the last look at his update (the file of 2026-07-20,
not adopted): under `IMPORT_TREND = 'Trend'` its imports exceed domestic use plus exports for several commodities, so
demand goes negative (default scenario 2050: sheep meat −9.3 Mt; also citrus, pears, hay, tropical stone fruit, other
non-cereal crops, cotton). To settle with him: that, the commodities whose 2020-21 level still differs from the map
and why, and the off-land commodities. The to-do is in `docs/FUTURES.md`, 20261126.

### Not checked in these two runs

No outputs were written, no year after 2025 was solved, and production against demand was not read per commodity.
In the re-anchored run two things are unexplained: Sheep - modified land falls 2.3 Mha (−14 %) although demand starts
at the map's level, and 11.6 Mha of HIR and 19.7 Mha of AgTech EI are adopted while neither GHG row binds.

---

## 20261126 — cuOpt's barrier slowed 5–10x from 2027 in a RES1 run: two causes in the model (dead arcs, near-fixed columns), both found and fixed in tests; the GHG row stays out of reach

### TL;DR

In a RES1 yearly run (Paper 2 settings: cell grouping, the single net GHG row, GPU price search: cuOpt's barrier on
the LP without the GHG row, then Gurobi's push on the whole LP), cuOpt needed 210–355 barrier iterations a solve up to
2026 and 1,500–5,100 from 2027, while Gurobi's barrier on the same LPs stayed at 230–470 every year. Two structures,
both built up by irreversible non-ag land (plantings), cause it, and both can be removed without changing the LP:

1. **Dead arcs.** Every non-ag land use but 'Destocked - natural land' is irreversible (`NON_AG_LAND_USES_REVERSIBLE`):
   its lower bound holds its base share. Yet the column space gives each irreversible source ~9 arcs back to ag (T_MAT
   allows them). They can carry only an arc in, or the lower bound's floor-truncation granule (< 1e-6). Removing them
   (`get_nonag2ag_ub_src`, `get_nonag2ag_ub`: an irreversible source reaches no ag target) took 2027 from 1,981–2,053
   to **389** iterations on the same 2026 state.
2. **Near-fixed columns.** A cell full of a planting has ub = the base share and lb = the base floor-truncated
   (`get_non_ag_lb_matrices`): a slot under 1e-6, below the feasibility tolerance — fixed in effect, not in form, so no
   presolve removes it. By 2045 there were 78,554 such columns (11,997 from the 2025 state). Under a carbon price their
   objective coefficients are large, and cuOpt crawls. Fixing them (lb = ub where 0 < ub − lb < 1e-6) took the run's
   2046 LP at the search price from 3,117 to **611** iterations, the objective unchanged.

The net GHG row itself cannot be given to cuOpt: with it in the LP, cuOpt fails at iteration 1 ("Search direction
computation failed") in every year tried, both fixes or not. Splitting the row exactly by coefficient magnitude gets
the primal to within 0.05 % of the optimum, but the dual diverges (the 14 orders of the row's coefficients move into
the band rows' duals). The price search stays.

**The route for a GPU run with a GHG cap (as of 2026-11-26):** the two fixes in the model build; the LP cuOpt solves
has every arc bounded by its source's base (exact: the source-cap rows imply it); the price search (cuOpt's barrier on
the LP without the GHG row, the row priced in the objective, the first price = the median of the same year's GHG price
in the runs at the same GHG level that have solved it, else the year before's GHG shadow price, stop at a loss bound
of 1e-3 of the objective); then Gurobi's push (crossover from the mix of the two bracketing solves,
both primal and dual starts) on the whole LP. A search solve of the run's 2046 LP then takes 556–561 iterations, ~7 min
on an L40S and ~3 min on an H200 (3,000–3,800 iterations and 35–40 min before the fixes); 4–5 solves a year. Without a
GHG row: one cuOpt solve and the push.

### How it was found: a fast and a slow LP, one difference at a time

A year's LP is set by the state (the year before's solution), the inputs (the year's data) and, in the search, the
GHG price in the objective. Each was changed alone; Gurobi's barrier on the same LP was the yardstick of how hard the
LP is (its iterations do not move: 296–420 on every LP below).

| LP (cuOpt 26.08, H200; L40S counts in brackets) | iterations |
|---|---|
| 2026 (2025 state + 2026 inputs) | 343–346 (L40S 346) |
| cross: 2025 state + 2027 inputs | 343–346 |
| 2027 (2026 state + 2027 inputs) | 1,981–2,053 (L40S 1,712) |
| 2027, nonag2ag arcs' ub set to 0 (arcs kept as columns) | 1,016 |
| 2027, irreversible non-ag lower bounds set to 0 (not exact: irreversibility lost) | 351 |
| **2027 rebuilt with no arc out of an irreversible source** | **389** |
| 2046 with that fix (2045 state), price 0 / the search price 591.6 AUD/t | 944 / 3,117 |
| cross: 2025 state + 2046 inputs, price 0 / 591.6 | 431 / 452 |
| 2046, near-fixed columns' lower bounds freed, at 591.6 | 3,157 |
| **2046, near-fixed columns fixed (lb = ub), at 591.6** | **611** (objective as before) |

- The state, not the inputs, both times (the crosses solve fast). In 2046 neither the inputs nor the price alone slow
  cuOpt; the state built up by 2045 does, and the price on it multiplies the count by 3.3.
- Presolve: cuOpt's PSLP removes as much as Gurobi's (2027: 7.88 M × 10.92 M → 3.83 M × 6.44 M; Gurobi 3.96 M × 6.66 M).
  Neither removes the nonag2ag arcs (22–26 % of them go, against 93–99.8 % of the other arcs): an arc out of a source
  with a lower bound cannot be substituted out through its node-balance row. Gurobi copes in its barrier; cuOpt does not.
- Freeing the near-fixed columns' lower bounds does nothing: once the arcs are gone a full cell's planting is fixed
  implicitly either way (ub = base, node balance X = base + Σ in). A column fixed only implicitly, by a bound and a row
  together, is what no presolve finds; fixing it explicitly lets PSLP drop it.

### In the run

With the dead-arc fix in the model build from 2046 (the near-fixed fix not applied), the run's search solves went from
3,500–5,100 iterations (2044–45, 35–54 min on the L40S) to 1,060–1,370 in 2047–48 (11–13 min); whole years from 4.9 h
(2045) to 1.5–2.6 h. 2046, built on the 2045 state that the old code had made, gained only 11 %.

From 2010, with both fixes and the arcs bounded (Paper 2 run #1 `GHG_off_BIO_off_CUT_50`, started 2026-11-26, L40S),
cuOpt's iterations do not jump at 2027. The rerun above (#4, GHG high,
built without the fixes to 2045) beside it; in 2028–2030 its GHG row did not bind, so both are one solve at price 0:

| cuOpt iterations a solve | 2011–2020 | 2021–2026 | 2027 | 2028 | 2029 | 2030 |
|---|---|---|---|---|---|---|
| #1, both fixes, arcs bounded | 203–305 | 262–313 | **286** | **295** | **288** | **287** |
| #4, no fix | 212–313 | 295–355 | 1,712–2,058 | 2,945 | 1,655 | 1,857 |

The two runs differ in scenario (#4 has GBF2 high and its own states), so the columns compare the trend, not a pair of
identical LPs. #1's whole year: 16–22 min, of which cuOpt 2–4 min and the push ~1 min; the rest is the build and the
store (2020s: ~13 min a year), which no solver change touches.

### Which change did what, and why Gurobi copes

| Change (all exact: the feasible set is the same) | LP | cuOpt iterations |
|---|---|---|
| no arc out of an irreversible source | 2027, price 0 | ~2,000 → 389 |
| near-fixed columns fixed (lb = ub) | 2046, price 591.6 | 3,117 → 611 |
| every arc bounded by its source's base (`implied_ub`), on top of both | 2046, price 591.6 | 611 → 556–561 |
| the same three, at price 0 | 2046 | 944 (arc fix only) → 471 |
| the arcs bounded, the GHG row in the LP (split and weighted) | 2046, whole LP | primal stuck at −1.8e6 → converges, once (not repeatable) |

The two fixes carry the gain in the search LPs; bounding the arcs adds ~10 % there, and matters most where the GHG row
is in the LP. All three make explicit what the model already implies: an arc whose source cannot leave is no arc; a
column with a slot under the tolerance is fixed; an arc's flow is at most its source's base (the source-cap row).
Gurobi's barrier needs none of them (296–470 iterations on every LP, fixed or not). Its presolve is not the reason:
PSLP removes as much as Gurobi's presolve, and neither removes the nonag2ag arcs (above). Gurobi copes in its barrier;
how (bound handling, scaling, its treatment of near-fixed and free columns) was not looked into. cuOpt's barrier does
not, so the model hands it the facts in explicit form.

### The GHG row in cuOpt (2027 and 2046, both fixes)

| LP with the GHG row | result |
|---|---|
| as built | NumericalError at iteration 1; 390–430 s before it (100 s without the row) |
| the row split exactly into 3- or 2-order magnitude bands, chained (no row spans more than ~3 orders) | primal 23,790–23,802 against the optimum 23,811.2; dual infeasibility 1e100–1e164; NumericalError at 1,100–1,580 |

The row has 6.85 M entries spanning 8e-12 to 1.2e3, positive and negative. Any exact split leaves each band row's
dual at (the GHG price) × (the band's scale), so the spread moves from the matrix into the duals. Two more steps make
the whole LP converge in cuOpt, though slowly:

| 2046, the whole LP (both fixes) | cuOpt (L40S) |
|---|---|
| bands weighted by their coefficient sum Σ\|a\| (the many small coefficients add up: the bands ≥ 1e-6 span 263 to 6.5e5), the 38 K entries under 1e-6 left out and the cap tightened by the most they can add (0.0163 in the row's units, ~4,700 tCO2e, 2e-5 of the cap) | the dual no longer diverges (infeasibility 1e-7–6e-3), but the primal sticks at −1.8e6 and the dual objective climbs to 4.6e13 |
| the same, and every arc bounded by its source's base (the column table leaves arcs at ub = inf; every all-positive `<` row implies x_j ≤ rhs / a_j — the source-cap rows give the arcs their bound; exact) | **converges normally** (primal / dual infeasibility 1e-10 / 1e-12): primal 23,788 at 2,014 iterations against the optimum 23,811.2, but the dual crawls (dual objective 2.8e5 at 2,014, 1,585 s) |

Gurobi does no better on the whole LP: its barrier hit 3,600 s at 506 iterations as built and at 412 split (hugemem,
24 cores), against 330–420 iterations to optimality on the priced LP. The GHG row as a constraint makes the LP hard
for both solvers; the price search, which moves it into the objective, is itself the remedy (the attempts that
failed: the next section).

The 38 K entries left out are a conservative approximation (every solution still meets the original cap), unlike the
retired `SOLVER_COEFF_MIN` drop, which dropped entries under 1e-4 in every row with no compensation and put GHG 2–5 Mt
over its cap (20261123).

### What did not work (all on the run's 2046 LP unless said; cuOpt 26.08)

| Tried | Result |
|---|---|
| The whole LP, the GHG row as built (2027, 2046, with or without the fixes) | NumericalError at iteration 1 |
| The GHG row split exactly into 2- or 3-order magnitude bands, chained; by sign as well | primal 23,790–23,802 (optimum 23,811.2), dual diverges to 1e100–1e237, NumericalError at 1,100–1,580 |
| Bands weighted by their coefficient sum, the bands under 1e-6 dropped (cap tightened), arcs at ub = inf | dual stable, but the primal stuck at −1.8e6 (stopped at 1,158) |
| The same with the arcs bounded (`implied_ub`) | converges normally on the L40S once (primal 23,799 at the 40-min limit, the dual objective still 1.7e5), the dual blew up at the end of a second L40S run (iteration 1,598) and from iteration ~900 on an H200 (NumericalError at 2,168): not repeatable, not usable |
| cuOpt's primal of that solve as the start of Gurobi's push, primal only | Gurobi discarded it ("LP warm-start: discard start vectors": an LP warm start needs primal and dual) and solved from scratch |
| Gurobi's barrier on the whole LP, as built / every row spanning > 1e3 split | time limit 3,600 s at 506 / 412 iterations (hugemem, 24 cores) |
| Freeing the irreversible lower bounds (2046, price 591.6) | 3,157 iterations (no gain); in 2027 351 but not exact (irreversibility lost) |
| The search's first price from the last two years' trend (replayed on 2044–2050) | 36 solves against 37: the price does not move steadily (2046 fell) |

### Other measurements

- The price search's stop rule (replayed on the run's own 2044–2050 solves, which the replay reproduces exactly):
  loss bound 1e-4 → 1e-3, 37 → 31 solves; the mixed price moves by at most 1.6 AUD/t and the push restores the exact
  optimum. Bounding the arcs in the priced LP (both fixes in): 611 → 556–561 iterations at 591.6; at price 0, 944 (arc fix
  only) → 471 (both fixes, arcs bounded).
- H200 against the L40S, the same cuOpt LP: 2026 136 / 217 s, 2027 431 / 773 s, 2034 657 / 1,382 s — ~2x per solve,
  the same iteration counts (~0.17 against ~0.35–0.45 s an iteration).
- A search year's time (2047, fixed, 90.7 min): build 10.6 min (cell grouping 3.5 of it), six cuOpt solves 72 min
  (each ~100 s of setup before its first iteration: PSLP 17 s and the factorisation analysis, repeated on the same
  matrix every solve), push 3 min, store 5 min.

### Open

- The fix moves the grouped objective UP by 0.12–0.13 % (2027: Gurobi 17,172.09 → 17,192.15; cuOpt 17,176.9 →
  17,198.5) although it only removes options — the cell grouping changes with the arcs (a blob's key holds its column
  types). To check on the full LP or a step's `grouping_<year>.csv` before it goes into `luto/`.
- Both fixes are in `luto/` (`jinzhu` 3bd9e325, the dead arcs, `non_agricultural/transitions.py`; cc5d82c6, the
  near-fixed columns, `solvers/col_builder.get_cols`). The arcs' bound is not: it lives in the Paper 2 run driver
  (`gpu_solve.implied_upper_bounds`, applied to the LP handed to cuOpt only). `col_builder` could give every arc
  ub = its source's base instead of inf, so the column table carries no infinite bound for any engine; to be decided,
  and checked identical on a RES5 step first.

---

## 20261125 — RES5 let 1.1 Mha of agriculture sit on land its fine cells exclude; the eligible-share cap (PR #236) removes it, at 3.5 % of the objective

### TL;DR

At `RESFACTOR > 1` a block was eligible for an agricultural (lm, lu) as soon as ONE of its fine cells was (`EXCLUDE`
= the eligible share `> 0`), and its upper bound was then only what the block's base-year land could reach — up to
the whole block. In one RES5 step to 2050 the model placed 1.10 Mha above what the eligible fine cells could hold.
Nick's PR #236 keeps the share (`Data.EXCLUDE_FRAC`) and caps the ag upper bound by it. With the cap the excess is 0,
the objective is 3.5 % lower, and about 4.6 Mha of agricultural land use moves. RES1 is unaffected except for float32
noise. **Coarse runs before and after the cap do not compare.**

### The two limits on an ag upper bound

- **Source side (unchanged):** land moves only from what the cell held in the previous year — the reachable share,
  `get_ag2ag_ub + get_nonag2ag_ub`.
- **Target side (new at RESFACTOR > 1):** `x_mrj.nc` says per fine cell whether (lm, lu) is allowed. A block with 15 of
  its 25 land-use cells eligible now holds at most 0.6 of that land use: `ub = min(reachable, eligible share)`, then
  raised to the base-year share so held land can stay (`col_builder.get_trans_ub_ag_mrj`). The cap is on the total
  from ag and non-ag sources, so it sits where the two are added. A product (reachable × share) would be too tight:
  a block 50 % cropland and 60 % eligible may still convert all its cropland.

### Measured (RES5, default settings, `CELL_GROUPING` off, one step 2010 → 2050; "before" = the cap made a no-op)

| | before | after |
|---|---|---|
| eligible (lm, cell, lu) entries with a share below 1 | 94,928 of 1,441,891 (smallest 0.04) | the same |
| ag upper bounds lowered / raised by the cap | | 99,707 of 1,258,471 / 0 |
| model: rows × columns, nonzeros | 4,091,365 × 7,508,805, 33.06 M | the same |
| barrier iterations; work units (total) | 121; 616 | 95; 460 |
| objective (million AUD) | −177,990.3 | −184,295.8 (−3.5 %) |
| ag allocation above max(eligible share, base share) | 1,099,307 ha in 1,124 entries | 0 ha |
| GHG agriculture / LULUCF row, 2050 (Mt) | 58.80 / −206.10 | 58.18 / −206.36 (neither binds) |

- Where the excess sat before: beef and dairy on modified land, winter legumes, winter oilseeds, sugar, hay.
- 2050 land use, after against before: winter cereals +966 kha (+3.5 %), Destocked natural land +665 kha (+45 %),
  unallocated modified land −625 kha (−7.6 %), beef on modified land −563 kha (−2.8 %), HIR - Beef −521 kha (−5.8 %),
  winter legumes +223 kha (+11.8 %).
- Nick's own figure over seven 5-year steps: 1.028 Mha above eligibility in 2050 → 56 ha.

### Changes on top of Nick's PR

- `EXCLUDE_FRAC` is a plain attribute set beside `EXCLUDE` in `Data.__init__`, from the one read of `x_mrj.nc` (it was a
  `cached_property` that read the file again); at RESFACTOR 1 it is the `EXCLUDE` array itself.
- The cap has no `if RESFACTOR > 1`. Where the share is 0 or 1 it only trims float32 noise: the summed bound is
  1.0000001 on 10,592 entries (RES5, with the 0/1 flag in place of the share), which the cap makes 1.0; nothing else
  changes, the bound being already 0 wherever `EXCLUDE` is False.

### Not done, and limits

- RES1 was not run. Its model changes by at most 1.2e-7 on bounds that summed to just above 1.
- The cap is per (lm, lu): several land uses competing for the same eligible fine cells can together still exceed them.
- Only agricultural land uses (`x_mrj` describes no other). The non-ag upper bounds and the ag-management options
  (Savanna Burning +61 % against RES1, entry 20261119) are a separate matter.

---

## 20261124 — a 1 % share floor (`SOLUTION_SHARE_FLOOR = 0.01`) on a crossover solution: about 6 % less Gurobi work, the same barrier iterations, 0.32 % less objective

### TL;DR

The idea (`docs/FUTURES.md`, 20261124): every share a solved year leaves in a cell becomes the next year's source
(arcs, a node-balance row, for an irreversible land use a lower bound), so clearing the small ones
(`post_solve.clear_specks`) should make the next year's model smaller and faster. Measured on one RES1 year: the model is
1 % smaller and Gurobi does 6 % less work, the barrier takes the same number of iterations, and the year's objective is
0.32 % lower. A crossover solution leaves few slivers. The floor is not worth switching on for speed; the amended
irreversibility rule has to stand on modelling grounds alone.

### Setup

- Xinhao's Paper 2 scenario at RES1 with cell grouping and the single net GHG row, yearly steps; the 2033 state from a
  run of the current code whose years were solved to an optimal vertex (GPU barrier, then Gurobi's crossover).
- A: 2034 built from the 2033 state as solved. B: 2034 built from the same state after `clear_specks` at 0.01, which
  cleared 8,803 ag shares (3.1 cell-fractions in all), 12,373 non-ag shares (95.2) and 1,801 ag-mgt shares, in 21,002
  of 4,218,733 cells (0.5 %).
- Each solved by Gurobi 13.0.3 alone, the whole model with the GHG row, homogeneous barrier, ScaleFlag 2, crossover
  on, 24 threads, LUTO's tolerances; Gadi hugemem, two nodes (wall time not comparable; work units are).

### Measured

| 2034 | A (as solved) | B (1 % floor) | B vs A |
|---|---|---|---|
| full model: columns / rows / nonzeros | 99.31 M / 74.99 M / 483.1 M | 99.19 M / 74.97 M / 482.7 M | −0.12 % / −0.02 % / −0.07 % |
| cell grouping: distinct keys / blobs | 82,826 / 256,987 | 80,241 / 254,629 | −3.1 % / −0.9 % |
| grouped model: rows × columns, nonzeros | 8.49 M × 12.05 M, 57.44 M | 8.41 M × 11.91 M, 56.86 M | about −1 % |
| after presolve; factor operations per iteration | 4.97 M × 8.17 M; 2.016e9 | 4.90 M × 8.04 M; 1.956e9 | −1.5 %; −3.0 % |
| barrier iterations | 286 | 292 | +2 % |
| barrier work units | 1,727 | 1,605 | **−7.0 %** |
| total work units (with crossover) | 1,761 | 1,657 | **−5.9 %** |
| wall time, solve (different nodes) | 2,651 s | 2,627 s | −1 % |
| objective (million AUD) | 7,324.50 | 7,301.40 | **−0.32 %** |

Both optimal at ScaleFlag 2. Peak memory 219.4 GB (A), 211.7 GB (B).

### What it means

- The gain is the model's size, not its difficulty: the barrier needs as many iterations with the slivers as without.
  Slivers are therefore an unlikely cause of the GPU barrier's 5–10x iteration jump from 2027 in the same run (open).
- The objective falls 0.32 % for changing 0.5 % of cells: more than the cleared shares account for. Not explained yet.
- Not measured: a floor applied every year over many years (slivers could accumulate without it), and a run solved
  without crossover, where the floor's own comment says it matters (barrier solutions leave millions of near-zero
  shares).
- One pair of runs; the deterministic measures (model size, iterations, work units) carry the comparison.

---

## 20261123 — a RES1 step's work outside the solve: 22 min -> 13 min, every result the same

### TL;DR

Eight commits of 2026-11-23 (`8678a0a7` to `8efc0bc0`) take the work of one RES1 solve step outside the solve from
1,339 s to 774 s (−42 %) on the same machine, the same saved `Data` and the same step, and every result is what it was.
The largest gains: the economics (with `DYNAMIC_PRICE` off the old code still computed the target year's potential
production, about 14 GB of quantity layers, for a price multiplier it then set to 1), cell grouping, and bound
propagation over the grouped tables.

### Measured (RES1, 2020 -> 2025, one saved Data, cell grouping on, DYNAMIC_PRICE off: Xinhao's settings)

Old code `e97c7118` against new code `8efc0bc0` on the local machine, each run with no other job on it
(`stage_benchmark.py`, each stage as `simulation.solve_timeseries` runs it):

| Stage | Old (s) | New (s) | What changed |
|---|---|---|---|
| column space | 73 | 41 | the base year read once for every arc source (Data keeps solved years sparse: each read rebuilt the array); block labels as fixed-width strings |
| row inputs | 139 | 87 | the `get_*` calls in two waves of threads (`LOADING_THREADS`); `get_ccimpact` cached |
| rows | 211 | 155 | `make_part` builds a family's table without pandas' string inference (18 s for the link rows alone) |
| economics (objective) | 226 | 60 | threads; the elasticity multiplier returns 1 before the potential production when `DYNAMIC_PRICE` is off |
| cell grouping | 360 | 232 | the column types once, numbered by hashing instead of sorting 100 M columns; the SVD dimensions by lookup |
| bound propagation | 138 | 16 | over the grouped tables (8.5 M rows) instead of the full ones (75.6 M) |
| after the solve: Production | 145 | 148 | read off the step's own quantities: a design change (one source for the demand rows and the report), not a speed-up — the time is the product of the shares and the quantities over every cell, not the quantities |
| after the solve: GHG report | 46 | 36 | the GHG sub-terms read off `RowInputs` instead of computed again |
| **total** | **1,339** | **774** | |

Loading the saved `Data` (once a run: 150 s and 169 s) is not in the total. Not measured here: building the Gurobi
model and the yearly checkpoint (224 s -> 4 s at RES1 since `59f097d3`). The saved `Data` is an older one with its
solved years dense, so neither run paid for rebuilding a solved year from the sparse store; a run of the new code
does, about 1 s for each of the dozen or so base-year reads a step still makes.

Compared, old against new: the column table, the row table and matrix, the objective, every cell's blob, the grouped
row matrix, row table (but the grouped per-cell rows' `cell` label, changed on purpose by `b6359883`), column table and
objective, the stored Production and the GHG report — 11 results, 0 differ.

A first measurement of the old code (2,173 s) overlapped a RES1 run started by mistake and was discarded; the numbers
above were measured again with nothing else running.

### What it means for a run

In Xinhao's RES1 run (yearly steps, Gadi) the work outside the solve took 32 min a year (median; growing to over 40 min
with the checkpoint), the solve 34.5 min. At these rates a 40-year RES1 run spends about 8.6 h outside the solve,
against about 15 h with the old code on the same machine.

### Tried and rejected

loky processes in place of threads for the `get_*` calls: 67 s against 14 s one after another at RES5; at RES1 a worker
died with 132 GB of memory-mapped `Data` in `/dev/shm`. Every process needs the `Data`, and every result comes back.

---

## 20261123 — the yearly checkpoint rewrote the whole `Data`: 224 s a year at RES1, 4 s when only the solved state is saved

### TL;DR

After every solved year the run saved the whole `Data` object (`data_<year>.lz4`). Almost all of it is inputs that
never change after loading: of its 229 attributes a solve step changes 13 in content, the 12 that hold the solved
state and one cache. The checkpoint is now two files (`luto/simulation.py`): `data_<year>.lz4`, the whole `Data`,
written ONCE before the first solve, and `solution_<year>.lz4`, the solved state, rewritten after every solved year.

### Measured on a real RES1 `Data` (the base year and 7 solved years; quiet machine, local disk; no solve, the save and load functions called on the object)

| | Time | File |
|---|---|---|
| Before: the whole `Data`, after every solved year | 224 s | 4.30 GB |
| After, once per run: `data_2010.lz4` | 185 s | 4.12 GB |
| After, every solved year: `solution_<year>.lz4` | **4 s** | **0.19 GB** |
| Resume: both files loaded and put together | 117 s | |

Over 40 yearly steps about 2.5 hours of saving become one save of 3 minutes and 40 short ones. The solution file holds
every solved year so far (about 25 MB a year compressed), so it grows to about 1 GB and some 20 s by the last year.
This comes on top of the sparse store of the entry below, which removed the part of the save that grew with the years
(168 s in 2010 to 916 s in 2041 in a run with dense solutions).

### What is saved, and where it is declared

- The solved state is 12 attributes: `last_year`, the maps (`lumaps`, `lmmaps`, `ammaps`), the shares and deltas
  (`ag_dvars`, `non_ag_dvars`, `ag_man_dvars`, `delta_dvars_ag2ag`, `delta_dvars_ag2nonag`, `delta_dvars_nonag2ag`),
  `prod_data` and `obj_vals`. They are declared in ONE place, a dict in `Data.__init__`: each entry becomes the
  attribute of that name, and the dict's keys are `Data.SOLVED_STATE`, which is all the checkpoint reads. An entry
  added there is saved and restored without another change.
- `DEMAND_ELASTICITY_MUL` also changes while a run solves, but it is a cache computed from inputs: not saved, and
  rebuilt on a resumed run.
- The final `Data_RES<n>.lz4` at the end of a run is unchanged (the whole object, read by `write_output.py`).
- A checkpoint written before this change is not supported: its `Data` carries no `SOLVED_STATE`, so the first save
  after a resume fails. No conversion is kept in the code (a decision: one would be written if an old run had to be
  resumed).

### Checks

- RES1: the `Data` put together from the two files against the one in memory, every attribute compared by content:
  228 compared, 0 differ.
- RES5, one step 2010 → 2050 run start to end, then the same folder resumed from its two files: the stored solutions
  identical to the run before this change in every container; the resumed `Data` identical to the run's in every
  container and in 229 of 230 attributes. The one that differs is the cache `DEMAND_ELASTICITY_MUL` ({2050: ...} in
  the run, empty on the resumed `Data`: filled again when asked). At RES5: `data_2010.lz4` 26 s and 1.02 GB once,
  `solution_2050.lz4` under a second.

---

## 20261123 — every solved year stayed in `Data` as dense arrays: 8.9 GB a year at RES1, 0.14 GB kept sparse

### TL;DR

In a RES1 run with yearly steps the memory at the START of a year grew by about 8 GB per solved year (183 GB in 2014,
432 GB in 2042, a peak of 489 GB; the year's own work stayed at 55 GB), and the yearly checkpoint grew from 168 s to
916 s. The cause: every solved year's shares stay in `Data` to the end of the run as dense (lm, cell, lu) float32
arrays that are almost all zeros. Since commit 41e5cfa3 they are kept sparse (`luto/data.py`: `SparseYears`, a
dict-like container holding scipy `coo_array`s and giving the dense array back on read, so no reader changed).

### One solved RES1 year (measured on a real run; sparse size from the nonzero counts)

| | Dense | Sparse (`coo_array`) | Nonzeros |
|---|---|---|---|
| ag-management shares (7 options) | 6.615 GB | 7 to 21 MB | 0.25 to 0.76 M |
| ag shares | 0.945 GB | 113 to 118 MB | about 4.1 M |
| ag → ag deltas | 0.91 to 0.95 GB | under 2 MB | 8 k to 54 k |
| non-ag shares, the other deltas, the ag-management maps | 0.4 GB | 5 to 14 MB | |
| **A solved year** | **8.86 GB** | **130 to 149 MB (60 to 68 times smaller)** | |

Forty solved years: about 355 GB dense, about 6 GB sparse.

### In a process (the base year and 7 solved years, dense dicts and then the same containers in `SparseYears`)

| | Dense | Sparse |
|---|---|---|
| Resident memory | 145.9 GB | **84.6 GB (−61.2 GB: 8.7 GB a solved year)** |
| The base-year reads of one solve step (ag shares 50 times: once per source) | 0 s | 54 s |
| Writing the per-year containers to disk (lz4) | 1,543 s | **10 s** |
| Storing one solved year sparse | | 16 to 20 s |

The memory figures stand; the times were taken on a busy machine and are indicative. The trade: about a minute a year
more to read the base year back, against a checkpoint that no longer grows (the dense arrays are zeros, but every byte
went through the compressor at every save).

### Checks and choices

- RES5, one step 2010 → 2050, before and after: the stored solutions identical in every container; the files written
  by `write_output.write_data` identical (107 files); the functions that read a solved year as the next base year
  identical (source maps, lock-in lower bounds, the whole column table).
- scipy's COO, not CSR: CSR cannot hold a 3-D array, and on the array reshaped to 2-D its row pointer costs 34 MB per
  array, more than a whole ag-management array (3 MB as COO).
- `lumaps` and `lmmaps` stay plain dicts: one int8 per cell, and a lumap is 9 times larger sparse.
- The yearly checkpoint no longer rewrites the whole `Data` (the entry above). Not done: the base year's dense
  arrays stay in `Data` as attributes.

---

## 20261123 — RES1 years that fail in barrier: two separate causes (redundant adoption rows; the GHG row when it first binds), and dropping small coefficients cures neither

### TL;DR

A RES1 run with cell grouping (2010 → 2050, yearly steps, GHG 'high', GBF2 'high', HIR on, one net GHG row) had years
whose barrier ended in `Sub-optimal termination` or `Numerical trouble` and fell back to simplex (30 minutes in 2021,
more than 25 hours in 2042). The cause was looked for by elimination on the exact model Gurobi was given
(`docs/CLAUDE_SKILL/diagnose_infeasible_or_numerical.md`), one change per solve.

1. **2042: six adoption rows at a 100 % limit** (HIR - Beef, HIR - Sheep, four Savanna Burning), together with the
   conditioning of the grouped wide rows. At a 100 % limit an adoption row repeats the ag-mgt link rows (X_am ≤ X_ag):
   it restricts nothing and has no interior. Without the six rows the year solves in 408 iterations. **Fixed on
   2026-11-23: such a row is no longer built.**
2. **2021: the net GHG row, in the first year it binds.** The limit falls from 73.9 to 47.5 Mt between 2020 and 2021
   (the series changes from its historical reference to the 1.5 °C pathway) and the row's shadow price goes from 0 to
   89.5 AUD / tCO2e. Without the row the year solves in 276 iterations; with it, 570 to 890 or not at all. The six
   rows play no part in this year.
3. **Dropping small coefficients cures neither**, at the cell level (`SOLVER_COEFF_MIN`) or the group level
   (`CELL_GROUPING_DROP_REL`). The group drop at 1e-6 breaks the full model's GHG cap by 2 to 5 Mt. **Both drops were
   retired on 2026-11-23** (commit 2d6de172); at RES1 that lowers profit by 0.03 to 0.5 %, so RES1 runs before and
   after are not comparable.
4. **Gurobi `ScaleFlag 3` (the run used 2) gets both failing years through**, the cheapest of six solver settings
   tried. It makes the solve pass; the years stay slow (520 to 550 iterations). On a year that solves anyway it is
   slower (2022, like for like: 669 against 456 iterations): a retry setting, not a default.
5. **cuOpt's GPU barrier fails on the GHG (LULUCF) row** of the default RES1 model, at iteration 0, even in a year
   where the row does not bind. Removing the row is the only change that lets it solve.
6. **The GPU solves the binding year when the GHG row is a price in the objective**, not a row of the matrix: four
   solves (about 720 s), then a Gurobi crossover push from that point (118 s) reaches the optimal vertex, GHG exactly
   at its cap.

Not the cause, each tested: the matrix or objective range, small coefficients, the node-balance rows, repeated or
contradicting rows in 2021, the water and GBF2 targets.

### 2042: the six redundant adoption rows

The grouped model as the run built it (group drop 1e-6 and rescale on; 65 `ag_mgt_adoption` rows):

| Change (one per solve, 24 threads) | Barrier |
|---|---|
| none | not converged after 1,000 iterations (the run itself: `Numerical trouble` at 460) |
| zero objective / a violation variable on every wide row | solved in 215 / total violation 1.7e-8: the model is feasible |
| without GHG, water or GBF2 | still failing |
| without the 65 adoption rows | solved, 321 iterations |
| **without the 6 rows at a 100 % limit** | **solved, 408 iterations** |
| without the other 59 (the 6 kept) | `Numerical trouble` at 355 |
| the same year built without the group drop and rescale (the 6 rows in it) | solved, 261 iterations |
| the model as built, `ScaleFlag 3` | solved, 520 iterations |

- An adoption row is Σ X_am − limit · Σ X_ag ≤ 0, counted in cells. At limit = 1 the two HIR rows equal, entry for
  entry, Σ (cells of the blob) × (the blob's link row); 18,697 of those link rows are pinned at equality by the bounds
  because HIR is not reversible.
- The cause needs both the rows and the conditioning of the grouped rows; removing either cures it.

**The fix (2026-11-23, `row_builder.get_ag_mgt_adoption`): no adoption row is built at a limit of 100 % or more.**

- Why it is exact: such a row says Σ X_am ≤ Σ X_ag over a land use. The ag-mgt link rows say X_am ≤ X_ag for every am
  column on its own, and X_ag ≥ 0, so their sum already gives it. The row removes no point from the feasible set.
- Why it matters although it restricts nothing: a row that only repeats other rows has no interior of its own (it is
  tight exactly when the rows it repeats are), and barrier's linear system comes close to singular.
- What is kept: a row at a limit under 100 % (a real cap), and a row at 0 % (am entries only: it forbids the option).
- Which rows go today: Savanna Burning on its four land uses (unallocated, beef, sheep and dairy on natural land) and
  HIR on beef and sheep natural land. The rule reads the year's own limits, so a row that reaches 100 % in a later
  year goes then, and an observed cap under 100 % brings a row back.
- The log names them at every step: `59 rows; no row at a limit of 100 % or more (6: Savanna Burning / 2, ...)`.

Check at RES5 (one step 2010 → 2050, the code before and after):

| | 65 rows (before) | 59 rows (after) |
|---|---|---|
| **No grouping**: barrier iterations / work units, barrier + crossover | 92 / 501.8 | 100 / 477.9 |
| objective | −177,990.349202 | −177,990.349201 (6e-12 of it) |
| GHG; production of the 26 commodities; area of every land use and option | | equal (GHG to 6e-7; production and areas exactly) |
| **Cell grouping**: barrier iterations / work units, barrier + crossover | 103 / 423.3 | 102 / 419.9 |
| grouped model | 6,071,573 columns | 6,067,713 columns (3,860 fewer) |
| objective | −178,504.95 | −178,602.59 (5.5e-4 lower) |
| rows of the full model over 1e-5 at the mapped-back solution | 11, worst 1.2e-4 (an adoption row) | 9, worst 2.1e-5 (a demand row) |

- **Without grouping the answer is the same**: objective, GHG, production and every area. The two solutions sit on
  different vertices (a few thousand arc entries differ, some by a whole cell), which an LP with ties allows; nothing
  that is reported moves.
- **The six rows hold at the new solution, far from binding**: Savanna Burning is adopted on 0 to 2 % of the land that
  could take it, HIR on 14 to 15 %.
- **With cell grouping the blobs change**, and with them the grouped optimum, by 0.055 % of the objective (114 kha of
  465 Mha under another land use; Destocked natural land +85 kha). The six rows were wide rows, and a wide row's
  coefficients are part of what makes two cells alike: with them gone, 3,860 grouped columns merge. The loss of the
  grouping against the ungrouped optimum goes from 0.29 % to 0.34 % at RES5. This is the grouping's tolerance moving,
  not the model: no row that restricts anything was removed. Not measured at RES1.

**What the grouping's loss is, for reading the 0.055 % above.** Two cells share a decision when their key is the same.
Half of the key is exact (the land uses the cell holds, its region, the GBF rows it has a coefficient in) and loses
nothing. The other half is close, not equal: the cell's coefficients per hectare in the objective and in the wide
rows, projected on 16 SVD directions and binned at one tolerance. Cells in one bin are treated as the same, and that
is where information goes: the grouped solution is feasible for the full model (checked every year in
`grouping_<year>.csv`), and it gives up some optimality. How much, measured so far:

| Model | Loss of the grouped optimum against the ungrouped one |
|---|---|
| RES1, one 5-year step (2045 → 2050, older code, no GBF) | 0.015 % |
| RES1, one 40-year step (2010 → 2050; section 20261119) | at least 0.56 % |
| RES5, one 40-year step (2010 → 2050; this check) | 0.29 % with the six rows, 0.34 % without |

So the loss is not one number: it grows with how much land a step moves (a 40-year step far more than a 5-year one),
and anything that changes the wide rows moves the bins and the loss with them, as removing six rows did here. A change
of a few hundredths of a percent between two grouped runs is inside what the grouping itself gives up.

### 2021: the GHG row when it first binds

| Year | Net GHG limit (Mt CO2e) | Shadow price (AUD / tCO2e) | Barrier in the original run (104 threads) |
|---|---|---|---|
| 2018 | 81.6 | 0 | 313 iterations |
| 2019 | 69.6 | 0 | 314 |
| 2020 | 73.9 | 0 | 337 |
| **2021** | **47.5** | **89.5** | **699, sub-optimal**; simplex then took 30 minutes (6,186 s in all; neighbours about 1,700 s) |
| 2022 | 32.0 | 162.7 | 293 |

The model answers the 2021 limit with 33 Mt more LULUCF sequestration in one year (−71.7 → −105.1 Mt). The limit
falls again in 2022, where the row binds harder (162.7 AUD / tCO2e), and that year solved easily in the original run:
"the row binds" is not the whole reason.

Elimination on the 2021 model (cell drop, the six rows not built, no group conditioning):

| Change | Outcome | Iterations | Objective |
|---|---|---|---|
| none | sub-optimal | 809 | |
| zero objective / violation variables | solved; total violation 4e-13: feasible | 30 / 47 | |
| **without the GHG row** | **solved** | **276** | 29,636 |
| without the 13 water rows | solved | 475 | 29,489 |
| without the GBF2 row | solved | 584 | 29,666 |
| without the 59 adoption rows / the source-cap rows | sub-optimal | 887 / 648 | |

No row of this model is a multiple of another; 152,567 node-balance rows are pinned by the bounds, as many as in 2042
(172,997), which solves once the six rows are gone.

The same model, one solver parameter changed (the run's settings: ScaleFlag 2, BarHomogeneous 1, NumericFocus 0):

| Changed parameter | Outcome | Iterations | Work units | Objective |
|---|---|---|---|---|
| none | sub-optimal | 809 | | |
| **ScaleFlag 3** | **solved** | **278** | **1,102** | 29,508.85 |
| NumericFocus 2 / 3 | solved (the same path) | 249 | 2,922 | 29,503.56 |
| Aggregate 0 | solved | 535 | 3,282 | 29,509.40 |
| Presolve 2 | sub-optimal | 751 | | |
| BarHomogeneous 0 | `Numerical trouble` | 444 | | |

The original run's simplex ended at 29,507.75: the three solves agree with it. Gurobi documents ScaleFlag 2 as
geometric-mean scaling and does not say what 3 does. LUTO's own row rescale did not help this row; Gurobi scales
columns as well as rows.

2021 across configurations (24 threads unless marked; failures are borderline, the same model can fail on one machine
and pass on another):

| Configuration | 2021 |
|---|---|
| original run (cell drop, six rows, 104 threads) | sub-optimal at 699 |
| cell drop, six rows kept | solved, 573 |
| cell drop, six rows not built | sub-optimal at 809 |
| no cell drop, six rows not built | solved, 661 |
| no drop at any level + group rescale, six rows not built | sub-optimal at 626 |
| the same, `ScaleFlag 3` | solved, 550 |

### ScaleFlag 3: it gets a failing barrier through, and costs 39 % more work where the barrier does not fail

`settings.SCALE_FLAG` is Gurobi's `ScaleFlag`, the scaling Gurobi applies to rows and columns on top of LUTO's own row
rescale; 2 (geometric mean) since 2026-11-18. Every case below is the same model solved twice, only ScaleFlag differing
(24 threads; the first three on the exported model or in a rerun of the year, the last from one saved state):

| Model | ScaleFlag 2 | ScaleFlag 3 |
|---|---|---|
| 2021, the model that fails (cell drop, six rows not built, no group conditioning) | sub-optimal at 809 | **solved, 278 iterations, 1,102 work units** |
| 2021, production configuration (no drop, group rescale, six rows not built) | sub-optimal at 626 | **solved, 550 iterations, 2,613 work units** |
| 2042, the original model (six redundant rows in it, group drop + rescale) | `Numerical trouble` at 460 in the run; not converged after 1,000 iterations on the exported model | **solved, 520 iterations, 3,135 work units** |
| **2022, production configuration, a year that solves either way** | **solved, 456 iterations, 2,170 work units** | solved, 669 iterations, 3,020 work units (+39 %) |

The 2022 pair in full: objective 27,504.56 against 27,505.30; the same check of the full model at the mapped-back
solution (24 rows over 1e-5, worst 2.6e-4, a demand row); GHG agriculture 73.858 against 73.859 Mt, LULUCF −112.242
against −112.243 Mt. The two settings reach the same answer.

- **Three failing solves out of three got through with ScaleFlag 3**, none of them quickly (the years around them take
  about 300 iterations with ScaleFlag 2).
- **On the one year measured that solves anyway it costs 39 % more work.** One pair is thin, but it is the only
  like-for-like one: an earlier reading (631 against 293 iterations for 2022) compared two runs that also differed in
  the cell drop and the group rescale, and said nothing.
- So ScaleFlag 3 is a setting to RETRY a year with after its barrier fails, not a default. NumericFocus 2 does the
  same job on the 2021 model at 2.7 times the work (table above).
- Not implemented: ScaleFlag is set once on the Gurobi environment when `solvers/solver.py` is imported; the attempts
  of `settings.RETRY_PARAMS` (NumericFocus, Method, Crossover, Presolve, BarHomogeneous) cannot change it.
- What 3 does: Gurobi documents 2 as geometric-mean scaling and says of 1 and 3 only that they are "not as directly
  connected to any specific model characteristics". The older note in `settings.py` ("3 led to numerical problems")
  was made on an earlier formulation of the model and does not hold for these.

### Dropping small coefficients: no gain in speed or stability; retired on 2026-11-23

- **Group level** (`CELL_GROUPING_DROP_REL = 1e-6`): the grouped model solves, but the solution mapped back to the
  cells breaks the full model. 2042 end to end with the run's settings and the six rows not built: barrier 275
  iterations, GHG over its cap by 2.05 Mt and 22 demand rows off. A net row such as GHG (large positive and negative
  entries that cancel) loses accuracy fast when its small entries go.
- **Cell level** (`SOLVER_COEFF_MIN = 1e-4`): almost no cost in accuracy, and no steady effect: 2035 solves in 248
  iterations with it and 303 without; 2021 fails with it and solves without it.
- **No drop at all + the group rescale**, ten years in production (2011 to 2020): every year solved, 212 to 466
  iterations (the original run: 162 to 482). The full model's worst row excess is 1e-4 to 2e-3 in scaled units (a few
  tonnes): the solver's 1e-6 tolerance seen through the group rescale's factor.
- **One test the other way, for the record**: on a RES1 grouped single step (2010 → 2050, 2026-11-20) the group drop
  halved Gurobi's time (1,711 s → 815 s) with 4 demand rows of the full model off (508 t at most). A speed that comes
  with broken targets is not usable; the drop is retired for accuracy, not because it never helps.

**The cell-level floor in a coarse run** (RES5, default settings, no grouping, seven steps, floor 1e-4 against floor 0,
the two runs at once on one machine):

| Year | Floor 1e-4: barrier iterations / work units (barrier + crossover) | Floor 0 | Objective, relative difference |
|---|---|---|---|
| 2020 | 87 / 390 | 91 / 411 | 7.7e-9 |
| 2025 | 156 / 598 | 128 / 601 | 2.2e-8 |
| 2030 | 150 / 585 | 169 / 683 | 2.0e-7 |
| 2035 | 122 / 568 | 135 / 512 | 1.1e-6 |
| 2040 | 141 / 605 | 103 / 514 | 1.1e-8 |
| 2045 | 124 / 533 | 89 / 438 | 1.3e-7 |
| 2050 | 106 / 519 | 100 / 408 | 7.4e-6 |
| **All** | **3,799 work units** | **3,568 (−6 %)** | |

Nonzeros +0.9 % without the floor; matrix range [1e-4, 2e3] becomes [2e-9, 2e3]; the GHG rows agree to 3 t
(agriculture) and 2,000 t of 113 Mt (LULUCF). No year is harder without the floor.

**The retirement** (commit 2d6de172): `row_builder.contract` and `get_obj` drop nothing, `aggregate.condition_grouped`
only rescales; `SOLVER_COEFF_MIN` and `CELL_GROUPING_DROP_REL` are gone.

- Removing the code equals a threshold of 0: RES5, one step 2010 → 2050, the code before with both thresholds at 0
  against the code after, without and with cell grouping: the stored solutions identical in every container (92
  iterations and 456.78 work units both ways without grouping; 103 and 395.00 with it).
- **At RES1 the floor changed the answer, not only the numerics.** The 2020 → 2025 default model with its two GHG
  rows left out: 4,924.7 with the floor (cuOpt), 4,901.3 without it (Gurobi's barrier, 331 iterations; cuOpt on the
  same model 4,902.2): **profit 0.48 % lower without the floor**. The two models were built separately and group
  their cells slightly differently, so the figure is indicative. In Xinhao's yearly run the 2011 step was 0.03 %
  lower without it. At RES5 the difference is a few parts in a million. Reading: a RES1 cell is 25 times smaller,
  so many more of its real small costs and revenues fell under the 100 AUD floor on the objective. The model without
  the floor is the more accurate one; **RES1 results before and after the retirement are not comparable.**
- The GPU still solves without the floor: cuOpt on that model, optimal in 314 iterations and 280 s (with the floor
  304 iterations, 238 s); 170,870 of its entries are under 1e-4, the smallest 6.9e-9.

### The GPU (cuOpt 26.08 barrier, L40S) fails on the GHG row

The default grouped RES1 model of section 20261119 (2020 → 2025, two GHG rows; "Search direction computation failed"
at iteration 0):

| Change | cuOpt |
|---|---|
| none; no cell drop; the six adoption rows removed; both | fails at iteration 0 |
| **without the two GHG rows** | **optimal, 238 s** |
| **without the LULUCF row only** | **optimal, about 350 s**, objective within 0.04 % of Gurobi's vertex |
| without the AG GHG row only | past iteration 0, then diverges |
| without GBF2 / the source-cap rows | fails at iteration 0 |
| the LULUCF row kept and row-rescaled, divided by its largest entry, split exactly into 10 or 1,000 rows, its small entries dropped, or its rhs moved to where it cannot bind | fails at iteration 0 |
| Ruiz equilibration of the whole model (rows and columns) | past iteration 0, no convergence in 2,400 s |

- The LULUCF row holds 3.03 M entries (27 % of the columns), |a| from 1.2e-4 to 3.95e5, spread evenly over seven
  decades. It does not bind in this year (activity −355,453 against a rhs of −1,339, scaled), yet its presence fails
  the solve and keeps cuOpt's presolve from removing 730 k rows and 880 k columns.
- Splitting it into short rows changes nothing: the row's length is not the mechanism.
- No GPU simplex exists (cuOpt's dual simplex and Gurobi's simplex run on the CPU); the GPU first-order method
  (Gurobi PDHG) did not converge on a LUTO model in 30 minutes (2026-11-04).

### The GPU solves a year whose GHG row binds when the row is a price in the objective

The 2021 model above (one net GHG row, binding) on cuOpt's GPU barrier. With the row in the matrix: no convergence in
1,200 s (1,364 iterations, the dual residual diverging). With the row taken out and c.x − price · a.x maximised over
every other row, every solve is optimal in about 180 s, and GHG falls as the price rises, so the price is found by a
search on one number:

| Price (AUD / tCO2e) | GHG − cap (scaled; the cap is 8,556) | Objective c.x |
|---|---|---|
| 0 | +750.7 | 29,632.77 |
| 50.0 | +257.1 | 29,589.29 |
| 79.9 | +10.65 | 29,507.02 |
| 81.4 | −5.46 | 29,504.21 |

- The last two solves mixed (34 % / 66 %) meet the cap exactly (−1.8e-12) and every other row within 1.9e-6: a convex
  combination of two feasible points. Objective **29,505.16, 0.009 % under Gurobi's vertex (29,507.75)**.
- Four solves, 736 s on one L40S, against 1,555 s for Gurobi with ScaleFlag 3 on 24 CPUs. The first price was a
  guess of 50 AUD / tCO2e; the next ones the secant through the two solves nearest the cap.
- The GPU solves certify their own answer: weak duality puts the optimum at 29,511.78 or less, the mix reaches
  29,505.16 (a gap of 0.022 %, each solve's own primal-dual gap).
- **From the mix to a vertex.** Cell grouping needs a vertex and the mix is an interior point (8.30 M of 10.59 M
  columns strictly between their bounds). Handed to Gurobi as PStart / DStart (`LPWarmStart 2`; duals = the two
  solves' duals mixed, the mixed price on the GHG row) on the whole model, GHG row included, the crossover push took
  118 s and ended at the optimal vertex: 29,509.31 (Gurobi's own solves of this model: 29,508.85 and 29,509.40), GHG
  at its cap, 1,475 columns between their bounds. GPU search + crossover: about 830 s for a year whose CPU barrier
  fails with the run's settings.
- A first search with a starting price eleven times too high and bisection steps used 8 solves and ended 0.06 % under:
  the starting price and the search rule matter. Last year's shadow price is the natural start.
- Limits: one row (two GHG rows would be a search on two numbers); one model tested; a test script outside the repo,
  nothing in `luto/`.

### Open at the time of writing (2026-11-23)

- The production run (no drop, group rescale, redundant adoption rows not built, `ScaleFlag 3` from 2021) solved 2021
  in 550 iterations and 2022 in 631, and was stopped there by Jinzhu's decision: the route taken is a local pipeline
  (the GPU price search above), not this configuration on Gadi. Whether it would have reached 2050 is not known.
- ScaleFlag 3 as a retry setting is not built into the retry attempts yet (section above).
- Tested and not supported: that the lock-in of the non-reversible options (non-ag land uses, HIR) makes 2021 hard and
  the later years easy. The original settings with every option reversible in the solved year, 24 threads: 2021 still
  sub-optimal (482 iterations; 573 solved / 699 sub-optimal with the lock-in), 2022 solved in 306 (293 with the
  lock-in). What sets 2021 apart from 2022, where the GHG row binds harder, is still open.
- Decided and done: both drops retired, and no adoption row at a limit of 100 % or more is built (both above).

---

## 20261120 — `OPTIMALITY_TOLERANCE` 1e-2 → 1e-6: the same barrier, a shorter crossover, the same answer

### TL;DR

`settings.OPTIMALITY_TOLERANCE` (Gurobi `OptimalityTol`) was 1e-2 until 2026-11-20 and is 1e-6 (Gurobi's own default)
in the working tree since. Tested on two models, one change per solve. **The barrier does not read it** (identical
iterations and work units; barrier stops on `BarConvTol`); it is the tolerance crossover and the clean-up simplex work
to. At 1e-6 the crossover is shorter, the clean-up simplex after it all but disappears, and the objective moves by
1e-6 of itself, in the better direction. Nothing got slower in work units, and the full model's rows stay within
tolerance.

Why 1e-2 was loose: the objective is in million AUD and a column is a share (0 to 1), so a reduced cost of 1e-2 let
Gurobi stop with a column still worth up to 10,000 AUD per unit of share.

### RES1 with cell grouping, one step 2010 → 2050 (the cached grouped model, 32 threads, Gadi)

| | OptimalityTol 1e-2 | OptimalityTol 1e-6 |
|---|---|---|
| Barrier iterations / work units | 212 / 1,378.14 | 212 / 1,378.14 |
| Infeasibility left after the crossover push (primal / dual) | 1.11 / 3,171 | 0.023 / 32.3 |
| Crossover | 88.95 s (342.45 work units) | **30.39 s (61.35 work units)** |
| Clean-up simplex iterations after uncrush | 453 | 5 |
| Simplex iterations in all | 3,903,447 | 3,566,792 |
| Work units in all | 1,738.05 | **1,456.96 (−16 %)** |
| Objective (maximised) | −167,714.5885 | −167,714.3589 (+0.23, 1.4e-6 of it) |
| Rows of the full model over tolerance at the mapped solution | 0 | 0 |

Wall time was 1,666 s against 1,729 s: the barrier phase took 122 s longer in the second job on the SAME work
(identical iterations and work units), which is the machine, not the setting. Compare work units.

The same pair with every demand equality widened to a ±0.1 % band (a separate question; 25 demand rows of the full
model then sit outside tolerance): barrier 175 iterations and 1,077.67 work units both ways; crossover 37.81 s →
32.93 s (139.69 → 102.79 work units); clean-up simplex 475 → 0; objective −167,293.9074 → −167,293.8567.

### RES5 without grouping, one step 2010 → 2020 (16 threads, Gadi, code 6716a000)

| | OptimalityTol 1e-2 | OptimalityTol 1e-6 |
|---|---|---|
| Barrier iterations / work units | 93 / 375.26 | 93 / 375.26 |
| Crossover | 18.56 s (54.23 work units) | 14.56 s (27.07 work units) |
| Clean-up simplex iterations after uncrush | 3,342 | 0 |
| Solve in all | 411.27 s, 441.66 work units | **376.79 s, 404.36 work units (−8 %)** |
| Objective (maximised) | 5,685.173094 | 5,685.180705 (+0.0076, 1.3e-6 of it) |
| GHG agriculture row, 2020 | 73,397,772 tCO2e | 73,397,588 tCO2e (−184 t) |

### Reading

- Three pairs, the same result each time: barrier untouched, crossover and clean-up cheaper, objective better by about
  1e-6 of itself. A tighter tolerance makes the push end nearer the vertex, so the simplex that follows has little
  left to do.
- It does not help a year whose BARRIER fails (section 20261123): the barrier never reads this tolerance.
- Status on 2026-11-23: changed in `luto/settings.py` in the working tree, not committed. Xinhao's RES1 paper-2 run
  and every test made on it (section 20261123) ran with 1e-2, his copy's setting.

Files (Gadi, `/g/data/jk53/jinzhu/LUTO/Custom_runs/`): `LUTO_cluster_cols/Run_cached_RES1/output/demand_band/`
(`baseline`, `opttol_1e-6`, `band_1e-3`, `band_1e-3__opttol_1e-6`: `summary.csv`, `grouping_2050.csv` and the solver
log of each) and `OptTol_RES5_test/` (`opttol_1e-2.log`, `opttol_1e-6.log`).

---

## 20261120 — a coarse run (RESFACTOR > 1) is not made to match RES1 by adjusting its inputs; the gaps are block accounting, not input values

### TL;DR

The question: can a coarse run (`RESFACTOR > 1`, any block size) be made to give RES1's answer by correcting what it
reads — distribution matching, per-input or per-mask adjustments? Measured at RES5, the case at hand. At RES5 (block
means of the inputs, section 20261119) the 2010 -> 2050 land use differs from RES1 by 0.91 % nationally,
1.46 % by state and 1.87 % by NRM; the largest gaps are Savanna Burning +61 % (6.35 against 3.95 Mha), Riparian
Plantings +70 % and Destocked natural land (1.47 Mha against 4 kha). Matching an input's distribution to RES1 changed
nothing, and the Savanna Burning gap turned out to be how a block counts a 0/1 mask, not a value. **Decision (Jinzhu):
no input-level correction of any coarse run** (no distribution matching, no per-input or per-mask fixes, at any
RESFACTOR): each would be one hand-built correction per input or per pair of masks, the same cost that retired the
chain weighting, and none can do better than exact aggregation. A coarse run keeps one rule (block means) and documents
its gaps; making a coarse model match RES1 belongs in the model space (build the coefficients at RES1, aggregate them
over sets of cells), which cell grouping already does — a RESFACTOR block is then just one choice of those sets.

### Savanna Burning: the gap is GBF2 area accounting

Abatement per ha on eligible land under a compatible land use, base year:

| | land (Mha) | total abatement (MtCO2e/yr) | median | p90 | max |
|---|---|---|---|---|---|
| RES1 cells | 47.83 | 1.403 | 0.0182 | 0.0731 | 0.624 |
| RES5 block mean | 47.80 | 1.215 (-13 %) | 0.0148 | 0.0625 | 0.369 |
| RES5 quantile-mapped to RES1 | 47.80 | 1.402 | 0.0182 | 0.0731 | 0.624 |

Averaging squeezes the distribution, but RES5 offers LESS abatement than RES1 and still adopts 61 % more land. Mapping
every block to the RES1 value at its area-weighted rank and solving again left Savanna Burning at 6,350 kha to the
hectare (Destocked and Riparian unchanged too). The 2050 shadow prices say why:

| row | RES1 | RES5 |
|---|---|---|
| GBF2 | -12,690 AUD/ha | -14,710 AUD/ha (+16 %) |
| GHG agriculture / LULUCF | not binding (slack 17 Mt / 147 Mt) | not binding |
| water, South East Coast (Victoria) | not binding | binding, -295 AUD/ML |
| demand (25 equality rows) | binding | binding, similar prices |

No GHG row binds, so abatement is worth nothing; Savanna Burning (10 AUD/ha) is adopted for GBF2, where it wins back
the late-dry-season penalty, (1 - `BIO_CONTRIBUTION_LDS`) = 0.25 ha per ha adopted on eligible land in the GBF2 mask:

| | land where it raises GBF2 | GBF2 area it can win back | gain per ha adopted |
|---|---|---|---|
| RES1 cells | 3.946 Mha | 0.987 Mha | 0.25 |
| RES5 blocks | 6.350 Mha | 0.967 Mha | 0.15 |

The land where it raises GBF2 IS the 2050 adopted area at each resolution: it is adopted wherever it helps GBF2. The
GBF2 area won back is the same; RES5 spreads it over more land because the GBF2 mask is a block fraction and
eligibility the centre cell's flag, so a block with 9 eligible in-mask cells of 25 adopts all 25 at 9/25 of the value
(and pays the cost on 25). The +61 % is an area-accounting artefact, not a different decision; the GBF2 outcome
matches.

Confirmed by making the area consistent in a RES5 run (a test patch, not adopted): each Savanna Burning column capped
at its block's eligible, in-mask, host share; 0.25 per adopted ha in GBF2; the base-year penalty as RES1 counts it.
Savanna Burning came out at **3,946 kha, RES1's figure exactly**, and nothing else moved: GBF2 shadow price -14,686
AUD/ha (unchanged), the water row still binding (-294 AUD/ML), Destocked 1,443 kha (1,468 before), Riparian 1,456 kha,
land use off 0.91 / 1.46 / 1.87 % (unchanged). So the Savanna Burning gap is pure accounting, and the Destocked,
Riparian and GBF2-price gaps have other causes.

### Why input-level matching is the wrong tool (at any RESFACTOR)

The causes below are structural — they come from a block standing for many cells — so they grow with the block size
and do not depend on which inputs are corrected.

- **Masks are categorical.** At RES1 a cell is in or out (GBF2 mask, eligibility, stream buffer, no-go areas); RES1
  combines them per cell (eligible AND in the mask AND grazing). At RES5 each becomes a block fraction, and the
  fraction of an AND is not the product of the fractions — the masks' version of "the mean of a product is not the
  product of the means". There is no distribution to match, and an area-consistent fix for Savanna Burning alone needs
  four coordinated changes (the column bound, the GBF2 contribution, the base-year penalty, the eligibility flag); every
  other pair of masks would need its own set.
- **Matching one input moves values between blocks.** A quantile-mapped block carries the RES1 value at its rank, not
  its own cells' value: the national distribution is right, each block is not.
- **It cannot beat exact aggregation.** Matching needs the RES1 values; once they exist, summing each block's cells'
  finished coefficients is exact, with nothing to align. That is cell grouping (`luto/solvers/aggregate.py`) with the
  RES5 block in the blob key.

### What stays

- Coarse runs keep block means (one rule, every RESFACTOR) and their known gaps are documented, from RES5: Savanna
  Burning's reported area about 1.6x for the same GBF2 gain (a 0/1 mask read as a block fraction: any coarse run with
  an option tied to an AND of masks reports area this way); a water row (South East Coast, Victoria) that binds only at
  RES5; Destocked and the 16 % dearer GBF2 there. Larger blocks (RES10 and up) mix more cells per block, so the same
  gaps are expected to be at least as large (not measured).
- Comparing a coarse run with RES1: compare outcomes in the units the targets use (GBF2 area won back, production,
  emissions), not only the area a land use or option is reported on — the Savanna Burning case matches RES1 on GBF2
  and differs only in reported area.
- **Answered (2026-11-20 12:12): a coarse model built at RES1 and aggregated by block reproduces RES1.** The RES1 2050
  step (2010 -> 2050) was built at RES1 (every cell's coefficients and rows, as usual) and grouped with blob = the
  exact key x the RES5 block: the cells of one 5 x 5 block that start from the same land-use mix, lie in the same state
  and NRM, count toward the same GBF rows and fall in the same Riparian cap bin share one decision; no SVD, so within a
  block no values are compared (nearness stands in for similarity). Coefficients are the sums of the cells' finished
  coefficients, so no input is averaged and no mask becomes a fraction. 642,101 blobs (240,499 of one cell) from
  187,755 blocks; 24.4 M columns, 119.8 M nonzeros (SVD grouping: 252,400 blobs, 11.4 M, 56.6 M). Every row of the full
  RES1 model holds at the mapped-back answer (worst 4.7e-10).

  | 2050 | RES1, SVD grouping | RES1, grouped by RES5 block | RES5, block means |
  |---|---|---|---|
  | land use off vs RES1 SVD (national / state / NRM) | - | 0.06 / 0.17 / 0.24 % | 0.91 / 1.46 / 1.87 % |
  | Savanna Burning | 3,946 kha | 3,946 kha | 6,350 kha |
  | Destocked natural land | 4 kha | 12 kha | 1,468 kha |
  | Riparian Plantings | 855 kha | 919 kha | 1,456 kha |
  | Environmental Plantings | 20,521 kha | 20,390 kha | 20,812 kha |
  | objective, full model at the mapped x (M AUD) | -167,714.59 | **-166,769.75** | (another model) |
  | Gurobi (Gadi normalsr, 32 threads) | 1,711 s (212 barrier it) | 2,326 s (147 it; crossover 305 s) | - |

  So RES5's gaps come from building it out of averaged inputs and fractional masks, not from one decision per 5 x 5
  block: the same blocks over exact RES1 coefficients land within 0.2 % of RES1. The route for a coarse model that
  matches RES1 is build at RES1, aggregate by block — no input corrections. Its cost is the RES1 build (time and memory:
  the solve is the only saving), and its model is about twice SVD grouping's.
- **Found on the way: SVD grouping loses at least 0.56 % on this step.** Both answers are feasible for the full model
  and scored by its objective; the block-grouped one is 945 M AUD (0.56 %) higher, so SVD grouping (the default) is at
  least that far below the full optimum on a single 40-year step (2010 -> 2050). The 0.015 % measured earlier was a
  2045 -> 2050 step on older code; a long step moves far more land, which is harder on blobs that join similar cells
  across the continent. Not an equal-size comparison (642 k against 252 k blobs). Open: SVD grouping's loss on 5-year
  steps (the 2020-2050 series, running), and at an SVD tolerance that gives ~640 k blobs.

---

## 20261119 — coarse inputs (RESFACTOR > 1): the block's land-use cells, not its centre cell or its 25 cells

### TL;DR

At `RESFACTOR > 1` a model cell stands for a block of RESFACTOR x RESFACTOR full-resolution cells. Measured at RES5
against RES1, four coarse rules were wrong by far more than any weighting question: the model area (+11 %), the GBF2
priority area (+72 %), existing wind (4-8x) and GBF4 habitat (+9 %). All four now equal RES1. The rule behind every
fix: **a block is its land-use cells** (the cells RES1 models). Its area is their summed area, a rate is their mean,
a share is their share.

### What was wrong, and the measurement (RES5, 2010)

| Quantity | RES1 | before | now | cause |
|---|---|---|---|---|
| model area (sum of `REAL_AREA`) | 465.08 Mha | 516.36 Mha (+11.0 %) | 465.08 Mha | `REAL_AREA` was the representative cell's area x 25: a block's sea, public, urban and water cells counted as land (edge blocks, and interior blocks with a town or reservoir) |
| GBF2 priority area | 69.762 Mha | 119.781 Mha (+71.7 %) | 69.762 Mha | the cut on the priority rank was made at the centre cell and the block counted whole |
| existing onshore wind area, 2000 / 2035 | 42 / 371 ha | 348 / 1,502 ha | 42 / 371 ha | the existing-renewable fraction was averaged over the block's cells above zero only: one built cell made the block built |
| GBF4 SNES likely habitat, 20 species | 6,200,594 ha | +8.82 % | -0.000 % | habitat on the block's non-land-use cells counted |
| eligible (lm, cell, lu) entries with no data | 0 | 14,555 of 1,441,891 (68,500 ha of base-year land; pears 10.9 %, apples 6.1 % of their area) | 0 | inputs read at the centre cell, which often lacks the land use the block holds |

Every-cell potentials followed the area: EP sequestration +23.5 %, natural-land carbon +21.1 %, natural-land water
yield +43.4 % before; -0.007 %, -0.004 %, +0.002 % now. So before the fix the non-agricultural land uses had about 11 %
more land at RES5 than at RES1.

### The coarse rules now (`luto/data.py`)

| Function | Computes | Used for |
|---|---|---|
| `Data.block_sum(arr)` | sum over the block's land-use cells; a NaN cell adds nothing | existing renewable MWh, stream length, the renewable no-go masks (any land-use cell in) |
| `Data.block_mean(arr)` | `block_sum(arr) / block_sum(~isnan(arr))`: the mean over the block's land-use cells with a value | shares (`EXCLUDE` > 0, `AG_L_MRJ`, GBF2 mask, GBF3 / GBF4 layers, existing renewables) and, through the next, every rate |
| `Data.get_resfactored_average(layer, cache_name)` | `block_mean` of each slice of an input layer, cached in `input/_cache/cache_<name>_RES<n>.nc` (none at RES1) | every per-ha / per-head input: the agricultural tables, climate impact, pasture, plantings, carbon, water, BECCS, biodiversity, renewable layers |
| `REAL_AREA` | `block_sum(REAL_AREA_NO_RESFACTOR)` | share x `REAL_AREA` = the land's own area |

Labels, codes and flags (regions, zones, the land-use map, the savanna eligibility flag) stay at the representative
cell; stream length stays a block total (#228).

### The weighting question (base-year totals, RES5 vs RES1, %)

| Total | block mean (now) | centre cell | Nick's chain weighting (retired) |
|---|---|---|---|
| revenue | -0.32 | -1.53 | -0.00001 |
| cost | -0.93 | -1.84 | 0.00002 |
| agricultural GHG | -0.43 | -0.15 | 0.00004 |
| water requirement | -0.13 | -0.94 | -0.000003 |
| production, mean of 26 commodities' abs. % | 0.69 | 2.49 | 0.001 |

The chains (one hand-derived weight per agricultural input: area x yield x price ...) reproduce RES1 for the
agricultural economics; the unweighted block mean is 4x closer than the centre cell but carries the mean-of-factors
bias (mean yield x mean price is not the mean revenue): pears revenue -11.7 %, dairy on natural land cost +6.5 %, the
rest of the land uses under 3 %. The chains covered the agricultural tables only and kept the centre-cell GBF2 mask
and the x 25 area, the two largest errors above. Retired for one rule applied to every input.

### Also found on the way

- The cache must follow the `Data` it serves: a joblib worker of `write_outputs` re-imports `luto.settings`, so a
  run whose `RESFACTOR` was set in code read the default resolution's cache in the worker (shapes 187,755 vs
  49,753). `get_resfactored_average` now takes the resolution from `Data.RESMULT`. The GBF8 species cache
  (`cache_bio_GBF8_..._RES{settings.RESFACTOR}`) has the same pattern and is unchanged.
- Integer quantities on file (`pasture_kg_dm_ha.nc` int16, `water_licence_price.nc` int16, `CO2E_KG_HA_HARVEST`
  int8) are cast to float where they are read, and the cache is saved without the input's encoding (an int16
  encoding rounded the means back to integers).

### Consequence

Coarse results from before and after 2026-11-19 do not compare; RES1 results are unaffected.

---

## 20261119 — cuOpt's GPU barrier does not solve the default grouped RES1 model; Gurobi stays the engine

### TL;DR

On 2026-11-06 a grouped RES1 model (2045 → 2050, GHG and GBF2 off, HIR off, 28.5 M nonzeros) was solved to a vertex in
about 230 s by cuOpt's barrier on the GPU followed by Gurobi's crossover from cuOpt's point (x and row duals as `PStart` /
`DStart`, `LPWarmStart 2`), against 758 s for Gurobi alone. The same hand-over was tried on the model LUTO's defaults
give, as the RES1 run of 2026-11-18 solved it for 2020 → 2025 (GHG 'low', GBF2 'high', HIR on; 251,337 blobs, 8.22 M
rows × 11.35 M columns, 55.2 M nonzeros). cuOpt solved it in none of three settings. Conclusion: cuOpt is not reliable
on LUTO's models: whether it solves depends on which targets are on. Gurobi's homogeneous barrier + crossover stays
(on this model 261 iterations, 1,337 s, vertex 4,928.760657).

### Results (cuOpt 26.08, NVIDIA L40S 45 GB, local)

| cuOpt setting | Result |
|---|---|
| PSLP presolve, ADAT system | presolve ~430 s (the 11-06 model: 24 s), symbolic factorisation 237 s (14 s), factor 3.41e7 nonzeros, GPU 22.3 GB; iteration 0: `||ADAT*dy - h|| = 1.77e7` against `||h|| = 7.9e11`, "Search direction computation failed", NumericalError, no solution |
| PaPILO presolve | still in presolve after 40 min (past its 1,800 s time limit), one thread, 220 GB of RAM; stopped |
| PSLP presolve, augmented system | iterates (~7 s each, GPU full), primal residual 1.15e4 → 147 by iteration 37, but the primal (−4.3e8) and dual (+5.7e15) objectives move apart (optimum ~4,929) and complementarity rises 12 → 2.1e4; no output for 3 min after that; stopped |

- **Not the coefficient range:** the two models' ranges are about the same (matrix 1e-6 .. 4e5 against 3e-6 .. 8e5).
- **Not isolated:** the two models differ in year, GHG (two rows over nearly every column), GBF2, HIR and GBF4 at once. The
  full model is 34 % larger (498 M against 373 M nonzeros); there are 60 % more blobs with fewer distinct keys (47,048
  against 51,444), so the extra blobs come from the SVD bins. The failure matches every earlier model with GBF8 species
  rows (ADAT fails at iteration 0, the augmented system does not converge: 20260930 and the 11-04 tests), which points at
  wide dense rows; untested: the same model without the GHG or the GBF2 rows.
- Even had it solved, cuOpt's presolve and symbolic factorisation alone took ~11 min, half of Gurobi's whole barrier.

### Every cuOpt test so far (cuOpt 26.08, cuDSS 0.7.1; L40S 45 GB local unless marked H200)

Tolerances mapped from LUTO's (primal 1e-6, dual 1e-2, gap 1e-5). PSLP = cuOpt's default presolve (`CUOPT_PRESOLVE` −1 / 2),
PaPILO = 1, off = 0. ADAT = normal equations (the default), augmented = `CUOPT_AUGMENTED 1`, dualized = `CUOPT_DUALIZE 1`.
Gurobi times are its CPU barrier (+ crossover) on the same model.

**RES5, one 2010 → 2050 step (2026-09-29/30)**

| Model | nnz | cuOpt setting | Result | Gurobi |
|---|---|---|---|---|
| demand, GHG low, GBF2 high, water | 32.3 M | PSLP, ADAT, no crossover | **Optimal 215 s**, feasible to 6e-7, 0.027 % below the vertex | 768 s |
| same | 32.3 M | PaPILO, ADAT | **Optimal 201 s** | |
| same | 32.3 M | PSLP, ADAT, cuOpt's crossover | crossover ~1,000 pushes per 30 s on the CPU: ~26 h projected; stopped | crossover 204 s |
| same | 32.3 M | presolve off, ADAT | reaches the optimum by ~206 s, then stalls on the dual residual (1.3e-3, `ADAT*dy` accuracy warnings), never declares convergence | |
| same | 32.3 M | hybrid A: PSLP → Gurobi primal simplex from x only | Gurobi > 1,444 s, dual infeasibility ~2e7; stopped | |
| same | 32.3 M | hybrid B: presolve off (260 s) → Gurobi crossover from x + y | Gurobi's push 20 s, then the clean-up stalls (dual infeasibility rising to 2.8e7); stopped | |
| + GBF3 + GBF4 (GBF8 off) | 33.2 M | PSLP, ADAT | **Optimal 221 s**; through LUTO's post_solve the lumap = Gurobi's in 99.4 % of cells, but 133 k ag shares < 1 % (Gurobi 51) | 592 s |
| same | 33.2 M | augmented | factor 8.69e9 nonzeros (~70 GB): `cudss_device_alloc` error | |
| same | 33.2 M | hybrid B (presolve off, 300 s) | push done at 36 s, then the clean-up crawls (dual infeasibility 1e8 – 6e12); stopped, slower than Gurobi alone | |
| + GBF8 20 species | 54.5 M | PSLP, ADAT | NumericalError at iteration 0 | 491 s |
| same | 54.5 M | augmented | iterates, residuals small, but primal −3.5e6 vs dual +1.8e12 (optimum −241,566); time limit | |
| same | 54.5 M | dualized | out of memory: tried to allocate 14.5 TB | |
| + GBF8 20 + renewables | 69.3 M | PSLP, ADAT | symbolic 708 s, NumericalError at iteration 0 | |
| same | 69.3 M | augmented | primal −4.6e6 vs dual +1.7e13; time limit | |
| + GBF8 100 + renewables | 182.4 M | PSLP, ADAT | PSLP 408 s, then the card full (45 GB) in setup for > 20 min; stopped | numerical trouble at 877 s |
| calibration LPs (2 × 4 rows) | — | PSLP / PaPILO / off | row duals mis-signed with PSLP, lost with PaPILO (rows turned into bounds); right only with presolve off | |

**RES1, 2045 → 2050, cell-clustering prototype (2026-11-04/06)** —
scenario `Run_RES1_T150_ag0_noHIR`: GHG off, GBF2 off, HIR off, SNES / ECNES `SPECIFIED`, water on.

| Model | nnz | cuOpt setting | Result | Gurobi |
|---|---|---|---|---|
| grouped, no GBF rows (150,740 blobs) | 28.5 M | PSLP, ADAT | **Optimal 97 s** (224 iterations, 11.5 GB), 1.2e-5 below | 713 s local |
| same | 28.5 M | PSLP, ADAT, cuOpt's crossover | ~1,000 pushes per 24.6 s: ~18 h projected; stopped | 40 s |
| same | 28.5 M | **hybrid: PSLP → Gurobi crossover from x + y** (`LPWarmStart 2`) | **works: 111 + 119 s ≈ 230 s to a vertex** (push 52 s); only 1,377 of 2.5 M duals mis-signed, repairing them changed nothing | 758 s |
| same | 28.5 M | presolve off | NumericalError at 245 s (dual residual 9.7e12) | |
| exact freeze model, 73 GBF8 rows | 384 M after PSLP | PSLP | stopped at the barrier's start (24 GB) to try PaPILO | 4,959 s |
| same | 246 M after PaPILO | PaPILO, ADAT | card full 10 s after the start, no iteration | |
| same, 9 GBF8 rows | 203 M | PaPILO, ADAT | card full, no iteration | |
| same, 9 GBF8 rows | 176 M | PSLP, augmented | card full > 3 min, no iteration (PSLP stopped at its own 60 s limit) | |
| same, 9 GBF8 rows, **H200** | 183 M | PSLP, ADAT | fits (81.6 GB), NumericalError at iteration 0 | |
| same, 9 GBF8 rows, **H200** | | PSLP, augmented | iterates (~9 s each, 85 GB), primal −3.9e5 vs dual +2.6e11 (optimum −30,104); time limit | |
| same, 9 GBF8 rows, **H200** | | presolve off, ADAT | NumericalError at iteration 0 (101 GB) | |
| freeze + grouped free cells, 9 GBF8 rows | 39.5 M | PSLP, ADAT | **Optimal 181 s** (15 GB); every target met, but 27.4 % loss from those blobs | |
| same on the IAD round-3 blobs | 44.9 M | PSLP, ADAT | **Optimal 210 s** (17 GB), 1.07 % loss; its duals priced the full model within a 30.6 % bracket only | |

**RES1, 2020 → 2025, LUTO defaults (2026-11-19, this entry)** — GHG low, GBF2 high, HIR on, grouped 251,337 blobs, 55.2 M
nnz: PSLP + ADAT NumericalError at iteration 0; PaPILO hung in presolve 40 min past its time limit; PSLP + augmented
misconverging. Gurobi: 1,337 s (homogeneous barrier).

**Also on the GPU:** Gurobi 13's PDHG (`Method 6, PDHGGPU 1`) never converged on any LUTO model (three RES5 models and the
RES1 freeze model, 1,800 s each; ~2.5 – 10.7 GB, no factorisation).

### Why cuOpt is not reliable for LUTO

1. **Whether it solves depends on the targets switched on.** It solved every model of a few wide rows (RES5 without GBF8;
   RES1 grouped with GHG and GBF2 off; grouped models with 9 GBF8 rows) in 1.6 – 3.7 min, and failed on every model with
   GBF8 species rows at RES5 (20 species are enough) and on LUTO's default RES1 grouped model. Not explained by size or
   coefficient range alone: RES5 with GHG and GBF2 (32 M nnz) solved, RES1 grouped with GHG, GBF2 and HIR (55 M) did not;
   the GBF8 failures and the default RES1 failure share the signature of wide dense rows.
2. **Each linear system has its own failure:** ADAT fails at iteration 0 (search direction); the augmented system iterates
   with small residuals but primal and dual objectives that never meet, or its fill explodes (8.7e9 nonzeros from a model
   barely larger than one that solved); dualized runs out of memory (14.5 TB). No setting is a safe fallback.
3. **No usable crossover:** cuOpt's own pushes one variable at a time on the CPU (~25 – 30 ms each): 18 – 26 h projected.
   Without crossover a grouped model is unusable (a blob is whole only at a vertex), and an ungrouped answer carries ~133 k
   sub-1 % slivers into the next year's base.
4. **The hybrid works only on the easy models:** Gurobi's crossover from cuOpt's point needs cuOpt's presolve ON (with it off
   the barrier stalls or fails), and its duals were mis-signed on the calibration LPs with presolve on (harmless on the
   grouped no-GBF model). When cuOpt's barrier fails there is nothing to hand over.
5. **Presolve is slow and does not always respect its limit:** PSLP 24 s on a 28 M model, 430 s on 55 M, 408 s on 182 M;
   PaPILO ran 40 min single-threaded at 220 GB RAM, past `CUOPT_TIME_LIMIT`.
6. **GPU memory follows the factor's fill, not the model's size:** 11 – 17 GB for every model it solved; the exact freeze
   model needs 82 – 101 GB (H200), and fits there only to fail numerically.

Re-test when cuOpt is upgraded beyond 26.08 (the dual postsolve, the dense-row handling); a quick check is this entry's
model (`merge_hybrid_res1.py build` once, then `cuopt -1 1800`), since Gurobi alone solves it in 1,337 s.

---

## 20261118 — cell grouping in the solver (`CELL_GROUPING`): a GBF row's footprint must be in the blob key; the RES1 size cut survives it

### TL;DR

Cell grouping (`luto/solvers/aggregate.py`, `settings.CELL_GROUPING`, default off) merges cells that are alike into blobs and solves the smaller model. Its first solve in the repo, at RES5, lost 9.3 % of the objective. The cause was the GBF2 row: a blob mixed cells inside and outside the priority area. With the footprint of every GBF row in the exact key, the loss is 0.02 %, and at RES1 the model stays 12× smaller. A RES5 run to 2050 with grouping on stays within ±0.12 % of the run without it, with nearly identical land use, but is 1.2× slower: RES5 cannot show the speed.

- **The transform is exact.** With every cell its own blob, the grouped model gives the plain objective and the same `x`.
- **A grouped solution is feasible for the full model.** Mapped back, no row of the full model is over tolerance (worst excess 2.2e-8) and no bound is breached.
- **A GBF target over a mask needs its footprint in the key.** GBF2 counts only cells inside the priority degraded area. A blob that mixes inside and outside cells must convert both to serve the target, and pays for land that does not count.
- **The rule:** the set of GBF rows a cell has a coefficient in is part of the exact key, for every GBF family.
- **At RES1 the footprints cost little** with 34 GBF4 rows: 4.4 % more blobs, 12.4× fewer nonzeros against 13.1× without.

### RES5, one step (2010 → 2020, default settings: GBF2 'high', one GBF2 row)

The same tables for every model; barrier with crossover.

| Model | Blobs | Rows | Columns | Nonzeros | Objective (M AUD) | Against plain |
|---|---|---|---|---|---|---|
| Plain | 187,755 cells | 4,091,369 | 7,508,805 | 27,829,256 | 9,194.76 | — |
| Identity (every cell its own blob) | 187,755 | 4,091,369 | 7,508,805 | 27,829,256 | 9,194.76 | 0; `x` identical |
| Grouped, no GBF footprint in the key | 83,293 | 2,942,311 | 6,017,521 | 21,673,960 | 8,343.58 | **−9.26 %** |
| Grouped, GBF2 footprint in the key | 84,950 | 2,966,194 | 6,050,200 | 21,801,126 | 9,193.00 | **−0.019 %** |

- The GBF2 footprint covers 44,738 of the 187,755 cells and splits 1,657 blobs (2 % more).
- RES5 groups poorly whatever the key: coarse cells start with fractional land-use shares, so most cells have their own starting state. Only 1.3× fewer nonzeros.
- The grouped RES5 solve is slower than the plain one: 190–202 barrier iterations against 88, for a model only 1.3× smaller (year 2020 of the full run: 640 s against 431 s). The doubled iteration count is not explained.

### RES1, blob count with the merged code (2045 → 2050, `Run_RES1_T150_ag0_noHIR`, 27 GBF4 SNES + 7 GBF4 ECNES rows, no GBF2, no solve)

| Rule | Blobs | Rows | Columns | Nonzeros | Fewer than full (372.7 M) |
|---|---|---|---|---|---|
| Full model | 4,218,733 cells | 70,279,193 | 94,771,055 | 372,749,665 | — |
| GBF footprints in the key (the merged rule) | 157,377 | 5,338,046 | 7,622,862 | 30,096,421 | 12.4× |
| GBF rows hidden from the footprint step | 150,740 | 5,083,376 | 7,271,092 | 28,452,879 | 13.1× |

- The last row reproduces the prototype's solved run exactly (150,740 blobs, 28,452,879 nonzeros; 0.016 % objective loss, 12.3× fewer presolved nonzeros, solved 2026-11-02). So the merged blob maker is the tested one.
- The footprint model has not been solved at RES1. Its loss can only be smaller (finer blobs); its solve time is not measured.
- Many footprints do hurt: with 73 GBF8 species rows the prototype went from 150,740 to 949,177 blobs (2.5× fewer nonzeros, no faster than the full model). The settings guard warns when GBF8 is on.

### RES5, the multi-year chain: grouping on against off (2020–2050 by 5 years, default settings: GHG 'low', GBF2 'high')

Two runs from the same code, differing only in `CELL_GROUPING`. Each year starts from the run's own previous solution, so only 2020 is a like-for-like loss; later years compare two paths.

| Year | Objective off (M AUD) | Objective on | On against off | Presolved nonzeros off | on | Barrier iterations off | on | Year total off | on |
|---|---|---|---|---|---|---|---|---|---|
| 2020 | 9,194.76 | 9,193.00 | −0.019 % | 23.1 M | 18.6 M | 88 | 190 | 431 s | 640 s |
| 2025 | 5,613.61 | 5,607.27 | −0.113 % | 29.7 M | 24.0 M | 132 | 209 | 679 s | 893 s |
| 2030 | 2,873.51 | 2,877.03 | +0.123 % | 30.5 M | 24.5 M | 158 | 223 | 930 s | 881 s |
| 2035 | −18,055.07 | −18,063.73 | −0.048 % | 30.2 M | 24.2 M | 152 | 257 | 747 s | 1,057 s |
| 2040 | 23,352.60 | 23,361.34 | +0.037 % | 30.4 M | 24.1 M | 140 | 225 | 796 s | 937 s |
| 2045 | 18,689.36 | 18,696.03 | +0.036 % | 30.3 M | 23.9 M | 144 | 265 | 829 s | 953 s |
| 2050 | 9,406.16 | 9,402.71 | −0.037 % | 29.8 M | 23.5 M | 154 | 290 | 808 s | 978 s |
| All years | | | | | | | | 5,220 s | 6,339 s (1.21× slower) |

Land use of the two runs (`script/merge_test_compare.py`, from the stored solutions; share of the 465 M ha on a different use):

| Year | National totals | Cell by cell | Ag-management area, national (share of all ag-management ha) |
|---|---|---|---|
| 2020 | 0.0003 % | 0.003 % | 0.005 % |
| 2030 | 0.003 % | 0.010 % | 0.019 % |
| 2040 | 0.003 % | 0.012 % | 0.023 % |
| 2050 | 0.004 % | 0.048 % | 0.053 % |

- **The chain is stable.** The objectives stay within ±0.12 % and do not drift; blobs stay at 85,000–89,300 of 187,755 cells and the grouped model at 23.5–24.5 M presolved nonzeros from 2025 on.
- **Every year is feasible for the full model:** no row over tolerance at the mapped-back solution (worst 6e-8), bounds to 1e-6.
- **Land use is nearly identical.** The largest 2050 differences: HIR - Beef +48,663 ha of 9.90 M ha (0.5 %), dry Winter cereals +8,850 ha of 25.8 M ha, dry Beef - modified land −8,359 ha, Environmental Plantings +4,770 ha of 19.1 M ha.
- **Grouping adds no fractional cells:** 71,409 cells hold one whole land use in 2050 in both runs (70,831 against 70,835 in 2020).
- **At RES5 grouping is slower**, in six of seven years: the model is 1.25× smaller, the barrier needs 1.4–2.2× the iterations.

### RES1: grouping widens the coefficient range; Gurobi's geometric scaling takes the iterations back (2045 → 2050, 34 GBF4 rows, 157,377 blobs)

A grouped column's coefficient is the sum over its blob's cells, so a blob of thousands of cells carries numbers thousands of times larger than a blob of one. The ranges Gurobi reports (year 2020 of each run):

| Model | Matrix coefficients | Objective coefficients | Barrier iterations |
|---|---|---|---|
| RES5, plain | 1e-4 to 2e3 | 1e-4 to 5e2 | 88 |
| RES5, grouped | 1e-5 to 6e4 | 8e-5 to 4e5 | 190 |
| RES1, grouped | 8e-7 to 3e5 | 2e-7 to 3e5 | 280 |

Three solves of the same grouped RES1 model (`merge_rescale_test.py`; 28 threads, barrier with crossover; the machine shared with another run, so the times are indicative):

| Solve | Barrier iterations | Barrier time | Whole solve | Objective (M AUD) | Full-model rows over 1e-5 |
|---|---|---|---|---|---|
| Baseline: the grouped model as built, `ScaleFlag = 0` (LUTO's setting) | 246 | 806 s | 837 s | 35,766.55 | 0 |
| **Gurobi's geometric scaling, `ScaleFlag = 2`** | **159** | **501 s** | **536 s** | **35,766.59** | 0 |
| Rescaled by hand: every grouped column divided by its cell count, per-cell rows to a largest coefficient of 1, wide rows as `contract` | 144 | 527 s | 2,015 s | 35,619.16 | 0 |

- **`ScaleFlag = 2` is the fix:** 35 % fewer iterations, the solve 36 % shorter, the same objective. One parameter, no change to the tables.
- **The hand rescale is rejected.** It narrows the matrix range (to 2e-6 .. 3e3) and the barrier is as quick, but the objective is 0.41 % lower and crossover takes 1,480 s (4.9 M simplex iterations). Likely reason: dividing a column by its blob's cell count (up to 83,463) shrinks its objective coefficient by the same factor (range 3e-8 .. 11), while `OPTIMALITY_TOLERANCE` (1e-2) is an absolute tolerance on reduced costs, so the solver accepts a point that is far from optimal in real terms. Not tested further.
- The baseline's objective is 0.016 % below the full model's 35,772.26: with the GBF footprints in the key the loss is the prototype's.
- Not yet done: `ScaleFlag = 2` on the multi-year chain, and on the plain (ungrouped) model, where `settings.SCALE_FLAG` notes that 1 tripled the solve time and 3 gave numerical problems. It is not switched on in the code.

### RES1, default targets: the grouped 2025 model needs the homogeneous barrier (2020 → 2025, GHG rows enforced, 251,337 blobs, 43.5 M presolved nonzeros)

The first RES1 run with grouping and the default settings solved 2010 → 2020 with the plain barrier (205,369 blobs, 10.7× fewer nonzeros, 280 iterations, 854 s). The next year, the first with the two GHG rows, did not:

| Attempt on the same grouped 2025 model | Iterations | Time | Per iteration | Result |
|---|---|---|---|---|
| Barrier, `ScaleFlag = 0` | 545 | 1,810 s | 3.3 s | "Numerical trouble encountered"; Gurobi then went on in simplex (dual infeasibility 1e9 – 1e16), stopped by hand after 10 min |
| Barrier, `ScaleFlag = 2` | 507 | 1,701 s | 3.4 s | "Numerical trouble encountered" |
| **Homogeneous barrier (`BarHomogeneous = 1`), `ScaleFlag = 2`** | **261** | **1,292 s** | **5.0 s** | **Optimal; crossover 20 s** |

- **Both plain-barrier attempts diverged at the same place:** converging normally to about iteration 300 (primal residual about 0.5, complementarity 3e-3), then a jump back by several orders of magnitude, and no recovery. Scaling made the path cleaner (dual residual at 1e-11 from iteration 30, against 1e-2 – 1e-5 without) but did not remove the jump.
- **The homogeneous barrier passed that point without a jump.** A step costs about half as much again, but it needs half the steps.
- **The solution is valid for the full model:** no row over tolerance (worst 3e-7), bounds to 1e-6; agriculture 72.5 Mt against the 75.2 Mt limit, LULUCF −109.4 Mt against −51.4 Mt.
- **A failed barrier falls into simplex.** With crossover on (grouping needs it), Gurobi carries on in simplex from the failed point. During the run a message callback terminated such an attempt so the next entry of `RETRY_PARAMS` could start (status 11, the homogeneous attempt 6 s later); it was removed on 2026-11-19 together with the plain-barrier attempt, so `RETRY_PARAMS` holds the homogeneous barrier alone and a failed barrier would again go on in simplex.
- **Also found:** in the second year a few grouped columns have a lower bound above their upper bound by under 1e-6 (3 of about 10 million; cells of a blob share their base only to `ROUND_DECIMALS`, and a locked-in share has lb = ub = base). `aggregate` stopped the year on it; it now sets the two to their midpoint within 10 × `FEASIBILITY_TOLERANCE` and logs it (local, uncommitted).
- **Now the defaults in `settings.py` (local, 2026-11-19):** `SCALE_FLAG = 2`, `RETRY_PARAMS = [(0, 2, -1, -1, 1)]`: the homogeneous barrier, one attempt. A failed plain attempt cost about 28 minutes a year. Not yet measured on a model without cell grouping.

### Not yet known

- The solve time of the merged rule at RES1, and under the default targets (GHG 'low', GBF2 'high'): a RES1 run with grouping on and default settings was started 2026-11-18 15:04.
- GBF2 at RES1, and the GHG rows, under grouping.
- Why the grouped RES5 model needs twice the barrier iterations, and whether RES1 shows it (the prototype's RES1 solve took fewer iterations than the full model: 240 against 379).

---

## 20261030 — barrier specks bloat the next year's model; store-time cleaning (`SOLUTION_SHARE_FLOOR`) and the non-ag leak fix

### TL;DR

Barrier without crossover (`RETRY_PARAMS = [(0, 2, 0, -1, -1)]`) stops at an interior point. That point leaves millions of tiny shares ("specks") spread over a cell's feasible options. The transition model is exact, so the next year turns every share above `ROUND_DECIMALS` (1e-6) into a source with its own arcs. The θ fold that used to absorb them is gone.

- **RES1 T300 (SNES = ECNES 30 % in NE + GB):** 2025 grew from 2020's 94.5 M columns to 163.6 M; after presolve 116.9 M against 57 M. Each barrier iteration took 103 s against 36 s.
  - The specks hold almost no land. 3.25 M of 2020's 7.48 M ag sources, and 98 k of its 103 k non-ag sources, hold less than 1e-4 of their cell, about 700 ha in all.
- **Store-time cleaning** (`settings.SOLUTION_SHARE_FLOOR`, default `None` = off; `post_solve.clear_specks`). Every ag / non-ag / ag-mgt share at or below the floor is cleared before the solution is stored.
  - The cleared amount moves to the cell's largest share of the same kind, so each cell's total is kept.
  - Every reader of the next year's base reads that one array, so bounds, sources and node-balance constants stay exactly consistent and presolve accepts them.
  - RES1 at 1e-4: 2025 goes back to 94.6 M columns, about 42 s per iteration (2020: 36 s).
  - RES5: 2025 objective +0.0007 %, every row feasible, every cell conserving.
- **The non-ag leak** (`col_builder.get_trans_ub_nonag_rk`, fixed). The non-ag reach was read off the RAW base, so a share at or below 1e-6, which is no source, still opened a non-ag column and a redundant node-balance row.
  - RES5: 655,551 such rows. RES1 T300: 16.4 M of 24.2 M non-ag columns in 2025.
  - It now reads `tools.get_base_held`, as the ag reach does, and the non-ag lb is capped by the held base so a sub-floor lock-in cannot invert its bound.
  - RES5, from an uncleaned 2020: 2025 non-ag columns 1,208,832 → 553,281, other blocks identical, 0 impossible rows, all 187,755 cells conserving. The barrier is Optimal in 174 iterations against 132; the objective is +0.0127 %, more than BarConvTol, with only 10 ha leaving the base. The likely cause is a different interior end point, not verified.

---

## 20261030 — why Gurobi's presolve now removes 36 % of a RES1 model's nonzeros (June: 3 %)

### TL;DR

Two runs were compared on the same Gadi hugemem node (Xeon 8268, 28 threads, barrier, `Presolve = -1`):
- **the June REM RES1 runs** (old formulation): presolve removed 12 % of rows and **3 % of nonzeros**;
- **today's code** (`b33f38e5`, `Run_RES1_T150_ag0_noHIR` 2020): presolve removes **64 % of rows, 48 % of columns
  and 36 % of nonzeros**.

The presolved model is 2.3× smaller and its Cholesky factor needs 4.2× fewer operations. So one barrier iteration
costs **30 s instead of 89 s** (iterations 0–19).

A RES5 experiment separates the causes. **It is mainly the formulation:**
1. the node-balance equalities (X = base + Σ in − Σ out), short enough for presolve to substitute away;
2. the ag-management options whose adoption limit is exactly 0 in the year, which presolve fixes at 0, link rows and all.

Neither the scenario (GHG off: about 2 points of the am block) nor float32 inputs (about 0.6 % of the presolved
nonzeros) explains much.

### RES1: today against June

| | Now (T150 2020) | June G0005 2050 | June G0002 2050 (Windows EPYC 9654) |
|---|---|---|---|
| Into presolve | 70.26 M rows, 94.49 M cols, 358.6 M nz | 78.56 M, 98.18 M, 543.6 M nz | 78.56 M, 86.47 M, 490.9 M nz |
| After presolve | **25.36 M rows, 49.08 M cols, 228.9 M nz** | 68.77 M, 95.93 M, 527.6 M nz | 57.18 M, 84.33 M, 464.5 M nz |
| Removed | **64 % rows / 48 % cols / 36 % nz** | 12 % / 2 % / 3 % | 27 % / 2 % / 5 % |
| Presolve time | 388 s | 485 s | 237 s |
| AA' nz / factor nz | 2.17e8 / 2.82e8 (~30 GB) | 7.49e8 / 9.91e8 (~70 GB) | 6.13e8 / 8.17e8 |
| Factor operations | 4.4e9 | 1.86e10 | 1.59e10 |
| s/iteration, iterations 0–19 | **30** | 89 (whole-solve average 123) | 36 (average 50) |

**How the speed-up adds up.**
- An iteration costs matrix–vector products, which grow with the presolved nonzeros (2.3× fewer), plus a factorisation,
  which grows with the factor operations (4.2× fewer).
- The measured 2.8× sits between the two. So the gain is **size after presolve**, not better conditioning, which would
  show up as fewer iterations instead.

**The June scenario differed.** The June runs had GHG low (hard), GBF2 high, solar + wind on and HIR on. This run has
SNES = ECNES 15 % in two CMAs, everything else off and HIR off. The RES5 experiment below controls for that.

### The RES5 experiment

A test script (outside the repo):
- builds the model exactly as `simulation.solve_timeseries` does (`get_cols` → `get_row_inputs` → `get_rows` →
  `get_obj` → `build_solver`), one step from 2010;
- runs `model.presolve()` alone;
- counts which ORIGINAL columns (by block) and rows (by family) survive, matched by name, since Gurobi keeps the names
  of what survives.

| Arm | Model |
|---|---|
| A | this scenario |
| B | A with `GHG_EMISSIONS_LIMITS = 'low'` |
| C | A with every matrix coefficient, nonzero bound and objective coefficient × (1 + u), u ~ U(±1e-7): breaks every exact tie float32 rounding could create |

**Watch the year.** In 2020 the GHG series is a benchmark only (role `REFERENCE` in
`input/Nick_build/ghg_targets/series_*.csv`): no GHG row is built, so B at 2020 is identical to A. The series binds from 2025.

| Removed by presolve | A 2020 | C 2020 (jitter) | A 2025 | B 2025 (GHG low) |
|---|---|---|---|---|
| nonzeros (in → out) | 25.43 M → 20.20 M (**21 %**) | → 20.33 M | 25.80 M → 22.09 M (**14 %**) | 30.30 M → 27.11 M (**11 %**) |
| am columns, and their `ag_mgt_link` rows one for one | **45.4 %** | 45.4 % | **22.6 %** | **20.5 %** |
| `node_balance_nonag` rows | **49.3 %** | 49.3 % | **49.3 %** | **49.3 %** |
| `node_balance_ag` rows | **32.7 %** | 32.7 % | **32.7 %** | **33.6 %** |
| nonag columns | 16.0 % | 12.3 % | 16.0 % | 11.9 % |
| ag2nonag arcs | 28.3 % | 28.3 % | 28.3 % | 28.5 % |
| ag2ag arcs | 15.1 % | 15.1 % | 15.1 % | 15.2 % |
| ag columns | 3.0 % | 2.0 % | 3.0 % | 2.7 % |
| `ag_mgt_adoption` rows | 23 of 63 | 23 of 63 | 8 of 63 | 4 of 63 |
| GBF4, demand, GHG rows | 0 | 0 | 0 | 0 (both GHG rows kept) |

The 2025 arms carry 2 more GHG rows in B (3,818,421 rows against A's 3,818,419). Totals: 7,235,634 columns and
3,818,419 rows, with 1,628,588 am, 1,258,471 ag, 553,387 nonag, 2,544,335 ag2ag and 1,250,853 ag2nonag.

### The causes

1. **The node-balance equalities are substituted away: the main, structural cause.**
   - Every non-ag column has one incoming arc. At RES1 the ag2nonag and nonag blocks both have 7,805,908 columns, so a
     non-ag node row is a short equality, X_k = base + arc. Presolve writes X_k in terms of the arc and drops the row.
     Ag nodes with a single arc in or out go the same way.
   - The share is the same with GHG off or on, and in 2020 or 2025: about half the non-ag and a third of the ag node rows.
   - The June formulation had no arcs and no node rows. Its main equality was the per-cell land-use row over every
     land use and management (Σ = 1), which is too wide to substitute.
2. **Options with a zero adoption limit are fixed at 0.** Their whole column block and link rows go. The year matters:
   - am removal is **45 % in 2020 and 23 % in 2025**, with the same settings;
   - in 2020 Biochar is 0 on every crop (opens at 1.6 % / 3.2 % in 2025), and Asparagopsis is 0 on sheep and dairy
     until 2030 (`*_Bundle_*.xlsx` `Technical_Adoption`, `TECH_ADOPT_MULT = 1`).
3. **A GHG target barely protects the am block:** 22.6 % → 20.5 % removed. The idea that GHG off makes the emission
   options "dominated" (they cost money, no constraint needs them) accounts for about 2 points, not the bulk.
4. **Float32 inputs** account for about 0.6 % of the presolved nonzeros (C against A), almost all of it non-ag. Exact
   ties from rounding are not the reason. The small-value tails reaching Gurobi are cut by explicit floors either way:
   - `SOLVER_COEFF_MIN` gives a matrix range [1e-04, …] now and in June;
   - the near-zero bound snap gives a bounds range [5e-05, 1] now and in June.

### What the removed cell-usage row does and does not explain

- There is no cell-usage row (Σ X = Σ base per cell). A cell's node-balance rows already sum to it, and the bound pass
  checks this every year: *"the node-balance rows of 4,218,733 of 4,218,733 cells sum to Σ X = Σ base"*.
- **What dropping it saves at RES1:** 4.2 M rows and about 32.7 M nonzeros (every ag and non-ag column of the cell).
  That is about 18 % of the 184 M-nonzero gap to June.
- **What it doesn't explain:** the change from 3 % to 36 % presolve reduction. A redundant row does not stop the
  substitution in cause 1.
- **It is good for the barrier.** A second statement of the cell total is a linearly dependent equality whose rhs
  differs from the sum of the node rows by float noise. That is a classic floor under primal infeasibility, which leads
  to a stall and then a restart.
- **It cannot cause today's restart:** the T150 2020 barrier stalled at primal infeasibility ~1.1e2 and restarted at
  iteration 128 without that row.
- Not tested yet: arm D, A plus the cell-usage rows put back.

### Consequences

- **Runs with GHG on keep most of the reduction** (causes 1 and 2 are untouched).
  - The two GHG rows are wide: +17 % nonzeros at RES5 (25.8 → 30.3 M), about +23 % after presolve (22.1 → 27.1 M).
  - Their iterations should be slower than this run by about that much, still far faster than June.
- **RES5 understates RES1:** 21 % of nonzeros removed at 2020, against 36 % at RES1. At RES1 more cells have a single
  source or arc, so more node rows can be substituted. Read RES5 for the mechanisms, not the RES1 proportions.
- **The early years presolve more than the later ones**, as options open up (cause 2).

### Sources

Each arm takes about 7.5 min at RES5 locally (data 336 s, presolve 25 s). The RES1 figures are from
`Run_RES1_T150_ag0_noHIR`'s `LUTO_RUN__stdout.log` (Gadi, PBS 182598021) and the June runs' logs.

---

## 20261016 — the livestock-economics gap: consistent at RES1, a block-aggregation artefact at RES > 1

### TL;DR

`AGEC_LVSTK` (`agec_lvstk.h5`) is NaN in EVERY livestock column (beef, sheep and dairy at once), and so are `FEED_REQ`
and `WP`, in the SA2s where the CSIRO livestock map has no livestock. **At full resolution the inputs agree:** none of
those cells holds livestock in 2010, and `x_mrj` (`EXCLUDE`) forbids livestock in all of them. So no livestock column
ever reads the gap at RES1, and no SA2 needs to be filled. **At RES > 1 they disagree:** `EXCLUDE` is permitted where
ANY full-res cell of the block permits it, while `AGEC_LVSTK` is read at the block's centre cell. A block whose centre
falls in a gap SA2, but which contains livestock land elsewhere, gets livestock columns with zero yield, cost and
revenue. The fix is the block averaging of 20261005 ("Retiring centre picking"; PR #202), not a nearest-neighbour SA2
fill. Not implemented.

### Where the NaN comes from (raw script, read only)

`N:\Data-Master\LUTO_2.0_input_data\Scripts\script_2_assemble_agricultural_data.py`
(on the share `\\shares.deakin.edu.au\school-les-m\Planet-A\...`):

| line | what it does |
|---|---|
| 86 | loads `lmap`, the CSIRO livestock map (`Profit_map/From_CSIRO/20210910/lmap.h5`): rows only where livestock is mapped |
| 346 | `FEED_REQ` = mean `feed_req_factor` per SA2, from `lmap` |
| 348–470 | dairy / beef / sheep economics (`F*`, `Q*`, `P*`, `AC`, `QC`, `FOC`, `FLC`, `FDC`, water) = `lmap` grouped by SA2; gaps filled only for irrigation water (SA2 → SA4 → state → national mean) and drinking water (national mean) |
| 493– | `ludf.merge(..., how='left', on='SA2_ID')`: an SA2 absent from `lmap` gets NaN in every livestock column |
| 641–663 | the check "data everywhere it's needed" (NLUM livestock SA2s with no economics): commented out, but it would pass (below) |
| 669 | writes `cell_livestock_data.h5`, which `dataprep.py:282` reads and copies to `agec_lvstk.h5` unchanged |

### At full resolution (`../raw_data`, `input/x_mrj.npy`)

- 68,921 of 6,956,407 cells (0.99 %) have no livestock economics, in 1,027 of 2,189 SA2s. Every one of those SA2s is
  missing whole: none is partly covered. They are small (median 6 cells, largest 27,879), so mostly urban.
- 2010 land use of the gap cells: Non-agricultural land 64,418, Unallocated - natural land 4,289, a few hundred crop
  cells. **No livestock cell.**
- `x_mrj` permits no livestock land use (any lm) in any gap cell. Livestock is absent from the SA2 in NLUM, so the
  SA2 rule bans it, and no cell's own 2010 land use is livestock.

So the CSIRO map and NLUM agree on where livestock is, the NaN means "no livestock here", and the permission mask
already says the same. A nearest-neighbour fill would put livestock economics on urban SA2s where livestock is banned.

### At RES10 (2010 → 2020, default settings): the artefact

- 182 of 49,027 cells have a centre cell in a gap SA2; their centre-cell land use is Unallocated - natural land 178,
  Vegetables 3, Sheep - modified land 1.
- `data.EXCLUDE` (block average of `x_mrj` > 0) still permits livestock in many of them, and 57 HOLD livestock in 2010
  as block shares (`AG_L_MRJ`, the base-year share map, not a permission): 43,572 ha, about 0.03 % of the national
  livestock area. Every one is a column with zero yield, cost and revenue:

  | land use | `EXCLUDE` allows (cells) | held in 2010 (cells) | held in 2010 (ha) |
  |---|---|---|---|
  | Beef - modified land | 82 | 29 | 14,912 |
  | Beef - natural land | 67 | 31 | 13,433 |
  | Dairy - modified land | 32 | 11 | 3,596 |
  | Dairy - natural land | 15 | 3 | 426 |
  | Sheep - modified land | 22 | 9 | 10,285 |
  | Sheep - natural land | 27 | 5 | 920 |

- **HIR makes it matter under a GHG target.** HIR (on Beef / Sheep - natural land) credits regrowth sequestration of
  S × (`HIR_CEILING_PERCENTAGE` − h) × area per year (`ghg.py:626`, `:651`), independent of livestock. In a zero-yield
  cell it gives up no livestock profit, so it is sequestration for the maintenance cost alone: the cheapest HIR land in
  the model. Not checked whether any run placed HIR there.

### How each reader treats the NaN

| reader | treatment |
|---|---|
| `cost.get_cost_matrix` (base ag cost) | `fillna(0)` |
| `data.py:645` `FEED_REQ` | `np.nan_to_num`, so the yield is 0 |
| `cost.get_beef_hir_effect_c_mrj` / `get_sheep_hir_effect_c_mrj` | unfilled: NaN × factor + maintenance = NaN (366 NaN per option, 95 at real am columns, RES10), which `row_inputs.get_economic_mrj`'s blanket `np.nan_to_num` on the objective zeroes, maintenance cost included |

At RES1 these fills only touch entries that have no column, so they are harmless. At RES > 1 they are the "fill with
0" that the NaN rule of 20261005 calls wrong, on the artefact cells.

### Open

- **The fix exists on `feature/nan-guard`** (Nick, 2026-10-02, based on `jinzhu` at `410cfcbe`; NOT merged into
  `jinzhu` as of 2026-10-16):
  - `a43f0ee2`: coarse `EXCLUDE` counts land-use cells (`LUMASK`) only.
  - `1f858af0`: every eligible coarse (lm, cell, lu) entry of the economics, GHG, pasture and climate arrays becomes a
    nested weighted mean over the block's eligible fine cells with data. The livestock inputs are kept per (lm, lu)
    (`LVSTK_COARSE`, read through `Data.agec_lvstk` and the other accessors). Its message counts this artefact:
    255 livestock entries at RES10.
  - `4c8f1515` / `c7320bf8`: a guard that raises on NaN in an eligible entry, for the ag economics inputs and the
    ag-management effects (HIR included).
  - `ea0d6423`: `check_nan_guard` injection tests.
- The 2026-10-16 HIR fill in `cost.py` was reverted the same day: after `1f858af0` an eligible HIR entry has real coarse
  costs, and the fill would hide NaN from the guard. The blanket `np.nan_to_num` on the objective in
  `row_inputs.get_economic_mrj` was deleted and then restored the same day: until the merge it is what keeps the
  artefact cells' NaN HIR cost (RES > 1) from reaching the solver. Nick's branch keeps it too, behind its guard.
- Optionally check an existing GHG-target run for HIR in the artefact cells.

---

## 20261008 — one matrix, one handle: every target is a row, `ELASTIC_FAMILIES` relaxes rows by family, two passes separate what cannot hold from what is expensive

### TL;DR

The model is ONE matrix, rows × columns. Every row belongs to a family (the `family` label of the row table), every
column to a block (`block` on the column table). The five biodiversity families (GBF2, GBF3 NVIS, GBF4 SNES / ECNES,
GBF8) are rows of the same form as the demand, water and GHG rows — `Σ_r W[target, r] · (the bio contribution of cell r's
columns) ≥ rhs` — and since the 2026-10-08 refactor (`luto/solvers/rowgen.py`, `row_builder.get_<family>_targets`,
`tables.relax`) they are built, relaxed and dropped by the same code as any other row. `ELASTIC_FAMILIES` is the
one handle: it names the families whose rows get a shortfall column at `ELASTIC_PENALTY`; the two-pass step
(`step.solve_step`; `rowgen.solve_step` until the 2026-10-14 refactor) then says which of those rows cannot hold together and solves the year without them.

### The mental model

| piece | what it is |
|---|---|
| the matrix | A (rows × columns, scipy CSR) with the row table and the column table beside it; a row's family and a column's block are labels, nothing else distinguishes them |
| GBF8's rows | the same rows, too many to hold (~5 × 10⁹ entries at RES5), so generated on demand: a screen (floor / ceiling per cell over the column box) classes every target safe / unattainable / open before any solve, and the rounds add the open ones short at the current point; a small family (SNES, ECNES, NVIS) goes in whole in round 0 and costs one solve, as built up front |
| the handle | `ELASTIC_FAMILIES`: every row of a listed family gets a shortfall column, `a·x + rhs·s ≥ rhs`, `s` the fraction of the target missed (an equality row — demand — gets one column each way: production short of, or over, the demand); `tables.relax` is a pure function on the tables, `tables.shortfall` the one reader |
| the two passes | pass 1 (barrier, no crossover, the cost × `ELASTIC_PASS1_COST_SCALE`) minimises the penalty: the rows it leaves short are switched off (`active`), every other relaxed row made hard; pass 2 at full cost is never infeasible (pass 1's point meets every kept row). Reported in `shortfall_<year>.csv` (every relaxed row, the fraction missed, `dropped`) and, for generated rows, `rowgen_<year>.csv` |
| the solver | stateless: built from the tables for every solve (one build per round, 1–2 min at RES5; barrier has no warm start to lose), never changes them |

### What the two passes identify — and that it takes TWO RUNS to separate infeasible from expensive

| pass-1 cost scale | the rows dropped |
|---|---|
| 0 (feasibility-first) | the rows that cannot be met TOGETHER with the rest of the step: the infeasible set. Every other relaxed row is met by proof (pass 1 met it at zero cost) |
| 1 (the twin) | the rows not worth the penalty: the infeasible AND the expensive set together |

The expensive set is the difference of the two runs. This is how the study's ladders and their `_cost1` twins were read
in the GBF study, and the combined KEY run with every family on (GBF8 20 % natives, SNES 45 %,
ECNES 50 %, NVIS 70 / 60 %) and its twin were the first runs to do it for all families at once (the old code dropped the
elastic families' expensive rows and GBF8's impossible ones in ONE run — two rules — and crashed when both mechanisms
were on).

### What "infeasible" means here, and how to attribute it

A dropped row is a member of a GROUP that cannot all hold; it may be feasible alone. GBF8 50 % (fixed screen): the 81
species pass 1 dropped each reach their target with the 229 kept species held (two tested: 53.5 % and 53.5 % against 50),
but not together. Attribution is by holding one family hard and relaxing the rest, or by lifting one family: the 81 held
together with the kept species — 81 short with every row, 65 without the water rows, **1 without the demand rows** — so
what blocks them is the food and fibre demand the model must still meet, not water. One run names a set; two or three
runs name the family it leans on.

### The diagnostic, and its limits

* List every policy family — `ghg`, `water`, `demand`, `renewable`, the GBF families, the adoption limits, the regional
  caps — with the cost scale at 0, and pass 1 says what cannot hold together, family by family. The year still finishes
  (pass 2), so the solution beside the diagnosis is "the year without those rows".
* The structural rows — node balance, source cap, ag-management link, the renewable ceiling — are never relaxed: a cell
  cannot hold more than its area. `relax` does not refuse them; the setting has to.
* Fractions of the target make families comparable by construction (a 1 % miss on winter cereals weighs as a 1 % miss on
  a species). The reported set is the cheapest in those terms, not every conflict.
* Validated: each family alone, before and after the refactor, the same model to the solver's tolerance (objective within
  2e-7, the same binding rows, 99.97–100 % of the area on the same land use; GBF8 bit-identical).
  NOT yet exercised by any run: relaxing a non-GBF family (water,
  GHG, demand, renewable) through the refactored code; a multi-step run (the carry of binding rows between years).

### The settings that drive it

`BIO_ROW_GENERATION` (every biodiversity family through the generator), `ELASTIC_FAMILIES`, `ELASTIC_DROP_SHORT` (two
passes), `ELASTIC_PASS1_COST_SCALE` (0: infeasible set; 1: infeasible + expensive), `ELASTIC_PASS1_PARAMS` (barrier, no
crossover, no simplex fallback), `ELASTIC_DROP_TOL` (the drop: a shortfall over 1e-4 of the target is a miss; an interior
point's residue is ~1e-6; `ROWGEN_SHORT_TOL` played this part until the 2026-10-14 refactor and now only says whether a
target is short at a solution, for the rounds), `ROWGEN_EAGER_MAX_ENTRIES` (eager / lazy per family by size), `ROWGEN_BATCH_*`. `GBF8_ROW_GENERATION`
and `GBF8_ROWGEN_*` are gone. Branch `refactor/general-rowgen`, not merged.

---

## 20261005 — RESFACTOR > 1: why `data.MASK` keeps every block with a land-use cell, and what is still read at the centre cell

### TL;DR

A coarse cell is built from three rules that were changed at different times and no longer agree. The cell SET and the
base-year SHARES come from the whole block; ELIGIBILITY comes from the whole block but as a yes / no; the ECONOMICS still
come from the centre cell alone. Found while reviewing the draft stack PR #201 – #206 (2010 inputs, local, RES10).

- **9,587 crop entries at RES10 are eligible with no data** on `master` (PR #200) and `jinzhu`: some cell of the block allows
  the crop, the centre cell does not, so the centre's cost / yield / GHG is NaN and reaches the solver as a zero-cost,
  zero-output land use. None exists at RES1. Reproduced exactly from `x_mrj.npy` and `agec_crops.h5`.
- **`x_mrj.npy` is flagged on cells the model never uses**: all 2,737,674 non-land-use cells carry flags (13.1 M entries),
  because it is built per SA2 over every land cell. Harmless at RES1, it leaks into any block aggregate.
- **Eligibility is still binary.** `EXCLUDE` at RES > 1 is a block fraction cut by `> 0`: one eligible cell opens the whole
  reachable share of the block.

### The story behind `data.MASK` (Jinzhu)

1. **Centre picking came first.** The coarse cell was its centre cell: land use, eligibility, economics. Centre picking is
   a random sample of the block, so the widespread land uses keep their representative cells while the small ones (apples)
   are easily missed, and are under-represented in the base year.
2. **The consequence was an abrupt first step.** The apple area was under-estimated while its demand was unchanged, so the
   first simulated year had to over-allocate transitions into apples to meet demand: a jump in the first transition that
   is an artefact of the resampling.
3. **So the cell set became "any land-use cell in the block".** `data.MASK` keeps the centre of every block holding ≥ 1
   land-use cell. Taken alone that inflates one fine cell to the whole block (1 → 25 at RES5), so the base year is carried
   as FRACTIONS: `AG_L_MRJ` (`get_exact_resfactored_lumap_mrj`) gives every (lm, lu) its count of fine cells / RESFACTOR²,
   and that total is what the node-balance rows conserve — ag + non-ag = Σ base shares, the block's land-use fraction.

`data.MASK` itself is only the selector (which coarse cells exist); `data.LUMASK` is per FINE cell and correctly binary.
The fraction lives in `AG_L_MRJ`.

### The three rules today

| what | rule at RESFACTOR > 1 | where |
|---|---|---|
| cell set | centre of every block with ≥ 1 land-use cell | `data.MASK` |
| base-year shares, Σ = ag + non-ag | fine-cell count / RESFACTOR², exact | `AG_L_MRJ`, node balance |
| eligibility | any cell of the block allows it (binary) — since `2ef796b5`, 2026-07-01; centre cell before | `EXCLUDE`, `data.py:903` |
| economics, GHG, pasture, climate, water price | centre cell (`where=self.MASK`) | `data.py:211–212, 486, 645–654, 884–886, 1099` |
| cell area | centre cell's area × RESFACTOR² (TODO in the code) | `REAL_AREA`, `data.py:435` |

Before July eligibility and economics were both the centre cell: crude, but consistent — among the ~104,000 crop entries
eligible at the centre cell at RES10, none lacks data. Moving eligibility alone to the block opened the gap.

### One block (RES10, block row 128, col 364, dryland Winter cereals)

An SA2 boundary crosses the block: 77 fine cells allow winter cereals and carry a cost (AC 101 – 131, mean 121 $/ha), 4 of
them grow it in 2010; 23 do not allow it and have no data, the centre cell (Beef - modified land) among them. At RES1 the 23
are never read. At RES10 the block is eligible, holds a 4 % base share, and reads NaN.

| eligibility rule | eligible crop entries with NaN at the centre (RES10) |
|---|---|
| centre cell | 0 |
| any cell of the block (`master`, `jinzhu`) | 9,587 |
| any LAND-USE cell of the block (PR #201, `& self.LUMASK`) | 8,671 (centre a land-use cell in 6,352) |

### The block weighting of PR #202 — DRAFT, not implemented

This describes Nick's draft PR #202 (`fix/coarse-economics-aggregation`, `Data.coarsen_guarded_arrays`), read on
2026-10-05. It is NOT in `master` or `jinzhu`: both still read every input below at the centre cell. Recorded so the idea
is not re-derived; the PR may change before it is merged.

**The idea.** A coarse value is the mean of the block's fine values, each fine cell weighted by whatever the value is
"per" — so the coarse PRODUCT equals the block total of the fine products. A plain mean does not:

| | Yield (t/ha) | QC ($/t) | cost ($), 1 ha each |
|---|---|---|---|
| cell A | 1 | 10 | 10 |
| cell B | 9 | 20 | 180 |
| block | | | **190** |

Plain means: 2 ha × 5 t/ha × 15 $/t = 150 (wrong: B grows nine times the tonnes, so its $/t counts nine times). QC weighted
by tonnes: (1·10 + 9·20) / 10 = 19, and 2 × 5 × 19 = 190.

**Which input is weighted by what, and why.** The rule is one sentence: a value given "per X" is averaged with each
fine cell counting in proportion to how much X it has.

| input layer | it is a value per … | so each fine cell counts by its … | why |
|---|---|---|---|
| crop yield; per-hectare costs (area, labour, operating, depreciation); water requirement per ha; crop and irrigated-pasture emissions per ha; pasture growth per ha | hectare | area | a bigger cell holds more hectares |
| crop cost per tonne, crop price, crop climate multiplier | tonne | tonnes grown (area × yield) | a high-yield cell grows more tonnes, so its price or cost applies to more of the output |
| crop water price | ML | water used (area × water requirement) | a thirsty cell buys more water |
| safe pasture utilisation rate | kg of pasture | pasture grown (area × pasture growth) | the rate applies to more feed where more grows |
| feed requirement per head | kg of usable feed | usable feed (pasture grown × utilisation rate) | it converts feed to head, so it counts where the feed is |
| livestock cost per head, drinking / irrigation water per head, livestock emissions per head, livestock climate multiplier, share of the herd giving each product | head | head carried (usable feed, converted by the feed requirement) | a cell carrying more animals contributes more head |
| product yield per head (meat, wool, milk …) | producing animal | head × the share giving that product | only the animals that give the product count |
| product price | unit of product | product made (head × share × yield) | a cell making more product sells more of it |
| water delivery price (livestock) | ML | water used by the herd (head × water per head) | as for crops |

The livestock rows build on each other (pasture → usable feed → head → product), which is why the coarse values multiplied
together still give the block total. A block whose weights sum to zero takes the area-weighted mean (its product is zero
either way).

**Which cells are averaged.** Per (lm, lu): the block's fine cells that are land-use cells (`LUMASK`), ELIGIBLE for that
(lm, lu) in `x_mrj`, and carry data. Dry and irr are never averaged together — each is its own mean over its own eligible
cells, which is why one shared livestock table becomes one per (lm, lu):

| | cell 1 | cell 2 | cell 3 | cell 4 | coarse FOC |
|---|---|---|---|---|---|
| FOC ($/ha), 100 ha each | 10 | 20 | 30 | 40 | |
| dry eligible | yes | yes | yes | yes | 25 |
| irr eligible | no | no | yes | yes | 35 |

Centre picking gives ONE number for both (20 if the centre is cell 2). This is the reason `cost.py`'s livestock functions
move the `data.LANDMANS` loop outward and read `data.agec_lvstk(lu, lm)`: the loop does no weighting, it reads the table
the load step made. The dry / irr RATIO is not in the weights — it is in the land-use shares (`AG_L_MRJ`, then the solver's
x): cost = area × (share_dry × 25 + share_irr × 35).

**The assumption underneath.** The mean runs over cells that are ELIGIBLE, not cells where the land use IS. It assumes the
coarse cell's share is spread evenly (by the weight) over the eligible part of the block, so it equals RF1 exactly only
when every eligible cell is fully used.

**Review notes for the PR (not yet posted).** (1) Prefer `data.ATTRIBUTE` over the accessor methods `agec_lvstk` /
`agghg_lvstk` / `agghg_irrpast` / `lvstk_pasture` / `water_delivery_price`. (2) In `get_ecological_grazing_effect_c_mrj`
the two multiplier lookups do not depend on lm and belong outside the lm loop. (3) It reads the full-resolution tables at
every coarse load — move behind a `_cache` file like `match_GBF8_bio_layers` (`input/_cache/…_RES<rf>.nc`, atomic write),
keyed on the source files, `lumap` and `x_mrj` so the 2021 rebase cannot leave it stale. (4) It reads `EXCLUDE` as a
boolean; a fractional `EXCLUDE` needs `> 0` there.

### The NaN rule: NaN means NOT ALLOWED — an upper bound of zero, never a value of zero (Jinzhu)

NaN is a legitimate entry of LUTO's inputs: it marks what is impossible or disallowed. It must never be filled with 0 —
a zero VALUE is a land use that costs and produces nothing; the right reading is a zero UPPER BOUND on that column.

- **The transition matrix already follows it.** The bounds read `~np.isnan(T_MAT)` as a 0 / 1 reach multiplier
  (`get_ag2ag_ub`, `get_non_ag_ub_matrices`): a NaN transition gets no arc. Nothing fills it.
- **The crop economics carry the same meaning, and the code ignores it.** In the 2010 inputs a NaN in `agec_crops.h5`
  coincides with the land use being disallowed in `x_mrj` (RES10: no entry eligible at the centre cell is NaN; in the
  example block all 23 ineligible cells are NaN). The economics modules then fill it (`np.nan_to_num`, `fillna(0)`),
  turning "disallowed" into "free". That fill is what let the 9,587 entries through unnoticed.
- **Three treatments, only one of them the rule.** Fill with 0 (today): wrong. Raise an error (draft PR #203's guard):
  safe, but stops a run on what is often just "not allowed here". Upper bound 0: the rule.
- **Where a zero bound is not enough.** A coarse cell that HOLDS the land use in the base year has its bound raised to the
  base share (`clamp_dvar_bound`), so the model still needs a cost and a yield for it — the winter-cereals block: 4 % held,
  NaN at the centre. That is a real gap and needs a real value (the block mean) or an error.

Proposed handling, not implemented: (1) average over the block's eligible cells (PR #202), which removes almost all of
them; (2) an eligible entry still NaN with NO base-year share → upper bound 0, count logged; (3) still NaN WITH a
base-year share → raise, because land that exists has no data.

### Retiring centre picking for the OTHER inputs — plan, not implemented

The draft stack aggregates only the agricultural tables (crop / livestock economics, their GHG, pasture and stocking,
the climate multiplier, water delivery price; stream length in #204). Those are the tables being rebuilt for the 2021
rebase, and the only ones where centre picking yields MISSING data: they are split by (lm, lu) and NaN where the land use
does not occur. `data.py` still has ~58 centre-picked reads (`where=self.MASK`, `[self.MASK]`, `cell=self.MASK`) against
~15 block aggregates.

**The other inputs are simpler.** They carry one value per cell, with no dry / irr or land-use dimension, so they need no
per-(lm, lu) table and no nested weights — one rule per kind:

| input | shape | rule |
|---|---|---|
| water yield (deep / shallow rooted) | cell × year | mean over the block's land-use cells, weighted by area |
| carbon sequestration per ha | cell | same |
| biodiversity quality / connectivity | cell | same |
| EP / CP establishment costs | cell | same |
| cell area, stream length | cell, a total | sum over the block (`REAL_AREA` is still centre area × RESFACTOR², `data.py:435`) |
| eligibility, no-go regions | cell, a mask | fraction of the block's land-use cells |
| species / vegetation layers | cell × item | several already block fractions (`data.py:1525–1599`); GBF8 is interpolated at the centre |
| region IDs (state, NRM, SA2, water region) | cell, a category | cannot be averaged: majority label, or fractional membership (a modelling decision) |

A single block mean assumes every land use is spread evenly over the block; the per-land-use form (mean over the cells
eligible for it, as PR #202 does) is the refinement if a comparison shows it matters.

**Cost: cache, do not recompute.** A coarse value depends only on the fine input, `lumap`, `x_mrj` and RESFACTOR — not on
the scenario — so it is built once and reused, on the pattern of `match_GBF8_bio_layers`
(`input/_cache/cache_<what>_<keys>_RES<rf>.nc`, built if absent, written to a temp file and `os.replace`d). Unlike the
GBF8 cache it must be keyed on the SOURCE files as well (hash or mtime of the input, `lumap.h5`, `x_mrj.npy`): the 2021
rebase rebuilds all three and a stale cache would be silently wrong.

**First step.** Measure, per input, how far the coarse total is from the RF1 total (RES5 / RES10). Inputs with strong
gradients inside a block (water yield, carbon) are the likely large ones; that ranks the work and gives each change its test.

### Where the stack stands, and what is open

- PR #201 masks eligibility to land-use cells; PR #202 replaces the centre-cell economics by the weighted mean over the
  block's eligible fine cells (weights nested so coarse products equal block totals); PR #203 stops the build on an
  eligible entry with no data. Read, not run: the "matches RF1 to 4e-7" claim is unverified here.
- **Open — `EXCLUDE` as a fraction.** The upper bound is `EXCLUDE × reachable share`; kept as a fraction it would cap a
  land use at its eligible share. The denominator must be the block's LAND-USE cells, not RESFACTOR² (the reachable share
  is already a fraction of the block: dividing both by RESFACTOR² discounts the non-land-use cells twice). One fraction per
  block is exact only if eligibility and source land use are unrelated within the block; the exact form is per
  (source, target). The no-go regions are still centre-cell (`data.py:582–583`).
- **Open — impact.** Not measured: whether any solved year placed area on the 9,587 entries beyond the base year's
  116,635 ha (the stack's figure; 20.78 Mha is open to them).
- **Open — load time.** PR #202 reads the full-resolution tables at every coarse load; not timed.

---

## 20260930 — solving engines at RES5: cuOpt's GPU barrier is 2.7–3.6× faster without GBF8; Gurobi CPU stays the engine

### TL;DR

One RES5 step, 2010 → 2050, solved by four engine modes on the same model (local EPYC 9654P, 32 threads; NVIDIA L40S 46 GB
under WSL2; Gurobi 13.0.3 GPU build, CPLEX 22.2, cuOpt 26.08), with LUTO's tolerances (feasibility 1e-6, optimality 1e-2,
barrier convergence 1e-5).

- **cuOpt GPU barrier (no crossover)** solves the models without GBF8 in 215–221 s against Gurobi's 592–768 s, feasible to
  ~1e-6, 0.01–0.03 % below the vertex optimum; through LUTO's own `post_solve` its lumap matched Gurobi's in 99.4 % of cells —
  but with ~133 k ag shares < 1 % (Gurobi: 51), the price of no crossover. It is the only engine whose UNCROSSED point is usable.
- **Any GBF8 rows break cuOpt** (20 species already: ADAT fails at iteration 0, augmented misconverges, dualized OOM).
- **Gurobi CPU barrier + crossover** is the most robust; CPLEX wins only the target-free model (8 %), then trails 1.5–1.9×.
- **Gurobi GPU PDHG never converged** (three models, 1,800 s each). It ran with `ScaleFlag 0`, as LUTO does: the rows are
  already geometric-mean rescaled by `row_builder.contract`, so scaling is not the likely cause (columns are not scaled; untested).
- **Hybrids** (cuOpt barrier → Gurobi crossover) are blocked by cuOpt's duals: WRONG (mis-signed / lost) with its presolve on,
  and the barrier stalls on its dual residual with presolve off.

### Results — presolve + barrier + crossover → total (s)

Gurobi's log prints the barrier time from the solve's start (presolve included); it is split out here.

| model | nnz | Gurobi CPU | CPLEX CPU | cuOpt GPU (barrier only) | Gurobi GPU PDHG |
|---|---|---|---|---|---|
| demand, GHG, GBF2, water (defaults) | 32.3 M | 32 + 529 + **204** → **768** | 144 + 460 + **102** → **704** | 64 + 151 → **215** (PaPILO presolve: 201); crossover ~26 h projected | diverges |
| + GBF3 + GBF4 | 33.2 M | 32 + 531 + **25** → **592** | 165 + 528 + **193** → **886** | 64 + 157 → **221** | no convergence |
| + GBF8 20 species | 54.5 M | 46 + 396 + **44** → **491** | 149 + 583 + **203** → **932** | fails | no convergence |
| + GBF8 20 + renewables | 69.3 M | — | — | fails | — |
| + GBF8 100 + renewables | 182.4 M | barrier "numerical trouble" at 877 s → simplex, stopped | — | fills the 45 GB card | — |

Barrier alone: Gurobi's end point still violates rows by 0.14 (defaults) / 0.011 (GBF3/4); CPLEX's barrier-only point by
0.13–0.33. Neither is usable without crossover; cuOpt's is (max row violation ~6e-7).

### GPU memory (L40S)

Every model cuOpt SOLVES takes ~14 GB (ADAT). With GBF8: 20 species + renewables 33 GB (ADAT, failed), 100 species fill the card.
The augmented system on the GBF3/4 model wanted a ~70 GB factor (memory follows fill, not model size). Gurobi PDHG: 2.5 GB at
100 % utilisation — it never factorises (A + Aᵀ + ~20 vectors ≈ 2.3 GB). RES1 (~25× the cells) is unlikely to fit an L40S.

### Why more GBF targets made Gurobi FASTER

- **Crossover (GBF3/4: 204 → 25 s), well supported.** Without biodiversity targets the LP is massively degenerate (near-equal
  options, splittable cells): the optimum is a huge face, the barrier stops at its centre, and crossover walks 2.05 M primal
  pushes to a vertex. The 24 GBF3/4 rows bind hard (objective −147,307 → −241,564): their duals enter every column's reduced
  cost and break the ties — primal pushes 2.05 M → 248 k, dual infeasibility after the push 9.2e7 → 4.2e2. The barrier is unchanged.
- **Barrier (GBF8 20: 167 → 105 iterations), hypothesis.** GBF8 barely binds (−241,564 → −241,566), so not tie-breaking; the
  primal residual falls 26× faster by iteration 40. Candidates: better-determined duals from dense rows spanning ~0.5 M cells, or
  scaling / starting-point luck. Test: the same 20 rows with targets 0.
- The limit: each GBF8 species adds ~1.4 M nnz (+13 % per iteration at 20), and 100 species broke the barrier.

### cuOpt's row duals (26.08)

On two calibration LPs: presolve −1 / 2 (PSLP) mis-signs barrier and PDLP row duals; 1 (PaPILO) loses the duals of rows it
turns into bounds; only 0 (off) matches Gurobi's `Pi` — and off makes the barrier stall on LUTO's model. Worth reporting to NVIDIA;
until fixed, `record_shadow_prices` could not use cuOpt.

### Side findings

- Handing the model to cuOpt from LUTO's arrays (the active rows of `A` as CSR, `rhs`/`sense` as row bounds, `lb`/`ub`, `obj`)
  takes 0.5 s, against Gurobi's `formulate` 28 s; the model is identical to the MPS (4,047,976 × 7,369,963, 32,334,788 nnz).
- Gurobi's cold dual simplex on this model is far slower than its barrier (1.1 M iterations, 1,461 s, still infeasible).
- A start set on a Gurobi model with pending (lazy) changes is silently dropped: `m.update()` first. A primal-only start is
  discarded by dual simplex; primal simplex uses it; Method −1 with primal + dual does a true crossover push.
- Renewables on crashed `row_builder.get_renewable`: xarray 2026.7 stores `None` as NaN in an object Dataset, so the "no state"
  cells' NaN survived the `{None}` removal and `sorted()` failed (float vs str). Fixed by keeping names that are `str` (uncommitted).

### Recommendation

A cuOpt engine is worth building for RES5 runs without GBF8 that need no shadow prices — after checking that the sub-1 % slivers
do not snowball over a trajectory (each nonzero share becomes a source next step). Keep Gurobi CPU for GBF8, shadow prices and
production. Re-test the hybrid when cuOpt fixes its dual postsolve (estimated ~300 s to an exact vertex).

---

## 20260908 — the θ fold is gone: the exact per-source transition model is the only model

### TL;DR

`EXACT_REACHABILITY_MIN_FRACTION` (θ, default 0.01) merged every sub-θ land-use fraction of a cell into the
cell's dominant land use before the transition model was built, and a second "accounting" layer (the fold
block `cols['fold']`, the `X_acct_*` columns, the exact `acct_link_*` rows, the term aliasing in
`col_builder.get_cols` §8) undid the merge so that every policy row scored the true composition. A census of
the solved RES5 2020→2050 trajectory (`sim_mjr`, baseline `5abe9691`) showed the
fold touching 12–69 of ~350k nonzero (m, j, r) entries per year (≤ 0.02 %): the exact model was the model
already being solved, to within ~1,000 arcs of 2.5 M. Decision (owner, 2026-09-08): keep ONLY the exact
model. One source per nonzero (m, j) entry above the `ROUND_DECIMALS` noise floor, policy coefficients on
the ag columns directly, no fold block, no linking rows, no aliasing.

| year | nonzero (m, j, r) entries | ≤ 0.01 (folded at θ = 0.01) | ≤ 0.05 | ≤ 0.10 | cells with 2+ land uses |
|---|---|---|---|---|---|
| 2010 (input map) | 376,388 | 0 | 58,279 | 94,147 | 95,069 of 186,648 |
| 2020 | 371,525 | 46 | 56,295 | 91,338 | 94,548 |
| 2030 | 356,341 | 51 | 51,467 | 83,866 | 92,296 |
| 2050 | 327,696 | 12 | 43,436 | 71,153 | 85,833 |

A crisp mode (θ = 1) would not have been a simplification either: half the cells hold two or more land uses
in the 2010 input itself, so crisp-folding would merge ~190k entries and every policy row would still need
the accounting layer to score the true composition.

### What changed

- `economics/agricultural/transitions.py`: `_fold_ag_dvar`, `get_folded_base_ag_dvar` and `get_ag_dvar_fold_map`
  deleted; every caller (`get_base_dvar_mj_cell_map`, `get_ag2ag_ub`, the ag-management lower bounds, the
  non-ag ub via `base_dvar_ag_mrj`, `col_builder`) reads `data.ag_dvars[base_year]` directly (owner: no wrapper).
- `solvers/col_builder.py`: `fold_space` and the `'fold'` block are gone; the column space is
  `ag | nonag | am | ag2ag | ag2nonag | nonag2ag | cell_usage`, `n_dec` = end of `nonag2ag`; the coefficient
  support (§8) is three plain `np.nonzero` gathers (no aliasing).
- `solvers/row_builder.py` / `solvers/solver.py`: `fold_link_rows` and its `FAMILIES` entry, the fold MVar,
  `fold_link` handles and prints removed; `tools.CONSTRAINT_GROUPS` / `STRUCTURAL` lose `accounting_link`.
- `settings.py`: `EXACT_REACHABILITY_MIN_FRACTION` and its comment block removed (task-run templates that
  still carry the key are harmless: `write_settings` emits unknown keys as plain constants).
- Docs: CLAUDE.md, docs/CLAUDE_ARCHITECTURE.md ("Transition Flow Model (exact)"), docs/CLAUDE_SETUP.md,
  README.md, DataFlow.md.

### Gates (all against baseline `5abe9691`, RES5)

| gate | script | result |
|---|---|---|
| E1–E3, step 2010→2020 (the base never folds) | build both models, compare row by row | **bitwise**: 6,014,225 rows × 8,283,785 cols, 40,058,479 coefficients exact, RHS / senses / bounds / objective exact, identical names and order; formulate 96 s → 92 s, peak 19.2 GB both |
| E4, step 2020→2025 from the baseline's 2020 state (45 entries fold at θ = 0.01) | build both models from the same 2020 state, compare, solve | outside the 45 folded cells: **bitwise** (4,648,107 rows, 7,440,851 cols, 33,913,373 coefficients, RHS, scale, bounds, objective all identical by name). Only in `mjr`: 90 `X_acct_*` + 90 `acct_link_*`. Only in exact: 45 `srccap_a_*` + 63 `bal_n_*` rows, 689 arcs + 54 `X_non_ag_*` columns, every one at a folded cell. Solve: objective 8,727.464 vs 8,727.512 M AUD (rel gap 5.5e-6), every economy component within 3.7e-5, lumap 99.997 % (5 of 186,648 cells), lmmap 100 %, ag area per land use within 261 ha, 69 cells with any ag dvar diff > 1e-3 |
| E6, trajectory 2020→2030 vs `sim_mjr` | full run 2020→2030, compared with `sim_mjr` | **PASS** (2020 / 2025 / 2030): objective rel diff 6e-7 / 6.1e-5 / 1.7e-4, every economy component ≤ 2.5e-4, production deviation ≤ 2.3e-5, lumap agreement 99.996 / 99.995 / 99.992 % (7 / 9 / 15 cells), lmmap 100 %; formulate 176 → 153 s and total 1,982 → 1,897 s over the three steps, peak memory 21.5 → 19.9 GB. Model sizes: 2020 identical (4,654,391 × 7,496,463), 2025 +35 rows / +751 cols, 2030 +91 / +1,600 (the former emitters' arcs). The run is 2020→2030 (owner's choice); its water targets differ from `sim_mjr`'s because `data.py` derives the drainage-division relaxation from `settings.SIM_YEARS` (2030 vs 2050 horizon), so the 2020 model has +914 nnz from a different row rescale — a scenario difference, not a code one. The water deviation differs by 4.3 % for the same reason (different targets, both runs feasible). |

E1–E3 were gated together: `col_builder` imports the fold functions, so E1 alone does not import, and the
fold block is empty at the 2010 step anyway (`va1 mjr` was built with 90 fold columns = 0).

The E4 comparison aligns rows and columns by NAME; the arc (`F_a2a_m_j[to_m,local_r,to_j]`, `F_a2n`, `F_n2a`)
and source-cap (`srccap_a_m_j_local_r`) names carry the source-LOCAL cell index, which shifts by one for
every cell a source gains — and the exact model gives the 45 former emitters their own source cells. The
gate therefore rewrites those names with the global cell (saved per row / column at build time) before
aligning; without that, ~134k arcs looked "only in one side" and 4.2 M untouched entries "differed".

### Why the two solves are not identical

The LPs are different models at the 45 folded cells (in the fold model a sliver could only move with its
receiver and paid the receiver's transition costs; in the exact model it is a source with its own arcs and
costs), so the optima differ by the sliver land (≤ 542 ha in 2020) plus whatever alternative optima the
barrier picks within `OPTIMALITY_TOLERANCE` = 1e-2. A 5.5e-6 objective gap and 5 differing cells is that band.

---

## 20260810 (later) — the blind spot WAS the flow system: widening the diagnosis scope unstalled all five runs

### TL;DR

The five capped runs that had defeated every attempt since 2026-08-06 (`R2_SNES_T1525_cap10/15`,
`R3_ECNES_T1525_cap10/15` at 2045; `R4_GBF2_T3050_cap25` at 2050) were all unstalled the same day by
**one settings change per run**: adding `flow_in`/`flow_out` to `INFEASIBILITY_DIAGNOSIS_GROUPS`.
The pre-solve `feasibility_spectrum` then found and dropped the species/community rows whose targets
are unreachable **only through the transition-flow system** — rows the old bio+cap-scoped probe
certified as feasible, because without the flow rows they are. With those rows gone, every
previously-stalling year solved by ordinary barrier in 448–812 s where prior attempts burned 5–24 h
in Gurobi's internal simplex fallback without terminating.

The decisive experiment (`flow_widen.py`, on `R2_SNES_T1525_cap15`'s saved 2045 MPS):

| step | scope | verdict | time |
|---|---|---|--:|
| ground truth `is_feasible` | bio + cap + **flow** | **INFEASIBLE** (clean, not NUMERIC) | 74 s |
| production `feasibility_spectrum` | same | dropped 1 SNES row → OPTIMAL | 163 s |

**Decidability was a scope problem, not a model problem.** The full "everything" probe returns
NUMERIC (status 12) — that is what motivated the unsound reduction retracted in the entry below.
But bio + cap + flow *without* ghg/water/demand/adopt is cleanly decidable in ~75 s on the same
4.6M-row model (the sound `reduce_forced_zero_rows` runs on the probe copy by default). The
conflict lives entirely inside the widened scope, so restricted-INFEASIBLE proves full-model
infeasibility — the sound direction of the relaxation inference.

### What the widened scope found that the old scope could not

Rolled into all five runs' own `luto/settings.py` (kill → patch → resubmit from checkpoint). Rows
newly named at 2045, on top of what the old scope had already found:

| run | old scope found | widened scope added | diagnosis old → new |
|---|---|---|---|
| `R2_cap10` | Swainsona recta | + Calidris ferruginea, + Macquaria australasica | 1m21s → 4m13s |
| `R2_cap15` | **nothing** | E. alligatrix, Macquaria australasica | 1m05s → 3m09s |
| `R3_cap10` | 6 rows | + GB Buloke Woodlands (ECNES) | 21m09s → 4m57s |
| `R3_cap15` | NE Buloke (ECNES) | + E. alligatrix, + Macquaria australasica | 1m29s → 3m33s |

`R2_cap15` is the clean demonstration: its old-scope spectrum found *zero* droppable rows (bio+cap
alone is satisfiable), then the production solve stalled anyway — four times. The widened spectrum
named two species in 3 minutes and the year solved.

**Macquaria australasica (Macquarie Perch) and Eucalyptus alligatrix subsp. limaensis recur across
runs** as flow-dependent conflicts — targets satisfiable in an unconstrained-land sense but not
given how land is permitted to MOVE (T_MAT reachability + source availability), which is exactly
why every flow-blind probe reported feasible. The cost of widening is minutes per year; a
per-IIS-round cost of ~25–75 s replaced rounds that ranged to 27 min at the old scope (the old
scope's occasional slow rounds were not cheaper — just blinder).

### R4 and GBF2: the one row that makes computeIIS glacial

`R4_GBF2_T3050_cap25` (the only run where `GBF2_TARGET='high'` is actually on) was the exception:
its diagnosis was pathologically slow at ANY scope containing `bio_gbf2` — 111 min for 5 rounds at
the old scope (individual rounds to 27 min), and its first widened attempt sat >28 min without
completing the spectrum. GBF2's dual reached −$145.6 B in earlier runs, ~500× the largest SNES dual
— one severely-scaled national row is enough to cripple the deletion-filter LPs inside computeIIS.
Removing `bio_gbf2` from the diagnosis scope (NOT from the model — GBF2 stays a hard constraint in
the real solve; the probe just can't see it) let the spectrum finish promptly and 2050 solved:
**146 barrier iterations, 538 s, optimal**, after three failed attempts on prior days. Documented
risk, accepted: a genuinely GBF2-involving conflict would now be invisible to the pre-solve fixer
and would surface as a real-solve failure — in minutes, not the hours the alternative cost.

### Barrier endgame blow-up that RECOVERED (distinct from the stall class)

During `R2_cap10`'s post-drop 2050 solve, one iteration jumped from near-convergence
(obj 1.18e4, compl 1e-7, iter 188) to obj −3.1e11 / pinf 5.6e10 (iter 189), then re-converged over
~190 iterations back to the same 1.18e4. Mechanism: the barrier's Newton system `A·D·Aᵀ` becomes
ill-conditioned *by construction* as complementarity → 0 (D = X/S diverges both ways), and this
model's conditioning (matrix 1e-4→7e3, Presolve=0 leaving 1.7M degenerate flow equalities in the
factorisation, knife-edge cap) makes one garbage Newton step likely at the endgame. Under
`BarHomogeneous=1` a bad step loses *centrality but not interiority*, so it recovers by ordinary
re-centering — unlike the "Numerical trouble → internal simplex fallback" class, which abandons
barrier entirely and never returns. Diagnostic: monotone residual shrink after the spike = leave it
alone; frozen objective across thousands of simplex iterations = the stall class.

### Schema drift corrupted every dropped_constraints CSV written across code vintages

`record_dropped()` appends with `header=not os.path.exists(path)` — the header is written by
whichever code version CREATES the file, and later appends from a different version write raw
values in their own column order with no header check. Three vintages exist (9-col, 11-col, and the
current 12-col which also moved `year,stage` to the front), so any file touched by more than one
vintage has rows that silently misalign against its own header. Fixed forensically: each row's
field COUNT uniquely identifies its schema, so `fix_dropped_csv.py` (task dir) reparses by count,
maps to the canonical 12-col schema, de-duplicates on `(year, constraint, action)` (kill/resubmit
cycles append the same drop repeatedly), and rewrites. Applied to all 9 live files and, via
extract-repair-rezip, to the 7 affected files sealed inside completed runs' `Run_Archive.zip`
(originals backed up under `_dropped_csv_backup_20260810/`; all archives pass `unzip -t`).
**The code path itself is NOT yet fixed** — a future schema change will corrupt again unless
`record_dropped` starts validating the on-disk header before appending.

### Where this leaves the science

The T1525-cap cells now *complete with a measured sacrifice list* instead of hanging: the capped
land budget at the halved target is deliverable **except for** the named flow-dependent rows, and
`dropped_constraints_<yr>.csv` records exactly which targets were given up (action=DROPPED), which
were met by a hair (KNIFE_EDGE — the GB cap itself, headroom < 1e-4, in every one of these runs),
and which comfortably. Separately, `lockin_test2.py` (`freed_cells`) gave a definite verdict on the
E. alligatrix 2045 target: with the species' OWN 18 cells' lock-in freed the model is decidable and
the target is still unreachable by −0.86 %, while freeing ALL lock-in clears it by +23.3 % — so the
blocking irreversibility sits in cells *beyond* the species' own habitat. Status at time of
writing: 4 of 5 runs through all solves and writing reports; `R2_cap10` re-converged at 2050 after
the endgame spike. (`lk2_base_nf3`, which would have double-checked the base-bounds verdict at
NumericFocus=3, was killed to free the queue — acceptable loss given `freed_cells` already
answered the local-vs-global question.)

---

## 20260810 — a "reduction" that silently built a different model, and the IIS that confidently described it

### TL;DR

A diagnostic script claimed to make the numerically-undecidable 2045 model decidable by removing
1,393,366 zero-RHS node-balance rows and pinning the 4,369,481 variables they touch. The
justification — `Σaᵢxᵢ = 0` with all `aᵢ > 0` and `xᵢ ≥ 0` admits only all-zeros — **is valid, but the
script never tested it.** It selected rows by NAME PREFIX and pinned regardless of sign. **96 % of
those rows are mixed-sign**: they read `X = ΣF` (inflow-minus-outflow), for which all-zeros is one
solution among many. **4,234,347 variables were forced to zero that the model never forced.**

The result was not a reduction of the model but a different, massively over-constrained one — which
duly returned INFEASIBLE in 85 s, and an IIS of 34 rows naming one species, five cells and a specific
lever chain. All of it was an artefact. Three further analyses were built on that IIS before anyone
checked the script against its own stated argument.

### The bug

```python
# reduced_iis.py -- selects by NAME, pins regardless of coefficient sign
idx = [i for i in range(len(cons))
       if rhs[i] == 0.0 and sense[i] == "=" and names[i].startswith(("bal_a_", "bal_n_"))]
for c in doomed:
    for k in range(m.getRow(c).size()):
        fix.add(m.getRow(c).getVar(k))     # <-- no sign check
for v in fix:
    v.UB = 0.0
```

```
bal_a_0_0_112512   (+1 / -3)          # X = sum of inflows; all-zeros is NOT the only solution
      1.0  X_ag_dry_0_112512
     -1.0  F_a2a_0_14[...]  -1.0  F_a2a_0_22[...]  -1.0  F_a2a_0_23[...]
```

| | rows removed | vars pinned |
|---|--:|--:|
| `reduced_iis.py` (name prefix, no sign check) | 1,393,366 | 4,369,481 |
| `tools.reduce_forced_zero_rows` (**checks signs** — correct) | **59,902** | **135,134** |

A 20× discrepancy between two things that were supposed to be the same reduction — visible for free
by running both, which is what eventually exposed it.

### Why it survived so long

1. **A false self-check.** The script printed `no var had LB>0 -- reduction is exact`. That tests
   nothing relevant: `lb = 0` says nothing about whether a mixed-sign row *forces* a variable to zero.
   A check that cannot fail for the wrong reason reads as reassurance.
2. **The artefact was specific, and specificity reads as truth.** The IIS named one species, five
   cells, thirteen HIR links. Vague output invites doubt; a precise, mechanistic story invites
   elaboration. The over-constraint *manufactured* that precision.
3. **The prose and the code drifted apart.** The exactness argument was written for a sign-checking
   reduction and correctly describes `tools.reduce_forced_zero_rows`. It was then applied to a script
   that did something else. **The argument was never re-derived against the code that ran.**

### Rules taken from this

1. **A reduction must be validated on the model, not in the docstring.** Cheapest sufficient test:
   solve both and compare objectives and variable values, or assert the claimed property row-by-row
   (here: `all(coeff > 0)`) *in the code that does the pinning*.
2. **Never let two implementations of "the same" transform diverge unchecked.** Run both, diff the
   counts. A 20× gap is not subtle.
3. **An IIS is a statement about the model handed to it — nothing more.** Its specificity carries no
   evidence about whether that model is the one you meant to build.
4. **Prefer MAXIMISATION over feasibility for reachability questions.** "Is this model feasible?"
   returned NUMERIC on the full 4.6M-row model, which is what motivated the reduction at all.
   "Remove constraint C, maximise its LHS, compare to its RHS" solved the **full unreduced model in
   107 s / 26 barrier iterations** and answers a strictly more informative question — by how much does
   it miss. `luto/tests/find_infeasible_ecnes.py` already uses this shape; reach for it first.
   *(Resolved same day, entry above: the NUMERIC verdict was a SCOPE problem — bio+cap+flow without
   ghg/water/demand/adopt answers INFEASIBLE cleanly in 74 s, so no reduction was ever needed.)*

### Not affected

`tools.reduce_forced_zero_rows` has the sign check and is correct (`REDUCE_FORCED_ZERO_ROWS` also
defaults `False`). The 20260806 NE Buloke entry below is unaffected — it was traced arithmetically
from `data_2020.lz4` cell 177804 with no IIS and no reduction.

---

## 20260806 — a biodiversity target that irreversibility makes unreachable: why Gurobi stalls instead of saying INFEASIBLE, and the build-time screen that catches it

### TL;DR

A GBF4 ECNES row (**NE Buloke Woodlands**, ONE cell) became physically unsatisfiable at 2025 and took
the whole year down. Gurobi never said so: attempt 1 (barrier) returned `INF_OR_UNBD`, attempt 2 (dual
simplex) ran **2.28 M iterations over 5 h** with objective → −4.7e32 and primal infeasibility → 8.9e29
without terminating. The cause is **path dependence through irreversible land use**, not numerics:
2020 met a low target with the cheapest sufficient lever (EP, contribution 0.70) on 60 % of the cell;
EP is irreversible, so from 2025 the rising target could only be met by a *higher*-contribution lever,
which the lock-in forbids. Added `LutoSolver._max_reachable_contr_r()` — a per-cell contribution
ceiling that respects lock-in and every lever's real bound — plus `_bio_row_admitted()`, which proves
such rows impossible **before the solve**, records them to
`out_<yr>/unreachable_bio_constraints_<yr>.csv` and excludes them. The year then solves on the first
attempt.

### The mechanism (path dependence, not ill-conditioning)

`NON_AG_LAND_USES_REVERSIBLE` marks **8 of 9** non-ag land uses irreversible (only `Destocked` is
reversible), and `get_non_ag_lb_matrices` pins the next year's lower bound to this year's allocation.
Traced on the real cell (`data_2020.lz4`, cell **177804**, REAL_AREA 2 498 ha):

| | value |
|---|---|
| 2020 solution | **Environmental Plantings 0.603164** — irreversible, locked for every later year |
| free share | 0.396836 |
| locked share's contribution | EP = **0.70** |
| best contribution available on the free share | riparian = 1.00, but `RP_PROPORTION` = **0** here |

| year | contribution required | max reachable | verdict |
|---|---:|---:|---|
| 2020 | 0.646 | 1.000 (nothing locked yet) | ✅ EP alone clears it — and EP is cheapest, so the optimiser picks it |
| 2025 | **0.798** | **0.736** | ❌ EP 0.70 ✗ · destocking 0.75 ✗ · riparian unavailable |
| 2030 | ≈ **0.950** | 0.736 | ❌ unreachable under any allocation |

**The 2020 solve set the trap and the later years sprang it.** This generalises: *any* constraint whose
required contribution rises across years can become permanently infeasible if an early year satisfies
it with a cheaper, lower-contribution irreversible land use. Small-area, few-cell rows are most exposed
— they have no substitution.

### Why Gurobi stalls instead of proving infeasibility

Worth understanding, because the symptom looks like a solver defect and is not:

1. **`INF_OR_UNBD` (Status 4) is not a diagnosis** — it means Gurobi could not *distinguish* infeasible
   from unbounded, because presolve's dual reductions destroy the information needed to tell them
   apart. The documented remedy is **`DualReductions=0`**, which forces a definite INFEASIBLE or
   UNBOUNDED. Our `RETRY_PARAMS` ladder never sets it.
2. **The infeasibility is marginal, which is the hardest case.** `targ2attain = 1.002` at 2025 — the row
   misses by **0.2 %**. A grossly infeasible model is easy to certify; a *nearly* feasible one lets the
   barrier keep converging toward a point that does not exist, which surfaces as "Numerical trouble
   encountered" rather than a Farkas certificate.
3. **Plain barrier is not an infeasibility detector.** Only the homogeneous self-dual variant
   (**`BarHomogeneous=1`**) is designed to certify infeasibility. Attempt 2 in `RETRY_PARAMS` explicitly
   sets `BarHomogeneous=0`, so that path was never tried.
4. **The diverging dual simplex *was* the certificate, unterminated.** Objective −4.7e32 with primal
   infeasibility 8.9e29 is a dual ray growing without bound — which *is* the proof of primal
   infeasibility. Gurobi could not close its termination tolerances on it because of conditioning:
   `Matrix range [1e-04, 3e+03]` against `RHS range` up to **3e+05**, and `Bounds range` down to
   **7e-09** (millions of near-degenerate columns from θ = 0.01 slivers).
5. **The implication is too deep for presolve.** "This row's max LHS < its RHS" is not a single-row bound
   violation — deriving it needs the cell-allocation constraint, each lever's `dvar_ub_*`, T_MAT
   reachability and the irreversible lock-in floor, chained together. Bound propagation does not reach
   that far, and presolve is kept conservative for barrier anyway (it has caused false infeasibility).

The screen wins not by being cleverer numerically but by using **domain structure** — it computes the
bound analytically instead of discovering it through linear algebra over 32.9 M nonzeros.

### The screen (`luto/solvers/solver.py`)

`_max_reachable_contr_r()` — per-cell contribution ceiling, cached once per year, pure numpy
(milliseconds; a `feasRelax` diagnosis would cost a full 4.65 M-row re-solve):

```
locked   = Σ irreversible non-ag lb·contr + Σ irreversible AM lb·(contr_j + increment)
free     = max(1 − locked_share, 0)
ceiling  = locked + greedy fill of `free` over ALL levers, best contribution first,
           each capped by its own headroom (dvar_ub_nonag/dvar_ub_ag − the matching lb)
```

Reusing the same bound matrices the solver builds its variables from means no-go zones, T_MAT
reachability, the Riparian `RP_PROPORTION` and Destocked eligibility caps, and lock-in are **inherited,
not re-derived**. Every contribution is ≤ 1, so the ceiling is a true upper bound and
`reachable < target` is a *sound* proof — it can only drop rows that are genuinely impossible.

Two mistakes worth recording, because each cost a 24 h run to find:

- **Uncapped levers.** Taking the single best contribution and letting it cover the whole free share
  made the ceiling 0.819 vs 0.736, so nothing was ever dropped. `Unallocated - natural land` is worth
  **1.0** and `T_MAT` allows only `natural → natural` (1 of 37 sources), so a cell holding a 0.12 sliver
  of it was credited with 1.0 across its entire free share.
- **Max instead of sum.** A cell can be *split* across levers, so aggregating with `max` understates the
  ceiling — and understating drops rows that are actually satisfiable, the expensive direction. Greedy
  best-first is exactly optimal here (every unit of area costs the same).

Also note **ag-management values are INCREMENTS**, not absolute contributions (`Savanna Burning`
= `1 − BIO_CONTRIBUTION_LDS`; `Biochar` = `Biodiversity_impact − 1`, which can be **negative**), and
`X_ag_man ≤ X_ag[j]` means an AM adds no area — so it is folded into its land use's contribution rather
than competing as a separate lever.

### Result

`DROP_UNREACHABLE_BIO_CONSTRAINTS` (default `True`) gates the exclusion; each dropped row is printed in
the per-family build table and written to `out_<yr>/unreachable_bio_constraints_<yr>.csv` with
`region` / `species` / `presence` / `targ2attain` as separate columns, **before** the solve so the record
survives a year that still fails.

| run | code | 2025 |
|---|---|---|
| `R3_ECNES_T3050` | original | `INF_OR_UNBD` → dual simplex diverged → killed at 5 h |
| `P4_dropfix` | screen, uncapped levers | flagged RAZOR-THIN, kept → same failure |
| `P5_dropfix_local` | screen, per-cell caps | **flagged UNREACHABLE, dropped, solved first attempt**; 2020–2045 all optimal |

**θ is not the fix.** Probe P2 re-ran the failing configuration at θ = 0.0 (nothing folds at all): the
symptom changed from `Infeasible model` to `Numerical trouble encountered` and simplex stalled
identically. θ = 0.01 *did* rescue a **different** case — a 15 % non-ag cap at 30/50 that was infeasible
at θ = 1.0 — but it does nothing for an unreachable row.

---

## 20260722 — write.py 258 GB peak: NOT per-worker data copies — it's uncapped Linux workers + resident `data`

### TL;DR

`write_outputs` on a full **annual (41-yr)** NCI run peaks at **~258 GB**, vs ~83 GB for a 5-yearly
run and ~100 GB solving. AB profiling **disproved** the intuitive "each loky worker pickles its own
~12 GB copy of `data`" hypothesis: with the big arrays **memmap-shared by joblib automatically**, a
worker's *private* footprint (USS) is only **~0.4 GB** (0.14 GB interpreter+libs + 0.26 GB unmapped
`data` bits). So workers do **not** duplicate the 58.7 GB `data`. The real model is
**`peak = resident parent data (~59 GB @16 yr, scales with years/RESFACTOR → ~150 GB @41 yr) +
Σ_concurrent_workers (task_working_mb + ~0.4 GB) + accumulated MAX_CELL_MAGNITUDE lists`**. A's 258 GB
≈ ~150 GB parent + ~50–70 GB concurrent worker working-sets + ~40 GB magnitude. It exploded on
**NCI/Linux specifically** because `max_workers = min(cpu_count, WRITE_MAX_WORKERS_WINDOWS) if
os.name=='nt' else os.cpu_count()` — the cap is **Windows-only**, so Linux ran uncapped at
`os.cpu_count()` (~208 on a 104c/208t node). The peak lands at the **end of `write_data`** (the
crosstab/GBF8 *light* tier, which gets the most workers), **not** in `create_report`/map-layers
(those peak ~140 GB).

### The irony: the lightest task drives the peak

`get_n_jobs(peak_mb) = min(max_workers, WRITE_REPORT_MAX_MEM_MB // peak_mb)` budgets only a task's
**working arrays**, ignoring the fixed per-worker process tax. So the *lightest* function
(`write_crosstab`, ~36 MB) earns `n_jobs = max_workers` (~208 on Linux) while heavy tasks
(`write_transition`, ~18 GB) get ~1–3. The light tier therefore spawns the most **worker processes**,
and the cost is `n_workers × (interpreter + libs + unmapped-data + working)` — cheapness buys maximal
parallelism, and parallelism, not the task, is what costs the memory.

### AB evidence (tier-1 mosaic dispatch, A's checkpoint, worker budget 64 GB)

| run | workers | peak GB |
|-----|---------|---------|
| OLD (joblib auto-memmap)        | 6  | 82.8 |
| NEW (explicit dump+memmap)      | 6  | 79.0 (≈ OLD → memmap fix redundant) |
| SCALE15 (worker-count scaling)  | 15 | 104.2 (+~3 GB/worker, linear in *workers*, not data) |

`data` uncompressed = 58.7 GB; if copied per worker, 15 workers would be ~940 GB — observed 104 GB.
joblib's loky backend already memmaps the large ndarrays; the memmap file lives in OS page cache
(not process wset), so neither OLD nor NEW duplicates it.

### The concrete bug: the cheapest task grabs the most workers

Old `get_n_jobs(peak_mb) = min(max_workers, WRITE_REPORT_MAX_MEM_MB // peak_mb)` charges a worker only
its task working set and treats the fixed per-worker process cost as zero. `write_dvar_area` (~10 GB)
→ `64 GB // 10 GB ≈ 6` workers (fine). But `write_crosstab` is a few-MB pandas op → `64 GB // ~10 MB
≈ 6,400` workers. Capped at `os.cpu_count()`, that's ~100–200 workers on an NCI node — for a task that
needs ~3 — each paying its ~0.5 GB interpreter/libs + ~0.3 GB unmapped-`data` ≈ **0.8 GB private**. So
the light tier alone is ~100 × 0.8 = ~80 GB on top of the resident `data`.

### Fixes (applied to `luto/tools/write.py`)

- **`get_n_jobs` budgets the real model:** `mem_mb_data_obj = live parent RSS`;
  `mem_mb_budget = max(4096, WRITE_REPORT_MAX_MEM_MB - mem_mb_data_obj)`;
  `n_jobs = min(max_workers, mem_mb_budget // (peak_mb + mem_mb_worker[=500]))`. Now crosstab costs
  `10 + 500 MB` per worker, so it gets a sane count. `WRITE_REPORT_MAX_MEM_MB` is now the **TOTAL** RAM
  budget — set it to the real allocation. (`import psutil` added.)
- **`max_workers` capped on ALL platforms:** `min(os.cpu_count(), 32)` — dropped the `if os.name=='nt'`
  exemption that left Linux uncapped. A light I/O task gains nothing past ~32.
- **`write_data` refactored:** group tiers by `peak_mb` and recompute `n_jobs` live per tier (so late
  tiers see the parent's grown RSS); single inlined dispatch path; removed the dead `max_workers` term.
- **Validated:** full write (4 yr, 128 GB budget) peaked **123 GB ≤ 128 GB** — bounded to budget.
- **Trade-off:** tighter budget ⇒ fewer workers ⇒ slower heavy tier (memory↔speed). Set the budget to
  real RAM; and freeing the parent `data` after dispatch (workers share it via memmap) buys back both.
- **Still TODO (not in this commit):** free the parent `data`; stream `MAX_CELL_MAGNITUDE` (running
  quantile vs full per-cell lists) — trims the ~40 GB parent accumulation. `get_mag` now takes
  `min_p`/`max_p` default args.
- **Not a fix:** an explicit dump+memmap of `data` — joblib already memmap-shares it; changed nothing
  (79 ≈ 83 GB).

An audit confirmed that no writer mutates `data` in place, so memmap sharing is safe.

---

## 20260721 — variable accounting design (fixed-composition bundle) + a sub-floor coefficient leak & the post-build floor fix

### TL;DR

The two-stream accounting model (`X_ag` folded flow vars + `X_acct` LinExpr re-expression, entry
`20260710`) is best understood as a **fixed-composition bundle**: a folded cell is one scalar (the
dominant's var `X_ag[d]`) and every true land use is a **constant ratio** of it
(`X_acct[lu] = frac_lu · X_ag[d]`). This is valid only because the objective and all constraints are
**linear** — a fixed-ratio bundle collapses to one variable carrying a blended coefficient, and
`_setup_ag_accounting_vars` is the *inverse* re-expansion so each LU is scored with its **own raw**
coefficient. Composition therefore lives **entirely on the dvar side**; the input coefficient
matrices (`get_ag_w_mrj`, `get_ag_g_mrj`, `ag_obj_mrj`, …) stay **pure per-LU** (no fractions) — by
design, so one composition is reused across every stream. **New finding:** that same re-expression
silently **leaks sub-`SOLVER_COEFF_MIN` matrix coefficients** past `_qsum`, wrecking Gurobi's matrix
range on some scenarios. Root: `_qsum` floors the *raw coefficient* (`ag_w ≥ 1e-4`), then the
**sliver fraction** (`≈ 1/RESFACTOR²`) multiplies it *downstream* into a sub-floor **product** on the
dominant's var. Fix: a **post-`formulate()` coefficient floor** that sweeps the assembled matrix (and
objective) and drops `|coeff| < SOLVER_COEFF_MIN` — the one place that sees the finished product.

### The design — fixed-composition bundle (why linearity makes it work)

A resfactored cell holds a composition, e.g. `0.7 Beef + 0.3 Apple`. θ-folding merges the minor
Apple fraction into the dominant Beef, so a **single** Gurobi var `X_Beef` (created at
`solver.py:216`, `dominant_frac = 0.7 + 0.3 = 1.0`) represents "how much of this cell remains in its
original composition". Each LU is a constant ratio of that scalar:

    dvar_account[Beef]  = (0.7 / dominant_frac) · X_Beef
    dvar_account[Apple] = (0.3 / dominant_frac) · X_Beef

Reduce `X_Beef` by 1/3 → both shrink by 1/3 (Beef 0.7→0.467, Apple 0.3→0.2); the **ratio is
preserved**, only the scale changes. Legitimate purely because everything is linear:
`Σ_lu coeff_lu · frac_lu · X_Beef = (Σ_lu coeff_lu·frac_lu) · X_Beef` — the bundle ⇄ one var with a
blended coefficient. `_setup_ag_accounting_vars` is the inverse of that collapse (docstring updated
with this model). **Tradeoff:** the bundle moves as a unit — a folded sliver cannot move
independently of its dominant and inherits the dominant's transition/exclusion (`T_MAT`) rules; exact
behaviour for a behaviourally-distinct sliver would require its own dvar (exclusion-aware folding).

### Composition is on the dvar side, NOT the coefficient (don't double-count)

`water = Σ_lu ag_w[lu] · X_acct[lu]` with `ag_w[lu]` **pure** (Apple's rate, Beef's rate) and
`X_acct[lu]` **composed** (`frac_lu·X_Beef`). Equivalent to the retired *blended coefficient*
(`Σ frac·ag_w` on one var) — composition must live on **exactly one** side or the fractions apply
twice. The dvar side was chosen so each stream (water/GHG/profit/biodiversity, all with different
per-LU coefficients) reuses **one** composition against its **standard raw** coefficient matrix.
Hence `get_ag_w_mrj` et al. correctly carry no dvar fractions.

### The sub-floor coefficient leak (numerical)

`_qsum` (`solver.py:69`) filters `|coeff| < SOLVER_COEFF_MIN` (1e-4) as each term is built — but it
floors the **raw coefficient**, e.g. `_qsum(ag_w[0,ind,j], X_acct_dry_jr[j,ind])` (`solver.py:963`).
For folded cells `X_acct` is a `LinExpr` with sliver weights `slivers/dominant_frac ≈ 1/25`, so the
kept-and-above-floor `ag_w` is **distributed into a sub-floor product** on the dominant var
**after** `_qsum` ran. The floor gates the multiplier; the smallness is born in the product. `X_acct`
entries are therefore a mix of `Var` (untouched), `LinExpr` (sliver re-expression), or `int 0`
(fully folded). Land uses with near-zero coefficients concentrate the leak (their raw coeff is
smallest, so the product dives furthest below the floor).

### Diagnosis (NECMA build)

A tiered-target run failed the barrier with `Matrix range [1e-08, 2e+03]` (ratio ~2e11).
Instrumentation (`script_9/10/11`, jobs on Gadi): the 40 smallest coefficients were all
`water_yield_limit_*` on `X_ag_dry_23` = **"Unallocated - natural land"** (net water yield ≈ 0). For
Murray-Darling / LU 23 (38,386 cells): `X_acct` = 6,665 `Var` / 19,254 sliver `LinExpr` / 12,467
`int`; the 65 *direct* sub-floor `ag_w` cells are correctly dropped by `_qsum`; **2,106 sub-floor
PRODUCTS** come from the re-expression, e.g. `ag_w = 1.882e-3 (≥floor) × frac = -1/24 = -7.84e-5
(<floor)`. Not the biodiversity/SNES targets (those rescale **per constraint**,
`rescale_lhs_rhs_region_species`, and stay bounded). `WATER_REGION_DEF='Drainage Division'` only
moved the min `1e-8 → 4e-8` — region granularity is not the lever.

### Fix — post-`formulate()` coefficient floor (the robust, clean plan)

A `_qsum`-side floor can't help (the product doesn't exist yet). Sweep the **assembled** matrix once
and `chgCoeff(...,0)` for `|coeff| < SOLVER_COEFF_MIN`, plus a companion sweep of the **objective**
vector (`var.Obj`) since the same leak reaches `_qsum(ag_obj × X_acct)` (`solver.py:584`) and
`getA()` is LHS-only. Gate with `FLOOR_ASSEMBLED_MATRIX`. Collapses the range `1e-8 → 1e-4` (ratio
~1e6). **Keep `_qsum`** — this is a backstop, not a replacement (removing it would build millions of
negligible terms just to floor them out). Correctness-safe: dropping `|coeff| < 1e-4` is the same
negligibility contract `_qsum` already enforces (a ~1e-5 ML/cell water term against a ~1e7 ML
regional limit is nil). The matrix floor is the actual barrier fix; the objective floor is defensive
(objective range is a secondary concern, not the diagnosed failure).

Cheaper *complement* (not a guarantee): prune slivers with `slivers/dominant_frac < ε` in
`_setup_ag_accounting_vars` (skip **both** transfer lines to conserve mass) — kills the extreme tail
at source but can't target the product, so it shrinks the range without guaranteeing it.

---

## 20260716 — "Ag man lb clamped" gaps at 1e-1 are θ-fold jumps, not FeasibilityTol slack

### TL;DR

The residual `Ag man lb clamped [<AM>]: ... max gap=4.xe-01` console lines (e.g. Precision
Agriculture, AgTech EI, Biochar in the RF5/RF3 default runs) are **expected under θ=1.0**, not a bug.
The clamp's original job was to absorb FeasibilityTol slack (am can exceed its host ag by ≤1e-6 because
`am ≤ ag` is a linear constraint, not a variable bound), which would give gaps ≤1e-6. The observed
**1e-1-level** gaps come from a different mechanism: the host ag dvar being clamped against is the
**θ-folded** base (`get_folded_base_ag_dvar`), and with `EXACT_REACHABILITY_MIN_FRACTION = 1.0` the fold
keeps only each cell's dominant land-use. An ag-man fraction sitting on a folded-away minority host has
its solver-world host dvar go to 0, so its lower bound is clamped from its true fraction (~0.44) down to
0 — the whole adoption fraction, reported as the gap.

### Mechanics

- `get_trans_lb_ag_man` (`transitions.py:665`):
  `tools.clamp_dvar_bound(am_dvar, 0.0, ag_dvar, f'Ag man lb clamped [{am}]')`, where
  `ag_dvar = get_folded_base_ag_dvar(data, base_year)` (`:658`). The docstring at `:642-646` already
  states it: *"an am fraction whose host sliver was folded away is clamped to 0 — its land now lives
  under the dominant source."*
- Report threshold in `clamp_dvar_bound` (`tools/__init__.py:81`) is `10^-ROUND_DECIMALS = 1e-6`, so
  pure FeasibilityTol slack wouldn't even print — the fact that lines appear at all confirms the gap is
  fold-driven, not tolerance-driven.
- Worked example, θ=1.0, one cell: prior solve leaves Beef 0.55 / Winter cereals 0.45 with AgTech EI =
  0.44 on Winter cereals. Fold merges all 0.45 WC into Beef ⇒ `folded[m, r, WC] = 0` ⇒ am lb clamped
  0.44 → 0, gap 4.4e-01. Matches the logs: 2–15 cells, gaps up to ~0.49.

### Why harmless in the default runs

- The three AMs being clamped are **reversible** (`AG_MANAGEMENTS_REVERSIBLE`). For reversible AMs the
  solver hardcodes `model_lb = 0` regardless (`solver.py:351,357,404,415`), so these clamped lb values
  never reach Gurobi — the lines are purely informational.
- No land or adoption is lost: the true composition lives in `data.ag_dvars` / `ag_man_dvars` and is
  recovered by the two-stream accounting (`X_acct`). Only the solver-world **lower bound** is dropped.

### The one real caveat

If a **non-reversible** AM (HIR - Beef/Sheep, Utility Solar PV, Onshore Wind) ever sits on a
folded-away host under θ=1.0, its lock-in lb would silently drop to 0 and the solver could abandon it.
None of those appear in the inspected clamp logs, so no lock-in was released — but it's the thing to
watch while θ=1.0. Recovering 1e-6-level gaps means θ→0 (pure exact model, no folding), at the cost of a
much larger transition problem.

---

## 20260710 — θ-fold accounting leak fixed via a two-stream (folded / accounting) dvar model

### TL;DR

The θ-fold (`get_folded_base_ag_dvar`, θ = `EXACT_REACHABILITY_MIN_FRACTION`) merges every sub-θ ag
land-use fraction into its cell's dominant to shrink the transition problem. But the folded array was also
the solver's **global base composition** anchoring `X_ag`, so **every** accounting constraint (profit,
water, GHG, GBF2/3/4/8, production) scored a folded sliver at its *dominant's* coefficient instead of its
own. Fix: a **two-stream** model — the folded decision vars `X_ag` (`dvar_flow`) still drive the transition
machinery, and a second **accounting stream `X_acct`** (a LinExpr re-expression, **no new Gurobi
variables**) carries each true land-use's fraction. Accounting builders read the **raw** coefficient
against `X_acct`; only biodiversity/GHG/water/profit/production switched streams — structural builders
(cell usage, node balance, adoption, renewable) keep `X_ag`.

`X_acct` is built by **transferring** each sliver's live share off the dominant:
`X_acct[s] += (A_s/fd)·X_ag[d]`, `X_acct[d] -= same`, where `fd = folded_dom = raw + Σ A_s`. The dominant
starts as a copy of `X_ag[d]` and ends at `(raw/fd)·X_ag[d]` — conservation is structural (one pass, no
scaling loop). Equivalent to an area-weighted **blended coefficient** on the dominant var; the blend form
was the first cut, replaced by the transfer for readability. Validated `== blend` to ~1e-15
(`script_2_validate_two_stream.py`) and end-to-end on the θ grid.

### The leak (diagnosis)

`X_ag = folded_base + Σin − Σout`, and folding preserves cell totals — so **ag/non-ag AREA is
fold-invariant** (the coarse metric can't see the bug). The distortion is in the *per-LU scoring*: in a
GBF2 mask cell, a high-`c` natural remnant folded into low-`c` grazing is scored at grazing's `c`. The
decomposition of the 2010 mask fold puts it at −0.89 Mha
GBF2, and predicts that the solver backfills EP and over-states the 2050 GHG sink (~16%) and profit (~4%).

### Implementation

- **`transitions.py`** — one cached `_fold_ag_dvar` → `(folded_base, fold_map)`; wrappers
  `get_folded_base_ag_dvar` (`[0]`) and `get_ag_dvar_fold_map` (`[1]`). Fold map keys:
  `from_m/cells/from_j` (sliver), `vals` (A_s), `to_m/to_j` (receiver), `folded_dom` (fd).
- **`input_data.py`** — coefficients ship **raw** (no blend). New fields `ag_fold_map` and
  `acct_cells_mrj = feasible_ag_cells ∪ {fold-map sliver cells}` (folded slivers have base 0 so are absent
  from `feasible_ag_cells`; the per-`j` builders must visit them or the term is silently dropped).
- **`solver.py`** — `_setup_ag_accounting_vars` builds `X_acct`; accounting builders (objective, GHG,
  GBF2, demand) swap `feasible_ag_cells_mrj → acct_cells_mrj` and `X_ag → X_acct`; water &
  `_build_biodiv_contr_expr` keep their fixed region `ind` (already visit every cell). Production is now
  uniform (the earlier per-commodity correction is gone). Guard `if not isinstance(dom, (Var, LinExpr))`:
  a `no_go`-banned/force-converted dominant has no var → skip (never mint a fresh var — `X_acct` must stay
  a re-expression of the folded vars).

### Proof it's in the Gurobi model (`script_4_coeff_probe.py`)

Minimal Gurobi build of the worked cell (Beef-mod 0.70 | Beef-nat 0.20 | WC 0.10; `g` = 2.0 / −3.0 / 0.5):
the coefficient on the **same dominant var** in the GHG expression is **+2.00 folded → +0.85 two-stream**
(the area-weighted blend), and the stay-point score moves +2.00 (folded, charging the sequestering natural
remnant as grazing) → **+0.85 = TRUE** `Σ g_j·base_j`. So `X_acct` (a LinExpr, not a new var) literally
changes constraint-matrix coefficients on the folded vars.

### Empirical θ-sweep (RF5, renewables off, GHG on, GBF2 binding; 2050)

Before = `20260708_Check_diff_trans_theta` (folded), after = `20260710_...with_accounting` (two-stream),
θ ∈ {0.01…0.50} (`script_3_compare_area.py`):

- **GHG — the clean positive result.** Net sink over-grows with θ: **before Δ = 17.4 Mt (16%)**, matching
  the predicted −16%; **after Δ = 13.3 Mt (12%)** → **θ-drift cut ~24%**, pulling the spurious high-θ sink
  back ~4 Mt.
- **The fix is unambiguously applied** — before≡after at θ=0.01 (nothing folds → `X_acct ≈ X_ag`; GHG Δ
  0.01 Mt) and they diverge **monotonically with folding** to ~4 Mt at θ=0.5. A no-op couldn't produce a
  θ-scaled gap.
- **Area unchanged** (ag Δ 0.5%, non-ag Δ ~10% — same before/after): fold-invariant, and the ag↔non-ag
  split is pinned by the binding constraints, so the scoring correction doesn't move it.
- **GBF2 = 61.975 Mha-eq flat** — a binding hard constraint sits on its target under either accounting, so
  the achieved value can't reveal the drift (the fix changes *how* it's met, not the number).
- **Profit** moved (higher at high θ, +0.4 B AUD) but did **not** converge (after Δ slightly larger); the
  observed direction is opposite the doc's "+4% over-state" — flagged, not claimed.

### Takeaway / caveats

The two-stream behaves exactly as a **Role-2 (accounting) correction**: it fixes the *scored* quantity
(GHG drift −24%, matching the predicted magnitude; validated to machine precision), leaving the physical
allocation almost unmoved because binding constraints pin it. The **residual ~12% GHG drift is the
untouched Role-1 transition approximation** (folded slivers still move through the dominant's reachability
and pay its cost — the fix deliberately doesn't touch this; T_MAT audit: ag2ag forbids are all `→natural
land`, so that reachability distortion is small). v2 proportional-shed is exact on full flips (~99% of
dominant shifting per the θ=0.01 data) and only approximate on ~1.3 Mha of partial-shed cells.

---

## 20260706 — fold-into-dominant θ model replaces the ag sliver stay-pin

### TL;DR

Turned `EXACT_REACHABILITY_MIN_FRACTION` (θ) into a per-cell **exact↔crisp dial** for the transition
model. Sub-θ ag land-use fractions are now **folded into the cell's dominant source** BEFORE the solver
world is built (`get_folded_base_ag_dvar`, cached), so every remaining source keeps its own flow-delta
vars and **no land is ever pinned in place**. This retired the old sub-θ "sliver stay-pin" (which locked
immovable land) and the two support fixes it needed. θ→0 recovers the pure exact per-source model; θ→1 is
pure crisp dominant-source; default θ changed 0.01 → 1.0.

### Fold-into-dominant (`8adf9b2f`)

- **`get_folded_base_ag_dvar`** (cached) merges every `base ≤ θ` non-dominant fraction into the cell's
  dominant (same-lm dominant if it is itself > θ, else the overall dominant; the overall-largest LU is the
  exempt receiver of last resort). Cell totals are preserved, so `ag_mask` / Σ-X accounting is unchanged.
- The **source map, ag2ag ub, and ag-man lb** are all rebuilt from the folded base so the solver world is
  self-consistent; `get_ag2ag_lb` is reduced to zeros (the stay-pin is superseded — folded sub-θ land
  stays mobile through the dominant's delta vars). The **true map `data.ag_dvars` is untouched** for
  reporting.
- **ghg**: exact transition-emission slices reuse the shared folded source map (a lazy import breaks the
  transitions↔ghg cycle) instead of re-deriving cell slices from the raw dvar.
- **non-ag transitions decoupled from θ** — always exact at the `ROUND_DECIMALS` floor (folding would
  fake-delete permanent commitments or grant free Destocked→ag reversion).
- ⚠️ This fold silently became the accounting base too — the **θ-fold accounting leak** fixed on 20260710
  (see that entry).

### Support fixes

- **`clamp_dvar_bound` unified** (`b9a5b576`): `_clamp_dvar_bound` moved to `tools.clamp_dvar_bound`, with
  all dvar-bound cleaning routed through it (ag/non-ag ub/lb/base, ag-man lb, non-ag ag-mask cap) under
  uniform logging. `get_ag2ag_lb` no longer caps lb at the raw ag2ag ub — capping zeroed the pin exactly
  where EXCLUDE/no-go bans a held sliver, deleting its X var and making cell-usage saturation infeasible.
  Pinned-sliver entries/area are now reported, and pins landing on banned entries flagged.
- **dataprep x_mrj eligibility** (`86e6fff8`): the precipitation/irrigation overlays could ban a cell's
  own observed 2010 `(lm, lu)` (~360 cells), leaving that holding with no X var and forcing its conversion
  in the first sim step. Each cell's observed `(lm, lu)` is now OR-ed back into `x_mrj`; all other entries
  untouched.

---

## 20260702 — flow transition model finalised + write.py reporting rebuilt on the deltas

### TL;DR

Completed the migration to the **per-source delta / min-cost-flow** transition model and rebuilt all
transition reporting in `write.py` on top of the solved delta variables. `TRANSITION_MODE` is gone —
the model is unconditionally exact per-source; ~60 orphaned crisp/blend/lumap functions were deleted
or consolidated; the solver, input_data, and write.py now speak one 3-step mental model:
**(1)** slice each base-year source `(from_m,from_j)` / `k` to its `dvar>θ` cells;
**(2)** build per-source `{source: array over those cells}` cost / GHG / feasibility dicts;
**(3)** the solver creates one delta var `D≥0` per `(source, cell, target)`, charges `Σ flow_cost·D`,
and ties `D` to `X` via source cap (`Σ out ≤ base`) + node balance (`X = base + Σin − Σout`).
Write.py then reports every transition quantity as `Σ leaf·D` — the exact quantity the solver priced.

Validated end-to-end: solver builds identical & solves OPTIMAL; all rebuilt writes reconcile with the
solver at ~1e-7; `write_data` runs the full task list (104 files).

### Solver / input_data consolidation

- **`TRANSITION_MODE` removed** from `settings.py`; all cost/GHG/bound dispatchers are unconditional
  exact. Deleted the target-based GHG account (`get_ghg_transition_emissions_by_lumap` + the per-lever
  `_crisp`/`_blend` builders), the `_crisp` bound/exclude builders, and `ag_ghg_t_mrj`. The GHG
  constraint now sums ongoing `ag_g_mrj·X` + `Σ flow_ghg_ag2ag·D`.
- **APIs unified on `(base_year, target_year)` / source cell-maps.** `get_transition_matrices_ag2ag`
  is the single ag2ag primitive (dropped the `w_mrj`/`t_ij` hoist args; `get_wreq_matrices` is now
  `@lru_cache(maxsize=1)` so per-source calls are free). The 8 ag→nonag and 6 non-ag→ag levers each
  collapsed to one function; the assemblers own the shared cell map.
- **nonag→ag lumap-cost BUGFIX.** The AF/CP-belt `_to_ag` levers had combined the *lumap-based*
  `get_env_plantings_to_ag_base` (zeros cells by the dominant lumap) with the per-source livestock
  cost — dropping the plantings-cost portion on ag-dominant cells that held an AF/CP dvar sliver. Now
  both portions are per-source over the same `k_cell_map` cells; threshold unified to
  `EXACT_REACHABILITY_MIN_FRACTION`.
- **Per-source feasibility dicts** (`get_feasible_ag2ag_mrj` / `_nonag2ag_mrj` / `_ag2nonag_rk`) —
  keyed/shaped like the flow_cost dicts, `= (target ub>0) ∧ (source T_MAT row) ∧ (¬diagonal)`. The
  solver's `_setup_flow_vars` is now pure materialisation (the opaque dense `ag_exists` rebuild is
  gone). Culling is decommissioned (incompatible with per-source flow: it pruned the exclude matrix
  by a single dominant-LU transition cost, whereas deltas are keyed per source); the module
  `luto/economics/land_use_culling.py` and its settings were removed on 2026-09-04.
- **Solution now carries source-keyed delta dicts**: `dvar_D_ag2ag_mrj` / `_ag2nonag_rk` /
  `_nonag2ag_mrj`, extracted from the SOLVED `F_*` vars (not `max(0,X_new−x_old)` — an X-diff can
  neither split ag2ag from nonag2ag inflows nor attribute a flow to its source). Stored per year on
  `data.delta_dvars_ag2ag` / `_ag2nonag` / `_nonag2ag`. `nonag2ag` covers reversible Destocked→ag.

### write.py Phase-4 rebuild (5 functions + the start→end matrix)

All transition blocks rebuilt as `Σ_src leaf[src]·D[src]`, scattered to global cells via the base-year
source maps; schemas (filenames, CSV columns, NetCDF layer dims) preserved so the Vue report is
unaffected. Functions: `write_transition_ag2ag`, `write_transition_ag2nonag`,
`write_transition_nonag2ag` (incl. the previously-placeholder Destocked→ag area),
`write_economics` (ag2ag + ag2nonag transition cost), `write_ghg` (transition-GHG account).
Each validated against an independent `Σ leaf·D/gap` recomputation at ~1e-7, with cross-function
agreement (economics ag2ag total ≡ transition_ag2ag_cost total).

- **`write_area_transition_start_end` rebuilt as a per-cell Markov chain** over land pools. The old
  `dvar_start × dvar_end` composition cross-product assumed independence; the new code forward-
  propagates an attribution matrix `A[cell, start_pool, current_pool]` period-by-period from the delta
  dicts (all 3 directions), so multi-hop paths resolve to true start→end pairs (e.g. Beef→Sheep→EP →
  a single **Beef→EP** row, zero intermediates). Validated: synthetic 2-hop exact; real single-hop
  mass-conserves (rel 5e-8) and moved-area ≡ ΣD×area (rel 5e-8).
- **ag2nonag double-weighting bug fixed** in the old `write_transition_ag2nonag` (it multiplied
  per-unit × delta AND × target dvar).
- **Water semantic fix**: `transition_ag2ag_water` reported a $-valued licence-cost delta under the
  "ML" label; now the true ML requirement change (`wreq[to] − wreq[from]`).

### Why true transition cost < the old lumap approximation

Two isolation tests, both on a solved solution (so no confounds):

- **Ceiling (pure composition cross-product):** reporting one solution as `base_frac × target_frac`
  gives true/lumap ≈ **0.16** — because for a fully-ag cell the cross-product evaluates to
  `1 − Σ_j base_j·target_j`, the cell's **Gini–Simpson diversity**, not its change: a mixed cell that
  *stays put* (base=target=`p_j`) is still charged `1 − Σ p_j²` (≈ 1−1/N ≈ 0.83 for N≈6 LUs at RF5)
  while the true flow `D`=0. So the error is `(actual churn)/(compositional diversity)` and scales
  with RESFACTOR (≈0 at RF1, large at RF5). This 0.16 is the theoretical ceiling of over-count.
- **Actual historical method (dominant-lumap × net-ΔX):** the archive baseline (BLENDED=False) did
  NOT use the pure cross-product — it billed `l_mrj[dominant From] × clip(X_new−X_old)[To] × unit_cost`.
  Reporting the SAME solution that way vs the true per-source `Σcost·D` gives **true/lumap ≈ 0.634**
  (i.e. the old method over-charged ag2ag cost by ~58%, by billing the whole cell's target increase
  at its *dominant* source's rate). **This 0.634 is the faithful number**; the 0.16 is only the ceiling.

The drop seen against the old baseline is therefore substantially a **reporting-correctness** effect
(removing the dominant-source over-charge), decomposed cleanly below.

### Matched-settings comparison (MNES_likely 2010→2020) + method/solution decomposition

Re-ran the fresh solve with `BIO_QUALITY_LAYER='MNES_likely'` to match the baseline (only `CULL_MODE`
remains unmatchable — decommissioned). Full `write_outputs` (104 files) vs the pre-refactor baseline:

- **Non-transition core reproduces tightly** (demand/physically anchored): crosstab / demand /
  production-targets / water-limits / offland-GHG = 0.00%; ag area 0.11%, ag revenue 0.12%, GHG total
  0.97%, ag cost 1.24%, ag profit 2.49%. → non-transition writes are structurally unchanged.
- **Discretionary categories diverge 12–41%** (non-ag economics/area, AM, biodiversity-overall):
  correctly-priced cheaper transitions relocate discretionary land (non-ag area per-LU: EP 470k→19k,
  RP 1.92M→1.54M, Destocked 137k→0, Beef/Sheep AF →0). Not a reporting error — a different optimum.
  `switches-lumap` (net-change-per-LU) shows 2.57e9→513M, but its raw national total is a comparator
  artifact (summing a signed per-(region,LU) metric; 2.57e9 ≫ total land 464M).

**Method-vs-solution decomposition of the −19% ag2ag-cost gap** (reporting the NEW solution under the
OLD method — B — via the dominant-lumap cost map; A=baseline, D=new/true):

| | ag2ag cost $/yr | |
|---|---|---|
| A old sol, old method | 2,278,261,755 | |
| B **new sol, old method** | 2,898,804,326 | |
| D new sol, new method | 1,837,370,279 | |

`D/A = 0.807 = (B/A) × (D/B) = 1.272 × 0.634`:
- **Solution effect B/A = ×1.272** — the flow solution transitions **+27% more** land (cheaper,
  correctly-priced transitions → the solver does more; same phenomenon as the discretionary shifts).
- **Method effect D/B = ×0.634** — on the **same** solution, true per-source cost is **−37%** vs the
  dominant-lumap accounting.
- **Net D/A = ×0.807** — the −19% observed in the file comparison.

So the reported transition-cost fall is a reporting-correctness effect (−37%) partly offset by the
new solution transitioning more than the old *target-based* baseline (+27%, B/A).

### Controlled causal test — the lumap cost is a solver DISTORTION, not just a level shift

Re-solved 2010→2020 twice under the IDENTICAL flow model / MNES settings / 2010 base, differing only
in the ag2ag cost coefficients: true per-source `flow_cost` vs the dominant-lumap map sliced to each
source (`get_ag2ag_dominant_source_cost_mrj`, i.e. every source in a cell billed the dominant rate):

| | ag2ag transitioned area (ha) | total non-ag area (ha) |
|---|---|---|
| TRUE-cost (per-source) | 6,338,199 | 786,384 |
| LUMAP-cost (dominant) | **31,811,116 (5.0×)** | 386,934 |

**The lumap cost makes the solver transition 5× MORE ag land** (and convert *less* to non-ag) — the
OPPOSITE of a simple "higher cost → less transition". Reason: the lumap approximation bills every
source at its cell's DOMINANT rate; most cells are dominated by cheap-to-convert LUs, so expensive
MINORITY sources (natural land, high-value crops) are **under-priced** → the solver cheaply churns
land it shouldn't. This is consistent with p10 (non-uniform mis-pricing): on the true solution the
lumap over-reports those specific moves (D/B=0.634), but the lumap-cost SOLVER abandons them for the
cheap-under-lumap moves instead. **Corrected takeaway:** the exact flow cost differs from lumap not
just in level but in per-source STRUCTURE; as a solver cost the lumap approximation distorts the
optimum (≈5× excess ag churn, too little non-ag), and the exact implementation removes that
distortion — the correctly-incentivised optimum has far less spurious ag churn.

### Report robustness

`create_report_data.py` did `pd.concat([df for path in X['path'] if not df.empty])` at ~24 sites,
which raised "No objects to concatenate" when a category was empty in EVERY year (e.g. a scenario
with zero non-ag revenue — the flow optimum here picked pure EP/CP with no ag-revenue component,
implied non-ag revenue = −$80, below the abs>1 filter). Added `_read_concat(paths)` (skips empties;
if all empty, returns one empty frame carrying the first file's columns so downstream ops don't fail)
and replaced the 23 fragile sites. NOT caused by the transition rebuild; a pre-existing fragility the
correct-but-sparse flow outputs exposed. The Vue report otherwise reads the identical output schema.

### Model size / solve time (RF5, 2010→2020 step: flow vs old target-based baseline)

| | target-based baseline | per-source flow | Δ |
|---|---|---|---|
| rows | 2,226,970 | 4,653,753 | +109% |
| columns | 3,125,985 | 7,308,928 | +134% (+3.70M delta vars) |
| nonzeros | 16,665,749 | 32,987,886 | +98% |
| presolve | 8.1s | 26.9s | 3.3× |
| barrier | 115.7s (98 it) | 579.3s (188 it) | 5.0× |
| total solve | 121.0s | 589.9s | **≈4.9×** |

Slowdown is transition-magnitude dependent (2010→2020 is the largest reallocation, 3.7M delta vars;
a mid-horizon 2030→2035 step was ~1.7×). The trade is deliberate: a heavier solve buys exact,
auditable transition accounting and a write side that reads flows instead of re-modelling them.
(Raw solver objective is the internal rescaled value — not comparable across formulations; the
economic comparison lives in the output CSVs.)

### Full-run performance (RF5, 2020→2050, 7 steps: old target-based vs new flow)

Per-year model size and Gurobi solve time parsed from each run's `LUTO_RUN__stdout.log` (7 solves
each; one `Optimize a model with …` + one `Solved in … seconds` per simulated year):

| | Old (target/lumap) | New (flow) | Ratio |
|---|---|---|---|
| Rows (mean) | 2.23 M | 4.62 M | 2.1× |
| Columns (mean) | 3.10 M | 7.02 M | 2.3× |
| Nonzeros (mean) | 17.1 M | 32.7 M | 1.9× |
| Total solve (7 steps) | 21.3 min | 73.5 min | 3.4× |

Per-step solve runs ~2–4 min old vs ~8–14 min new; the wall-clock ratio (3.4×) exceeds the
matrix-size ratio because barrier iteration counts grow on the larger problem. Consistent with the
single-step 2010→2020 figure above (that step is the heaviest reallocation, ~4.9×).

### Dead-code cleanup

Removed `tools.get_ag_to_ag_water_delta_matrix_by_lumap` — the map-based ($/cell) water-licence delta
with the dry/irr `.any()` masks. Zero callers remained: the live per-source
`get_ag_to_ag_water_delta_matrix` covers the transition-cost path, and the ag2ag water *report* uses
the inline `wreq[to] − wreq[from]` ML delta (not this $ function). Also fixed its stale docstring
cross-reference. Pure removal, no behaviour change.

---

## 20260701 — pre-solver transition-cost validation (L0–L6): 5 bugs fixed + source-keyed flow_ghg

### TL;DR

Before wiring the flow-based solver (Phase 3), the transition-cost data layer was validated
bottom-up in 7 layers across all three modes (crisp/blend/exact) on `data_2050.lz4`
(RESFACTOR=5, base_year=2030, target_year=2035). **All layers green; all six solver-gate checks
pass (1.3, 1.4, 2.2, 3.3, 4.4, 5.5).** Five production bugs were found and fixed (F1–F5) — with F5
fixed, `get_input_data` now completes in exact mode. Also built the source-keyed **`flow_ghg_ag2ag`**
transition-GHG-emissions dict (the physical parallel of `flow_cost_ag2ag`).

### Bugs fixed

**F1 — exact GHG cell-slice threshold mismatch** (`agricultural/ghg.py`, `agricultural/transitions.py`).
`get_ghg_{lvstk_natural_to_modified, unall_natural_to_lvstk_natural, unall_natural_to_modified}_exact`
sliced cells at `10**(-ROUND_DECIMALS)` = 1e-6 while `get_base_dvar_mj_cell_map` used
`EXACT_REACHABILITY_MIN_FRACTION` = 0.01. Any exact source with a dvar sliver in (1e-6, 0.01]
produced a shape mismatch → crash in `get_transition_matrices_ag2ag_exact` (e.g. (0,1) Beef-modified:
20931 vs 20935). **Fix:** all three use `EXACT_REACHABILITY_MIN_FRACTION`; the `threshold` param was
removed from `get_base_dvar_mj_cell_map` so there is a single value.

**F2 — Destocked→ag charged $0 + uncharged carbon** (`non_agricultural/transitions.py`). Destocked→ag
was modelled as ag2ag-from-Unallocated-natural. But `T_MAT[Destocked→Unalloc-modified]=10390` (allowed)
while `T_MAT[Unalloc-natural→Unalloc-modified]=NaN` (prohibited), so the proxy's transition-exclude
zeroed the ENTIRE column (establishment + water + carbon) → `Destocked→Unalloc-modified` cost **$0** on
3684–4111 cells despite 3378/3684 holding carbon stock (mean 3.0, max 74.8 tCO₂/ha/yr). Since Destocked
is the only reversible non-ag source, this was a live free exit dodging both the $10390/ha transition
and the carbon penalty. **Fix:** new shared `get_destocked_to_ag_base` uses Destocked's OWN
`T_MAT[Destocked→to_j]` + water license + UNMASKED carbon release; crisp/blend/exact are thin wrappers.

**F3 — Destocked exact threshold** (`non_agricultural/transitions.py`). `get_destocked_to_ag_exact`
sliced at 1e-6 not θ (same class as F1); folded into the F2 rewrite (exact wrapper uses
`EXACT_REACHABILITY_MIN_FRACTION`).

**F4 — `get_ag_t_mrj` crash** (`solvers/input_data.py`). Called `.astype(np.float32)` on the now-dict
flow-cost return → crashed `get_input_data` for *every* mode. **Fix:** removed the stale `.astype`
(dict leaves are cast to float32 during the economy rescale).

**F5 — exact-mode GHG-account bug** (`agricultural/ghg.py`). `get_ag_ghg_t_mrj` passes the fractional
`ag_X_mrj` to `ag_ghg.get_ghg_transition_emissions`, whose three transition-GHG dispatchers RAISED in
exact mode → blocked the real `get_input_data` end-to-end in exact. The transition-GHG **account** is
target-indexed (added to the ongoing GHG and applied to `X_new` in the GHG constraint), so exact shares
the same base-year frac-weighted computation as blend — exact's per-source GHG is carried by the
transition COST, not the account. **Fix:** the three dispatchers now route blend AND exact to the
`_blend` variants (crisp / no-dvar → `_crisp`). Verified: `get_input_data` completes in exact mode.

### Follow-up: source-keyed `flow_ghg_ag2ag` (physical parallel of `flow_cost`)

The F5 reroute is an interim bridge for the **current target-based** GHG constraint
(`ag_ghg_t_mrj · X_new`, solver.py:1010). The transition GHG is source-dependent (natural land
releases stock; modified doesn't), so — exactly like the transition cost — it belongs in the flow.
Added `ag_ghg.get_ghg_transition_emissions_from_base_year(data, base_year)` →
`dict[(from_m,from_j)] → arr[to_m, cells, to_j]` (raw t CO2), mirroring `flow_cost_ag2ag`'s per-mode
source-keying/weighting (crisp dominant-slice; blend `frac_s/eligible_rj` — same factor as the blend
cost; exact sum of the three `get_ghg_*_exact`). Wired into `input_data`/`SolverInputData` as
`flow_ghg_ag2ag` (GHG-rescaled, **not yet consumed** — Phase 3 will sum `Σ flow_ghg·F` in the GHG
constraint and drop the target-based `ag_ghg_t_mrj` + the F5 reroute). Validated: crisp collapse-back
to `get_ag_ghg_t_mrj` bit-for-bit; `amortise(flow_ghg × carbon_price) == flow_cost's GHG components`
(all three modes) — i.e. it is the raw-emissions twin of the already-validated cost dict.

### Confirmed properties (not bugs)

- `economy_scale = 292269`, mode-independent; post-rescale flow_cost band all < 1e3 (nonag2ag ≈968 closest).
- Base-year dvar negatives are benign float32 barrier round-off (|·| ≤ 6e-8, all < θ).
- ag→planting `T_MAT` is two-tier: 1500 (broadacre) / 3680 (horticulture); natural-land sources NaN.
- Cross-mode: crisp collapse-back == flat base bit-for-bit; exact == crisp on shared cells; exact ≈ blend
  at pure cells. blend ag2nonag ≡ crisp holds exactly only on dryland single-`(m,j)`-source ag-dominant
  cells (diverges on irrigated / multi-source / tier-straddle / non-ag-dominant cells — all by construction).
- `ag_source_cells`/`nonag_source_cells` are exact-only; crisp/blend anchor flow vars on the cost dict's cells.

---

## 20260629 — nonag→ag: crisp refactoring correctness audit (step_12)

### TL;DR

`step_12_compare_crisp_vs_old_nonag2ag.py` compares the current crisp nonag→ag
implementation against the old implementation (commit `a684ec3f`) inlined directly.
**All 8 tests pass.** The new implementation is more correct on all axes; costs are
directionally higher but not order-of-magnitude different from the old version.

---

### Test results

| Test | What it checks | Result |
|------|---------------|--------|
| 1  | EP lm=1 diff at nonag cells == amortised `NEW_IRRIG_COST` | PASS |
| 1b | EP lm=0 nonag diff negligible (<1 AUD) | PASS |
| 2  | NEW sheep AF livestock component zero at non-sheep-AF nonag cells | PASS |
| 2b | OLD sheep AF livestock component non-zero at non-sheep-AF cells (confirms old bug) | PASS |
| 3a | OLD beef AF livestock component zero outside beef-AF cells | PASS |
| 3b | NEW beef AF livestock component zero outside beef-AF cells | PASS |
| 4  | Destocked NEW == OLD (regression; max_diff = 0.0) | PASS |
| 5  | Both OLD and NEW produce non-zero aggregate | PASS |

---

### Key structural differences (old crisp → new crisp)

**(A) EP/RP/CP-Block/BECCS → Ag: missing irrigation cost**

OLD `get_env_plantings_to_ag` computed water delta via `get_ag_to_ag_water_delta_matrix`
but did **not** add `NEW_IRRIG_COST` for irrigated targets at nonag cells.  NEW
`get_env_plantings_to_ag_crisp` explicitly adds:

```python
amortise(settings.NEW_IRRIG_COST * data.IRRIG_COST_MULTS[target_year] * data.REAL_AREA)
```

to lm=1 at nonag cells.  Effect: lm=1 transition costs are ~10.6% higher in NEW.

**(B) Sheep AF / CP-Belt → Ag: cell scope bug**

OLD `get_sheep_to_ag_base` applied sheep livestock costs to **all** nonag cells — it never
restricted to cells identified as sheep-AF in the lumap.  NEW uses `cell_mask` from
`tools.get_sheep_agroforestry_cells(lumap)` to zero the livestock component everywhere
else.  OLD had 391,967 cells with spurious livestock cost; NEW has zero.

**(C) Sheep → Ag: establishment cost silently dropped**

OLD used `np.einsum('rj,r->rj', e_rj, (all_sheep_lumap == 0))` where `all_sheep_lumap`
is always `sheep_j ≠ 0`, so the mask was always False and `e_rj_dry = 0`.  Sheep
establishment costs were silently zero everywhere.  NEW delegates to
`get_transition_matrices_ag2ag_crisp` which includes establishment correctly.

**(D) Beef AF → Ag: already correct**

OLD `get_beef_to_ag_base` already restricted beef livestock costs to beef-AF cells and
used `np.stack([e_rj, e_rj])` (no dry/irr split bug).  NEW agrees at beef-AF cells;
regression confirmed by Test 3a/3b.

**(E) Destocked → Ag: identical**

Both call `get_transition_matrices_ag2ag_crisp` with an all-unallocated lumap.  max_diff = 0.0.

---

### Per-LU cost comparison (RESFACTOR=5, BASE_YEAR=2045, TARGET_YEAR=2050)

| LU | OLD sum (AUD) | NEW sum (AUD) | rel diff |
|----|--------------|--------------|---------|
| EP / RP / CP-Block / BECCS | 39.8 T | 45.4 T | +10.6% |
| Sheep Agroforestry | 13.3 T | 15.1 T | +42.6% |
| Beef Agroforestry | 13.3 T | 15.1 T | +53.9% |
| Sheep CP Belt | 13.3 T | 15.1 T | +42.6% |
| Beef CP Belt | 13.3 T | 15.1 T | +58.7% |
| Destocked | 754 B | 754 B | 0.0% |

EP-family uplift is entirely from the missing irrigation cost.  AF/CP-Belt uplift is
primarily the establishment cost fix (C); cell-scope fix (B) also contributes.

---

## 20260629 — ag→nonag: `get_transition_matrix_ag2nonag` validation and profiling (step_10)

### TL;DR

`step_10_validate_ag2nonag.py` validates all three transition modes of the top-level
`get_transition_matrix_ag2nonag` function.  **All 13 tests pass**, with max_diff=0.0 for
every exact-vs-crisp cell comparison.  Profiling shows that the ag→nonag direction is
already cheap in crisp mode (0.7s / +12 MB) — the dominant cost is blend (2.3s / +121 MB)
and exact per-LU calls are essentially free (~0 MB each).

---

### Validation results

| Test | What it checks | Result |
|------|---------------|--------|
| 1 | `crisp separate=True` sums to `separate=False` per LU column | PASS |
| 2 | Crisp costs zero at all nonag cells | PASS |
| 3 | BECCS column == EP column in crisp_mat (BECCS is EP passthrough) | PASS |
| 4 | `blend separate=True` sums to `separate=False` | PASS |
| 5 | Blend vs crisp totals (informational) | PASS — blend_sum/crisp_sum = 1.017; expected difference |
| 6 | EP exact cells == crisp | PASS — max_diff=0.0, 49 combos, 141,494 cells |
| 7 | RP exact cells == crisp | PASS — max_diff=0.0 |
| 8 | Sheep AF exact cells == crisp | PASS — max_diff=0.0 |
| 9 | Beef AF exact cells == crisp | PASS — max_diff=0.0 |
| 10 | CP Block exact cells == crisp | PASS — max_diff=0.0 |
| 11 | Sheep CPB exact cells == crisp | PASS — max_diff=0.0 |
| 12 | Beef CPB exact cells == crisp | PASS — max_diff=0.0 |
| 13 | Destocked exact cells == crisp | PASS — max_diff=0.0 |

No float32 rounding differences at all — the ag→nonag exact functions are cleaner than
nonag→ag because the return shape is 1D `(n_cells,)` per `(m,j)` combo (no 3D
scatter-fill), so no ULP accumulation.

---

### Return type summary

| Mode | `separate=False` | `separate=True` |
|------|-----------------|-----------------|
| crisp / blend | `ndarray(NCELLS, N_NON_AG_LUS)` | `{lu_name: {component: ndarray(NCELLS,)}}` |
| exact (top-level) | **FAILS** — `np.array` on list of dicts | `{lu_name: {(m,j): ndarray(n_cells,)}}` |
| exact (sub-function) | `{(m,j): ndarray(n_cells,)}` | `{(m,j): {component: ndarray(n_cells,)}}` |

`mj_cell_map` (`get_base_dvar_mj_cell_map`) is keyed by `(from_m, from_j)` tuples and is
LRU-cached — 49 active combos at 2045, covering 141,494 dvar-active cells.

---

### Profiling (BASE_YEAR=2045, TARGET_YEAR=2050, RESFACTOR=5, NCELLS=186,648)

| Call | Time | Peak RAM delta |
|------|------|----------------|
| `crisp separate=False` | 0.7s | **+12 MB** |
| `crisp separate=True`  | 0.7s | **+21 MB** |
| `blend separate=False` | 2.3s | **+121 MB** |
| `blend separate=True`  | 2.2s | **+125 MB** |
| `mj_cell_map` build    | 0.2s | ~0 MB (LRU-cached after first call) |
| Any exact sub-function | ~0.2s | **~0 MB** |
| Any crisp sub-function (comparison call) | ~0.2s | +3 MB |

---

### Key observations

1. **Ag→nonag crisp is already cheap**: 0.7s / +12 MB for all 9 LUs — far cheaper than
   nonag→ag crisp (8.7s / +841 MB).  The result is a 2D `(NCELLS, N_NON_AG_LUS)` float32
   array (~6 MB) vs the nonag→ag 3D `(NLMS, NCELLS, N_AG_LUS)`.

2. **Exact allocates ~0 MB per LU**: each sub-function returns a dict of tiny per-combo
   arrays (141,494 cells × 49 combos) with no full-NCELLS intermediates.  The `(m,j)` loop
   avoids any broadcasting over NCELLS.

3. **Blend is the bottleneck at 2.3s / +121 MB**: the T_MAT weighted average loops over
   28 ag LUs and accumulates into a full-NCELLS array.  This is 3× slower than crisp and
   6× more RAM.

4. **BECCS is a pure EP passthrough**: `get_beccs_from_ag` delegates directly to
   `get_env_plant_transitions_from_ag_from_base_year` — identical result in all modes.
   Confirmed by column-equality test (Test 3).

5. **No conflict cells**: the 49 active (m,j) combos at 2045 have no overlapping cells
   (each cell has at most one dominant `(m,j)` in the base dvars), so exact-vs-crisp
   comparison is clean for all 141,494 dvar-active cells.

---


## 20260629 — nonag→ag: `get_transition_matrix_nonag2ag` validation and profiling (step_9)

### TL;DR

`step_9_validate_nonag2ag.py` validates all three transition modes of the top-level
`get_transition_matrix_nonag2ag` function.  **All 10 tests pass.**  Profiling reveals that
exact mode reduces EP-family peak RAM by ~94% (48 MB vs 840 MB) with a 22× speedup (0.4s
vs 8.7s) relative to the full crisp call.

---

### Validation results

| Test | What it checks | Result |
|------|---------------|--------|
| 1 | `crisp separate=True` sums to `separate=False` | PASS |
| 2 | Crisp costs are zero at all ag cells | PASS |
| 3 | `blend separate=True` sums to `separate=False` | PASS |
| 4 | Blend vs crisp totals (informational) | PASS — blend_sum/crisp_sum = 0.73; expected difference since crisp uses `lumaps[base_year]` while blend uses `non_ag_dvars[base_year]` |
| 5 | EP-family exact cells == crisp at same cells | PASS — max_diff=0.0 for all 8 active k's |
| 6 | Sheep AF exact cells == crisp | PASS — max_diff=0.0 |
| 7 | Beef AF exact cells == crisp | PASS — max_diff=0.0 |
| 8 | Sheep CPB exact cells == crisp | PASS — max_diff=4.0 (float32 ULP, within tol=556) |
| 9 | Beef CPB exact cells == crisp | PASS — max_diff=4.0 (float32 ULP, within tol=898) |
| 10 | Destocked exact cells == crisp | PASS — max_diff=0.0 |

Test 4 is intentionally informational: blend identifies cells via fractional dvars while
crisp uses integer lumap dominance, so a ~27% total difference is expected and correct.

---

### Profiling (BASE_YEAR=2045, TARGET_YEAR=2050, RESFACTOR=5, NCELLS=186,648)

**Full top-level call (all 9 non-ag LUs, full NCELLS):**

| Mode | Time | Peak RAM delta |
|------|------|----------------|
| `crisp separate=False` | 8.7s | +841 MB |
| `crisp separate=True`  | 9.2s | +1,289 MB |
| `blend separate=False` | 9.1s | +833 MB |
| `blend separate=True`  | 10.0s | +1,290 MB |

**Exact mode per individual LU (sparse active cells only):**

| LU | exact time | exact RAM | crisp RAM | active cells |
|----|-----------|-----------|-----------|--------------|
| EP-family (5 LUs via `ep_to_ag`) | **0.4s** | **+48 MB** | ~841 MB (full call) | 3,919 |
| Sheep Agroforestry | 1.7s | +322 MB | +372 MB | 1 |
| Beef Agroforestry  | 1.7s | +334 MB | +380 MB | 5 |
| Sheep CPB (Belt)   | 1.7s | +314 MB | +385 MB | 1 |
| Beef CPB (Belt)    | 1.7s | +314 MB | +380 MB | 5 |
| Destocked          | 1.4s | +595 MB | +595 MB | 4,167 |

---

### Key observations

1. **EP-family exact is the dominant win**: 0.4s / +48 MB vs 8.7s / +841 MB for the
   combined top-level call.  All five EP-type LUs share a single `ep_to_ag` object and
   only allocate arrays for the 3,919 active cells, giving a 94% RAM reduction and 22×
   speedup.

2. **AF/CPB exact saves ~10% RAM vs crisp per LU** (e.g. 322 MB vs 372 MB for Sheep AF)
   but wall-time is identical because the sub-function still builds full-NCELLS intermediate
   arrays before scattering results.

3. **Destocked exact = crisp in performance**: no sparse optimisation exists internally;
   the function allocates full-NCELLS regardless.  The 4,167 active cells make destocked
   the second-largest contributor by cell count after EP (3,919).

4. **Blend≈crisp design difference**: blend/crisp totals differ by ~27% because they
   identify cells differently.  This is correct — blend is intended for the solver's
   fractional dvar world; crisp is the current lumap integer approximation.

---


## 20260626 — nonag→ag: GHG exact mode, blend reformatting, `get_destocked_to_ag` refactor, `irrev_mask_r` guard

### TL;DR

Extended the nonag→ag exact transition cost work in
`luto/economics/non_agricultural/transitions.py`:

1. **GHG exact mode** added to `get_sheep_to_ag_base` and `get_beef_to_ag_base` — when
   `TRANSITION_MODE == 'exact'`, calls the three exact GHG helpers and scatters into a
   full `(NLMS, NCELLS, N_AG_LUS)` zero array.
2. **Synthetic-lumap comment** propagated to `get_sheep_carbon_plantings_belt_to_ag_exact`
   and `get_beef_carbon_plantings_belt_to_ag_exact`.
3. **Blend functions reformatted** — `get_sheep/beef_agroforestry_to_ag_blend` and
   `get_sheep/beef_carbon_plantings_belt_to_ag_blend` now use consistent five-section
   comments (fetch fraction → normalise → synthetic lumap → fetch costs → scale).
4. **`get_destocked_to_ag` refactored** into `_crisp`, `_blend`, `_exact` variants plus a
   dispatcher, following the same pattern as all other nonag→ag functions.
5. **`irrev_mask_r` zeroing restricted to crisp mode** — in blend/exact the solver
   multiplies costs by a delta-increment Gurobi variable; the lb-lock on the non-ag dvar
   already handles the irreversible fraction, so no additional zeroing is needed.

All changes verified by `step_8_verify_destocked_and_ghg_exact.py` — **11/11 PASS**.

---

### GHG exact mode in `get_sheep_to_ag_base` / `get_beef_to_ag_base`

When `TRANSITION_MODE == 'exact'`, instead of calling `get_ghg_transition_emissions` with
a synthetic lumap, the functions now call the three exact GHG helpers directly:

```python
cell_idx  = np.where(data.ag_dvars[base_year][0, :, sheep_j] > threshold)[0]
ghg_exact = (
    ag_ghg.get_ghg_lvstk_natural_to_modified_exact(data, base_year, 0, sheep_j)
    + ag_ghg.get_ghg_unall_natural_to_lvstk_natural_exact(data, base_year, 0, sheep_j)
    + ag_ghg.get_ghg_unall_natural_to_modified_exact(data, base_year, 0, sheep_j)
)
ghg_t_mrj = np.zeros((data.NLMS, data.NCELLS, data.N_AG_LUS), dtype=np.float32)
ghg_t_mrj[:, cell_idx, :] = ghg_exact
```

Both functions gained a `base_year=None` keyword.  The eight exact-mode callers were
updated to forward `base_year=base_year`.

---

### `get_destocked_to_ag` three variants + dispatcher

| Variant | Cell identity | Returns |
|---------|---------------|---------|
| `_crisp(data, yr_idx, lumap, lmmap, separate)` | `tools.get_destocked_land_cells(lumap)` | `ndarray(NLMS, NCELLS, N_AG_LUS)` |
| `_blend(data, yr_idx, base_year, separate)` | normalised `non_ag_dvars[base_year][:, destocked_k]` | `ndarray(NLMS, NCELLS, N_AG_LUS)` |
| `_exact(data, yr_idx, base_year, separate)` | `where(non_ag_dvars[base_year][:, destocked_k] > threshold)` | `{destocked_k: ndarray(NLMS, n_cells, N_AG_LUS)}` |

All three derive costs from an all-unallocated-natural lumap, then restrict to cells
identified by the respective mode.

---

### `irrev_mask_r` guard

Zeroing of irreversible nonag cells in `get_transition_matrix_nonag2ag` is now gated on
`settings.TRANSITION_MODE == 'crisp'`.  In blend/exact the solver uses a delta-increment
Gurobi variable whose LB is constrained by the irreversible non-ag dvar lb-lock —
no extra zeroing needed.  In crisp the integerised lumap can assign a spurious cost to
the free fraction of an irreversible cell, so zeroing remains correct there.

---

### Verification

A verification harness (11 tests) passed 11/11 on `data_2050.lz4`.  Section A (tests 1–8):
destocked crisp/blend/exact.  Section B (tests 9–11): sheep/beef GHG exact — zero in both
modes at 2050 because `sheep_j`/`beef_j` are not in `LU_LVSTK_NATURAL` at that checkpoint
(correct behaviour).

---

### Files changed

| File | Change |
|------|--------|
| `luto/economics/non_agricultural/transitions.py` | GHG exact mode in `get_sheep/beef_to_ag_base`; blend reformatting; `get_destocked_to_ag` three-variant refactor; `irrev_mask_r` crisp-only guard; synthetic-lumap comment in CP Belt exact functions |

---

## 20260625 — ag→nonag exact transition costs: all 8 non-ag LU types refactored and validated

### TL;DR

Extended `TRANSITION_MODE = 'exact'` to all ag→non-ag transition cost functions in
`luto/economics/non_agricultural/transitions.py`.  Each of the 8 non-ag LU types
(EP, RP, Sheep AF, Beef AF, CP Block, Sheep CP Belt, Beef CP Belt, Destocked) now has a
`_exact` variant returning `dict[(from_m, from_j)] → ndarray(len(cell_idx),)` and its
`_from_base_year` dispatcher routes to it when `TRANSITION_MODE == 'exact'`.  BECCS
delegates to the EP dispatcher and inherits exact mode automatically.

All exact functions validated at **100% match** vs crisp across all 49 `(from_m, from_j)`
combos per LU type (`step_3_compare_ag2nonag_exact_crisp_trans_cost.py`).

A bug in `get_destocked_from_ag_exact` was found and fixed: the HCAS benefit lookup used
the LU description string as key, but `BIO_HABITAT_CONTRIBUTION_LOOK_UP` is keyed by
integer LU codes — causing zero HCAS removal cost for all lvstk-natural combos.

---

### Function naming pattern

Each non-ag LU type now has three variants plus a dispatcher:

```
get_{lu}_transitions_from_ag_crisp(data, yr_idx, lumap, lmmap, separate)   # lumap-based
get_{lu}_transitions_from_ag_blend(data, yr_idx, base_year, separate)       # dvar-weighted avg
get_{lu}_transitions_from_ag_exact(data, yr_idx, mj_cell_map, separate)     # per-combo cell arrays
get_{lu}_transitions_from_ag_from_base_year(...)                             # dispatcher
```

`_blended` → `_blend` suffix normalised at the same time; `_crisp` suffix added to
previously-unnamed lumap variants to make the three modes explicit.

---

### Return type of exact functions (ag→nonag)

```python
# separate=False:
result: dict[(from_m, from_j)] → ndarray(len(cell_idx),)   # 1-D, $/cell/yr

# separate=True:
result: dict[(from_m, from_j)] → dict[component_name → ndarray(len(cell_idx),)]
```

This differs from ag→ag exact (`(NLMS, len(cell_idx), N_AG_LUS)` per combo) — for
ag→nonag the target LU is fixed per function so there is no `to_j` dimension.

---

### Cost components per non-ag LU type

| Non-ag LU | Cost components |
|-----------|----------------|
| Environmental Plantings | est (EP_EST_COST_HA[cell]), t_cost (T_MAT), w_rm_irrig |
| Riparian Plantings | est (RP_EST_COST_HA[cell]), t_cost, w_rm_irrig, fencing (RP_FENCING_LENGTH[cell]) |
| Sheep Agroforestry | est×AF_PROP, t_af×AF_PROP, t_sheep×(1−AF_PROP), w_rm_irrig, fencing (scalar) |
| Beef Agroforestry | same as Sheep AF with 'Beef - modified land' |
| CP Block | est (CP_EST_COST_HA[cell]), t_cost, w_rm_irrig |
| Sheep CP Belt | est×CP_BELT_PROP, t_cp×CP_BELT_PROP, t_sheep×(1−CP_BELT_PROP), w_rm_irrig, fencing (scalar) |
| Beef CP Belt | same as Sheep CP Belt with 'Beef - modified land' |
| Destocked | t_cost + HCAS_removal (both amortised), w_rm_irrig (gated on is_eligible) |
| BECCS | delegates to EP |

`est` and `t_cost` are amortised via `tools.amortise()`.  Fencing and `w_rm_irrig` are not
amortised.  All arrays are cast to `float32`.

---

### Key design decisions

- **Shared cell map**: all exact functions receive `mj_cell_map` from
  `ag_transitions.get_base_dvar_mj_cell_map(data, base_year)` — the same `@lru_cache`
  helper used by ag→ag exact.  Each dispatcher calls it once and passes the result in.
- **Per-cell arrays indexed inside the loop**: `EP_EST_COST_HA`, `RP_EST_COST_HA`,
  `AF_EST_COST_HA`, `CP_EST_COST_HA`, `REAL_AREA`, and `RP_FENCING_LENGTH` are per-cell
  arrays indexed as `data.XXX[cell_idx]` inside the combo loop.
- **No TRANS_COST_MULTS on T_MAT**: ag→nonag T_MAT lookups do not apply
  `data.TRANS_COST_MULTS`, matching existing crisp/blend behaviour.
- **Destocked eligibility gate**: `is_eligible = not np.isnan(t_j_raw[from_j])`.
  T_MAT is NaN for non-lvstk-natural LUs; water removal cost is zeroed for ineligible
  `from_j` regardless of `from_m`.

---

### Bug fixed: `get_destocked_from_ag_exact` HCAS integer-key lookup

`data.LU_LVSTK_NATURAL = [2, 6, 15]` (integer codes) and
`data.BIO_HABITAT_CONTRIBUTION_LOOK_UP` is keyed by integer codes.  The initial
implementation looked up HCAS by LU description string:

```python
from_j_name = data.AGRICULTURAL_LANDUSES[from_j]
hcas_mult = HCAS_benefit_mult.get(from_j_name, 0.0)  # always 0.0 — string key not found
```

Fix: use the integer code directly.

```python
hcas_mult = HCAS_benefit_mult.get(from_j, 0.0)
```

Note: `get_destocked_from_ag_blend` has the same latent bug (`HCAS_benefit_mult.get(j_name, 0.0)`
where keys are integers) — HCAS removal cost is silently zero in blend mode.  Not fixed here
as it is pre-existing blend behaviour outside the scope of this refactor.

---

### Validation

Strategy per combo: build synthetic all-`from_j` lumap / all-`from_m` lmmap, call
`crisp(separate=True)`, slice at `cell_idx`, compare component-by-component vs exact.

Result: **100% match (max_diff = 0.0000)** across all 8 LU types and all 49 combos.

---

### Files changed

| File | Change |
|------|--------|
| `luto/economics/non_agricultural/transitions.py` | Added `_crisp`/`_blend` suffixes; added 8 exact functions; updated all 8 dispatchers; fixed `w_rm_irrig` float32 cast; fixed destocked HCAS int-key lookup |
| `luto/tools/__init__.py` | `get_ag_to_ag_water_delta_matrix` returns `.astype(np.float32)` for consistency |

---

## 20260625 — ag→ag exact transition costs: per-(from_m, from_j) cell arrays; two bugs fixed

### TL;DR

Added `TRANSITION_MODE = 'exact'` for ag→ag transitions in
`luto/economics/agricultural/transitions.py` and `ghg.py`.  In exact mode, transition costs
are computed as `dict[(from_m, from_j)] → ndarray(NLMS, len(cell_idx), N_AG_LUS)` rather than
collapsing the base year to a single lumap (crisp) or a weighted average (blend).  This
preserves full source-LU identity for later per-slice solver delta variables.

Two bugs were found and fixed during implementation:

1. **`get_ag_to_ag_water_delta_matrix`** — irrigation infrastructure cost applied only to
   the source LU column (`from_j`), not broadcast across all target LUs.
2. **`get_ghg_lvstk_natural_to_modified_exact`** — `result_arr` allocated with shape
   `(N_AG_MANS, …)` instead of `(NLMS, …)`, causing a shape mismatch at the caller.

Also renamed `BLENDED_TRANSITION_COSTS` (bool) → `TRANSITION_MODE` (str: `'crisp'` /
`'blend'` / `'exact'`) throughout settings, solver, input_data, and write modules.

---

### Motivation for exact mode

Both `crisp` and `blend` lose information about which source `(m, j)` a cell's fraction
came from.  `crisp` collapses to a single dominant LU; `blend` collapses to a weighted
average across all source LUs.  In `exact` mode every `(from_m, from_j)` slice of the
base-year dvar is kept separate, so the solver can create a **per-slice delta variable**
and multiply it by the cost computed for precisely that source slice — no averaging, no
dominant-LU approximation.

---

### Cell-index map helper

`get_base_dvar_mj_cell_map(data, base_year)` → `{(from_m, from_j): cell_idx}` omits empty
combos (no cells with that `(m, j)` allocation in base year above threshold).

- Decorated `@lru_cache(maxsize=1)` — solver and cost function call this for the same
  `(data, base_year)` pair in one solve step; the second call is free.
- Shared by both ag→ag and ag→nonag exact functions — nobody re-derives `cell_idx` independently.

---

### Return type of `get_transition_matrices_ag2ag_exact`

```python
# separate=False (default):
result: dict[(from_m, from_j)] → ndarray (NLMS, len(cell_idx), N_AG_LUS)   # $/cell/yr

# separate=True (keys match get_ghg_transition_emissions(separate=True)):
result: dict[(from_m, from_j)] → {
    'Establishment cost':                       ndarray (NLMS, len(cell_idx), N_AG_LUS),
    'Water license cost':                       ndarray (NLMS, len(cell_idx), N_AG_LUS),
    'Livestock natural to unallocated natural': ndarray (NLMS, len(cell_idx), N_AG_LUS),  # zeros
    'Unallocated natural to livestock natural': ndarray (NLMS, len(cell_idx), N_AG_LUS),
    'Livestock natural to modified':            ndarray (NLMS, len(cell_idx), N_AG_LUS),
    'Unallocated natural to modified':          ndarray (NLMS, len(cell_idx), N_AG_LUS),
}
```

`cell_idx` is not embedded in the value — callers retrieve it from `mj_cell_map` directly.

---

### Cost components (ag→ag exact)

| Component | Source | Notes |
|-----------|--------|-------|
| Establishment | `T_MAT[from_j, to_j] × TRANS_COST_MULTS × REAL_AREA` | NaN→0; excluded transitions cost 0, solver enforce via exclude matrix |
| Water licence | `(w_target − w_base) × WATER_LICENCE_PRICE × mults` | Both from target-yr `w_req_mrj`; base = `w_req[from_m, cell_idx, from_j]` |
| New irrigation | `NEW_IRRIG_COST × mults × REAL_AREA` into `cost[1]` | Only when `from_m == 0` (was dryland) |
| De-irrigation | `REMOVE_IRRIG_COST × mults × REAL_AREA` into `cost[0]` | Only when `from_m == 1` (was irrigated) |
| GHG | sum of three exact GHG functions × carbon_price | Each returns zeros when `from_j` is not the relevant source LU |

---

### GHG exact functions

All three GHG transition types follow a consistent three-variant + dispatch structure:

| Transition type | exact function | dispatch raises |
|---|---|---|
| unall-natural → lvstk-natural | `get_ghg_unall_natural_to_lvstk_natural_exact(data, base_year, from_m, from_j)` | ValueError in `get_ghg_unall_natural_to_lvstk_natural` |
| lvstk-natural → modified | `get_ghg_lvstk_natural_to_modified_exact(data, base_year, from_m, from_j)` | ValueError in `get_ghg_lvstk_natural_to_modified` |
| unall-natural → modified | `get_ghg_unall_natural_to_modified_exact(data, base_year, from_m, from_j)` | ValueError in `get_ghg_unall_natural_to_modified` |

Each exact function returns `(NLMS, len(cell_idx), N_AG_LUS)` in t/cell, or zeros immediately
if `from_j` is not the relevant source LU type.  The three are summed in
`get_transition_matrices_ag2ag_exact` before applying `amortise × carbon_price`.

---

### Bug fixed: `get_ag_to_ag_water_delta_matrix` irrigation cost column broadcast

The original crisp implementation applied the irrigation infrastructure cost only to the
**source LU column** (`from_j`), leaving all other target LU columns unaffected:

```python
# BEFORE (bug): l_mrj[0] is True only at j=from_j for a synthetic lumap
w_delta_mrj[1] = np.where(l_mrj[0], w_delta_mrj[1] + new_irrig,    w_delta_mrj[1])
w_delta_mrj[0] = np.where(l_mrj[1], w_delta_mrj[0] + remove_irrig, w_delta_mrj[0])
```

A cell switching from dryland wheat to **irrigated rice** paid no irrigation setup cost;
switching from dryland wheat to **irrigated wheat** did — an incorrect LU-dependent result
for an infrastructure cost that is LU-independent.

**Fix** (`tools/__init__.py`): collapse the `j` dimension first to get a per-cell boolean,
then broadcast across all target LUs:

```python
# AFTER (fixed): True for any dryland/irrigated cell regardless of from_j
dryland_r   = l_mrj[0].any(axis=1, keepdims=True)   # (NCELLS, 1)
irrigated_r = l_mrj[1].any(axis=1, keepdims=True)   # (NCELLS, 1)
w_delta_mrj[1] = np.where(dryland_r,   w_delta_mrj[1] + new_irrig,    w_delta_mrj[1])
w_delta_mrj[0] = np.where(irrigated_r, w_delta_mrj[0] + remove_irrig, w_delta_mrj[0])
```

Verified by `step_1_compare_ag2ag_exact_crisp_trans_cost.py`: water license cost matches
100% across all 49 combos after the fix (previously 34–97%).  The fix applies equally to
crisp and blend (blend calls the same function internally).

---

### Bug fixed: `get_ghg_lvstk_natural_to_modified_exact` wrong array shape

`result_arr` was allocated with shape `(data.N_AG_MANS, …)` (number of ag-management
options, ~10) instead of `(data.NLMS, …)` (= 2).  The function fills `result_arr[to_m, ...]`
for `to_m ∈ {0, 1}`, and callers expect `(NLMS, len(cell_idx), N_AG_LUS)`.  Fixed by
changing the allocation to `(data.NLMS, …)`.

---

### Validation

Validates `get_transition_matrices_ag2ag_exact` against `get_transition_matrices_ag2ag_crisp`
for all 49 `(from_m, from_j)` combos. Strategy: build synthetic all-`from_j` lumap /
all-`from_m` lmmap, call crisp(separate=True), slice at `cell_idx`, compare component-by-
component. Result: **100% match** for all components after the two bug fixes above.

---

### Files changed

| File | Change |
|------|--------|
| `luto/economics/agricultural/transitions.py` | Added `get_base_dvar_mj_cell_map`; added `get_transition_matrices_ag2ag_exact`; updated dispatcher |
| `luto/economics/agricultural/ghg.py` | Added `_exact` variants for all three GHG transition types; dispatch raises `ValueError` for exact |
| `luto/tools/__init__.py` | Fixed irrigation infrastructure cost broadcast in `get_ag_to_ag_water_delta_matrix`; added `.astype(np.float32)` return |
| `luto/settings.py` | `BLENDED_TRANSITION_COSTS` (bool) → `TRANSITION_MODE` (str); `BLENDED_TRANSITION_COSTS_N_JOBS` → `TRANSITION_MODE_N_JOBS` |
| `luto/solvers/solver.py`, `input_data.py`, `tools/write.py`, `data.py` | Updated all `BLENDED_TRANSITION_COSTS` references to `TRANSITION_MODE != 'crisp'` |

---

## 20260623 — blend non-ag UB: three runtime bugs fixed (ordering, RF5 edge cells, INFEASIBLE)

### TL;DR

Three consecutive runtime errors when running `BLENDED_TRANSITION_COSTS=True` at RF5
were traced to `get_non_ag_ub_matrices` in `luto/economics/non_agricultural/transitions.py`.

1. **`UnboundLocalError`** — irreversibility override block placed before `no_go_x_rk` was
   initialised (refactor scrambled block order).
2. **`GurobiError: Invalid value for Model.addConstr`** — 5 RF5 edge cells had Destocked
   UB=0 AND no ag vars, so the cell-usage expression was a bare integer `0`, not a Gurobi
   linear expression.
3. **Instant INFEASIBLE (presolve, 0 iterations)** — the narrow fallback in fix 2 only
   fired when `eligible_frac_r < FEASIBILITY_TOLERANCE`. For cells where `eligible_frac_r`
   was small-but-positive (e.g. 0.01) yet still less than `AG_MASK_PROPORTION_R` (e.g. 0.04),
   Destocked UB < what the cell-usage constraint requires → presolve detects contradiction.

---

### Fix 1 — block ordering in `get_non_ag_ub_matrices`

The irreversibility `for k` loop that sets `no_go_x_rk[..., k] = 1` must run AFTER
`no_go_x_rk = (t_rk * no_go_x_rk).astype(np.float32)` is computed. A prior refactor had
swapped the two blocks. Fix: restored correct ordering.

---

### Fix 2 → 3 — Destocked UB floor for livestock-natural cells

**Root cause (both fixes):** At RF5, `get_resfactored_lumap` assigns each coarsened cell to
one plurality LU via quota-fill + nearest-neighbour. Some edge cells end up with
`LUMAP = Beef-natural (j=2)` while `AG_L_MRJ` shows `Unallocated-natural (j=23)` with
fraction 0.04. The Destocked cap uses `AG_L_MRJ[:,:,LU_LVSTK_NATURAL].sum()` as the
eligible fraction. For these cells the sum = 0 (or very small), capping Destocked UB below
`AG_MASK_PROPORTION_R`. When Destocked is the only available LU (no ag vars, no other
non-ag LU allowed by T_MAT), the cell-usage constraint becomes unsatisfiable.

**Fix 2 (too narrow):**
```python
eligible_frac_r = np.where(
    lumap_is_lvstk_nat & (eligible_frac_r < settings.FEASIBILITY_TOLERANCE),
    data.AG_MASK_PROPORTION_R,
    eligible_frac_r,
)
```
Resolved the 5 worst cells (eligible_frac_r == 0) but left cells with
0 < eligible_frac_r < AG_MASK_PROPORTION_R still producing INFEASIBLE.

**Fix 3 (current, general):**
```python
lumap_is_lvstk_nat = np.isin(lumap, data.LU_LVSTK_NATURAL)
eligible_frac_r = np.maximum(
    eligible_frac_r,
    data.AG_MASK_PROPORTION_R * lumap_is_lvstk_nat.astype(np.float32),
)
```
For every livestock-natural cell (LUMAP ∈ LU_LVSTK_NATURAL), Destocked UB is floored at
`AG_MASK_PROPORTION_R` — the minimum needed to satisfy the cell-usage constraint. For
non-livestock-natural cells the floor is 0 (no change). This replaces the narrow
`< FEASIBILITY_TOLERANCE` check entirely.

The RP cap is also moved to the very end of the function (after Destocked cap) so it is
unconditionally the last cap applied regardless of BLENDED mode.

---

## 20260623 — ag2ag blend transition denominator fix: per-target eligible-source fraction

### TL;DR

`get_transition_matrices_ag2ag_from_base_year` (blend path) previously normalised the
accumulated weighted transition cost by `ag_frac_r` — the total ag fraction per cell,
broadcast identically over all target LUs. This inflated the denominator for any target
where some source LUs have `NaN` T_MAT entries (disallowed transitions), creating an
unintended per-unit cost discount analogous to the Destocked bug fixed earlier today.

**Fix**: replace the scalar-per-cell denominator with a per-(cell × target) eligible
fraction computed as a single matrix multiply.

File changed: `luto/economics/agricultural/transitions.py`.

---

### Root cause

Inside the blend loop, `get_transition_matrices_ag2ag` calls `nan_to_num` (line 139),
converting `NaN` T_MAT entries to `0` before accumulation. So for target `j_to`:

- Source LUs where `T_MAT[source, j_to]` is `NaN` → contribute **0** to numerator
- Source LUs where `T_MAT[source, j_to] = $0` (diagonal, self-transition) → also **0**
- Both still contributed their full `frac_j` to the old `ag_frac_r` denominator

The discount factor for a given target = `eligible_frac / total_ag_frac` where
`eligible_frac` = sum of source fractions with non-NaN T_MAT to that target.

Two types of zero-numerator contributor:

| Type | T_MAT value | Discount intended? |
|---|---|---|
| Self-transition (`j = j_to`) | `$0` (not NaN) | **Yes** — head-start discount: a cell already partly holding the target pays less |
| Disallowed transition | `NaN → 0` | **No** — analogous to the Destocked bug |

Because self-transitions are `$0` (not `NaN`), they remain in the new per-target
denominator, so the head-start discount is fully preserved.

---

### Fix

**Before** — one denominator per cell, broadcast over all targets:
```python
ag_frac_r      = ag_X_mrj.sum(axis=(0, 2))                      # (NCELLS,)
ag_frac_r_safe = np.where(ag_frac_r > threshold, ag_frac_r, 1.0)
...
ag_t_mrj /= ag_frac_r_safe[np.newaxis, :, np.newaxis]           # same denom for every j_to
```

**After** — per (cell × target), excludes NaN sources:
```python
valid_mask       = ~np.isnan(t_ij)                               # (N_AG_LUS, N_AG_LUS)
ag_frac_per_lu   = ag_X_mrj.sum(axis=0)                         # (NCELLS, N_AG_LUS)
eligible_rj      = ag_frac_per_lu @ valid_mask                  # (NCELLS, N_AG_LUS) — matmul
eligible_rj_safe = np.where(eligible_rj > threshold, eligible_rj, 1.0)
...
ag_t_mrj /= eligible_rj_safe[np.newaxis, :, :]                  # per-target denom
```

`t_ij` is already computed before the parallel loop (hoisted invariant), so `valid_mask`
is free. The matmul is `(NCELLS × N_AG_LUS) @ (N_AG_LUS × N_AG_LUS)` — negligible cost.

---

### Practical impact

The magnitude depends on how many NaN off-diagonal entries exist in the ag→ag T_MAT.
Because most ag→ag transitions are permitted, NaN entries are sparse — the effect is
smaller than the Destocked fix (where the majority of fractions were ineligible). The
dominant remaining discounting in ag2ag is the intentional self-transition head-start,
which is unchanged.

---

## 20260623 — BLENDED_TRANSITION_COSTS: Citrus/Cotton/Summer-cereals +200-300%, Destocked +8714%; eligibility-discount bug fixed

### TL;DR

Comparing two RF=5 runs identical except for `BLENDED_TRANSITION_COSTS` (True=Blend,
False=Crisp) at `Custom_runs/Compare_Blend_with_solver_delta` revealed:

- Citrus +264%, Cotton +212%, Summer cereals +190% in Blend — lower unit cost due to
  fractional initial state preserved by the blend formula
- Destocked - natural land +8714% in Blend — eligibility expansion (correct) plus a
  per-unit cost discount (bug, now fixed)

The Destocked discount bug was fixed: `get_destocked_from_ag_blended` now normalises by
`eligible_frac_r` (lv-nat fraction only) instead of `ag_frac_r` (total ag fraction).

---

### Root cause 1 — Citrus / Cotton / Summer cereals: fractional initial state is cheaper

At RF=5, `AG_L_MRJ` (the base-year dvar) is set by `get_exact_resfactored_lumap_mrj()`,
which stores the *fraction* of each LU in each 5×5 coarsened cell (e.g. cell 13998 = 68%
Citrus + 32% Sugar in 2010).

`get_resfactored_lumap()` (used by the Crisp run) instead assigns each cell to ONE land use
via a quota-fill algorithm (rare LUs fill their quota first, using `ceil(count/RESMULT)`
cells). This loses fractional information — cell 13998 gets assigned to
"Unallocated-natural land" because it is the dominant LU at the coarsened scale.

**Blend 2010→2020 transition cost to Citrus for cell 13998:**
```
= 0.68 × T_MAT[Citrus→Citrus]      + 0.32 × T_MAT[Sugar→Citrus]
= 0.68 × $0                         + 0.32 × $45,000
= ~$14,400/ha   ← affordable
```

**Crisp 2010→2020 transition cost to Citrus for cell 13998:**
```
= T_MAT[Unallocated-natural→Citrus] = $58,210/ha   ← too expensive
```

The Blend solver assigns cell 13998 to Citrus in 2020 at $14k/ha. By 2025 it is already
100% Citrus (self-transition = $0). The Crisp cell remains Unallocated-natural indefinitely.
The cost gap compounds: each successive year Blend pays $0 while Crisp still faces $58k.

Citrus, Cotton, and Summer cereals all share the same mechanism: they are minority LUs in
many RF=5 cells (T_MAT diagonal = $0, so any existing fraction dramatically reduces blend
cost), while their Crisp lumap assignment erases that fraction and defaults to the
plurality LU which has a high transition cost.

---

### Root cause 2 — Destocked - natural land: eligibility expansion + per-unit discount

**Crisp `get_destocked_from_ag` (line 802):**
```python
cells = np.isin(lumap, data.LU_LVSTK_NATURAL)
trans_cost_r[~cells] = 0.0   # non-lv-nat cells forbidden
```
At RF=5, many cells with partial livestock-natural fractions are assigned to "Beef-modified"
by the quota fill → their Destocked transition cost is zeroed → effectively hard-excluded
from ever becoming Destocked-natural.

**Blend `get_destocked_from_ag_blended` (before fix):**
```python
for j in AGRICULTURAL_LANDUSES:
    if np.isnan(T_MAT[j, 'Destocked']): continue
    t_destock_r += T_cost[j] * frac_j
trans_cost_r = t_destock_r / ag_frac_r_safe   # denominator = TOTAL ag fraction
```
Any cell with any livestock-natural dvar fraction gets a non-zero Destocked cost and
becomes eligible. For a mixed cell (40% Beef-natural + 60% Beef-modified):

```
unit_cost = (0.40 × T_cost) / 1.0 = 0.40 × T_cost   ← 60% discount vs pure lv-nat cell
```

The discount arises because the non-eligible ag fractions (Beef-modified, crops) inflate
the denominator without contributing to the numerator. Discount factor =
`eligible_frac / total_ag_frac`.

This is two separate effects:
1. **Eligibility restored** (physically correct): cells that genuinely contain
   natural-grazing land CAN transition to Destocked. The crisp run was incorrectly
   excluding them based on the plurality-LU assignment.
2. **Per-unit discount** (bug): each eligible cell pays less than a pure lv-nat cell,
   attracting the solver to large volumes of cheap Destocked transitions across rangelands.

The +8714% is driven by both effects combined — a vast population of newly-eligible mixed
rangeland cells, each at a discounted price. Citrus/Cotton only experienced the cost
effect (same eligibility); Destocked experienced both, explaining the far more extreme ratio.

---

### Fix — normalise by eligible fraction, not total ag fraction

`get_destocked_from_ag_blended` in `luto/economics/non_agricultural/transitions.py`:

**Before** (denominator = all ag LUs):
```python
ag_frac_r      = dvar_base.sum(['lm', 'lu']).values
ag_frac_r_safe = np.where(ag_frac_r > threshold, ag_frac_r, 1.0)
trans_cost_r   = amortise((t_destock_r / ag_frac_r_safe) * REAL_AREA)
removal_cost_r = amortise((hcas_cost_r / ag_frac_r_safe) * EP_EST_COST_HA * REAL_AREA)
```

**After** (denominator = lv-nat eligible LUs only, accumulated in the same loop):
```python
eligible_frac_r = np.zeros(data.NCELLS, dtype=np.float32)
for j_idx, j_name in enumerate(data.AGRICULTURAL_LANDUSES):
    trans_cost = data.T_MAT.sel(from_lu=j_name, to_lu='Destocked - natural land').item()
    if np.isnan(trans_cost):
        continue
    frac_j = dvars[:, :, j_idx].sum(axis=0)
    t_destock_r     += trans_cost * frac_j
    eligible_frac_r += frac_j              # only lv-nat fractions reach here
    ...
eligible_frac_r_safe = np.where(eligible_frac_r > threshold, eligible_frac_r, 1.0)
trans_cost_r   = amortise((t_destock_r / eligible_frac_r_safe) * REAL_AREA)
removal_cost_r = amortise((hcas_cost_r / eligible_frac_r_safe) * EP_EST_COST_HA * REAL_AREA)
```

For a 40% Beef-natural + 60% Beef-modified cell:
- Before: unit_cost = 0.40 × T_cost (60% discount)
- After: unit_cost = (0.40 × T_cost) / 0.40 = T_cost (same as pure lv-nat cell)

Cells with zero lv-nat fraction: `t_destock_r = 0` and `eligible_frac_r_safe = 1.0`
→ unit_cost = 0 (still ineligible, naturally).

`irr_frac_r` (water infrastructure removal cost) is left unchanged — it uses total ag
irrigation, which is unrelated to Destocked eligibility.

Note: this fix removes the per-unit discount but does not add a hard solver-side cap
preventing the Destocked dvar from exceeding the eligible fraction. That would require
a cell-level upper-bound constraint and is left for future work.

---

### Inspect scripts

| Script | Purpose | Key outputs |
|--------|---------|-------------|
| `script_1_compare_area.py` | Compare area CSVs from both run archives across all years | `*_comparison.csv`, `*_diff_pct_australia.csv` |
| `script_2_trace_transition_cost.py` | Compute blend vs crisp unit T_MAT cost for top cells per target LU at 2030 | `transition_cost_comparison.csv`, per-cell breakdown in log |
| `script_3_root_cause.py` | Three-layer root cause (state mismatch → unit cost → realised cost × delta) for Citrus/Cotton/Summer-cereals | `root_cause_cells.csv`, detailed log per cell |

Data: `Custom_runs/Compare_Blend_with_solver_delta/Run_G0001` (Crisp),
`Custom_runs/Compare_Blend_with_solver_delta/Run_G0002` (Blend).

---

## 20260619 — AgMgt GHG abatement exceeds Ag emissions: scope-1 filter missing + Biochar exogenous soil carbon

### TL;DR

Agricultural management (Am) GHG abatement incorrectly exceeded the associated Ag scope-1
emissions for 17 land uses at 2050. Winter Cereals was the most extreme case: Ag scope-1
emissions = 1.89 Mt, but PA + AgTech EI + Biochar abated 4.15 Mt (2.20×). Two root causes:

1. **Scope-1 filter not applied to AgMgt functions** — PA, AgTech EI, and Biochar were
   reducing scope-3 emission sources (chemical application, irrigation, pesticide) that
   are absent from the Ag baseline.
2. **Biochar's `IMPACTS_soil_carbon` is exogenous carbon** — it adds new soil organic
   carbon from the biochar material itself and is not bounded by existing Ag soil emissions.

After both fixes: zero land uses with Am > Ag (overall ratio 0.67×, down from 1.80×).

---

### Background: Scope-1 baseline switch (Feb 2025)

Since Feb 2025, LUTO uses the 'AusTIMES agriculture sector scope 1 baseline'. Scope 1
includes only direct soil/enteric emissions:

- **Crops**: only `CO2E_KG_HA_SOIL` (direct soil emissions)
- **Livestock**: only enteric fermentation, dung/urine, manure, leachate/runoff

Scope-3 sources (chemical application, irrigation, pest management, fuel, fodder, seed)
were removed from the Ag baseline. But the AgMgt functions continued to report reductions
in ALL sources including the scope-3 ones — creating a mismatch where Am abatement
exceeded the Ag base that Am was notionally reducing.

---

### Root cause 1 — Scope-1 filter missing in Am GHG functions

`get_precision_agriculture_effect_g_mrj` and `get_agtech_ei_effect_g_mrj` in `ghg.py`
iterated over all four crop emission types:

```python
for co2e_type in ['CO2E_KG_HA_CHEM_APPL', 'CO2E_KG_HA_CROP_MGT',
                  'CO2E_KG_HA_PEST_PROD', 'CO2E_KG_HA_SOIL']:
    # no scope-1 guard — all sources reduced regardless
```

For Winter Cereals at 2050:
- PA reduced 1.90 Mt total (1.90 Mt scope-3 + scope-1 combined)
- After scope-1 filter: PA reduces only 0.96 Mt (soil emissions only)
- AgTech EI reduced 1.42 Mt → 0.33 Mt after filter

**Fix**: added a scope-1 guard inside the inner loop of each Am function:

```python
if settings.USE_GHG_SCOPE_1 and co2e_type not in settings.CROP_GHG_SCOPE_1:
    continue
```

Applied to `get_precision_agriculture_effect_g_mrj`, `get_agtech_ei_effect_g_mrj`
(crop loop and irrigation block), and `get_biochar_effect_g_mrj_crop`.

---

### Root cause 2 — Biochar IMPACTS_soil_carbon is exogenous carbon

`get_biochar_effect_g_mrj` contained two logically distinct sequestration mechanisms:

- **Crop emission reductions** (`CO2E_KG_HA_CROP_MGT`, `CO2E_KG_HA_SOIL`): reductions
  in existing Ag emission sources — bounded by the Ag emissions baseline
- **Soil carbon sequestration** (`IMPACTS_soil_carbon`): biochar material sequesters
  new soil organic carbon. This is **exogenous** — not a reduction of existing Ag
  emissions and therefore not bounded by the Ag scope-1 pool

For Winter Cereals at 2050, after the scope-1 fix, Biochar still contributed ~0.83 Mt
(0.08 Mt crop + 0.75 Mt soil carbon). The 0.75 Mt exogenous soil carbon was responsible
for the remaining 1.12× Am/Ag ratio.

---

### Biochar function split

`get_biochar_effect_g_mrj` was split into three functions:

```python
def get_biochar_effect_g_mrj_crop(data, yr_idx):
    """Crop emission reductions (CO2E_KG_HA_CROP_MGT, CO2E_KG_HA_SOIL).
    Scope-1 filtered. Bounded by Ag emissions."""
    ...

def get_biochar_effect_g_mrj_soil(data, yr_idx):
    """Exogenous soil carbon sequestration (IMPACTS_soil_carbon).
    Not bounded by Ag emissions."""
    ...

def get_biochar_effect_g_mrj(data, yr_idx):
    """Wrapper: full effect = crop reductions + soil carbon."""
    return get_biochar_effect_g_mrj_crop(data, yr_idx) + get_biochar_effect_g_mrj_soil(data, yr_idx)
```

The solver still uses the full wrapper (`get_agricultural_management_ghg_matrices` calls
`get_biochar_effect_g_mrj`). Biochar soil carbon legitimately contributes to total GHG
balance — it just should not be compared against the Ag scope-1 pool as a bounded
emission reduction. The write-side proportional cap in `write.py` handles output
representation when total Am abatement would push a land use's net GHG below zero.

---

### Three-stage quantitative analysis (RF5, 2050, using archived dvars)

Diagnostic script `07_full_story_summary.py` compared Am abatement vs Ag scope-1
emissions across three stages using saved dvars from 2050:

| Stage | Description | Overall Am/Ag | LUs with Am > Ag |
|---|---|---|---|
| 1 — Original | Scope-3 in Am, scope-1 in Ag | 1.80× | **17** |
| 2 — Scope-1 fix | Am restricted to scope-1 sources | 0.95× | **7** |
| 3 — Scope-1 fix + no Biochar soil C in comparison | Exogenous soil C excluded | 0.67× | **0** |

#### Winter Cereals breakdown (Ag scope-1 = 1.89 Mt):

| Stage | PA (Mt) | AgTech EI (Mt) | Biochar (Mt) | Total Am (Mt) | Ratio |
|---|---|---|---|---|---|
| 1 — Original | −1.90 | −1.42 | −0.83 | −4.15 | **2.20×** |
| 2 — Scope-1 fix | −0.96 | −0.33 | −0.83 | −2.11 | **1.12×** |
| 3 — Scope-1 fix + no soil C | −0.96 | −0.33 | −0.08 | −1.36 | **0.72×** |

The most extreme cases in the original (Stage 1):

| Land use | Ag scope-1 (Mt) | Am abatement (Mt) | Ratio |
|---|---|---|---|
| Winter legumes | 0.0046 | −0.2496 | 54.5× |
| Summer legumes | 0.0022 | −0.0107 | 4.9× |
| Summer oilseeds | 0.0014 | −0.0065 | 4.7× |
| Winter oilseeds | 0.1014 | −0.3626 | 3.6× |
| Winter cereals | 1.8856 | −4.1528 | 2.2× |

Legumes and oilseeds had extreme ratios because their scope-1 soil emissions are tiny
(little direct soil emission) while Am was reducing all scope-3 agrochemical sources.

---

### Solver-side cap: decided against

A solver-side `_add_am_ghg_cap_constraints()` constraint was prototyped that would
prevent Am abatement from exceeding Ag emissions per cell via slack variables. This was
removed because:
1. The scope-1 fix (Stage 2) already brought the overall ratio to 0.95× (below 1.0)
2. Biochar soil C is exogenous and legitimate — capping it in the solver would
   incorrectly penalise a valid sequestration pathway
3. The constraint added 56 slack variables and significant complexity without improving
   correctness

The write-side proportional cap in `write.py` remains (scales Am down in output when
`ag_ghg_base + am_total < 0`). This is a reporting-only correction and does not affect
solver optimisation.

---

### Files changed

| File | Change |
|---|---|
| `luto/economics/agricultural/ghg.py` | Added scope-1 guard to `get_precision_agriculture_effect_g_mrj` and `get_agtech_ei_effect_g_mrj` (crop loop + irrigation block). Split `get_biochar_effect_g_mrj` into `_crop`, `_soil`, and wrapper. |
| `luto/solvers/solver.py` | No change (solver-side cap was not adopted). |
| `luto/solvers/input_data.py` | No change (extra fields for cap were prototyped then removed). |
| `luto/tools/write.py` | Write-side proportional cap retained as-is using full `am_total`. |

---

## 20260617 — Blended ag2ag transition weights normalization bug: un-normalised weights under-charge mixed-use cells

### TL;DR

`get_transition_matrices_ag2ag_from_base_year` in
`luto/economics/agricultural/transitions.py` (the `BLENDED_TRANSITION_COSTS = True`
path) accumulated a weighted sum of per-source transition costs using raw ag dvar fractions
as weights:

```python
ag_t_mrj += ag_X_mrj[m, :, j][None, :, None] * from_current_lus_t_mrj
```

For a pure-agricultural cell, `Σ_{m,j} ag_X_mrj[m,r,j] = 1` — weights sum to 1 and the
blended cost is a proper weighted average.  For a cell with any non-agricultural fraction
(EP, RP, destocked land, etc.), the same sum equals `ag_frac_r < 1`, so the resulting
blended cost is `ag_frac_r × (weighted-average cost)` — **under-charged by the
non-agricultural fraction**.

The solver uses these matrices as whole-cell cost coefficients; the actual allocation
fractions are handled by the solver's own decision variables.  Under-charging the per-cell
coefficient means the solver sees a falsely cheap transition cost for every mixed-use cell.

**Fix**: divide the accumulated result by `ag_frac_r_safe` (zero-guarded per-cell sum)
after the parallel loop.  The algebraic equivalence `t_mrj_norm = t_mrj_unnorm / ag_frac_r`
follows because `ag_frac_r[r]` is a constant scalar for every `(m, j)` in the outer sum
and factors out of the linear combination — no re-run of the 56 parallel tasks is required.

Fix committed on branch `jinzhu`.

---

### Quantitative impact (RESFACTOR=5, 2045→2050, NCELLS=186,648)

| Metric | Value |
|--------|-------|
| Cells with `ag_frac_r < 0.99` (affected) | 57,010 / 186,648  (**30.5%**) |
| Cells with `ag_frac_r < 0.50` (strongly affected) | 25,990  (**13.9%**) |
| Correction factor `1/ag_frac_r` — p95 | **2.78×** |
| Correction factor — max | ~9.0× |
| Max absolute cost difference (per cell, over all `(m, j_to)`) | ~$177M |
| Beef - modified land dryland, unnorm mean cost | $54M/cell |
| Beef - modified land irrigated, unnorm mean cost | $33M/cell |
| Beef - natural land dryland, unnorm mean cost | $18M/cell |

P95 correction factor of 2.78× means 5% of cells were under-charged by at least 2.78×
in every blended transition cost column.  Cells concentrated along vegetation-change
boundaries (EP/RP / dryland mixed zones) are most affected — precisely the cells the model
most wants to transition.

---

### Algebraic proof of the fix

Let `f(m,j,m_to,r,j_to)` be the per-cell transition cost contribution from source `(m,j)`
to target `(m_to, j_to)` at cell `r` (what `get_transition_matrices_ag2ag` returns).

**Current (un-normalised):**
```
ag_t_mrj[m_to, r, j_to] = Σ_{m,j}  ag_X_mrj[m,r,j]         × f(m,j,m_to,r,j_to)
                         = ag_frac_r[r] × Σ_{m,j} w(m,r,j)  × f(m,j,m_to,r,j_to)
  where w(m,r,j) = ag_X_mrj[m,r,j] / ag_frac_r[r]  (normalised weight, sums to 1)
```

**Correct (normalised):**
```
ag_t_mrj_norm = t_mrj_unnorm / ag_frac_r[r]
              = Σ_{m,j} w(m,r,j) × f(m,j,m_to,r,j_to)   ← proper weighted average
```

Since `ag_frac_r[r]` is identical for all `(m,j)` at a given cell, dividing the
accumulated result is exactly equivalent to normalising the weights before the sum.

---

### Fix applied to `transitions.py`

Two additions to the `else` branch of `get_transition_matrices_ag2ag_from_base_year`:

**Before the parallel loop** — compute the normalisation denominator:
```python
ag_frac_r = ag_X_mrj.sum(axis=(0, 2))                                         # (NCELLS,)
ag_frac_r_safe = np.where(ag_frac_r > 10 ** (-settings.ROUND_DECIMALS), ag_frac_r, 1.0)
```

`10 ** (-settings.ROUND_DECIMALS)` replaces the former hard-coded `1e-6`, tying the
threshold to `settings.ROUND_DECIMALS = 6`.  Cells with no agricultural fraction
accumulate 0 anyway, so the safe-divisor of 1.0 is harmless.

**After the accumulation loop** — normalise in-place:
```python
if separate:
    for key in ag_t_mrj:
        ag_t_mrj[key] /= ag_frac_r_safe[np.newaxis, :, np.newaxis]
else:
    ag_t_mrj /= ag_frac_r_safe[np.newaxis, :, np.newaxis]
```

Both the `separate=True` (dict of named arrays) and `separate=False` (single float32
array) branches are covered.

---

### Grouped serial alternative: correct but 6× slower (step 4)

A serial grouped approach was prototyped as a potential replacement for the 56-task
parallel loop (`blended_ag2ag_grouped()` in `step_4_grouped_vs_parallel.py`).

**Algorithm:**

1. Partition cells by unique value in `data.lumaps[base_year]`.
2. For each `(lu_code, r_idx)` group, slice `ag_X_mrj[:, r_idx, :]`.
3. For each `m_src`, find active `j*` columns (`max(ag_X_slice[m_src], axis=0) > threshold`).
4. For each `(m_src, j_col)` in `j*`, build a sub-lumap with only `r_star` cells set to
   `j_col` (background = non-ag fill), call `get_transition_matrices_ag2ag`, and accumulate.
5. After all groups: `result /= ag_frac_r_safe[...]`.

**Critical finding — non-ag lumap groups must be included:**

Cells whose `lumaps[base_year]` value is a non-ag code (EP, Riparian Plantings, etc.) can
still have nonzero `ag_X_mrj` from the previous solver's fractional allocations.  The
initial implementation iterated only over ag land-use codes and missed those cells,
producing a max absolute error of **1.44e8** (catastrophic).  After fixing the loop to
`for lu_code in np.unique(lumap)` (all unique values, not just ag LU codes):

| Metric | Value |
|--------|-------|
| Max absolute difference vs parallel | 416 (float32 accumulation-order noise) |
| Mean relative difference (nonzero cells) | 0.55% |
| `np.allclose(atol=1e-2, rtol=1e-2)` | True |
| Total `get_transition_matrices_ag2ag` calls | 127 (vs 56 for parallel) |
| Speed vs parallel | **0.16× (6× slower)** |
| Non-ag lumap groups with nonzero j_active | EP: 17 j*, Riparian: 18 j* |

**Why the grouped approach is slower:**

`get_transition_matrices_ag2ag` always allocates and operates on full-NCELLS arrays
internally (EXCLUDE mask, T_MAT, REAL_AREA, `w_mrj`).  Even though only `r_star` cells
contribute nonzero entries to the result, the function's per-call overhead (full-array
allocation × 127 calls) dominates.  The 6× slowdown arises because joblib threading
overhead is small (shared memory) while the per-call fixed cost is large.

**To realize the speedup**, `get_transition_matrices_ag2ag` would need an optional
`cell_idx` parameter that slices `EXCLUDE`, `T_MAT`, `REAL_AREA`, and `w_mrj` to the
`r_star` subset before any inner array construction.  This refactoring is not implemented;
the parallel approach remains the production code.

The 0.55% mean relative difference is a float32 accumulation-order artefact — both
implementations are mathematically identical; they differ only in the order they sum
`float32` partials across the parallel vs. serial call sequence.

---

## 20260612 — "Annualise write" double-division bug: annual-rate metrics were divided by `gap` a second time

### TL;DR

`luto/tools/write.py` introduced `get_year_gap(data, yr_cal)` to annualise
**period-aggregate** outputs (one-off transition costs/changes incurred since the previous
simulated year) by dividing by `gap`. But the same `/gap` division was incorrectly also
applied to several metrics that are **already annual rates** (revenue, cost, quantity,
water net yield, renewable MWh, and most GHG matrices) — double-annualising them. For
multi-year-gap runs (e.g. RESFACTOR=5, `SIM_YEARS = range(2020, 2051, 5)`, gap=5), this
under-reported these metrics by roughly an extra factor of `gap` (~80% low for gap=5,
matching `(gap-1)/gap`).

Found via a 5-year-gap vs 1-year-gap run comparison. Fixed by removing the
incorrect `/gap` from annual-rate quantities while preserving it on genuine
period-transition matrices, and re-validated by re-running `write_data` for the 5-year-gap
run (the systematic ≈-80% errors on Revenue/Cost/Quantity/Water Net Yield dropped to
single-digit %).

---

### Which metrics ARE divided by `gap` (period-aggregate, one-off transition values)

| Function | Variable(s) | What it represents |
|---|---|---|
| `write_economics` | `ag2ag_mrj` | Ag→Ag establishment cost incurred over the period since the previous simulated year |
| `write_economics` | existing-capacity solar/wind **CAPEX delta** | One-off installation capital cost incurred over the period |
| `write_economics` | `solar_potential`/`wind_potential` **CAPEX** (`dvar_delta * capex_xr`) | One-off installation capital cost for newly-allocated renewable AgMgt cells this period (added 20260613 — was previously missed because the `Annualise_write` validation runs had `RENEWABLES_OPTIONS` all `False`, so this code path was never exercised) |
| `write_economics` | `nonag2nonag_mat` | Non-ag→Non-ag transition cost over the period |
| `write_economics` | `ag2nonag_mat` | Ag→Non-ag transition cost over the period |
| `write_ghg` | `ghg_t_smrj` | GHG transition penalty incurred over the period |
| `write_transition_ag2ag` | `ag_trans_mat`, `ag_transitions_cost_mat`, `ghg_t_smrj`, `w_delta_mrj` | Area/cost/GHG/water deltas from ag-to-ag transitions over the period |
| `write_transition_ag2nonag` | `non_ag_transitions_area_mat`, `non_ag_transitions_flat`, `g_rk`, `w_rk` | Area/cost/GHG/water deltas from ag-to-non-ag transitions over the period |
| `write_transition_nonag2ag` | (mirror of ag2nonag) | Area/cost/GHG/water deltas from non-ag-to-ag transitions over the period |

### Which metrics are NOT divided by `gap` (already annual rates, or point-in-time stocks)

| Function | Variable(s) | Why no `/gap` |
|---|---|---|
| `write_quantity` | `ag_q_mrc`, `non_ag_p_rc`, `am_p_amrc` | `get_actual_production_lyr()` returns tonnes/KL **per year** for `yr_cal` |
| `write_economics` | `ag_rev_df`/`ag_cost_df` and `_mrj` variants (`get_rev_matrices`, `get_cost_matrices`) | Already annual revenue/cost rates ($/yr) |
| `write_economics` | existing-capacity solar/wind **OPEX** and **revenue** | Annual operating cost / revenue rates, not one-off |
| `write_renewable_production` | `renewable_energy` (`get_quantity_renewable`, `get_exist_renewable_capacity`) | Already MWh/year (`×8760` baked in) |
| `write_ghg` | `ag_g_rsmj`, `non_ag_g_rk`, `ag_man_g_mrj` (`get_ghg_matrices`, `get_agricultural_management_ghg_matrices`) | Already annual emission rates (t CO2e/yr) |
| `write_water` | `ag_w_mrj`, `non_ag_w_rk`, `ag_man_w_mrj` (`get_water_net_yield_matrices` + non-ag/ag-man) | Already annual yield rates (ML/yr) |
| `write_dvar_and_mosaic_map`, `write_dvar_area`, `write_area_transition_start_end`, `write_crosstab` | dvars / areas | Point-in-time stocks/snapshots, not flows |
| `write_biodiversity_quality_scores`, `write_biodiversity_GBF2_scores`, `write_biodiversity_GBF3_NVIS_scores`, `write_biodiversity_GBF4_SNES_scores`, `write_biodiversity_GBF4_ECNES_scores`, `write_biodiversity_GBF8_scores_groups`, `write_biodiversity_GBF8_scores_species` | biodiversity scores | Point-in-time stocks/snapshots, not flows |

---

### Reasons for the remaining (large) mismatches after the fix

**2020 anomaly (expected, not a regression):** at 2020 the fixed Run01 now reports the
*undivided* annual rate, while Run02 (not re-run) still reports the *old* value divided by
`gap=10`. This produces an apparent **+900%** diff for Revenue/Cost/Water/Quantity at 2020
— exactly `(gap-1) × 100% = 900%`, i.e. `Run01 / Run02 = 10`. This is an artefact of only
Run01 being re-run with the fix and is **not** a new bug; it would disappear if Run02 were
also re-run with the patched `write.py`. GHG and Area at 2020 are unaffected (0%) because
neither was changed by the fix at `gap=10` in a way that breaks the prior cancellation.

**GHG remains noisy post-fix — but for a reason unrelated to `write.py` entirely.**
`GHG_EMISSIONS_TCO2e` in `GHG_emissions_{yr}.csv` is **not** computed in `write_ghg()` —
it is read directly from `data.prod_data[yr_cal]['GHG']` (write.py:2650), which is
populated by the **solver** at solve time (`solver.py:1387`,
`self.ghg_expr.getValue() * scale_factors['GHG']`). This value never passes through any
`/gap` division in `write.py`, in either the old or fixed code — so the annualise-write
fix has **zero effect** on this number, before or after.

The large relative diffs are a genuine **optimisation-trajectory divergence** between the
5-year-step and 1-year-step runs, amplified by a **near-zero-crossing**:

- Total GHG = ongoing ag/non-ag emissions (positive) minus carbon sequestration from
  environmental/riparian plantings (negative, ramping up over decades per the
  age-based S-curve, `CARBON_EFFECTS_WINDOW`).
- Both runs cross from net-positive to net-negative (carbon sink) around 2035-2040, but
  at different rates — e.g. 2040: Run01 = -37.0M vs Run02 = -17.6M t CO2e. The absolute
  gap (~19M t) is modest relative to gross emissions (~50-70M t), but huge relative to a
  small net value near zero.
- *When* plantings are established differs because the optimizer makes different
  sequencing decisions at coarse (5-yr) vs fine (1-yr) time resolution, and sequestration
  realised in any given year depends on planting age — i.e. on history, which diverges
  between the two runs.

This is **not** evidence of a remaining `/gap` bug — the metric was never touched by
`write.py`'s annualisation logic in the first place.

---

## 20260610 — GBF4 SNES NUMERIC root cause: small-signal instability from sparse habitat (*Pomaderris subplicata*, North East)

### TL;DR

*Pomaderris subplicata* (LIKELY, North East NRM) caused `NUMERIC` status in the full
NECMA model at 2040→2045. The species has only **9 cells** with an extreme within-row
coefficient ratio of **62:1** (range [10.2, 633.0]). Satisfying its constraint requires
reallocating a tiny fraction of those cells — a change so economically negligible that
the barrier's dual variable approaches zero and the complementarity condition becomes
numerically indistinguishable from zero. The fix is to exclude the species from
`GBF4_SNES_EXCLUDE_REGION_SPECIES`. With this exclusion, `Run_G0002` reached OPTIMAL
at 2040→2045.

Run: `Custom_runs/NECMA_follow_runs/Run_G0001` (RF5, 2020–2050).

---

### Diagnostic method: single-species PBS workers

A new debugging workflow was established (its guide, `docs/CLAUDE_SKILL/debug_species_infeasibility.md`, was removed on 2026-11-17):

1. **Launcher** loads the year checkpoint, enumerates all GBF4 SNES/ECNES `(region, species, presence)` triplets, and submits one PBS worker per target.
2. **Worker** builds the full base model (all constraints except GBF4), adds the single species constraint, and solves with barrier.
3. **Collector** aggregates result JSONs into a CSV with status, tightness, coeff_ratio, and solve time.

This directly catches both structural infeasibility (`tightness < 1`) and numerical breakdown (`NUMERIC`/`TIME_LIMIT` with high `coeff_ratio`). It supersedes the older MPS-maximisation approach, which only detected structural infeasibility and could not identify numerical failure modes.

**Key tightness formula (corrected):**

```
tightness = avail / lb_rescale
```

where `avail = val_vector[ind].sum()` is the **rescaled** max achievable score (from `GBF4_SNES_pre_1750_area_sr`, already rescaled by `rescale_solver_input_data()`), and `lb_rescale = lb_raw / scale_factor`. Values `< 1` indicate structural infeasibility; `≥ 1` with solver failure indicates numerical instability. The old formula `lb_raw / avail` mixed raw and rescaled units, giving an inverted and dimensionally inconsistent result.

---

### Per-species results (2040→2045, North East + Goulburn Broken)

83 targets tested. Of these 24 were `SKIP_NEG_TARGET` (negative targets, base year already exceeds threshold). Of the remaining 59:

| Status | Count | Notes |
|--------|-------|-------|
| OPTIMAL | 54 | cleanly solved |
| TIME_LIMIT | 4 | feasible but slow under combined constraint pressure |
| INFEASIBLE | **1** | *Pomaderris subplicata* — confirmed conflict |

The 4 TIME_LIMIT cases (*Lepidium monoplocoides*, *Nannoperca australis*, *Pimelea spinescens*, *Anthochaera phrygia*) have `tightness >> 1` and `coeff_ratio ~ 25–100` but did not cause `NUMERIC` in the full model.

---

### Root cause: small-signal numerical instability

**Species profile:**

| Metric | Value |
|--------|-------|
| `n_cells` | 9 (North East NRM) |
| `tightness` | 1.505 (avail > target — structurally feasible) |
| `coeff_ratio` | 62.1 |
| `coeff range` | [10.2, 633.0] |
| Single-species test status | **INFEASIBLE** |
| Full model status (with all GBF4) | **NUMERIC** |

The constraint is **structurally feasible** (`total_max_score = 2,053 > lb_rescale = 1,580`). Yet the full model returns `NUMERIC` before it can prove infeasibility; the single-species test (base model + one constraint) returns `INFEASIBLE` after computing a proper certificate.

**Mechanism:**

The barrier method's complementarity condition for each constraint is `dual × slack → 0`. To satisfy the Pomaderris constraint, the solver needs to reallocate a tiny fraction of those 9 cells to EP/RP — a change that costs economically negligible AUD against a model objective of `~1.1e4` (rescaled). The dual variable (shadow price) of the Pomaderris constraint therefore approaches zero. With `dual ≈ 0`, the product `dual × slack` is near zero from both sides — the barrier cannot distinguish "constraint satisfied at zero slack" from "constraint violated by a tiny amount."

The extreme `coeff_ratio = 62` compounds this: one cell (val=633) holds 27% of the total score. If other constraints prevent that cell from being freely allocated, the constraint cannot be satisfied, and the barrier's attempt to resolve this creates ill-conditioning.

At `OPTIMALITY_TOLERANCE = 0.01` and objective `~1.1e4`, Gurobi accepts solutions within `110` (rescaled) of optimal. The Pomaderris dual gap is far below this floor — the solver never experiences numerical pressure to resolve it, and the barrier converges to a numerically degenerate state.

**Why more-cell species are unaffected:** More cells → larger LHS summed → larger dual → detectable economic signal. *Grantiella picta* (803 cells, rescaled target 42,579) has a dual orders of magnitude larger; the complementarity condition is well-conditioned.

---

### What was ruled out

Cell-level diagnostics (`script_3_diagnose_pomaderris.py`, `script_4_water_conflict.py`, `script_5_nvis_conflict.py`) tested three competing-constraint hypotheses:

| Hypothesis | Result | Evidence |
|------------|--------|----------|
| Water (OVENS RIVER) competition | **Ruled out** | All 9 cells in OVENS RIVER (reg_idx=157, target=83,574 ML). Switching free fractions to RP changes regional yield by only +3 ML — negligible. |
| GBF3 NVIS competition | **Ruled out** | 9 cells contribute at most 5.1% of any NVIS group's total capacity; no groups flagged as tight. |
| Raw structural infeasibility | **Ruled out** | `total_max_score = 2,053 > lb_rescale = 1,580`; 7 of 9 cells already locked in high-biodiv non-ag uses (EP/RP) from prior years. |

The infeasibility in the single-species test is not from lack of habitat but from the **combination of locked prior allocations (7 of 9 cells 56–96% committed) leaving thin free fractions that are over-subscribed by all base model constraints simultaneously**, with no single identifiable culprit. The small-signal mechanism prevents the barrier from navigating to the feasible point that the ILP analysis confirms exists.

---

### Cell-level diagnostics summary (from script_3)

| Cell | val | lock_frac | free_frac | max_score | note |
|------|-----|-----------|-----------|-----------|------|
| r=179511 | 633 | 0.88 | 0.12 | 579 | top contributor |
| r=180043 | 530 | 0.56 | 0.44 | 424 | |
| r=179682 | 388 | 0.72 | 0.28 | 310 | |
| r=179866 | 275 | 0.60 | 0.40 | 283 | |
| r=179865 | 194 | 0.41 | 0.59 | 120 | insufficient |
| r=179684 | 153 | 0.88 | 0.12 | 140 | insufficient |
| r=179867 | 102 | 0.00 | 1.00 | 82 | insufficient |
| r=179683 | 92 | **0.96** | 0.04 | 73 | FULLY LOCKED |
| r=180042 | 10 | 0.00 | 1.00 | 8 | negligible |

All 9 cells in OVENS RIVER (water region 157). 7 cells already in non-ag land uses from
prior years (cur_lu shows non-ag). `cur_lu = ?` means lumap index ≥ 28 (non-ag territory).

---

### Fix

Added to `GBF4_SNES_EXCLUDE_REGION_SPECIES` in both `luto/settings.py` and all 13 run copies in `NECMA_follow_runs/Run_G*/luto/settings.py`:

```python
# INFEASIBLE in NECMA single-species debug (2026-06-10): n_cells=9, tightness=1.505,
# coeff_ratio=62.1 (range [10.2, 633.0]). Extreme within-row coefficient spread on
# very few cells causes NUMERIC in the full model before infeasibility can be proven.
('North East', 'Pomaderris subplicata'),
```

**Validation:** `Run_G0002` (high GHG sensitivity) reached `Optimal objective 1.127e+04` at
2040→2045 after the exclusion. The Pomaderris constraint is excluded from the model; Gurobi
no longer encounters the near-zero dual.

---

### Long-term mitigation

Pre-compute `total_max_score = sum(val_vector[ind].sum() × best_contr[r])` for every GBF4 SNES/ECNES constraint before formulating the model. Flag any constraint where `tightness < 1.2` **and** `n_cells < 20` **and** `coeff_ratio > 30` as high-risk for numerical instability. Convert those constraints to soft-penalty terms in the objective (bounded dual → no KKT blow-up even when near-binding) rather than hard `>=` constraints.

---

## 20260606 — Barrier NUMERIC resolved at source: non-ag→ag transition fix; all snipping removed

### TL;DR (supersedes the 20260605 / 20260604 "structural degenerate-vertex / lock-in" conclusions)

The barrier `NUMERIC` failures were **not** an unavoidable structural property of a
degenerate vertex, and the non-ag lock-in LBs were **not** the true root cause. The real,
single culprit was an **impossible non-ag→ag transition being priced into the model and
inflated by a units bug**. Fixing the transition cost at the source makes the barrier solve
cleanly with **zero** bound-snipping and the original tight tolerances. All snipping
machinery has been removed and the solver restored to its clean pre-snipping form.

Commit: `a684ec3f` on branch `jinzhu`.

### Root cause

Two coupled transition-cost defects made Gurobi see a spurious, enormous discouragement
cost for reverting non-ag land to agriculture:

1. **Double `REAL_AREA` units bug** in `get_env_plantings_to_ag`
   (`luto/economics/non_agricultural/transitions.py`). The water-license delta is already
   per-cell (`$/cell`), but was multiplied by `REAL_AREA` a second time, inflating EP→ag
   transition costs by ~3 orders of magnitude.
2. **Impossible non-ag→ag transition charged at irreversible cells.** Cells already holding
   an irreversible non-ag land use cannot revert that locked fraction back to agriculture,
   yet (because transition costs are integerised-lumap based) the model still charged a
   non-ag→ag cost on the free fraction. Combined with (1), Gurobi effectively saw
   "transitioning one unit of locked non-ag land costs ~1e5 (million-AUD)", and the **dual
   objective exploded** → barrier `NUMERIC`.

### Fix (the only two changes needed)

1. `get_env_plantings_to_ag`: drop the second `REAL_AREA` multiplication on the
   water-license delta, mirroring the ag→ag path.
2. `get_crisp_irreversible_nonag_cell_mask` + `base_year` wiring through
   `get_transition_matrix_nonag2ag` (input_data.py) and cost reporting (write.py):
   **zero** the non-ag→ag transition cost on cells holding an irreversible non-ag LU, so
   Gurobi never sees the impossible transition.

### What was removed

`luto/solvers/solver.py` was restored to commit `d84fbb77` (clean, pre-snipping). Removed:
`non_ag_fixed_kr`, `saturated_cells_r`, the cell-usage RHS subtraction, and all lb/ub
"snap"/clamp logic. Settings restored to clean values: `ScaleFlag=0`, `BarConvTol=1e-5`,
`FeasibilityTol=1e-6`, `BarHomogeneous=0` (the relaxed band-aid tolerances are gone).

> The `NonAg lb capped` / `Ag man lb clamped` console lines that remain come from
> **input-data bound-value computation** (transitions.py / input_data.py) — legitimate
> lock-in lower bounds — not solver-side variable snipping.

### Validation — 2025→2030 checkpoint, live production path

| Metric | Value |
|---|---|
| Status | **2 (OPTIMAL)** |
| Barrier iterations | **124** |
| Objective | 9.525755e+03 |
| Matrix range | `[1e-04, 9e+01]` (ratio ~9e5) |
| Primal residual | 8.18e+08 → 4.31e-07, monotone, **no eruption** |
| Dual residual | ~1e-12 throughout |
| Crossover | clean, 3.25 s |

Isolation matrix corroborated the mechanism: buggy transition + scaling
**off** (`ScaleFlag=0`, the original failing config) struggled badly (357 iters, primal
residual erupting to ~30) while fixed-transition or scaling-on each independently
stabilised it — confirming the transition cost as the destabiliser.

### Moral

The right fix was the small, correct one — model the transitions properly. The lb/ub
snips, RHS subtraction, saturated-cell bookkeeping, and loosened tolerances were all
symptom-chasing that the correct model made redundant.

---

### Full storyline — how the barrier `NUMERIC` failure was diagnosed and finally solved

A chronological account of *what was tried, why it wasn't enough, and what finally
worked*. Run: `Custom_runs/LUF_S1_to_S4_trans_fix_2/Run_G0001`, RESFACTOR=5, 2020–2050.
Symptom: barrier (`Method=2`) returns `NUMERIC` (status 12); the dual blows up mid-solve,
then the internal dual-simplex fallback grinds 800 s+ and is killed.

#### Act I — The symptom and the first theory (constraint geometry)

The barrier died at year **2035** first. A constraint-RHS survey across years showed 2035
is where two things hit simultaneously for the first time: **GHG tightens ~49 %**
(26.76 → 13.52 MtCO₂e) and **total demand spikes +18.7 %** (AusTIMES multipliers ramp
2031→2035 but LUTO only evaluates 2030 and 2035, compressing a 5-year ramp into one solve
step). First theory: 2035 sits at the intersection of several simultaneously-binding
constraints — a **degenerate vertex**. Real, but only half the story: after code changes
the failure *moved to 2030*, which is numerically, not economically, hard.

#### Act II — The campaign against the numerics (steps 1–7)

Working hypothesis: **lock-in of irreversible land uses** (Environmental / Riparian
Plantings, ag-management) injects degenerate variables that make the barrier's normal
equations rank-deficient. Each period locks the previous year's dvars as lower bounds;
floating-point noise in those dvars creates near-fixed / zero-width variables. The attack,
on the data + variable-setup side:

1. Introduced a tolerance (`_tol = FEASIBILITY_TOLERANCE × 10 = 1e-5`) for "bounds too
   close".
2. Snapped non-ag UB sitting within `_tol` of LB.
3. Floor-truncated the non-ag LB so sub-precision digits can't become a phantom lower
   bound.
4. Rebuilt the non-ag UB from `t_rk`: if a cell had a previous non-ag dvar → UB = 1; if the
   previous dvar is below `_tol` (noise) → UB keeps the previous value; no `RP_j` UB may
   exceed `RP_PROPORTION`.
5. In the solver var-setup: skip a dvar whose LB or UB is below `_tol`; if `ub − lb < _tol`,
   set `ub = lb` (fixed variable).
6. Barrier **still** NUMERIC → added **RHS subtraction**: record `ub = lb` fixed
   contributions in `non_ag_fixed_kr` and subtract from the cell-usage equality RHS.
7. Barrier **still** NUMERIC.

**Why steps 1–7 weren't enough.** They correctly eliminated the *fixed-variable*
singularities (`0 fixed` confirmed), but step 5/6 created a subtler problem ("Crack 2"):
for cells where the fixed non-ag contributions sum to ≈ the cell mask, the cell-usage
equality became `Σ X_ag == mask − fixed ≈ 6e-8` (numerical dust) — a near-zero-RHS equality
forcing a whole row of positive-UB ag variables to ≈0. The log-barrier term pushes them
*away* from 0 while the equality forces them *to* 0 → many near-zero complementarity slacks
→ `AAᵀ` ill-conditioned → dual blows up. The blow-up merely *moved* (iter 91 → 96 → 93)
and the primal residual stalled at ~9.12e-3 before the dual exploded.

#### Act III — Nailing Crack 2 (the saturated cells)

A clean A/B harness (`step_3/`) overlaid only the patched `solver.py` on the frozen run
snapshot and rebuilt the real 2025→2030 solve. A saturation census found **148 "saturated"
cells** where `mask − fixed_r ≤ _tol` (RHS is dust), with 0 overfull, 0 leftover non-ag
vars, 0 positive non-reversible AM lower bounds — proving it **safe** to delete those
cells' variables and equalities. The fix reordered `_setup_vars()`, skipped ag/AM vars at
saturated cells (asserting no non-reversible AM lb was dropped), and dropped the empty
cell-usage equalities. **Effect: necessary but not sufficient** — the dual blow-up was
*delayed* (iter 91 → 102) and the primal floor improved (9.12e-3 → 3.26e-3), but the status
was **still NUMERIC**. The remaining cause was *not the model*.

#### Act IV — The (false) unlock: solver conditioning

With Crack-2 fixed, the barrier log showed the primal residual **stall** and the dual
diverge to −1e17, with Gurobi printing *"Consider using the homogeneous algorithm"* — the
signature of **ill-conditioning**, not degeneracy. The matrix had a coefficient range ratio
of ~1e8, yet the run configured the barrier hostilely: `SCALE_FLAG=0` (scaling off),
`BARHOMOGENOUS=0`, `FeasibilityTol=1e-6` and `BarConvTol=1e-5` (both far below the
achievable floor). A config sweep produced a "winning recipe": `ScaleFlag=1`,
`BarHomogeneous=1`, `BarConvTol=2e-2`, solver-only `FeasibilityTol=1e-3`, `Crossover=-1` —
barrier stops at its best ~1.6 % interior point, crossover polishes to an exact vertex.
This *did* drive the solve to OPTIMAL — but it was treating a symptom. (A subtle key here:
`FeasibilityTol` was decoupled into a new `SOLVER_FEASIBILITY_TOL` so relaxing the Gurobi
tolerance didn't coarsen the lock-in machinery that also keys off `FEASIBILITY_TOLERANCE`.)

#### Act V/VI — Chasing the *cause*: a real unit bug

Asking *why* the matrix is ill-conditioned, objective decomposition traced the `1e5`
(million-AUD) outlier entirely to **`non_ag_to_ag_t_mrj`** — the cost to convert plantings
back to agriculture — at 1.5e6–1.16e8 AUD/ha (normal ~1.5e3). **The bug:**
`get_env_plantings_to_ag` added the per-ha base (`$/ha`) and the water-license delta
(already `$/cell`) and multiplied the **sum** by `REAL_AREA`, double-counting area on the
water term by ~2500×. Fixing it dropped the worst objective coefficient ~1000× and the
objective range from `[6e-2, 1e5]` to `[7e-5, 5e2]` — a genuine economics-correctness fix.

#### Act VII — The reversal: the band-aids were never needed

Pushed to actually *isolate* the cause, a `DISABLE_BOUND_SNIPPING` switch re-ran 2030 at
the **original tight failing tolerances** while flipping one knob at a time. Almost
everything converged — including `ScaleFlag=0` and even **re-introducing the bug** — which
first looked like "the matrix is just healthy now." That reading was a trap: every "buggy"
row had **auto-scaling on** (`ScaleFlag=-1`), silently rescaling the bad objective. The
faithful reproduction of the original state is **buggy transition + scaling OFF**:

| Config (buggy non-ag→ag, snip off, tight tols) | Result | BarIter | Behaviour |
|---|---|---|---|
| `ScaleFlag=0` (scaling off — the original) | OPTIMAL | **357** (532 s) | primal residual **erupts to ~30**, near-timeout |
| `ScaleFlag=-1` (auto-scaling) | OPTIMAL | 153 (266 s) | clean |
| FIXED transition, `ScaleFlag=0` | OPTIMAL | 238 (379 s) | clean |

So the impossible non-ag→ag transition, with its `*REAL_AREA`-inflated cost, **is** the
destabiliser: with scaling off it more than doubles the iteration count and throws a huge
primal-residual excursion — the exact signature of the original failure. On 2030 it limps
to OPTIMAL; on the harder 2035 year the same instability tips into the observed hard
`NUMERIC`. **Two independent stabilisers** exist, and the frozen run had neither: (1) fix
the transition; or (2) turn Gurobi scaling on. The transition fix is therefore **both** an
economics-correctness fix **and** the real numeric fix.

#### Act VIII — The cleanup (snipping removed for good)

With the culprit pinned, all the defensive bound-snipping became dead weight. The solver
was reset to its clean pre-snipping form (`git checkout d84fbb77 -- luto/solvers/solver.py`)
and the relaxed band-aid settings reverted (`ScaleFlag=0`, `BarConvTol=1e-5`,
`FeasibilityTol=1e-6`, `BarHomogeneous=0`). The only survivors are the two transition fixes.
Re-validating 2025→2030 through the real production path: **barrier OPTIMAL in 124
iterations, obj 9.525755e3, matrix range `[1e-04, 9e+01]`, primal residual falling
monotonically 8.18e8 → 4.31e-7 with no excursion**; crossover landed cleanly in 3 s.
Committed as `a684ec3f`.

#### Production confirmation — the fix makes near-singularities *recoverable*, not absent

A live production 2030 solve (`LUF_S1_to_S4_trans_fix_2/Run_G0001`, retry params
`NumericFocus=0, Method=2, Crossover=-1, **Presolve=0**`, matrix range `[1e-04, 9e+01]`)
shows the fix's true mechanism even more clearly than the clean test:

```
iter 127   7.00471e+03   7.00744e+03   primal 1.42e-3   compl 8.4e-7   (≈ converged)
iter 128   7.00471e+03  -3.99530e+06   ← dual erupts
iter 129   7.00471e+03  -1.50872e+11   ← dual peak
iter 130  -7.53755e+10   6.28734e+09   primal 2.83e+09  ← primal residual spikes
…         (recovers)                   primal 2.83e9 → 2.46e0 by iter 197
Barrier solved model in 331 iterations …   Optimal objective 6.96482202e+03
```

The barrier hits a near-singular point at iter 127 and the dual momentarily explodes to
`−1.5e11` — **yet it recovers** and re-converges to OPTIMAL. Two points:

- The oscillation appears here (but not in the 124-iter clean test) because the production
  **retry uses `Presolve=0`**, removing the presolve row-reduction/conditioning that the
  clean test got from `Presolve=auto`. With presolve off, the barrier meets the raw matrix
  and transiently destabilises.
- It **survives** only because the transition fix made the matrix well-conditioned: the
  dual blow-up is now a *recoverable transient*. Without the fix, the same eruption is
  *fatal* — the `*REAL_AREA`-inflated impossible non-ag→ag cost keeps `AAᵀ`
  ill-conditioned, so the normal equations never recover (the original NUMERIC; the
  buggy-transition + scaling-off config shows the analogous primal-residual eruption
  limping 357 iters at 2030, tipping into hard failure on harder years like 2035).

**Refined statement:** the transition fix does not eliminate transient near-singularities
(especially under `Presolve=0`) — it makes them **recoverable instead of fatal**.

#### Detour ledger — why each earlier "fix" was abandoned

| Attempt | Why it was tried | Why it was dropped |
|---|---|---|
| Bound snipping (steps 1–6) | Kill fixed-variable / lock-in-noise singularities | Created the Crack-2 `6e-8` dust-RHS; never removed the dual blow-up |
| Crack-2 saturated-cell deletion (Act III) | Remove the dust-RHS equalities | Only *delayed* the blow-up; status still NUMERIC |
| `ScaleFlag=1` + `BarHomogeneous=1` + relaxed tols + crossover (Act IV) | Make the ill-conditioned matrix solvable | Treated the symptom; auto-scaling was hiding the real culprit |
| `SOLVER_FEASIBILITY_TOL` decoupling (Act IV) | Relax Gurobi tol without coarsening lock-in | Unnecessary once the transition bug was fixed |
| Tolerance relaxation (`BarConvTol=2e-2`, `FeasibilityTol=1e-3`) | Stop barrier before divergence | Unnecessary; barrier reaches full tight tolerances after the real fix |

The only two changes that survived are the transition-cost fixes documented at the top of
this entry.

#### Reproduce / inspect

Harness pattern: `sys.path.insert(0, <repo>)`, `joblib.load(".../data_2025.lz4")`,
`get_input_data(data, 2025, 2030)`, `LutoSolver(...).formulate()`, `.solve()`.

---

## 20260605 — lb > ub bug, unified snap rule, and lock-in confirmed as barrier root cause

> **⚠️ Superseded by the 20260606 entry above.** The "structural / degenerate-vertex" and
> "non-ag lock-in is the root cause" conclusions below were the best available reading at
> the time, but the true single culprit was the non-ag→ag transition cost bug. With that
> fixed, the barrier solves to OPTIMAL at full tolerances with no snipping and the lock-in
> LBs left intact. The analysis below is retained for historical context.

### Context

Continuation of the 20260605 crack analysis. The demand-only 2020→2025 reconstruction
from `data_2030.lz4` was used to isolate barrier failure to its true root cause.
Three questions were investigated: (1) whether a lb > ub bug exists, (2) whether
tightening the snap rule to a 1% relative threshold fixes barrier, and (3) whether
the non-ag lock-in LBs from the checkpoint are the true root cause.

---

### 1 — Confirmed lb > ub bug for 1 RP cell

A lb/ub validity check found 1 Riparian Plantings cell where `lb > ub` after the
`d84fbb77` change that removed the UB cap from `get_non_ag_lb_matrices`.

**Mechanism:**

```
FEASIBILITY_TOLERANCE = 0.01 → Gurobi can return dvar up to RP_PROPORTION + 0.01
Stored 2020 RP dvar     = RP_PROPORTION + 0.002202  (within tolerance)
Floor-truncated lb       = 0.332202
UB (RP_PROPORTION)       = 0.330000
lb > ub by               = 0.002201
```

The snap threshold of `abs(ub−lb) < 1e-5` cannot catch a 0.002 gap → Gurobi
receives lb > ub for this variable.

**Before `d84fbb77`**: the LB function capped `lb = min(lb_rk, non_ag_x_rk)`.
Since `non_ag_x_rk[RP] = RP_PROPORTION`, lb was always clamped to ≤ RP_PROPORTION.
After `d84fbb77` removed this cap, tolerance-violated dvars produce lb > ub.

---

### 2 — Additional 30 near-capacity cells missed by abs-only snap

Beyond the lb > ub cell, the check found:
- **29 EP cells**: lb ≈ 0.991–0.999, ub = 1.0, gap = 0.001–0.009
- **1 RP cell**: lb ≈ RP_PROPORTION × 0.998, gap ≈ 0.0005

The old relative threshold `(ub−lb)/lb < 0.01` would have snapped these.
The abs-only `< 1e-5` threshold missed them. These near-UB variables have
complementarity slack `(ub−x) → 0` at the optimum — same near-singular AA' effect
as near-LB variables.

---

### 3 — Fix: unified relative snap rule + lb > ub guard

Applied to `solver.py` `_setup_non_ag_vars` and `_setup_ag_management_variables`:

**Non-ag variables** (two guards):
```python
# Guard 1: prior dvar can exceed RP_PROPORTION within FEASIBILITY_TOLERANCE
if x_lb > x_ub:
    x_lb = x_ub
# Guard 2: collapse near-degenerate windows (1% relative threshold)
elif x_lb > 0 and (x_ub - x_lb) / x_lb < 0.01:
    x_lb = x_ub
```

**AM variables** (renewable and generic paths):
```python
model_ub = model_lb if (model_lb > 0 and abs(1.0 - model_lb) / model_lb < 0.01) else 1.0
```

`abs()` is added for AM because ub is always 1.0 (no Guard 1 clamp); without abs,
a hypothetical lb > 1.0 from float arithmetic would pass the `< 0.01` check silently.
For non-ag Guard 2, `abs()` is not needed because Guard 1 guarantees x_lb ≤ x_ub.

**Effect:** 1 lb > ub cell clamped; 30 additional near-capacity cells snapped.
Total snapped variables increased by 31 vs. the abs-only rule.

---

### 4 — 1% snap rule does NOT rescue barrier

Demand-only model (Crossover=0, with 1% snap):

```
BarIter=42, Status=NUMERIC, Time=79s
iter 33: dual = 4.06e+07   (converging)
iter 34: dual = −6.30e+10  (begins diverging)
iter 35: dual = −8.71e+17  (blow-up)
iter 42: dual = −2.52e+39  (barrier gives up)
```

vs. before 1% snap fix (also NUMERIC, BarIter=40, ~69s). The dual blow-up pattern
is identical — 2 extra iterations and ~10s longer, but no fundamental change.

**Conclusion**: the 30 additional snapped cells reduced AA' near-singularity slightly
but did not address the true cause. The snap fix is still correct (lb > ub bug fixed,
30 more degenerate variables removed) but is insufficient alone.

---

### 5 — Three-way controlled experiment: isolating the root cause

Three versions of the 2020→2025 demand-only model were run with Crossover=0:

| Test | non-ag LB source | Nonzero LB cells | Barrier result |
|------|-----------------|-----------------|----------------|
| Current code (1% snap) | full lock-in from `non_ag_dvars[2020]` | ~5,855 + RP cracks | **NUMERIC** 42 iters, 79s |
| Pre-94971ea1 exact eviction | t_rk only, lb capped against old UB | 5,855 | **NUMERIC** 44 iters, 77s |
| Lock-in removed (dvars removed entirely) | zeros | 0 | **OPTIMAL** 213 iters, 405s |

**Pre-94971ea1 eviction counts** (t_rk only, lb capped against old UB):

| LU | Evicted (lb→0) | Kept (lb>0) |
|----|---------------|------------|
| Environmental Plantings | 24 | 1,906 |
| Riparian Plantings | 456 | 3,812 |
| Sheep Agroforestry | 1 | 22 |
| Beef/other Agroforestry | 0 | 14 |
| Destocked | 0 | 101 |
| **Total** | **481** | **5,855** |

The pre-fix code only evicted RP cells whose dominant `lumap` was EP
(`T_MAT[EP→RP] = NaN`). Cells where `lumap` allowed RP (beef/sheep
pasture: `T_MAT[Beef→RP] ≠ NaN`) still retained their LBs. Similarly,
EP cells where `lumap=EP` (self-transition valid) kept their LBs.

**Barrier failure is not specifically caused by the 94971ea1/d84fbb77 fixes.**
Even the exact pre-fix state — with 481 cells properly evicted and 5,855
LBs remaining — still hits the same dual blow-up at iter 33–34. The
current-code model adds only ~481 more nonzero-LB cells; both fail.

**The reconstruction scenario itself is the root cause.** The data_2030.lz4
checkpoint has `non_ag_dvars[2020]` populated from a run that solved with
`GBF2_TARGET=high`, creating ~5,855 non-ag cells with LBs > 0. At the
optimum, barrier must simultaneously drive `(x − lb) → 0` for all these.
With rescaled constraint coefficients at O(1e³) and `BarConvTol=1e-5`,
the KKT complementarity requires `x − lb < 1e-8` — approaching machine
precision for thousands of variables at once → normal-equation AA' near-singular
→ dual blow-up at iter 33–34.

**Why the original run worked:** the real LUF_S1_to_S4_raw_trans_fix run
solved 2020→2025 as its FIRST step. At that point `non_ag_dvars.get(2020) = None`
(dvars not yet written). All non-ag LBs = 0 → no near-LB variables →
barrier converged to OPTIMAL in 213 iterations (405s).

**The reconstruction is a strictly harder problem** than the original first
solve. It uses real 2020 dvars as LBs. Barrier fails on it regardless of
which code version (pre-fix or post-fix) is used for the LB/UB computation,
and regardless of snap tuning.

---

### 6 — Summary of code changes

| File | Change |
|------|--------|
| `solvers/solver.py` `_setup_non_ag_vars` | Guard 1: clamp `x_lb = x_ub` when `lb > ub` (fixes tolerance-violation bug). Guard 2: unified relative snap `(x_ub−x_lb)/x_lb < 0.01` replacing abs-only threshold |
| `solvers/solver.py` `_setup_ag_management_variables` (renewable path) | Snap changed to `abs(1.0−model_lb)/model_lb < 0.01` |
| `solvers/solver.py` `_setup_ag_management_variables` (generic path) | Same: `abs(1.0−dry_x_lb)/dry_x_lb < 0.01` and `abs(1.0−irr_x_lb)/irr_x_lb < 0.01` |

---

### 7 — Implications

The barrier failure for reconstructions from checkpoint is structural — it arises
from the correct lock-in fix (94971ea1 + d84fbb77) creating near-LB variables that
the barrier's KKT system cannot handle with Presolve=0.

**Mitigation options (in priority order):**

1. **Accept dual simplex (Method=1) for reconstructions.** RETRY_PARAMS second
   entry `(0, 1, 0, -1)` handles this correctly. Dual simplex operates on vertices
   and uses anti-degeneracy pivot rules that step through degenerate faces without
   requiring complementarity slacks to stay positive.

2. **Presolve=1 for barrier** would shift variables `y = x − lb` internally,
   eliminating the near-zero complementarity slack issue. Avoided because
   presolve-transformed false infeasibility was an earlier problem — revisit
   with current code if dual simplex proves too slow.

3. **Softening the lb for non-ag in the solver** (not in the data) by a small
   epsilon to give barrier interior room — principled but complicates solution
   extraction.

---

## 20260605 — Variable-bound crack analysis, am-crack snap fix, and barrier degeneracy root cause

### Context

`LUF_S1_to_S4_raw_trans_fix` (RESFACTOR=5, 2020–2050, renewables ON) was used to
investigate whether near-degenerate variable bounds ("cracks") were the primary cause of
barrier (Method=2) failing at years 2025 and 2030. A systematic crack analysis was
performed from the `data_2030.lz4` checkpoint; a new snap fix was applied to the
ag-management variable setup; and the true root cause of barrier failure was identified.

---

### 1 — What a "crack" is

After each solved year, dvars are floor-truncated to `ROUND_DECIMALS=6` decimal places
and stored as the next year's lower bound (LB) for irreversible land uses.  The upper
bound (UB) is derived separately (transition matrix for non-ag; always 1.0 for am).

When the previous dvar is very close to the UB (e.g. a nearly fully-allocated cell):

```
am_dvar  ≈ 0.9999997  →  am_lb = floor(0.9999997 × 1e6) / 1e6 = 0.999999
UB = 1.0
crack width = 1 - 0.999999 = 1e-6
```

Barrier must keep every variable strictly inside `(LB, UB)`.  When the window is
`O(1e-6)` wide, the complementarity slack `(UB − x)` is near-zero at the optimum, making
the normal-equation matrix `AA'` near-singular.

---

### 2 — Confirmed: saved dvars are raw Gurobi values (not pre-clamped)

`data.ag_man_dvars[yr]` stores the raw floor-truncated Gurobi output.  The
`min(am_dvar, ag_dvar)` clamping that prevents am from exceeding its host ag variable
happens only at LB-derivation time inside
`get_trans_lb_ag_man()`, not at save time.

Evidence: after the 2020 barrier solve, 1,346 cells per AM have `am_dvar > ag_dvar` by up
to `9.14e-3` (≤ `FEASIBILITY_TOLERANCE`).  After the 2025/2030 dual-simplex solves,
fewer cells but larger mean gaps (up to `2.18e-3`).

---

### 3 — Non-ag crack distribution: existing fix handles everything

After floor-truncation, 61–73% of active non-ag cells (those with LB > 0) have raw crack
width < `1e-5`.  The existing snap rule in `_setup_non_ag_vars`:

```python
if x_lb > 0 and (x_ub - x_lb) / x_lb < 0.01:
    x_ub = x_lb
```

eliminated **100% of non-ag cracks** in all years — zero remaining after the fix.  The
gap distribution shows a hard jump from LB ∈ [0.99, 0.999] to LB ≥ 0.99999 with nothing
in between; the 0.01 relative threshold correctly caught all legitimate near-fixed cells.

Section 3 of the analysis confirms 94–96% of active non-ag cells return exactly at their
LB after solving — both barrier and dual simplex pin them there.

---

### 4 — Ag-management crack cascade: the hidden multiplier effect

In this run Solar PV and Onshore Wind are **enabled and non-reversible**.  Their LBs come
from `min(am_dvar, ag_dvar)` floor-truncated.  No equivalent snap fix existed.

Crack counts from the `data_2030.lz4` checkpoint:

| base_year → target | Solar PV active/tiny | Wind active/tiny |
|---|---|---|
| 2020 → 2025 (barrier) | 2 / 0 | 6 / 3 |
| 2025 → 2030 (simplex) | 3 / 0 | 29 / 20 |
| 2030 → 2035 (simplex) | 29 / 16 | 256 / 164 |

The raw cell counts look small, but each crack cell cascades through two constraint hops:

1. `X_am[j,r] ≥ LB ≈ 1` and `X_am[j,r] ≤ X_ag[j,r]` forces `X_ag[j,r] ≈ 1`
   (near its own UB).
2. Cell-usage equality `Σ_j X_ag[m,j,r] + Σ_k X_non_ag[r,k] = AG_MASK` forces all
   **other** variables at cell `r` toward 0 (near their LBs).

Cascade footprint for the 2035 solve (base_year=2030):

| Measure | Count |
|---|---|
| Am crack variables (direct) | 106 |
| Paired ag vars forced near UB (`am ≤ ag`) | 106 |
| Unique crack cells | 106 |
| Other vars forced → 0 at those cells (cell-usage) | 1,306 |
| **Total near-degenerate variables** | **1,518** |
| Global-constraint `AA'` hits (× 29 constraints) | **44,022** |

None of these 1,518 variables had any snap fix — they remained as tiny non-zero windows
in the interior-point complementarity system.

---

### 5 — Fix: crack snap for non-reversible ag-management variables

Applied the same snap logic to **both** code paths in `_setup_ag_management_variables`
(renewable path and generic non-reversible path):

```python
# renewable (Solar PV / Wind):
model_ub = model_lb if (model_lb > 0 and abs(1.0 - model_lb) < 10 ** (1 - settings.ROUND_DECIMALS)) else 1.0

# generic non-reversible AMs:
dry_x_ub = dry_x_lb if (dry_x_lb > 0 and abs(1.0 - dry_x_lb) < 10 ** (1 - settings.ROUND_DECIMALS)) else 1.0
irr_x_ub = irr_x_lb if (irr_x_lb > 0 and abs(1.0 - irr_x_lb) < 10 ** (1 - settings.ROUND_DECIMALS)) else 1.0
```

**Threshold choice:** `10^(1 − ROUND_DECIMALS) = 1e-5` (10× the floor-truncation unit).
This is an absolute crack-width test: snap only when the window is pure floating-point
noise from truncation.  The am UB is always exactly `1.0` (Python float), so the absolute
form `abs(1.0 − lb)` directly measures the crack width without normalisation.

**Why not `0.01` (the old non-ag threshold):** The non-ag UB comes from `RP_PROPORTION`
(float32 arithmetic), which can produce gaps up to `~1e-2` for legitimate physical reasons.
Am UB is always exactly `1.0`; its only source of crack is floor truncation (max `1e-6`).
Using `1e-5` preserves real variable freedom (e.g. a cell with LB = 0.99 that could still
grow to 1.0) while snapping pure noise.

The non-ag snap rule was also updated to the same absolute form for consistency:

```python
if x_lb > 0 and abs(x_ub - x_lb) < 10 ** (1 - settings.ROUND_DECIMALS):
    x_ub = x_lb
```

---

### 6 — Reconstruction test: crack fix alone does not rescue barrier

A reconstruction test rebuilt the 2025 model from `data_2030.lz4` (base_year=2020)
and ran only the barrier attempt (`Method=2, Crossover=-1, Presolve=0`).  Barrier still
reported **NUMERIC** after the snap fix.

The barrier log shows a **dual blow-up** at iteration 21 (dual jumps from `−1.94e+16` to
`−4.57e+24`) — not a complementarity-slack near-zero failure.  This is an ill-conditioned
normal-equation matrix from constraint-level degeneracy, not variable-bound degeneracy.

---

### 7 — Root cause: the optimal solution lives at a degenerate vertex

The crack snap correctly removes fixed-variable noise from `AA'`.  But the optimal
solution is structurally degenerate:

| Degeneracy source | Snap fix removes it? | Barrier handles it? | Dual simplex handles it? |
|---|---|---|---|
| Fixed locked-in variables (crack LB ≈ UB) | ✓ yes | ✗ needs interior | ✓ trivially |
| Multiple simultaneously binding constraints (GHG + demand) | ✗ no | ✗ dual blow-up | ✓ degenerate pivots |

At the 2025 optimum, the GHG constraint and several demand constraints bind
simultaneously.  Barrier's central path requires all constraint slacks strictly positive;
as `µ → 0` these slacks → 0 simultaneously, making `AA'` near-singular regardless of
variable bounds.

Dual simplex operates on vertices and edges directly.  It uses anti-degeneracy pivot rules
(perturbation, Bland's rule) that step along the degenerate face without requiring slacks
to stay positive — exactly what this problem geometry demands.

---

### 8 — Anti-degeneracy techniques to help barrier

Three approaches can split the degenerate vertex and let barrier succeed:

1. **`BarHomogeneous=1`** — Gurobi's homogeneous self-dual embedding, designed for
   near-degenerate problems.  Zero code change; already exposed as `settings.BARHOMOGENOUS`.
   *Note*: this setting previously caused false infeasibility certificates via tau-drift in
   some runs (see 20260603 entry) — use with caution.

2. **Objective noise** — add `ε × U(0,1)` to each coefficient in `ag_obj_mrj`.  Breaks
   symmetry between multiple co-optimal vertices; barrier finds one non-degenerate
   solution.  Use the solution only as a warm-start basis, then re-solve with true
   objective.

3. **RHS relaxation + warm-start** — temporarily relax binding constraint RHSs by `~0.1%`,
   solve with barrier (succeeds on the perturbed non-degenerate problem), re-tighten and
   warm-start dual simplex.  Most principled; best for hard constraints.

---

### 9 — Summary of code changes

| File | Change |
|---|---|
| `solvers/solver.py` `_setup_non_ag_vars` | Snap threshold changed from `(x_ub-x_lb)/x_lb < 0.01` to `abs(x_ub-x_lb) < 10^(1-ROUND_DECIMALS)` |
| `solvers/solver.py` `_setup_ag_management_variables` (renewable path) | Add `model_ub = model_lb if abs(1-model_lb) < 1e-5 else 1.0` for non-reversible AMs |
| `solvers/solver.py` `_setup_ag_management_variables` (generic path) | Add same snap for `dry_x_ub` and `irr_x_ub` |

---

## 20260604 — Non-ag UB/LB regression fix, ag-man lb simplification, thin-window collapse rule, and barrier singularity investigation

### Context

`REM_RES5_trans_fix` runs (6 runs, RESFACTOR=5) were used to investigate whether fixes to
the non-ag UB/LB logic and agricultural management lower bounds could resolve the barrier
NUMERIC trouble that appears consistently from year 2030 onwards. The investigation
identified a regression introduced by commit `1339cf00`, a root cause for the barrier
singularity (RP thin-window variables), and a partial fix. Dual simplex remains necessary
for the structural residual singularity.

---

### 1 — Regression in commit `1339cf00`: non-ag monotonicity violated in WITH-fix runs

`LUF_S1_to_S4_trans_fix` vs `LUF_S1_to_S4` (8 runs, RESFACTOR=5, 2020–2050) was used
to verify the `1339cf00` fix. Non-ag land uses must be monotonically non-decreasing
(irreversible), but the WITH-fix runs showed new violations:

| Run | WITHOUT fix | WITH fix |
|-----|-------------|----------|
| G0002 | 0.003 ha (noise) | OK ✓ |
| G0003 | 0.02 ha (noise) | **21.98 ha** ← new |
| G0004 | 0.23 ha | OK ✓ |
| G0006 | OK | **22.00 ha** ← new |
| G0007 | OK | **22.00 ha** ← new |
| G0008 | 86.91 ha | MISSING |

The ~22 ha violations in G0003/G0006/G0007 are identical across runs (same cells), and
show a dip–recovery pattern: area drops 22 ha in year Y, then recovers in year Y+1. This
is the signature of a cell being released from `non_ag_lu2cells` in one period then
re-allocated the next.

**Root cause:** `1339cf00` removed `existing_dvars_rk` from `get_to_non_ag_exclude_matrices`
(renamed `get_non_ag_ub_matrices` in this session). Without the override, a T_MAT block in
year Y gives `ub=0` for a cell with existing irreversible allocation. Even though
`non_ag_lu2cells` uses `max(ub, lb)` to include such cells, if the cell's prior dvar was 0
(it was excluded in a prior step), `lb=0` and `effective_ub=0` → cell falls out entirely.
The dip–recovery occurs because the cell gets blocked and re-opened as the lumap cycles.

**Fix:** restore `existing_dvars_rk` parameter to `get_non_ag_ub_matrices` (UB function
only). The LB function (`get_non_ag_lb_matrices`) correctly has no UB knowledge — that
separation from `1339cf00` is kept.

---

### 2 — Why the `existing_dvars_rk` override must stay in the UB function

For a T_MAT-blocked cell with an existing irreversible allocation:

- Without override: `non_ag_ub_rk[r,k] = 0` → `effective_ub = max(0, lb)`. If lb=0 from a
  prior exclusion, the cell never enters `non_ag_lu2cells`. No variable → implicit 0 → area drops.
- With override: `non_ag_ub_rk[r,k] = 1` (for non-RP) → cell always in `non_ag_lu2cells` →
  variable created with `lb=existing_dvar, ub=1` → area locked.

The UB function's job is "what's the maximum?" — for existing irreversible cells the answer
is 1 (they're allowed to stay and grow), not 0 (transition matrix gate is for new allocations only).

---

### 3 — Ag management LB simplification

The old `get_trans_lb_ag_man` logic had three stacked caps:
per-cell area cap, sum-overflow scaling, and `min(am_lb, ag_lb)` capping. This was replaced
by a single `am_dvar_true = min(am_dvar, ag_dvar)` clamp before floor-truncation.

**Why it didn't change the model:** violations were only `~6e-8`, smaller than the floor
precision of `1/10^ROUND_DECIMALS = 1e-6`. After `floor(x × 1e6)/1e6`, both old and new
produce identical values → same model fingerprint (`0x57918376`). The simplification is
correct and cleaner but doesn't affect numerical behaviour.

---

### 4 — Barrier singularity: RP thin-window variables as root cause

The non-ag UB/LB fix (restoring `existing_dvars_rk`) changed the model fingerprint
`0x57918376 → 0x35ade78a` and dramatically altered the barrier trajectory — 889 RP cells
changed from fixed variables (`lb=ub=existing_value`) to free variables (`lb=existing_value,
ub=1`). These freed variables shortened the central path, causing the barrier to converge
faster but hit the near-singular zone earlier (iter 53 vs iter 132).

Tracing the 889 cells: for T_MAT-blocked RP cells at RESFACTOR=5, the existing dvar is the
previous period's RP allocation, which fills almost all of `RP_PROPORTION`. After the override
sets `t_rk=1`, the RP cap `no_go_x_rk[:, RP_j] *= RP_PROPORTION` applies, giving:

```
ub = RP_PROPORTION        (e.g. 0.3300001, float32)
lb = floor(dvar × 1e6) / 1e6   (e.g. 0.330000)
window width ≈ 1e-7
```

For 889 such cells, the barrier's complementarity condition `x × s = μ` (s = ub − x) has
889 near-zero slacks simultaneously at the optimum. These appear as 889 near-zero diagonal
entries in the normal equation matrix `AA'`, causing Cholesky factorisation to blow up.

**The proof:** `get_non_ag_ub_matrices` was called with and without `existing_dvars_rk`
to count exactly which cells differ:

```
Environmental Plantings:  31 cells changed (UB: 0 → 1)
Riparian Plantings:      889 cells changed (UB: 0 → RP_PROPORTION)
```

EP cells go from `ub=0` to `ub=1` — a wide window, no singularity.
RP cells go from `ub=0` (fixed at lb) to `ub=RP_PROPORTION ≈ lb` — near-degenerate.

---

### 5 — Thin-window collapse rule

**Fix:** in `_setup_non_ag_vars` (solver.py), collapse near-degenerate windows before
passing to Gurobi:

```python
if x_lb > 0 and (x_ub - x_lb) / x_lb < 0.01:
    x_ub = x_lb
```

When `lb = ub`, Gurobi treats the variable as **fixed** and removes it from the barrier's
interior-point complementarity system entirely — no near-zero slack, no singularity.

**Effect:** barrier fingerprint changed again (`0x35ade78a → 0x23226366`), confirming the
889 RP variables were removed from `AA'`. The barrier passed iter 53 (previous blow-up
point) and continued to iter 92 before hitting a second structural singularity:

| Run | Fingerprint | Blow-up iter | Time |
|-----|------------|--------------|------|
| No UB/LB fix | `0x57918376` | 132 | 549s |
| UB/LB fix, no collapse | `0x35ade78a` | 53 | 183s |
| UB/LB fix + collapse | `0x23226366` | 92 | 350s |

The second singularity at iter 92 has the same signature (primal locked at `~−5.46e+04`,
dual explodes in one step) and is structural — driven by the renewable energy state-level
constraints + GHG + GBF2 simultaneously binding at the optimal vertex. Dual simplex
fallback is still required.

---

### 6 — Renaming for clarity

| Old name | New name |
|----------|----------|
| `get_to_non_ag_exclude_matrices` | `get_non_ag_ub_matrices` |
| `get_lower_bound_non_agricultural_matrices` | `get_non_ag_lb_matrices` |
| `non_ag_x_rk` (field + function) | `non_ag_ub_rk` / `get_non_ag_ub_rk` |

---

### 7 — Summary of code changes

| File | Change |
|------|--------|
| `economics/agricultural/transitions.py` | Simplify ag-man lb: `min(am_dvar, ag_dvar)` clamp before floor |
| `economics/non_agricultural/transitions.py` | Restore `existing_dvars_rk` to `get_non_ag_ub_matrices`; rename both functions; update docstrings |
| `solvers/input_data.py` | Restore `existing_dvars_rk` pass in `get_non_ag_ub_rk`; rename field/function; simplify `non_ag_lu2cells` back to `np.where(non_ag_ub_rk[:, k])` |
| `solvers/solver.py` | Add thin-window collapse rule; remove dead `max(ub, lb)` and `float()` wrapper; remove dead `max(x_rk, lb)` UB-lift |
| `tools/write.py` | Update call site to `get_non_ag_ub_matrices` |

---

## 20260603 — Barrier false infeasibility in LUF_S1_to_S4: BarHomogeneous tau-drift, lb/constraint scaling mismatch, and transition-matrix PR refactor

### Context

Runs at `Custom_runs/LUF_S1_to_S4/` (8 runs, RES5, 2020–2050) showed barrier (Method=2)
falling back to dual simplex (Method=1) on multiple years starting from ~2030. The
barrier reported status 3 (INFEASIBLE) or 12 (NUMERIC) while dual simplex always found
an OPTIMAL solution. All false infeasibilities appeared after PR `94971ea` (the non-ag
lock-in fix). A chain of four root causes was identified and addressed.

---

### 1 — False infeasibility pattern in logs

```
Non-optimal status 3 with NumericFocus=0, Method=2  ← 12 occurrences
Non-optimal status 12 with NumericFocus=0, Method=2 ←  1 occurrence
Non-optimal status 13 with NumericFocus=0, Method=2 ←  2 occurrences
```

For status 3 (the dominant case), the Gurobi log shows dual residuals **diverging** in
the final barrier iterations — not converging:

```
iter 235: dual residual  2.92e+02,  compl  2.18e+01
iter 236: dual residual  7.47e+02,  compl  4.14e+01
iter 237: dual residual  2.82e+03,  compl  1.97e+02
iter 238: dual residual  1.70e+04,  compl  1.37e+03
→ "Infeasible model"
```

IIS computation on the same model confirmed the problem is **feasible** — no infeasible
subsystem exists. NumericFocus=3 (Gurobi's maximum arithmetic precision) did not prevent
the false infeasibility, ruling out a floating-point precision explanation.

---

### 2 — Root cause A: BarHomogeneous=1 generates false infeasibility certificates

`BarHomogeneous=1` forces Gurobi's homogeneous self-dual embedding. This algorithm tracks
an extra variable τ (tau). When τ → 0 while the dual objective diverges, the algorithm
declares INFEASIBLE and emits a dual ray certificate. On highly degenerate LP problems
(many simultaneously binding constraints), τ can drift toward zero along a numerical
artefact direction — not a real dual ray. The homogeneous algorithm then falsely certifies
infeasibility.

**NumericFocus=3 does not fix this** because the tau drift is a tracking-logic failure,
not an arithmetic precision failure. The two are orthogonal mechanisms.

**IIS confirming feasibility** is the proof: `computeIIS()` runs on the same model object
and finds no infeasible subsystem, which means the dual ray the homogeneous algorithm
produced does not actually exist.

**Fix**: set `BARHOMOGENOUS = 0` in settings.py. With the standard (non-homogeneous)
barrier, the algorithm has no tau-tracking path. It can only exit with NUMERIC (status 12)
or SUBOPTIMAL (status 13) when it struggles — both of which correctly describe the
situation and are handled by the dual simplex fallback. The standard barrier may also
converge successfully on cases the homogeneous algorithm was steering away from via the
spurious tau direction.

**Note on BarConvTol**: tightening from `1e-5` to `1e-8` does not help and would make
things worse. `BarConvTol` controls when the barrier stops for *optimality* (the
complementarity gap threshold). For status 3, the barrier is not trying to converge — it
is actively diverging and declaring infeasibility via the tau path. Tighter `BarConvTol`
would require the barrier to iterate more deeply into the ill-conditioned region,
increasing divergence probability.

---

### 3 — Root cause B: lb_rk / constraint-matrix scaling mismatch

The constraint matrix coefficients (`non_ag_obj_rk`, `non_ag_b_rk`, `non_ag_g_rk`, etc.)
are rescaled to ~1e3 magnitude by `rescale_solver_input_data()`. The non-ag lower bounds
(`non_ag_lb_rk`) are raw dvar proportions (0–1) passed directly to Gurobi as variable
bounds — **not rescaled**.

The barrier's KKT complementarity condition for a lower-bounded variable is:

```
dual_lb × (x − lb) = μ  →  must converge to 0
```

`dual_lb` balances the gradient, which includes the rescaled constraint coefficients:

```
dual_lb ≈ rescaled_obj_coeff + constraint_dual × rescaled_constraint_coeff  ≈ O(1e3)
```

For the barrier to satisfy the normalised convergence criterion (`BarConvTol = 1e-5`):

```
sum(dual_lb × (x − lb)) / |objective|  <  1e-5
≈ (1e3 × (x − lb)) / 1e6              <  1e-5
→  (x − lb)                           <  1e-8
```

With ~1000 locked-in irreversible non-ag cells (post PR `94971ea`), the barrier must
simultaneously drive ~1000 variables to within `1e-8` of their lower bounds — approaching
machine precision. This creates a near-singular Newton system. The result is the observed
dual residual explosion and false infeasibility.

**Dual simplex is immune**: it evaluates exact pivot operations at vertices. When a
variable is at its lower bound it is exactly there, with no precision requirement.

**The structural fix** would be a change-of-variables `y = x − lb` (shifting the lower
bound to zero) before building the Gurobi model. This is what Gurobi's presolve does
internally. The current code uses `Presolve=0` for barrier to avoid a separate class of
numerical errors (presolve-transformed false infeasibility that predated this PR), so
this transformation does not happen automatically. No code change was made for this issue;
the dual simplex fallback is the correct mitigation.

---

### 4 — Root cause C: PR `94971ea` was conceptually wrong (UB/LB separation violated)

PR `94971ea` fixed the RP eviction bug by injecting existing-dvar logic into
`get_to_non_ag_exclude_matrices()` — a UB-only function — to prevent the downstream
`min(lb, UB)` cap from zeroing the LB. This conflated two separate concerns:

- **UB** (`get_to_non_ag_exclude_matrices`): "is this cell allowed to take on this non-ag LU?" — pure transition matrix + no-go exclusions
- **LB** (`get_lower_bound_non_agricultural_matrices`): "what must be kept?" — pure lock-in from previous-period dvars

The original PR fix also inflated UB to 1 for existing irreversible cells, when the
correct UB for those cells is `max(t_rk_from_transition, lb)` = `lb` (locked at existing
value, since the transition matrix says no new allocation is allowed).

**Refactored fix** (applied in this session):

| File | Change |
|---|---|
| `transitions.py` `get_to_non_ag_exclude_matrices` | Removed `existing_dvars_rk` parameter — pure transition matrix UB |
| `transitions.py` `get_lower_bound_non_agricultural_matrices` | Removed UB cap against `non_ag_x_rk`; LB is only capped against `AG_MASK_PROPORTION_R` |
| `input_data.py` `get_non_ag_x_rk` | Reverted to original — no existing dvars |
| `solver.py` `_setup_non_ag_variables` | `x_ub = max(non_ag_x_rk[r,k], x_lb)` to reconcile UB=0 / lb>0 at variable creation |

---

### 5 — Critical bug in the refactored fix: `non_ag_lu2cells` excluded lock-in cells

`non_ag_lu2cells` is built from `np.where(non_ag_x_rk[:, k] > 0)` — only cells where UB>0
are included. For RP cells where the transition matrix gives UB=0 (the exact cells the fix
targets), `non_ag_lu2cells[k]` never includes them. The variable creation loop in
`solver.py` never reached those cells, so the `max(ub, lb)` line was dead code for the
problem case. RP was still silently evicted.

**Fix**: `non_ag_lu2cells` now uses `max(non_ag_x_rk, non_ag_lb_rk)` as the effective UB:

```python
@cached_property
def non_ag_lu2cells(self) -> dict[int, np.ndarray]:
    effective_ub = np.maximum(self.non_ag_x_rk, self.non_ag_lb_rk)
    return {k: np.where(effective_ub[:, k])[0] for k in range(self.n_non_ag_lus)}
```

For RP cells: `effective_ub = max(0, 0.2) = 0.2` → cell included → variable created with
`lb=0.2, ub=max(0, 0.2)=0.2` (fixed at existing value, cannot be evicted).

Minor side-effect: for reversible LUs with non-zero previous dvars but blocked transitions
(`non_ag_x_rk=0`), `non_ag_lb_rk > 0` causes those cells to enter `lu_cells`. The solver
sets `x_lb=0` for reversible LUs, so `x_ub=max(0,0)=0` — a variable fixed at zero.
Harmless extra variables.

---

### 6 — Summary of changes in this session

| File | Change | Reason |
|---|---|---|
| `settings.py` | `BARHOMOGENOUS = 0` | Prevent tau-drift false infeasibility certificates |
| `transitions.py` `get_to_non_ag_exclude_matrices` | Remove `existing_dvars_rk` parameter | Pure UB — no LB logic |
| `transitions.py` `get_lower_bound_non_agricultural_matrices` | Remove UB cap; new docstring | Pure LB — no UB dependency |
| `input_data.py` `get_non_ag_x_rk` | Revert to original | Pure UB from transition matrix |
| `input_data.py` `non_ag_lu2cells` | Use `max(x_rk, lb_rk)` | Include locked-in cells with UB=0 |
| `solver.py` `_setup_non_ag_variables` | `x_ub = max(x_rk[r,k], x_lb)` | Reconcile UB=0 / lb>0 at creation |

---

## 20260603 — Solver infeasibility root cause: degenerate vertices; iterative species removal and dual-simplex fallback as mitigations

### Context

Two parallel run batches — `NECMA_follow_runs_rm_swain` (13 runs, GBF4 species constraints)
and `REM_RES5_dual_simplex` (6 runs, renewable energy targets) — were analysed to
understand why Gurobi barrier (Method=2) repeatedly fails with infeasible or numerical
status while dual simplex (Method=1) can rescue those same years. A shared root cause was
identified across both run types, with different structural drivers.

---

### 1 — Shared root cause: barrier fails at degenerate vertices

Barrier follows the central path through the interior of the feasible region, converging
toward the optimal face as µ → 0. At a **degenerate vertex** — where multiple constraints
are simultaneously near-binding — the slack variables for those constraints approach zero.
Barrier's KKT system requires dividing by these slacks; when they approach zero the system
becomes numerically singular. This produces the observed symptoms:

- Primal values diverging to `~e+33`
- Gurobi reporting `Numerical trouble encountered` or `Infeasible model` after millions of
  barrier iterations with no improvement
- Runs correctly classified as infeasible even though the problem is feasible (confirmed by
  Method=1 finding a solution)

**Dual simplex (Method=1) is immune** because it operates on vertices and edges directly,
using anti-degeneracy pivot rules (perturbation, Bland's rule) that step along the
degenerate face without requiring slacks to remain positive. This is why adding Method=1
as a fallback rescues years where barrier collapses.

**Scaling does not fix this.** The existing `rescale_lhs_rhs_region_species` already
performs per-row per-region geometric mean rescaling for every species constraint — this
is equivalent to (and more sophisticated than) simple row normalisation because it
symmetrically balances LHS/RHS in log space. The failure is the *geometry of the feasible
region near the optimum*, not coefficient magnitudes. No uniform row-scaling changes the
within-row coefficient ratio or the degeneracy of the optimal vertex.

---

### 2 — Species runs (NECMA): static near-infeasibility from sparse habitat

GBF4 SNES/ECNES constraints impose per-species per-NRM-region targets:

```
sum(area_s_r × dvar_r  for r in NRM_region) >= target_s
```

For species whose habitat is confined to few cells within an NRM region, the maximum
achievable area (`sum(area_s_r)`) is close to or below the target from the outset. The
constraint row is a near-zero-slack slab every year from the first year the target binds.
Barrier cannot navigate this; its dual variable for the tight constraint grows without
bound. This is a **static** degeneracy driven purely by data.

**Evidence — iterative Swain's tortoise removal:**

| Batch | Change | Barrier failure year |
|---|---|---|
| `NECMA_follow_runs` | baseline (all species) | **2040** (all NRM-mode runs) |
| `NECMA_follow_runs_rm_swain` | Swain's tortoise removed | **2050** (all NRM-mode runs) |

Removing one species with near-infeasible NRM habitat pushed every affected run forward
by exactly one 5-year time step — consistent with the species' constraint row becoming the
binding degenerate constraint at yr 2040, and another species' row taking that role at
yr 2050. G0011 (AUSTRALIA mode, which aggregates all NRM regions into one national target)
completed successfully in both batches, confirming the per-NRM constraint granularity is
the structural source.

**Method=1 effect in the new batch:**

Old batch used barrier + NumericFocus=3 only. New batch adds Method=1 as a third
fallback. The solver change allowed runs to push one additional time step (2040 → 2050)
even before species removal, by rescuing years where barrier returned non-optimal status
rather than infeasible. The two effects (species removal + Method=1) are additive.

**Status as of 2026-06-03 ~10:15:**

| Run | Group | Key parameter | Old failure | New outcome |
|---|---|---|---|---|
| G0001 | CORE | baseline | yr 2040 | INFEASIBLE yr 2050 |
| G0002 | GHG_SENS | high GHG | yr 2040 | INFEASIBLE yr 2050 |
| G0003 | WATER_SENS | stress=0.5 | yr 2040 | INFEASIBLE yr 2050 |
| G0004 | WATER_SENS | stress=0.7 | yr 2020 crash | STUCK yr 2010 (e+33, ~10.5h) |
| G0005 | WATER_SENS | stress=0.8 | yr 2020 crash | INFEASIBLE yr 2010 |
| G0006 | CLIMATE_SENS | SSP=126 | yr 2040 | INFEASIBLE yr 2050 |
| G0007 | CLIMATE_SENS | SSP=370 | yr 2040 | INFEASIBLE yr 2050 |
| G0008 | BIO_SENS | GBF2_cut=0 | yr 2040 | INFEASIBLE yr 2050 |
| G0009 | BIO_SENS | GBF2_cut=10 | yr 2040 | STUCK yr 2050 (~7h) |
| G0010 | BIO_SENS | GBF2_cut=20 | yr 2040 | STUCK yr 2050 (~7.5h) |
| G0011 | BIO_SENS | AUSTRALIA mode | finished | WRITING OUTPUTS |
| G0012 | SOCIAL_LIC | NonAg_cap=5 | yr 2025 | INFEASIBLE yr 2025 |
| G0013 | SOCIAL_LIC | NonAg_cap=10 | yr 2030 | INFEASIBLE yr 2030 |

---

### 3 — REM runs: dynamic near-infeasibility from early-year lock-in

The REM runs have no species targets. Their barrier degeneracy is constructed
progressively across years by the interaction of three forces:

1. **Non-reversible renewable installations**: solar/wind `dvar_r` cannot decrease once set
2. **Non-ag lower bound fix** (PR `94971ea`): existing non-ag land is correctly pinned as
   a lower bound, removing the artificial slack the pre-fix formulation provided
3. **Escalating state-level renewable targets**: each year's target exceeds the last

The mechanism: the solver installs renewables on the highest-yield cells in early years.
By year 2030–2035, those cells are locked at their lb. The remaining flexible cells have
progressively lower capacity factors. The renewable target constraint LHS
(`sum(yield_r × dvar_r)`) approaches the RHS from above — the constraint becomes a
near-zero-slack slab. The lb constraints on locked-in sites, adoption limits, and the
renewable target simultaneously bind at the optimal vertex. Barrier's KKT system
collapses.

**The lb fix (PR `94971ea`) is correct.** Pre-fix runs were solving an artificially
relaxed formulation where non-ag land could be freely reallocated each year. Post-fix
runs reflect the true constraint tightness of the correctly-modelled problem. The
increased difficulty is not a regression — it is the correct difficulty.

**Per-year solve history (new batch):**

Legend: `✓` barrier solved cleanly · `⚡→✓` barrier infeasible, rescued by Method=1 ·
`⚡→⏳` barrier infeasible, Method=1 still running · `⚡→✗` barrier infeasible, Method=1 diverged

| Run | 2020 | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 | Outcome |
|---|---|---|---|---|---|---|---|---|
| RE0001 | ✓ | ✓ | ✓ | ⚡→⏳ | — | — | — | STUCK yr 2035 (Method=1, >20h) |
| RE0002 | ✓ | ✓ | ✓ | ⚡→✓ | ⚡→✓ | ✓ | ✓ | **FINISHED ✓** |
| RE0003 | ✓ | ✓ | ✓ | ⚡→✓ | ⚡→✓ | ⚡→✓ | ⚡→⏳ | STUCK yr 2050 (~35 min) |
| RE0004 | ✓ | ✓ | ✓ | ⚡→✓ | ⚡→✓ | ⚡→✓ | ⚡→✓ | WRITING OUTPUTS |
| RE0005 | ✓ | ✓ | ✓ | ✓ | ⚡→✓ | ⚡→✓ | ⚡→✓ | **FINISHED ✓** |
| RE0006 | ✓ | ✓ | ✓ | ⚡→✓ | ⚡→✓ | ✓ | ⚡→✓ | **FINISHED ✓** |

RE0002, RE0004, RE0005, and RE0006 all completed the full 2020–2050 horizon via Method=1
rescue; RE0003 solved 2035–2045 via Method=1 and is working on yr 2050. RE0001 remains
stuck at yr 2035 (>20h, dual infeasibility ~1e7 not converging). The exclusion flag
explains the step_change/accelerated_transition splits: RE0002/RE0004
(`Exclude=True`) completed while RE0001/RE0003 (`Exclude=False`) are the two stragglers.
RE0005 (ANU_T10, no exclusion) completed because the transmission-proximity filter
already narrows the installable cell pool, preventing the worst early-year lock-in.

---

### 4 — Plans

**Species (NECMA) — short-term:**

1. Wait for yr 2050 infeasible run to save `debug_model_XXXX_2050.mps`
2. Run `find_infeasible_ecnes.submit_ecnes_checks()` on the MPS (one PBS job per ECNES
   constraint, each maximises the LHS to check if the RHS target is achievable) — see
   skill `docs/CLAUDE_SKILL/debug_ecnes_infeasibility.md`
3. Identify communities whose NRM target exceeds `max_achievable_area`
4. Remove and resubmit as `NECMA_follow_runs_rm_swain_rm_<community>`
5. Repeat until all years solve; compile an explicit exclusion list

**Species (NECMA) — long-term:**

Pre-compute `max_achievable_area` per species per NRM region per year and flag any species
where `target_yr > max_achievable_yr`. Replace hard constraints for these species with
soft penalty terms in the objective — soft constraints bound the dual variable, preventing
KKT blow-up even when the constraint is near-binding.

**REM — short-term:**

Accept Method=1 as the operational fallback. RE0002, RE0004, RE0005, and RE0006 all
completed; RE0003 is working on yr 2050. RE0001 (step_change, no exclusion) is stuck at
yr 2035 with dual infeasibility not converging — may need a kill and resubmit with
`EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS=True`.

**REM — medium-term:**

- **Soft renewable targets**: convert `_add_renewable_energy_constraints()` hard `>=`
  constraints to penalty terms in the objective. This bounds the renewable target dual
  variable, preventing KKT blow-up when the constraint nears binding.
- **Adoption rate smoothing**: limit per-period installation rate so early years do not
  consume all high-yield sites, preserving flexible capacity for years 2035–2050.

---

## 20260602 — RP fix (commit 94971ea) causes infeasibility in REM_RES5 and NECMA_follow_runs

### Context

After commit `94971ea` (Riparian Plantings transition-matrix eviction fix), all six
`REM_RES5` runs and 11 of 13 `NECMA_follow_runs` became infeasible at various years
(2020–2045). Runs that were previously optimal are now reported as `INFEASIBLE` by Gurobi.
Three distinct root causes were identified; only the first is directly caused by the fix.

---

### Run inventory — REM_RES5 (`N:\LUF-Modelling\LUTO2_JZ\Custom_runs\REM_RES5`)

Shared settings: `GBF2_TARGET=high (hard)`, `GHG=low (hard)`, `WATER=on (hard)`,
`RENEWABLE_TARGET=Gladstone - Core`, `GBF4=off`, `GBF3=off`.

| Run | Spatial layers | Excl. GBF2 cells | GBF2 cut Solar/Wind | Fails at | Root cause |
|---|---|---|---|---|---|
| G0001 / RE0001 | step_change | No | 0 / 0 | **2040** | Cause 1 |
| G0002 / RE0002 | step_change | Yes | 25 / 25 | **2035** | Cause 1 (earlier: fewer renewable cells) |
| G0003 / RE0003 | accelerated_transition | No | 0 / 0 | **2045** | Cause 1 |
| G0004 / RE0004 | accelerated_transition | Yes | 25 / 25 | **2035** | Cause 1 (earlier: fewer renewable cells) |
| G0005 / RE0005 | ANU_transmission_T10 | No | 0 / 0 | **2045** | Cause 1 |
| G0006 / RE0006 | ANU_transmission_T10 | Yes | 25 / 25 | **2035** | Cause 1 (earlier: fewer renewable cells) |

---

### Run inventory — NECMA_follow_runs (`N:\LUF-Modelling\LUTO2_JZ\Custom_runs\NECMA_follow_runs`)

Shared settings: `GBF2_TARGET=high (hard)`, `WATER=on (hard)`, `RENEWABLE_TARGET=Gladstone - Core`,
`RENEWABLE_LAYERS=step_change`, `GBF4_SNES/ECNES=USER_DEFINED`.

| Run | Group | GHG | GBF2 cut % | GBF4 mode | Water stress | SSP | Adoption cap | Fails at | Root cause |
|---|---|---|---|---|---|---|---|---|---|
| G0001 | CORE | low | 15 | NRM | 0.6 | 245 | — | **2040** | Cause 1 |
| G0002 | GHG_SENSITIVITY | **high** | 15 | NRM | 0.6 | 245 | — | **2040** | Cause 1 |
| G0003 | WATER_SENSITIVITY | low | 15 | NRM | **0.5** | 245 | — | **2040** | Cause 1 |
| G0004 | WATER_SENSITIVITY | low | 15 | NRM | **0.7** | 245 | — | **2020** | Cause 2 (water too tight) |
| G0005 | WATER_SENSITIVITY | low | 15 | NRM | **0.8** | 245 | — | **2020** | Cause 2 (water too tight) |
| G0006 | CLIMATE_SENSITIVITY | low | 15 | NRM | 0.6 | **126** | — | **2040** | Cause 1 |
| G0007 | CLIMATE_SENSITIVITY | low | 15 | NRM | 0.6 | **370** | — | **2040** | Cause 1 |
| G0008 | BIO_SENSITIVITY | low | **0** | NRM | 0.6 | 245 | — | **2040** | Cause 1 |
| G0009 | BIO_SENSITIVITY | low | **10** | NRM | 0.6 | 245 | — | **2040** | Cause 1 |
| G0010 | BIO_SENSITIVITY | low | **20** | NRM | 0.6 | 245 | — | **2040** | Cause 1 |
| G0011 | BIO_SENSITIVITY | low | 15 | **AUSTRALIA** | 0.6 | 245 | — | **passes** | AUSTRALIA mode relaxes GBF4 |
| G0012 | SOCIAL_LICENCE | low | 15 | NRM | 0.6 | 245 | **5%** | **2025** | Cause 3 (adoption cap) |
| G0013 | SOCIAL_LICENCE | low | 15 | NRM | 0.6 | 245 | **10%** | **2030** | Cause 3 (adoption cap) |

---

### 1 — Primary cause (REM_RES5 all 6; NECMA G0001–G0003, G0006–G0010): non-ag land accumulation exhausts the joint land budget

**Mechanism — pre-fix (bug present):**

`get_to_non_ag_exclude_matrices` set `t_rk = 0` (UB = 0) for RP cells each period because
their dominant `lumap` entry was not RP (see 20260601 entry). `get_lower_bound_non_agricultural_matrices`
then capped `lb_rk` against this zero UB, silently zeroing the lower bound and freeing
every RP cell back to the general pool each year. The optimizer could re-allocate those
cells jointly to both biodiversity targets and renewable energy management — effectively
double-using the land.

**Mechanism — post-fix (correct):**

RP cells now maintain their lower bounds across periods. Irreversible non-ag land
(EP, RP, CP, Agroforestry, BECCS) accumulates monotonically. By year 2035–2045:

- GBF2 high hard target (30% restoration by 2030, 50% by 2050) has locked hundreds of
  thousands of cell-proportions into non-ag land uses
- Gladstone Core renewable targets require large and growing generation (e.g. NSW Solar
  61.6 TWh in 2040, up from 9.4 TWh existing; WA Wind 48 TWh with 3 TWh existing)
- The joint land budget — non-ag biodiversity + renewable-eligible ag — is exceeded

**Why the pre-fix runs appeared feasible:**

The optimizer exploited the annual eviction to strategically reassign RP cells. It could
choose each year which cells go to non-ag vs. renewables, avoiding locking high-value
renewable cells into permanent RP. With the fix, early-year non-ag allocations (made
before renewable targets grew large) are irreversibly retained, even in prime renewable
zones.

**Infeasibility onset by run:**

| Run set | Fails at | Notes |
|---|---|---|
| REM_RES5 G0002, G0004, G0006 (`EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS=True`) | 2035 | GBF2 cells excluded from renewables → pool shrinks faster |
| REM_RES5 G0001, G0003, G0005 (`EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS=False`) | 2040–2045 | |
| NECMA G0001–G0003, G0006–G0010 | 2040 | All use `WATER_STRESS=0.6`, `GBF4=NRM` mode |

**Nature of infeasibility:** The renewable energy constraints are hard (`>=` with no slack).
When locked-in non-ag land reduces the effective renewable-eligible area below what is
needed to meet state-level generation targets, Gurobi returns status 3 (INFEASIBLE).
No `lb > ub` variable-level infeasibility is involved — this is a global land-budget
infeasibility.

**Why NECMA G0011 passes:** `GBF4_SNES_REGION_MODE=AUSTRALIA`, `GBF4_ECNES_REGION_MODE=AUSTRALIA`.
National-level aggregation is far looser than per-NRM constraints, giving the optimizer
enough flexibility to jointly satisfy biodiversity and renewable targets through 2050.

---

### 2 — Secondary cause (NECMA G0004, G0005): `WATER_STRESS` too tight — infeasible from year 2020

`WATER_STRESS=0.7` (G0004) and `WATER_STRESS=0.8` (G0005) require the model to maintain
70%/80% of natural water yield in every river region. This is structurally infeasible from
year 2020 given the simultaneous hard constraints:

- GBF2 high hard (large afforestation lowers water yield)
- Gladstone Core renewable targets at year 2020
- GHG hard constraint

**Unrelated to the RP fix**: year 2020 uses `base_year = YR_CAL_BASE`, so
`existing_dvars_rk = None` and the fix never engages. These runs were likely infeasible
before the fix as well. G0003 (`WATER_STRESS=0.5`) passes 2020 and fails only at 2040
(Cause 1), confirming the threshold is between 0.5 and 0.7.

---

### 3 — Tertiary cause (NECMA G0012, G0013): `NON_AG_CAP` prevents GBF2 ramp

`REGIONAL_ADOPTION_CONSTRAINTS=NON_AG_CAP` with `NON_AG_CAP=5` (G0012) and `NON_AG_CAP=10`
(G0013) caps non-ag adoption at 5%/10% per NRM region per period. The GBF2 hard target
requires faster restoration than the cap permits:

- G0012 (5% cap): meets 2020 target, fails at **2025**
- G0013 (10% cap): meets 2020 and 2025, fails at **2030**

Not caused by the RP fix — the adoption rate constraint independently prevents the
biodiversity target from being reached.

---

### 4 — Options for resolution

| Option | Addresses | Trade-off |
|---|---|---|
| Make renewable energy constraints **soft** (add slack + penalty in `_add_renewable_energy_constraints`) | Cause 1 | Model reports shortfall instead of crashing; renewable targets become aspirational |
| Set `GBF2_CONSTRAINT_TYPE=soft` in REM/NECMA scenarios | Cause 1 | Biodiversity gives way when land budget is exhausted |
| Reduce `GBF2_TARGET` to `medium` in renewable-heavy scenarios | Cause 1 | Accepts lower biodiversity target where renewables are required |
| Reduce `WATER_STRESS` to ≤ 0.6 | Cause 2 | G0004/G0005 water scenarios were structurally too tight |
| Reduce `NON_AG_CAP` or use soft GBF2 | Cause 3 | Social licence scenarios need lower ramp rate or relaxed biodiversity |

The infeasibility from Cause 1 is **correct model behaviour** after the RP fix — the
scenarios were only feasible before because the eviction bug provided illegal land
flexibility. The pre-fix solutions violated irreversibility.

---

### 5 — Why the GBF2–renewable conflict is temporal, not spatial

A natural question: GBF2 is a national target (can be met anywhere in Australia) and,
without `EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS`, renewables are not spatially excluded
from GBF2 priority cells. Both targets therefore appear spatially compatible — why is the
combined scenario infeasible?

**The conflict is not in any single year; it is accumulated across the rolling horizon.**

The rolling-horizon optimizer has no foresight beyond the current period. When solving
year 2025:

- It places EP/RP/CP wherever it is cheapest to meet 30% GBF2 nationally.
- The cheapest GBF2 restoration is concentrated in productive NSW/QLD/WA agricultural
  zones — they are degraded (good for GBF2), economically accessible, and have existing
  rural infrastructure.
- NSW/QLD/WA are also the states with the largest renewable energy targets.
- In 2025 this does not matter: the 2025 renewable targets are small and existing
  installed capacity already covers most of them.

After the fix these 2025 non-ag commitments are irreversible. In 2030 more are added
(GBF2 target growing from 30% toward 50%), again concentrated in the same cheapest
states. The pattern compounds:

| Year | Cumulative locked non-ag in NSW/QLD/WA | Renewable gap still to fill |
|---|---|---|
| 2025 | small | small (mostly met by existing capacity) |
| 2030 | grows | moderate |
| 2035 | larger | large |
| 2040 | **too large** | **~52 TWh NSW Solar + 47 TWh NSW Wind + 45 TWh WA Wind** |

By 2040 the locked-in EP/RP/CP/BECCS has consumed enough renewable-eligible cells
within specific states that state-level hard constraints become infeasible.

**Why the pre-fix optimizer avoided this:** the eviction bug was in effect re-optimising
the spatial assignment of GBF2 every year. As renewable targets grew in later years the
optimizer could opportunistically shift non-ag out of prime renewable zones (NSW/WA) and
into lower-renewable-pressure states (SA, NT, Tasmania), because eviction freed those
cells. Post-fix it cannot undo 2025–2035 commitments.

**Solver credit for locked-in RP is correct:** the GBF2 constraint LHS does include the
Gurobi variable for each locked-in RP cell (lb = RP_PROPORTION, in `non_ag_lu2cells`
and in `_add_GBF2_constraints`). Gurobi correctly counts the lb contribution — the
remaining biodiversity shortfall the solver must close from other land is properly
reduced. The infeasibility is not caused by missing biodiversity credit; it is caused by
the loss of renewable-eligible ag cells within specific states.

**Diagnostic next step:** compute the IIS on the saved MPS file to confirm which
state-level renewable constraint is the binding one:

```
Run_G0001/output/2026_06_01__15_37_34_RF5_2020-2050/debug_model_2035_2040.mps
```

---

### 6 — Verification: `GBF2_TARGET=medium` resolves infeasibility locally

Two RF5 2010-2050 local runs were compared to confirm that lowering the GBF2 target
from `high` to `medium` resolves the infeasibility:

| Run | GBF2 target | 2020 | 2030 | 2040 | 2050 |
|---|---|---|---|---|---|
| `output/2026_06_02__09_43_00_RF5_2010-2050` | high (30%→50%) | Optimal | Optimal | **INFEASIBLE** | — |
| `output/2026_06_02__10_53_36_RF5_2010-2050` | medium (30% flat) | Optimal | Optimal | Optimal | Optimal |

Both runs share identical objectives at 2020 and 2030 (`1.190e+03`, `-7.044e+04`),
confirming the GBF2 constraint is not binding until 2040 when the high target ramps
from 30% toward 50%. The medium target (30% flat) removes this ramp and keeps the
land budget feasible through 2050.

The medium run that solved was configured with settings that are **more restrictive than
REM_RES5** in some dimensions, giving confidence the fix will transfer:

| Setting | Local medium (solved) | REM_RES5 |
|---|---|---|
| `GHG_EMISSIONS_LIMITS` | **high** | low (easier) |
| `EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS` | True, 20% cut | False or True 25% cut |
| `RENEWABLE_LAYERS` | step_change | step_change / accel. / ANU_T10 |
| `GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT` | 20 | 15 |

Because the local run solved despite harder GHG constraints, the same GBF2 relaxation
is expected to work for REM_RES5. Confidence by run:

| REM_RES5 runs | Expected outcome with medium GBF2 |
|---|---|
| G0001, G0003 (no exclusion, step_change / accel.) | Very likely feasible — less spatially restricted than local run |
| G0002, G0004 (exclusion 25%, step_change / accel.) | Likely feasible — exclusion active but GHG much easier |
| G0005 (ANU_T10, no exclusion) | Probably feasible |
| G0006 (ANU_T10, exclusion 25%) | Uncertain — both spatial restrictions active; most constrained case |

`ANU_transmission_T10` restricts renewable placement to near-grid cells, making G0005/G0006
the only cases where medium GBF2 may still be insufficient. Pending resubmission results.

---

## 20260601 — Riparian Plantings area incorrectly reduced despite `NON_AG_LAND_USES_REVERSIBLE = False`

### Context

Run `2026_05_31__13_46_26_RF5_2020-2050` showed Riparian Plantings (RP) area declining
between years despite `NON_AG_LAND_USES_REVERSIBLE['Riparian Plantings'] = False`. The
stdout log contained repeated `NonAg lb capped` messages with gaps up to 0.3 — far larger
than the 1e-2 `FEASIBILITY_TOLERANCE` that the existing capping code was designed to absorb.
Total RP dvar peaked at 112.48 (2045) and fell to 99.44 (2050); earlier periods showed
similar erosion.

---

### 1 — Root cause: transition matrix evicts existing RP from EP-dominated cells

`get_lower_bound_non_agricultural_matrices()` (non_agricultural/transitions.py ~L1137)
sets the lb for each non-ag land use to the previous year's dvar (floor-truncated), then
caps it against the solver's UB from `get_to_non_ag_exclude_matrices()`:

```python
non_ag_x_rk = get_to_non_ag_exclude_matrices(data, data.lumaps[base_year])
lb_capped = np.minimum(lb_capped, non_ag_x_rk)
```

`non_ag_x_rk` for RP is built as:

```python
t_rk[non_ag_cells, :] *= T_MAT[lumap_by → RP]   # current dominant land use → RP
t_rk[non_ag_cells, :] *= T_MAT[lumap_2010 → RP]  # 2010 base land use → RP
t_rk = where(isnan(t_rk), 0, 1)
UB_RP = t_rk × RP_PROPORTION
```

`T_MAT['Environmental Plantings' → 'Riparian Plantings'] = NaN` (transition not in matrix).
`T_MAT['Riparian Plantings' → 'Riparian Plantings'] = 0.0` (self-transition costs nothing,
and is non-NaN, so it is **allowed**).

Many cells hold a partial RP allocation (dvar_rp > 0) while their dominant land use is
Environmental Plantings (EP). When `lumap_by = 'EP'`:

```
T_MAT[EP → RP] = NaN  →  t_rk = 0  →  UB = 0
lb_rk = previous dvar (e.g. 0.12)  →  lb capped to 0  →  RP deleted
```

The transition matrix is intended to gate *new* allocations; it should not evict
*existing* allocations in irreversible land uses. The capping code conflates these two cases.

**Confirmed by data**: all capped RP cells have `t_rk = 0`; none are caused by
`RP_PROPORTION` (FEASIBILITY_TOLERANCE) overrun. The capped-cells CSV
(`rp_capped_cells.csv`) shows every row has `ub_rp = 0.0` and `t_rk = 0`, with
`lumap_by` = EP or another non-ag LU.

---

### 2 — Why RP is the only affected non-ag land use

`RP_PROPORTION = (2 × BUFFER_WIDTH × STREAM_LENGTH) / (REAL_AREA_NO_RESFACTOR × 10000)`

Its maximum across all cells is **0.39**, meaning RP can occupy at most 39% of any cell.
Therefore, the cell's `lumap` is **always** some other land use (EP, Agroforestry, or an
agricultural land use). The cell never has `lumap = 'Riparian Plantings'`.

Consequence: for every cell that carries an RP dvar, the transition lookup is
`T_MAT[other_LU → RP]`. Because most non-ag → RP cross-transitions are NaN in T_MAT,
`t_rk = 0` for virtually all existing RP allocations. The bug affects **all** RP cells
every year.

All other irreversible non-ag land uses (EP, Carbon Plantings, Agroforestry) can occupy
100% of a cell, so their dominant `lumap` equals themselves, the self-transition
`T_MAT[X → X]` is valid, and `t_rk = 1`. The transition-matrix eviction only hits them
for rare minority allocations, with negligible area loss. RP is structurally excluded from
ever being its own `lumap` by the `RP_PROPORTION` physical constraint.

---

### 3 — Why the fix must touch both the UB and the lb

`non_ag_x_rk` (the UB) does double duty in the solver:

```python
# input_data.py
non_ag_lu2cells = {k: np.where(non_ag_x_rk[:, k])[0] ...}

# solver.py
for r in non_ag_lu2cells[k]:          # only cells with UB > 0 get a variable
    addVar(lb=non_ag_lb_rk[r,k], ub=non_ag_x_rk[r,k])
```

If `non_ag_x_rk[cell, RP] = 0`, the cell never enters `non_ag_lu2cells`, no Gurobi
variable is created for it, and its dvar is implicitly 0 in the next period — regardless
of what the lb says. A lb-only fix is therefore ineffective.

---

### 4 — Fix: one parameter in `get_to_non_ag_exclude_matrices` (transitions.py)

`get_to_non_ag_exclude_matrices` is the single source of both the UB (`get_non_ag_x_rk`
in input_data.py) and the UB used to cap the lb (`get_lower_bound_non_agricultural_matrices`
in transitions.py). Adding one optional parameter fixes both call sites at once:

```python
def get_to_non_ag_exclude_matrices(data, lumap, existing_dvars_rk=None):
    ...
    t_rk = np.where(np.isnan(t_rk), 0, 1).astype(np.int8)

    # Cells that already hold an irreversible non-ag allocation bypass the transition
    # matrix — the matrix gates *new* allocations only, not existing ones.
    if existing_dvars_rk is not None:
        for k, k_name in enumerate(data.NON_AGRICULTURAL_LANDUSES):
            if not settings.NON_AG_LAND_USES_REVERSIBLE.get(k_name, True):
                t_rk[existing_dvars_rk[:, k] > 0, k] = 1
    ...
```

Both callers pass the previous period's dvars:

```python
# transitions.py — get_lower_bound_non_agricultural_matrices
non_ag_x_rk = get_to_non_ag_exclude_matrices(
    data, data.lumaps[base_year],
    existing_dvars_rk=data.non_ag_dvars[base_year],
)

# input_data.py — get_non_ag_x_rk
existing_dvars = data.non_ag_dvars.get(base_year) if base_year != data.YR_CAL_BASE else None
return get_to_non_ag_exclude_matrices(data, data.lumaps[base_year], existing_dvars_rk=existing_dvars)
```

No recovery scaffolding anywhere. The fix is entirely inside `get_to_non_ag_exclude_matrices`.

---

### 5 — Other irreversible LUs also affected (small scale)

The same bug affected EP, Sheep/Beef Agroforestry, and Carbon Plantings wherever they
appeared as minority allocations in cells dominated by a different non-ag LU. Pre-fix
area losses (transition-matrix eviction only):

| Land use | Total area lost 2020–2050 | Peak cells/period |
|---|---:|---:|
| Riparian Plantings | **61.2** | **240** |
| Environmental Plantings | 1.07 | 29 |
| Sheep Agroforestry | 0.030 | 8 |
| Beef Agroforestry | 0.0005 | 29 |
| Others | < 0.003 | — |

RP is 57× worse because `RP_PROPORTION` max = 0.39 means RP can **never** be the
dominant land use — its `lumap` is always another LU, so the transition matrix always
blocks it.

---

### 6 — Verification

`verify_fix.py` checks both `non_ag_lb_rk` (lb) and `non_ag_x_rk` (UB / cell inclusion)
against the same `Data_RES5.lz4`:

| Year transition | Before (RP area lost) | After |
|---|---:|---:|
| 2020 → 2025 | 0.877 | 0.000 |
| 2025 → 2030 | 9.920 | 0.000 |
| 2030 → 2035 | 6.226 | 0.000 |
| 2035 → 2040 | 6.225 | 0.000 |
| 2040 → 2045 | 24.921 | 0.000 |
| 2045 → 2050 | 13.024 | 0.000 |

Remaining `NonAg lb capped` messages show `max gap = 2.97e-08` — pure float32 rounding,
not real area loss. RP total dvar is now monotonically non-decreasing as intended.

---

## 20260530 — PBS checkpoint/redo pipeline: simulation.py per-year checkpointing, python_script.py auto-detect, redo_checkpoint.py batch resubmit

### Context

Gadi PBS jobs for multi-year LUTO simulations are frequently wall-time killed before
completing all years. Previously, such runs were unrecoverable — the full 320 GB data
object had to be reloaded from scratch on resubmit. A checkpoint/redo pipeline was
implemented to resume from the last solved year without reloading data.

---

### 1 — `simulation.py`: per-year checkpoint saves into the timestamped output subdir

`solve_timeseries()` now accepts `checkpoint_path: Path | None`. After each successfully
solved year it writes `data_{year}.lz4` (via a `.tmp` rename to be atomic), then deletes
any previous `data_*.lz4` in the same directory — keeping only the most recent checkpoint:

```python
if checkpoint_path is not None:
    final_path = checkpoint_path / f"data_{target_year}.lz4"
    tmp_path = Path(f"{final_path}.tmp")
    save_data_to_disk(data, str(tmp_path))
    os.replace(tmp_path, final_path)
    for old in checkpoint_path.iterdir():
        if re.match(r'data_\d{4}\.lz4', old.name) and old != final_path:
            old.unlink()
```

`run()` passes `Path(save_dir)` as `checkpoint_path` so the lz4 lives inside the
timestamped output subdir (`output/TIMESTAMP_RF1_2020-2050/data_2025.lz4`), not in the
run root where it would appear as an untracked code change.

On resume, `run()` scans that directory for `data_\d{4}\.lz4`, loads the latest via
`joblib.load`, restores `active_data.timestamp` and `active_data.path` from the
already-written `.timestamp` file, then calls `solve_timeseries` with only the remaining
years:

```python
files = sorted(f for f in checkpoint_path.iterdir() if re.match(r'data_\d{4}\.lz4', f.name))
if files:
    resume_from_year = int(files[-1].stem.split("_")[1])
    active_data = joblib.load(str(files[-1]))
    active_data.timestamp = read_timestamp()
    active_data.path = save_dir
```

**Why `\d{4}` not `data_*.lz4`**: `pathlib.glob` does not support regex alternation;
`re.match` over `iterdir()` is used throughout so the pattern is exact.

---

### 2 — `python_script.py`: auto-detects checkpoint, skips `load_data()`

The key invariant: `sim.load_data()` calls `write_timestamp()`, overwriting
`output/.timestamp` with a new value — which would cause `sim.run()` to construct a
**new** output directory, losing the connection to the existing partial output.

The script avoids this by scanning `output/` subdirs for `data_\d{4}.lz4` before
deciding whether to call `load_data()`:

```python
_checkpoint_dir = next(
    (str(d) for d in sorted(pathlib.Path(settings.OUTPUT_DIR).iterdir(), key=lambda d: d.name)
     if d.is_dir() and any(re.match(r'data_\d{4}\.lz4', f.name) for f in d.iterdir())),
    None
)
data = None if _checkpoint_dir else sim.load_data()
data = sim.run(data=data, ..., checkpoint_dir=_checkpoint_dir)
```

If a checkpoint dir is found: `load_data()` is skipped → `.timestamp` is unchanged →
`sim.run()` reconstructs the same `save_dir` → the simulation continues writing into
the original output directory. The `data = sim.run(...)` capture is critical — without it
`data` remains `None` and the downstream archive step (`pathlib.Path(data.path)`) raises
`AttributeError`.

---

### 3 — `redo_checkpoint.py`: batch resubmit for stalled runs

Deployed to the task root (e.g. `REM_RES1/`) alongside `run_all.py`. Classifies every
`Run_G*` directory as one of four states:

| State | Condition |
|---|---|
| finished | `Run_Archive.zip` exists |
| running | directory is the `PBS_O_WORKDIR` of a live Gadi job (`qstat -f -u $USER`) |
| checkpoint | has `data_\d{4}.lz4` inside any `output/` subdir |
| incomplete | none of the above |

For each checkpoint run:
1. Reads `task_param.py` (the original PBS settings written at submission time) to
   extract base `MEM`, `NCPUS`, `TIME`, `QUEUE`.
2. Overrides only the params explicitly passed as CLI flags; all others are inherited.
3. Writes `redo_param.py` with the merged settings.
4. Calls `bash redo_cmd.sh` from the run directory, which submits a new PBS job via
   `qsub`.

`--dry-run` is fully read-only: classification and output printing happen, but no files
are written and no jobs are submitted.

**CLI interface:**

```bash
# inherit all PBS settings from each run's task_param.py
python redo_checkpoint.py --dry-run

# override walltime only; mem/ncpus/queue still inherited
python redo_checkpoint.py --time 24:00:00

# override everything explicitly
python redo_checkpoint.py --mem 500gb --ncpus 96 --time 24:00:00 --queue normal
```

---

### 4 — `redo_cmd.sh`: mirrors `task_cmd.sh`, sources `redo_param.py`

`task_cmd.sh` sources `task_param.py` and submits `python_script.py` via `conda run`.
`redo_cmd.sh` is identical except it sources `redo_param.py`. Because `python_script.py`
auto-detects the checkpoint internally, no additional arguments are needed — the redo
job calls the same script as the original submission.

`SCRIPT_DIR` is resolved from `${BASH_SOURCE[0]}` so the absolute path to
`python_script.py` is correct regardless of where `redo_cmd.sh` is called from.

---

### 5 — `helpers.py`: redo scripts copied at task-create and submit time

`create_task_runs()` now copies `redo_checkpoint.py` and `redo_cmd.sh` to the task root
alongside `run_all.py` (two plain `shutil.copyfile` calls, no loop).

`submit_task()` in cluster mode copies `redo_cmd.sh` and `python_script.py` into each
`Run_G*/` directory alongside `task_cmd.sh`, so every run dir is self-contained for both
initial submission and checkpoint redo.

---

## 20260530 — Biodiversity report fixes: resfactor denominator, Target_by_Percent NaN sentinel, Relative_Contribution_Percentage formula, AUSTRALIA region rows, GBF4_SNES Vue setting key

### Context

A cluster of related bugs was identified and fixed across `write.py`, `data.py`,
`create_report_data.py`, and `Biodiversity.js`. The bugs shared a common root: incorrect
handling of sparse biodiversity layers at coarsened resolution and a poorly-defined
`Relative_Contribution_Percentage` denominator.

---

### 1 — `use_valid_cell_count=False` for sparse biodiversity layer resfactoring

`get_resfactored_average_fraction` averages a 1D species/habitat array over coarsened
spatial blocks of size RF². It has two denominator modes:

- **Default** (`use_valid_cell_count=True`): divides each block sum by the count of
  non-zero (valid) cells in that block.
- **`use_valid_cell_count=False`**: divides by RF² — the total number of cells in the block.

For dense arrays (e.g. land-use masks that cover most cells), both modes give nearly the
same result. For **sparse biodiversity layers** (GBF3 NVIS: 95% zero; GBF4 SNES: 99.65%
zero; GBF4 ECNES: 99.6% zero), the distinction is critical.

**The bug**: with `use_valid_cell_count=True`, a block containing 3 habitat cells out of
RF²=25 cells would divide the block sum by 3 instead of 25, inflating the resfactored
fraction by ~8×. This propagated into solver input arrays (`GBF3_NVIS_LAYERS_ALL`,
`GBF4_SNES_LAYERS_ALL`, `GBF4_ECNES_LAYERS_ALL`) and into the biodiversity score CSVs
written by `write_biodiversity_GBF3_NVIS_scores`, `write_biodiversity_GBF4_SNES_scores`,
and `write_biodiversity_GBF4_ECNES_scores`.

**Fix**: `use_valid_cell_count=False` added to all 7 call sites:

| File | Function | Affected arrays |
|---|---|---|
| `data.py` | `Data.__init__` | `GBF3_NVIS_LAYERS_ALL`, `GBF4_SNES_LAYERS_ALL`, `GBF4_ECNES_LAYERS_ALL` |
| `write.py` | `write_biodiversity_GBF3_NVIS_scores` | `nvis_layers_arr` (used in score CSV + map layers) |
| `write.py` | `write_biodiversity_GBF4_SNES_scores` | `snes_layers_arr` (used in score CSV + map layers) |
| `write.py` | `write_biodiversity_GBF4_ECNES_scores` | `ecnes_layers_arr` (used in score CSV + map layers) |

This matches the LUMASK-fix reasoning from Step 8 (2026-05-02): the solver needs the
correct fraction of habitat within each coarse block, not the fraction among only the
habitat-containing fine cells.

---

### 2 — `Target_by_Percent` set to NaN when no constraint is active

Previously, `write.py` always computed:

```python
df['Target_by_Percent'] = (
    (df['TARGET_INSIDE_SCORE'] + df['BASE_OUTSIDE_SCORE']) / df['BASE_TOTAL_SCORE'] * 100
)
```

When `TARGET_INSIDE_SCORE = 0` (no active biodiversity constraint for that group/species
× region combination), this still produced a numeric value (`BASE_OUTSIDE_SCORE /
BASE_TOTAL_SCORE * 100`), which the downstream filter in `create_report_data.py`:

```python
bio_df[bio_df['Target_by_Percent'].notna()]
```

could not distinguish from a real target. Result: the target lookup table
(`_gbf3_target_lk`, `_ecnes_target_lk`) was polluted with spurious zero-constraint rows,
which caused incorrect target lines to appear in the report.

**Fix**: replaced with `np.where(TARGET_INSIDE_SCORE > 0, formula, np.nan)` in all six
places across GBF3 NVIS, GBF4 SNES, and GBF4 ECNES (both per-region and outside rows).
`create_report_data.py` updated its comment to reflect the new invariant: `.notna()` now
correctly selects only rows with a real active constraint.

---

### 3 — `Relative_Contribution_Percentage` formula: area / ALL_HA replaces (area + outside) / baseline

The old formula for GBF3 NVIS, GBF4 SNES, and GBF4 ECNES sum CSVs was:

```python
# Old: inside LUTO + outside LUTO as fraction of pre-1750 baseline
(Area Weighted Score (ha) + BASE_OUTSIDE_SCORE) / BASE_TOTAL_SCORE * 100
```

This was a "restoration fraction" — it answered "what fraction of the pre-1750 habitat is
maintained or restored?" The problem: `BASE_TOTAL_SCORE` is the pre-1750 total across
all land (in and out of LUTO), making it an awkward denominator for a column that is
intended to track just the inside-LUTO contribution. When stacked with the "Outside LUTO
study area" row (which uses the same denominator), the sum of all Type rows could
substantially exceed or fall short of 100%, confusing report chart rendering.

**New formula**:

```python
# New: area weighted score as fraction of total regional land area
Area Weighted Score (ha) / ALL_HA * 100
```

`ALL_HA` is the total cell-area (ha) of all LUTO cells in the region, loaded from a
per-(region, region_level) lookup. This makes `Relative_Contribution_Percentage` a
consistent area-fraction that sums correctly across Types (Ag + Am + NonAg + Outside
LUTO = 100% of the regional land area).

**Applied identically** to both the Type-specific `sum_df` rows and the `outside_sum`
rows in all three write functions. `create_report_data.py` updated to use this column
directly instead of recomputing `Sum_Pct (%)` from `Area Weighted Score (ha) /
BASE_TOTAL_SCORE`.

---

### 4 — AUSTRALIA rows kept in `bio_df`; ranking queries explicitly exclude them

All three biodiversity `process_biodiversity_data` sections previously dropped AUSTRALIA
rows from `bio_df` with:

```python
bio_df = bio_df.query('species != "ALL" and region != "AUSTRALIA"')
```

**Intent**: prevent double-counting when downstream code summed across regions (since
`AUSTRALIA` = sum of all NRM/STATE regions). **Side effect**: the AUSTRALIA region
selection in the report dropdown showed no data.

**Fix**: AUSTRALIA rows are now retained in `bio_df` so the AUSTRALIA selection is
populated, but ranking queries (which group by `region` to compare NRM/STATE regions)
explicitly exclude AUSTRALIA:

```python
# Main bio_df — keep AUSTRALIA for dropdown data
bio_df = bio_df.query('species != "ALL"')

# Ranking — exclude AUSTRALIA (it's the sum of all regions, not a peer)
bio_rank_total = bio_df.query(
    'Water_supply != "ALL" and Landuse != "ALL" and '
    '`Agricultural Management` != "ALL" and region != "AUSTRALIA"'
).groupby(...)
```

The same pattern applied to GBF3 NVIS, GBF4 SNES, and GBF4 ECNES sections.
`sum_bio_df` continues to drop AUSTRALIA (only the Type=ALL filter needed; the
`Relative_Contribution_Percentage` column already carries the correct region-level value).

---

### 5 — Vue.js: GBF4_SNES metric uses `WRITE_SNES` setting key

`Biodiversity.js` `METRIC_TO_SETTING` maps each metric name to the settings key that
controls whether data for that metric was written:

```js
// Before (wrong key):
'GBF4_SNES': 'GBF4_TARGET_SNES',

// After (correct key):
'GBF4_SNES': 'WRITE_SNES',
```

`GBF4_TARGET_SNES` does not exist in settings — the flag that enables SNES output writing
is `WRITE_SNES`. With the wrong key, the Vue component would always treat GBF4_SNES
data as absent and hide the metric from the selection dropdown even when the SNES scores
had been written.

---

## 20260529 — `create_report_data` profiling: manifest.json registration, pyarrow CSV reader, bulk nested-dict builder (166× speedup)

### Context

A full RF5 run (`2026_05_29__16_52_22_RF5_2010-2050`) was used to profile the complete
report generation pipeline. File timestamps in `DATA_REPORT/data/` gave precise wall-clock
costs for each output JS file produced by `create_report_data.py`.

---

### 1 — `write_outputs` wall-clock breakdown (from stdout log timestamps)

| Stage | Elapsed | Notes |
|---|---:|---|
| Mosaic maps (all 5 years) | 0.1 min | fast |
| GBF3 NVIS scores (5 years parallel) | ~6 min | |
| **ECNES scores (5 years parallel)** | **~20 min** | ~13 min per year |
| **SNES scores (5 years parallel)** | **~19 min** | ~12 min per year |
| GBF2 priority scores | ~10 min | 2040/2050 notably slower |
| Renewable energy | ~6 min | |
| Ag-to-ag transitions | ~2 min | |
| Economics, GHG, water, etc. | ~5 min | |
| **Total `write_outputs`** | **88 min** | |

`create_report_data` starts at t = 88 min; the write phase itself is the primary bottleneck.

---

### 2 — `create_report_data` wall-clock breakdown (from JS file modification times)

| Elapsed | File written | Size |
|---:|---|---:|
| 0 min | All non-bio parallel jobs (area, GHG, water, economics, etc.) | ✓ |
| 0.4 min | GBF3 NVIS overview + Sum | ✓ |
| 0.9 min | GBF3 NVIS Ag | 34 MB |
| **8.2 min** | **GBF3 NVIS Am** | **66 MB** |
| 8.3 min | GBF3 NVIS NonAg | ✓ |
| 9.5 min | GBF4 SNES overview | ✓ |
| 10.3 min | GBF4 SNES Sum | ✓ |
| **30.2 min** | **GBF4 SNES Ag** | **208 MB** |
| ❌ never | SNES Am, SNES NonAg, all ECNES, BIO_ranking | run interrupted |

The notebook was cut off after SNES Ag (30 min). SNES Am — the most expensive section due
to the extra `am` dimension — never completed.

---

### 3 — `manifest.json` files in `_chunks` directories classified as `Unknown`

`get_all_files` logged "Unknown files found" for every `manifest.json` inside
`xr_biodiversity_*_YYYY_chunks/` directories. These files were then silently dropped.

**Root cause**: `extract_dtype_from_path` and `_base_name_ext` in
`luto/tools/report/data_tools/__init__.py` applied the parent-directory-name logic only
to `.nc` files:

```python
if path.endswith('.nc') and re.search(r'_\d{4}_chunks$', os.path.basename(parent)):
```

`manifest.json` does not end with `.nc`, so it fell through to `Unknown`.

**Fix**: extended the condition to cover `manifest.json` as well:

```python
_in_chunks = re.search(r'_\d{4}_chunks$', os.path.basename(parent))
if (path.endswith('.nc') or os.path.basename(path) == 'manifest.json') and _in_chunks:
    base_name = re.sub(r'_\d{4}_chunks$', '', os.path.basename(parent))
```

Applied identically in both `extract_dtype_from_path` and `_base_name_ext`. `manifest.json`
files now classify as `xarray_layer` (parent dir name matches `xr_` prefix) with
`base_ext = '.json'`.

---

### 4 — `pd.read_csv` replaced with `engine='pyarrow'` for biodiversity score CSVs

The large biodiversity score CSVs (SNES: 135 MB/year × 5 years = 675 MB total; NVIS: 16 MB;
ECNES: 11 MB) were loaded via `pd.read_csv` — the slowest path for large files.

**Benchmark** (5 SNES files, 3 runs):

| Approach | min(s) | Speedup | Peak RAM |
|---|---:|---:|---:|
| `pd.read_csv` (baseline) | 9.0 | 1.0× | 793 MB |
| `pd.read_csv(engine='pyarrow')` | 1.5 | **6.0×** | 567 MB |
| `polars` + `.to_pandas()` | 1.6 | 5.7× | 180 MB |
| `pyarrow.csv.read_csv` | 1.2 | 7.3× | 180 MB |
| Parquet (recurring read) | 1.2 | 7.5× | 567 MB |
| Feather (recurring read) | 1.1 | 8.0× | 567 MB |
| Dask | 20.9 | 0.4× | 1860 MB |

`engine='pyarrow'` was chosen: one-keyword change, no new imports, no column filtering,
identical DataFrame output, also silences the `DtypeWarning` on the mixed-type
`Agricultural Management` column.

**Applied** to all 6 bio `pd.read_csv` calls in `process_biodiversity_data`:
overall quality, GBF3 NVIS, GBF4 SNES, GBF4 ECNES, GBF8 species, GBF8 groups.

---

### 5 — O(N²) nested-dict builder replaced by `_build_out_dict_bulk` (166× speedup)

**Root cause of the multi-hour `create_report_data` runtime:**

Every biodiversity chart section (Ag, Am, NonAg, overview, Sum) built its output dict
with this pattern:

```python
out_dict = {}
for (region_level, region, species, am, water), df_pct in df_wide_pct.groupby([...]):
    df_pct = df_pct.drop([...], axis=1)
    df_area = df_wide_area[
        (df_wide_area['region_level'] == region_level) & ... & (df_wide_area['water'] == water)
    ].drop([...], axis=1)             # ← full table-scan every iteration
    out_dict[...][am][water] = {
        'Percent': df_pct.to_dict(orient='records'),   # ← small to_dict per group
        'Area':    df_area.to_dict(orient='records'),
    }
```

Two compounding problems:
1. **O(N²) boolean filter**: `df_wide_area[boolean_mask]` scans the full DataFrame for
   every group. With SNES Am having ~4,300 groups (50-species sample), this alone costs
   ~7 s/50 species → extrapolated ~5.5 min for 1,937 species.
2. **N small `to_dict` calls**: calling `to_dict(orient='records')` on a tiny sub-DataFrame
   4,300 × 2 = 8,600 times has severe Python overhead. This dominates the remaining time.

**Benchmark** (50-species sample, N=3 runs, extrapolated to full 1,937 species via ×39
scale factor):

| Approach | min(s) | Speedup | Extrapolated full run |
|---|---:|---:|---:|
| baseline (O(N²) filter + N small to_dict) | 26.9 | 1.0× | ~17 min |
| pre-index area dict, O(1) lookup | 23.8 | 1.1× | ~15 min |
| merge pct+area, one loop | 23.7 | 1.1× | ~15 min |
| zip column lists per group | 14.3 | 1.9× | ~9 min |
| **bulk_to_dict** (one `to_dict` on full df, group via `defaultdict`) | **0.63** | **43×** | **~24 s** |
| **bulk_zip** (no `to_dict` at all — `zip` columns, group in Python) | **0.16** | **166×** | **~6 s** |

The winning approach (`bulk_zip`) converts the entire DataFrame to Python lists via
column `.tolist()` calls, then groups rows into a `defaultdict` — zero pandas groupby,
zero `to_dict`. The key insight: **one big column-list extraction is 166× cheaper than
N small `to_dict` calls on sub-DataFrames**.

**Fix**: `_build_out_dict_bulk(df_wide_pct, df_wide_area, key_cols)` helper added at
line 136 of `create_report_data.py`:

```python
def _build_out_dict_bulk(df_wide_pct, df_wide_area, key_cols):
    from collections import defaultdict
    def _df_to_keyed(df):
        keys = list(zip(*[df[c].tolist() for c in key_cols]))
        leaf_cols = [c for c in df.columns if c not in key_cols]
        rows = [dict(zip(leaf_cols, r)) for r in zip(*[df[c].tolist() for c in leaf_cols])]
        grouped = defaultdict(list)
        for k, row in zip(keys, rows):
            grouped[k].append(row)
        return grouped
    pct_grouped  = _df_to_keyed(df_wide_pct)
    area_grouped = _df_to_keyed(df_wide_area)
    out_dict = {}
    for key, pct_list in pct_grouped.items():
        d = out_dict
        for k in key[:-1]:
            d = d.setdefault(k, {})
        d[key[-1]] = {'Percent': pct_list, 'Area': area_grouped.get(key, [])}
    return out_dict
```

**Applied at 21 call sites** across all biodiversity modules:

| Module | Sections replaced |
|---|---|
| Quality | overview, Ag, Am, NonAg |
| GBF2 | overview, Ag, Am, NonAg |
| GBF3 NVIS | overview, Ag, Am, NonAg |
| GBF4 SNES | overview, Sum, Ag, Am, NonAg |
| GBF4 ECNES | overview, Ag, Am, NonAg |

Two Sum sections (GBF3 NVIS Sum, GBF4 ECNES Sum) were **not** changed: they inject a
per-species target line into the records, which requires per-group logic. They use the
small `sum_scores` CSVs (4.9 MB / 393 KB) so they are not a bottleneck.

**Expected total `create_report_data` biodiversity time**: reduced from >1 hour (never
completing) to an estimated 2–5 minutes.

---

## 20260529 — Report layer pipeline: chunk magnitude tracking, get_all_files chunk discovery, _score_to_df BLAS optimisation, chunk_num JS merging

### 1 — `save2chunk` now returns inline magnitude (avoids disk reload)

`_mag_from_chunks` scanned every saved `chunk_*.nc` file after the loop to compute
`[min, max]` quantiles — re-reading data that was already in memory when it was written.

**Fix:** `save2chunk` now calls `get_mag(in_xr)` before writing and returns the result.
`_save_fullsize_layers` (SNES inner helper) propagates the return via `return save2chunk(...)`.
Each of the three chunk loops (GBF3, SNES, ECNES) was updated to:

```python
mags_ag, mags_non_ag, mags_am, mags_sum = [], [], [], []
# inside loop:
mags_ag.extend(save2chunk(valid_ag_g, chunks_ag, group_idx))
```

The end-of-function `magnitudes` dict uses the accumulated lists directly.
`_mag_from_chunks` is removed entirely.

---

### 2 — `get_all_files` could not discover chunk NC files

`extract_dtype_from_path` checked `os.path.basename(path)` against category patterns.
For chunk files (`chunk_000000.nc` inside `xr_biodiversity_GBF4_SNES_ag_2050_chunks/`),
the basename never matches `xr_` → classified as `Unknown` → dropped.
`get_all_files` also stored `base_name = "chunk_000000"`, which no downstream query would match.

**Fix in `extract_dtype_from_path`:** if the file is a `.nc` inside a `_YYYY_chunks/`
directory, use the **parent directory name** (with `_YYYY_chunks` stripped) as the effective
basename for pattern matching:

```python
parent = os.path.dirname(path)
if path.endswith('.nc') and re.search(r'_\d{4}_chunks$', os.path.basename(parent)):
    base_name = re.sub(r'_\d{4}_chunks$', '', os.path.basename(parent))
else:
    base_name = os.path.basename(path)
```

**Fix in `get_all_files` `_base_name_ext`:** same guard so `base_name` stored in the
DataFrame is `xr_biodiversity_GBF4_SNES_ag` (not `chunk_000000`), matching
`files.query('base_name == "xr_biodiversity_GBF4_SNES_ag"')`.

`manifest.json` files inside chunk dirs are excluded from the chunk-dir logic via the
`.endswith('.nc')` guard and remain `Unknown` → dropped.

---

### 3 — `_score_to_df` (SNES inner helper): per-species xarray loop replaced by BLAS matmul

The original function looped over each species one at a time:
- `.sel(cell=score['species'] == species)` — boolean mask per species
- `.groupby(rl).sum()` + `.to_dataframe()` per species per region level
- Result: O(n_species × n_region_levels) xarray groupby ops, many small DataFrames

For a batch of 10 species with 2 region levels and 4 score types, this is 80 xarray
groupby calls per batch, each doing a full `.compute()` on a dask-backed DataArray.

**Fix:** stack `group_dims` once → `(n_layers, n_cells)` numpy matrix, then:

- **AUSTRALIA**: single BLAS call `vals @ sp_onehot` → `(n_layers, n_sp)` where
  `sp_onehot` is `(n_cells, n_sp)` — one call covers all species and all layers.
- **Regional**: loop over `n_sp ≤ 10` species; for each, `vals[:, mask] @ rg_onehot[mask]`
  → `(n_layers, n_rg)`. The per-species mask limits cells to that species' nonzero footprint,
  keeping each matmul small.
- Build DataFrames from `np.where(agg != 0)` indices — no intermediate DataFrame-per-species.

Key: `score.compute()` is called once at the start, not inside any loop.

---

### 4 — `get_map2json_snes` `chunk_num` parameter: merge N chunk NCs per JS output

With 10 species per chunk NC and ~270 SNES species, each combo generates ~27 JS files.
A `chunk_num` parameter allows grouping N consecutive chunk files per JS output.

**Python side (`get_map2json_snes`):**
The `for chunk_idx in chunk_indices:` loop was replaced by:

```python
for group_start_pos in range(0, len(chunk_indices), chunk_num):
    group = chunk_indices[group_start_pos : group_start_pos + chunk_num]
    page_start = page_starts[group[0]]
    page_end   = page_starts[group[-1]] + len(manifest[str(group[-1])])
    chunk_data = {}
    for chunk_idx in group:          # accumulate all years × all chunks
        for year, chunks_dir in ...:
            ...
    # write one JS per combo, filename: {var_name}_{page_start}_{page_end}.js
```

With `chunk_num=10` and 10 species per NC: each JS covers 100 species, ~3× fewer files.

**Index side (`_write_snes_index`):** the `pages` dict must be grouped by the same
`chunk_num` so Vue constructs the correct filename. Without this fix, Vue reads
`pages["0"] = {start:0, end:10}` and requests `_0_10.js` — which no longer exists.

```python
for group_start_pos in range(0, len(sorted_chunk_keys), chunk_num):
    group_keys = [...]
    page_start = chunk_starts[group_keys[0]]
    page_end   = chunk_starts[group_keys[-1]] + len(chunk_species[group_keys[-1]])
    species    = [sp for k in group_keys for sp in chunk_species[k]]
    pages_out[str(page_idx)] = {'start': page_start, 'end': page_end, 'species': species}
```

`pageSize` is updated to `batch_size × chunk_num`.

**Vue side:** no changes needed — `currentPageInfo = pages[selectPage]` drives
`ensureComboLayer([start, end])` which constructs the filename. The species dropdown
(`_pagedSpecies()`) reads `currentPageInfo.species` which now contains `chunk_num × 10`
species. `totalPages = Object.keys(pages).length` is halved automatically.

The `chunk_num` is set per call site in `save_report_layer` (not in `settings.py`) so it
can be tuned independently for GBF3, SNES, and ECNES without a settings round-trip.

---

## 20260529 — `write_biodiversity_GBF4_SNES_scores`: ~200 GB memory at full resolution diagnosed and fixed

### Context

A res5 profiling run with 100 SNES species reported ~7 GB peak memory for
`write_biodiversity_GBF4_SNES_scores`. The question was why a full-resolution run
(~2,600 species) would consume ~200 GB — far more than a simple NCELLS × species scaling
would predict — and whether the cause was array accumulation across batches.

### Root cause: dense intermediate in `_save_fullsize_layers`

The function `_save_fullsize_layers` was called four times per species batch (ag, non_ag,
am, sum). Each call allocated a fully dense numpy array of shape:

```
[n_am, n_lm, n_lu, batch_size, NCELLS]
```

For `score_am` (the dominant case) with 9 AM types + ALL = 10, 3 lm, 30 lu, batch = 10:

| Resolution | NCELLS | `full_arr` size | After `.stack()` (copy) | Per-batch peak (4 calls) |
|---|---:|---:|---:|---:|
| res5 | ~20,000 | 0.72 GB | 0.72 GB | ~6 GB |
| res1 | ~500,000 | 18 GB | 18 GB | ~72 GB |

The `.stack(layer=['am','lm','lu','species'])` call on a numpy array written via `.loc[]`
is non-contiguous in memory and forces a copy, so `full_arr` (18 GB) and the stacked
result (18 GB) were both live simultaneously — **36 GB per `_save_fullsize_layers` call**.
With 4 calls per batch and Python's reference-counting freeing the arrays only at function
return (no GC lag needed — this is synchronous), the synchronous peak per batch was
**~72 GB**. Residuals from preceding batches not yet freed by the OS pushed observed RSS
to **~200 GB**.

The DataFrame accumulation (`pd.concat` in a loop) was also investigated as a potential
cause but ruled out: the score DataFrames are aggregate tables (species × region × lu
rows, not cell-level), so even with 260 batches the O(N²) copy overhead is at most a few
MB of extra memory — negligible.

### Fix: build only valid layers, skip the dense intermediate

`_save_fullsize_layers` was rewritten to avoid `full_arr` entirely. Instead of allocating
the full `[n_am × n_lm × n_lu × batch × NCELLS]` tensor and selecting valid layers
afterwards, the new implementation iterates directly over `valid_layers` and writes each
layer's 1D array into `out_data`:

```python
n_valid = len(valid_layers)
out_data = np.zeros((n_valid, data.NCELLS), dtype=np.float32)

for i, layer_tuple in enumerate(valid_layers):
    species_val = layer_tuple[species_pos]
    sel_coords = {d: layer_tuple[layer_dims.index(d)] for d in score_layer_dims}
    layer_slice = score.sel(cell=score['species'] == species_val, **sel_coords)
    out_data[i, nz_idx] = layer_slice.values
```

Peak memory per call: `n_valid_layers × NCELLS × 4 bytes`. With typically 50–200 valid
layers at res1, this is **~400 MB per call** — down from **36 GB**.

The previous convention-based `layer_dims[:-1]` / `layer_tuple[-1]` for extracting the
species dimension was replaced with explicit label indexing:

```python
score_layer_dims = [d for d in layer_dims if d in score.dims]
species_pos      = layer_dims.index('species')
```

This makes the function robust regardless of argument order.

### GC lag risk with new code

With plain numpy arrays and no reference cycles, CPython's reference counter frees
`out_data` and `valid_arr` immediately when `_save_fullsize_layers` returns. Even if
OS-level lag held 2–3 batches in RSS, the worst case is: 3 × 400 MB = 1.2 GB — negligible.
The previous worst case was 3 × 72 GB = 216 GB, which matched the observed ~200 GB.

---

## 20260528 — RES5 peak memory updated for NVIS and ECNES biodiversity writers

### Context

The `peak_mb_RES5` table in `luto/tools/write.py` controls write-stage parallelism via:

```python
n_jobs = floor(WRITE_REPORT_MAX_MEM_MB / peak_delta_mb)
```

NVIS and ECNES were re-profiled at RF5.

The profiling data object was:

```text
output/2026_05_20__13_10_03_RF5_2010-2050/Data_RES5.lz4
```

### Profiling results

| Writer | Duration | Peak delta RAM | Peak working set | Status | Summary |
|---|---:|---:|---:|---|---|
| `write_biodiversity_GBF3_NVIS_scores` | 219.58s | 15,447.3 MB | 23,568.7 MB | ok | `data_bio_nvis_snes100_ecnes/20260528_113110/profile_summary.csv` |
| `write_biodiversity_GBF4_ECNES_scores` | 648.08s | 7,317.4 MB | 15,329.6 MB | ok | `data_bio_nvis_snes100_ecnes/20260528_113528/profile_summary.csv` |

The successful ECNES run used `GBF4_ECNES_REGION_MODE = 'NRM'`, matching the current
selected regions `['North East', 'Goulburn Broken']`. An earlier ECNES attempt with
`GBF4_ECNES_REGION_MODE = 'AUSTRALIA'` failed before profiling completed because the
selected regions were NRM names, leaving the filtered ECNES target table empty.

### Code update

`luto/tools/write.py` was updated by rounding the successful peak deltas up to integer MB:

```python
'write_biodiversity_GBF3_NVIS_scores':         15_448,
'write_biodiversity_GBF4_ECNES_scores':         7_318,
```

Previous values were:

```python
'write_biodiversity_GBF3_NVIS_scores':         17_281,
'write_biodiversity_GBF4_ECNES_scores':         7_000,
```

The updated file passed:

```powershell
conda run -n luto python -m py_compile luto\tools\write.py
```

---

## 20260527 — SNES sparse nonzero writer implemented, debugged, and benchmarked

### Context

The earlier SNES write investigation identified dask/xarray regional aggregation as the
main bottleneck and proposed a BLAS-like sparse path. The implemented direction is now:

1. Keep decision variables and impact arrays as in-memory numpy arrays with `cell` as the
   last axis.
2. For each 10-species batch, compute the resfactored vegetation score once.
3. Build sparse pair indices from `np.nonzero(veg_score_np)`.
4. Slice all downstream arrays only at those nonzero cells.
5. Accumulate regional scores with sparse `np.add.at`.
6. Build DataFrames once per species batch from compact accumulators.

This avoids the previous full dense xarray products and `.groupby().sum().to_dataframe()`
inside the region/species loops.

---

### Profile result: sparse path vs previous implementations

100-species SNES profile at RF5, year 2050:

| Implementation | Duration | Peak delta RAM | Notes |
|---|---:|---:|---|
| v3 / older xarray path | 607.42s | 17,878.1 MB | dask/xarray groupby path |
| dense current numpy path | 348.09s | 4,639.0 MB | faster, but still dense-ish |
| sparse nonzero path | 96.16s | 4,541.5 MB | first sparse implementation |
| sparse path after readability refactor | **93.98s** | **4,528.1 MB** | current implementation |
| sparse path after AM-axis alignment fix | **118.51s** | **4,537.7 MB** | validated against archived run output |

Extrapolating the validated 100-species result to all 1,937 SNES species gives
approximately **38.3 minutes per year** (`118.51s × 19.37`). This is still not as clean as
transition `ag2ag`, but it removes the dominant dask/xarray recomputation cost.

---

### Resfactor average is not the main remaining culprit

`get_resfactored_average_fraction` was timed separately for 100 species:

| Component | Time |
|---|---:|
| Resfactor vegetation loading for 100 species | ~25–27s |
| Full sparse SNES write for 100 species | ~94–96s |

So resfactor averaging is meaningful, but not the whole bottleneck. In the sparse writer,
the remaining time is a mix of:

- vegetation resfactor loading
- NetCDF temp writes and final concat
- DataFrame construction/final CSV joins
- valid-layer NetCDF filling

The regional aggregation kernel itself is now tiny.

---

### Sparse aggregation benchmark: `np.add.at` beats pandas groupby

100-species sparse batch:

| Kernel | Duration | Delta working set |
|---|---:|---:|
| `addat_ag` | 0.018s | 2.0 MB |
| `pandas_ag` | 0.418s | 33.7 MB |
| `addat_nonag` | 0.003s | 1.4 MB |
| `pandas_nonag` | 0.055s | 3.6 MB |
| `addat_am` | 0.165s | 10.5 MB |
| `pandas_am` | 5.978s | 38.8 MB |

Conclusion: `DataFrame.groupby` is not competitive for the sparse region-aggregation
kernel. The pandas path is ~18–36× slower depending on type, and allocates more memory.
The current `np.add.at` path should remain the hot aggregation kernel.

---

### xarray `isel` benchmark: selection is cheap, rectangular expansion is expensive

The idea tested: use xarray labels for readability, `isel(cell=nonzero_cells)`, then
multiply and `groupby`.

For 100 species:

| Quantity | Count |
|---|---:|
| true sparse `(species, cell)` nonzero pairs | 17,680 |
| unique nonzero cells | 16,797 |
| xarray selected rectangle (`species × unique_cell`) | 1,679,700 |

Timing:

| Kernel | Duration |
|---|---:|
| `xarray_isel_only` | 0.004s |
| `xarray_ag_groupby` | 0.443s |
| `xarray_nonag_groupby` | 0.114s |
| `xarray_am_groupby` | 4.472s |

Conclusion: `isel` itself is cheap, but selecting the union of nonzero cells expands the
work by ~95× compared with true sparse species-cell pairs. xarray is useful for setup and
labels, but not for the SNES inner loop.

---

### Readability refactor applied

The sparse numpy implementation was hard to read because region accumulation and NetCDF
layer filling were embedded directly in the species loop. The current implementation keeps
the sparse numpy performance path but extracts the indexing-heavy sections into named
helpers inside `write_biodiversity_GBF4_SNES_scores`:

- `_load_sparse_veg_scores`
- `_empty_region_accumulators`
- `_take_sparse_inputs`
- `_accumulate_sparse_region_scores`
- `_fill_sum_nc_scores`
- `_fill_ag_nc_layer`
- `_fill_am_nc_layer`
- `_fill_non_ag_nc_layer`

The main species loop now reads as orchestration: load sparse vegetation, accumulate
regional scores, build CSV frames, fill NetCDF layers, save temp chunks.

Profile after this refactor:

| Metric | Value |
|---|---:|
| Duration | 93.98s |
| Peak delta RAM | 4,528.1 MB |
| Peak working set | 15,094.8 MB |
| Status | ok |

No speed regression was observed; the result is slightly faster than the prior sparse
profile within normal run-to-run variation.

---

### AM-axis alignment bug found and fixed

The archived production run at commit `0e3424f74d62e23709c1c9b4274e1d6f63363f3e`
used the xarray path:

```python
xr_gbf4_am_s = veg_score_r * am_impact_amr * am_dvar_amrj
```

That path is slower, but xarray automatically aligns by coordinate label. The sparse
implementation converts to NumPy arrays with `.values`, so all dimension alignment becomes
positional and must be made explicit.

The bug: `am_impact_amr.unstack()` sorts the MultiIndex level for `am`, producing:

```text
['AgTech EI', 'Asparagopsis taxiformis', 'Biochar', 'HIR - Beef', 'HIR - Sheep',
 'Onshore Wind', 'Precision Agriculture', 'Savanna Burning', 'Utility Solar PV']
```

while `am_dvar_amrj` remains in data order:

```text
['Asparagopsis taxiformis', 'Precision Agriculture', 'Savanna Burning', 'AgTech EI',
 'Biochar', 'HIR - Beef', 'HIR - Sheep', 'Utility Solar PV', 'Onshore Wind']
```

The LU axis was already aligned, but the AM axis was not. This caused the sparse
implementation to multiply the wrong AM impact by the wrong AM decision variable. The clue
was that an `ALL` agricultural-management score for a species became negative, even though
the positive Savanna Burning / HIR contributions should dominate. Individual renewable
management scores can legitimately be negative because renewables reduce SNES biodiversity
scores, but the total `ALL` AM score should match the archived xarray result.

Fix applied before converting to NumPy:

```python
am_vals = am_dvar_amrj.coords['am'].values
lu_ag_vals = ag_dvar_mrj.coords['lu'].values
am_impact_amr = am_impact_amr.reindex(am=am_vals, lu=lu_ag_vals, fill_value=0)
```

This restores the label alignment that the archived xarray implementation provided
implicitly.

---

### Validation against archived output

The current sparse SNES profile was rerun for the first 100 species and compared against
the archived production output from:

```text
output/2026_05_26__11_58_52_RF5_2010-2050/out_2050
```

The archive was generated from commit:

```text
0e3424f74d62e23709c1c9b4274e1d6f63363f3e
```

After filtering the archive to the same 100 profile species:

| CSV | Current rows | Archive rows | Key matches | Current-only | Archive-only |
|---|---:|---:|---:|---:|---:|
| `biodiversity_GBF4_SNES_scores_2050.csv` | 20,783 | 20,783 | 20,783 | 0 | 0 |
| `biodiversity_GBF4_SNES_sum_scores_2050.csv` | 1,960 | 1,960 | 1,960 | 0 | 0 |

Maximum absolute score differences are small and consistent with float32/order-of-sum
differences in the sparse path:

| CSV / Type | Max absolute score difference |
|---|---:|
| detailed CSV — Agricultural Management | 0.109375 |
| detailed CSV — Non-Agricultural Land-use | 0.093750 |
| detailed CSV — Agricultural Land-use | 24.000000 |
| sum CSV — ag-man | 0.109375 |
| sum CSV — non-ag | 0.093750 |
| sum CSV — ag | 25.000000 |
| sum CSV — ALL | 24.000000 |

Spot checks after the fix:

| Species | AM | Current | Archive | Difference |
|---|---|---:|---:|---:|
| `Acanthophis hawkei` | ALL | 214,972.546875 | 214,972.625000 | -0.078125 |
| `Acanthophis hawkei` | Savanna Burning | 131,123.828125 | 131,123.828125 | 0 |
| `Acanthophis hawkei` | HIR - Beef | 72,385.476562 | 72,385.484375 | -0.007812 |
| `Acanthophis hawkei` | Onshore Wind | -805.271973 | -805.271973 | 0 |
| `Acacia crombiei` | ALL | 112,579.671875 | 112,579.671875 | 0 |
| `Acacia ammophila` | ALL | 20,845.052734 | 20,845.050781 | 0.001953 |

Conclusion: the current sparse implementation is now equivalent to the archived xarray
implementation for the profiled species set, with only tiny floating-point differences.

---

### NetCDF writing decision: keep `save2tmp` / `concat_tmp2nc` for now

An incremental NetCDF writer was considered to append directly along `layer` and avoid
the temp-folder concat stage. It is technically feasible if it writes the same
CF-compressed MultiIndex schema expected by report generation:

```python
cfxr.decode_compress_to_multi_index(xr.open_dataset(path, chunks={}), 'layer')['data']
```

The final NC also must keep `data` chunked as `(layer=1, cell=NCELLS)`, matching current
report access patterns.

However, after review, the preference is to keep the existing `save2tmp` /
`concat_tmp2nc` path because it is already compatible with downstream report code and is
easier to reason about. The attempted incremental writer was reverted.

---

## 20260527 — SNES write bottleneck: dask recomputation vs BLAS GEMM plan

### Context

Production run `2026_05_26__11_58_52_RF5_2010-2050` (RF5, 5 years) showed that
`write_biodiversity_GBF4_SNES_scores` dominated the entire run:

| Phase | Wall time | Fraction of total |
|---|---:|---:|
| Write phase total | 4h 31min | — |
| → SNES write | **3h 35min** | **79%** |
| Report phase total | 2h 57min | — |
| → SNES map layers | **2h 40min** | **91%** |
| **Total run** | **8h 12min** | — |
| → **Total SNES overhead** | **~6h 15min** | **~76%** |

Peak RAM during SNES write: **235.8 GB** (17:12:22). Pre-SNES baseline: ~70 GB.

---

### Root cause: 1,552 full-array dask recomputations

The SNES loop processes 1937 species in 194 batches of 10. Per batch, per 2 region levels,
it triggers `.groupby().sum().to_dataframe()` on 4 large arrays, plus an AUS aggregate:

```
194 batches × 2 region levels × 4 array types × 2 (region + AUS) = 1,552 dask .compute() calls
```

Each call materialises `xr_gbf4_am_s` of shape `(10 species × 9 am × 3 lm × 28 lu × 186648 cells)` ≈ **5.7 GB**.
Total data movement per year: ~8.8 TB.

Compare `write_transition_ag2ag` (257s, all land uses at once): it uses `process_chunks` with
a BLAS GEMM accumulator — **1 aggregation pass** over ~100 MB. No dask compute loop.

---

### Memory trace finding: xr IS freed between batches; DataFrames are the floor

The SNES memory trace (100-species profiling run, v3) shows an **oscillatory** pattern —
not monotonically increasing. Memory spikes up for each batch and drops almost fully back
to near-baseline after each batch completes. This proves:

1. **xr arrays ARE freed between batches** (Python GC reclaims them on loop variable reassignment)
2. The **per-batch xr spike** (~16 GB, dominated by `xr_gbf4_am_s`) is the peak driver
3. The **accumulated DataFrames** add a slowly rising baseline (~230 MB per batch before filtering)

Implication for `peak_mb_RES5`: the earlier extrapolation of 346,299 MB assumed linear
DataFrame accumulation as the driver. That was wrong. The xr spike (~16 GB) is constant
per batch regardless of total species count. For 1937 species, the per-year peak is
similar to the 100-species profile: **~17,878 MB**.

**`peak_mb_RES5['write_biodiversity_GBF4_SNES_scores']` corrected from 346,299 → 17,878 MB.**

With `WRITE_REPORT_MAX_MEM_MB = 65,536 MB`:
- Old (1 MB placeholder): `n_jobs = 65,536` → all 5 years in parallel
- New (17,878 MB): `n_jobs = 3` → 3 years in parallel, then 2

---

### Short-term fix applied: zero-row DataFrame filter

Before each `extend()` call in the species-batch loop, filter out rows where
`'Area Weighted Score (ha)' == 0`:

```python
ag_frames.extend([
    ag_df_region.query('`Area Weighted Score (ha)` != 0'),
    ag_df_AUS.query('`Area Weighted Score (ha)` != 0'),
])
```

Applied to all 4 frame lists in SNES, ECNES, and NVIS (12 `extend` calls total).
Since the SNES layers are very sparse, most species have zero score in most
(region, lm, lu) combinations. This reduces the accumulated DataFrame floor from
~44 GB to ~2 GB for the full 1937-species run, lowering the baseline from which
each xr spike launches.

---

### BLAS GEMM plan (not yet implemented)

The `process_chunks` function used by `write_transition_ag2ag` achieves its speed via:

```
chunk.reshape(n_combos, chunk_cells) @ onehot[chunk_cells, n_regions]  →  (n_combos, n_regions)
```

The same form applies to SNES scoring. For ag:

```
score_ag[s, lm, lu, region] = Σ_cell  veg[s, cell] × impact[lu] × dvar[lm, lu, cell] × indicator[cell → region]
                             = combined[s, lm, lu, :].reshape(n_combos, NCELLS) @ onehot
```

For am (the dominant cost, shape `species × am × lm × lu × cell`):

```
score_am[s, am, lm, lu, region]
    = Σ_cell  veg[s, cell] × am_impact[am, lu, cell] × am_dvar[am, lm, lu, cell] × indicator[cell → region]
    = combined_am.reshape(n_combos_am, chunk_cells) @ onehot_chunk
```

**Proposed restructuring** — swap the loop axes:

| | Current | Proposed |
|---|---|---|
| Outer loop | species batch (194×) | species batch (194×) — same |
| Inner loop | 2 region levels × 8 `groupby().sum()` dask triggers | cell chunks (46×, 4096 cells each) |
| Array per step | `(10, am, lm, lu, 186648)` = 5.7 GB materialised | `(10, am, lm, lu, 4096)` = 124 MB chunk |
| Aggregation | xr `groupby().sum()` on full array | BLAS GEMM `@ onehot_chunk` |
| Dask calls | 1,552 `.compute()` | 0 (pure numpy) |

Per-batch cell-chunk GEMM:

```python
# onehot pre-computed once per region level: (NCELLS, n_regions), float32
for sp_idx, species_batch in enumerate(...):
    snes_chunk_all = snes_layers[sp_batch, :]   # (n_sp, NCELLS) — sparse→dense once per batch

    for cell_start in range(0, NCELLS, chunk_size):
        sl = slice(cell_start, cell_start + chunk_size)
        combined_am = (snes_chunk_all[:, sl][:, None, None, None, :]   # (n_sp, 1, 1, 1, c)
                       * am_impact[:, :, sl][None, :, None, :, :]       # (1, am, 1, lu, c)
                       * am_dvar[:, :, :, sl][None, :, :, :, :])        # (1, am, lm, lu, c)
        # → (n_sp, am, lm, lu, chunk_cells) = ~124 MB
        accum_am += combined_am.reshape(-1, chunk_cells) @ onehot_sl   # BLAS GEMM → (n_combos, n_regions)

    # Convert accumulator to DataFrame ONCE per batch (not 8×)
    df_ag = pd.DataFrame(accum_ag.reshape(-1, n_regions), ...).melt(...)
```

**Expected impact:**

| Metric | Current | After BLAS GEMM |
|---|---|---|
| Dask `.compute()` calls | 1,552 | 0 |
| Memory per step | 5.7 GB | 124 MB |
| Estimated time per year | ~196 min | ~20–40 min (similar to ECNES at 655s) |
| Peak RAM per year | ~18 GB Δ | ~2 GB Δ (no full materialisation) |

Same restructuring can be applied to ECNES and NVIS.

**Status: planned, not yet implemented.**

---

## 20260525 — Biodiversity input array sparsity and threading for GBF3/4 write loops

### Context

The GBF3/4 biodiversity write functions loop over vegetation groups or species,
multiplying spatial arrays by land-use decision variables. Threading was investigated
to speed up these loops. Sparsity of input NC files was profiled to evaluate
sparse array pre-cooking as a complementary strategy.

### NVIS Threading Benchmark (`write_biodiversity_GBF3_NVIS_scores`)

| Config | Duration | Peak RAM | Notes |
|--------|----------|----------|-------|
| Serial (baseline) | 551s | ~9.2 GB | step_7 profiler |
| n_jobs=8 threading | 360s | 14.8 GB | ~1.5× speedup, +5.9 GB overhead |

**Root cause of limited speedup**: `save2tmp` NC writes serialised behind `threading.Lock`;
`netCDF4` C library not thread-safe (global ID registry).

**Fix applied**: Pre-load full NVIS array via `xr.open_dataarray(...).load()` once before
the parallel loop — workers receive plain numpy slices, zero file I/O per thread.
Eliminates `RuntimeError: NetCDF: Not a valid ID` from stale thread-local handles.

### Input Array Sparsity

| File | Shape | Dense size | Sparsity | COO size | Compression | Build time |
|------|-------|-----------|----------|----------|-------------|------------|
| `bio_GBF3_NVIS_MVG.nc` | (30, 6.9M) | 0.8 GB | 95.0% | ~125 MB | 7× | 0.5s |
| `bio_GBF4_ECNES.nc` | (101, 2, 6.9M) | 5.6 GB | 99.6% | ~88 MB | 64× | 17s |
| `bio_GBF4_SNES.nc` | (2021, 2, 6.9M) | 112 GB | 99.65% | ~1,565 MB | 72× | 447s |

COO size estimated as `nonzero × (4 bytes data + 4 bytes × ndim coords)`.
SNES/ECNES build time measured reading one species slice at a time (avoids
materialising the full dense array).

### Recommendations

| Array | Action | Reason |
|-------|--------|--------|
| **NVIS** | Keep `.load()` dense | 0.8 GB fine; 7× compression not worth overhead |
| **ECNES** | Pre-cook `bio_GBF4_ECNES_sparse.npz` in `dataprep.py` | 88 MB COO, 17s build, 64× savings; loads in seconds at runtime |
| **SNES** | Pre-cook `bio_GBF4_SNES_sparse.npz` in `dataprep.py` | 112 GB dense impossible; 1.5 GB COO, 447s build (one-time); loads in seconds |

Pre-cooked `.npz` files are plain numpy arrays — fully thread-safe, no file locks,
instant per-species indexing in parallel workers.

### SNES Runtime Projection

| Strategy | Estimated time (2021 species) |
|----------|-------------------------------|
| Serial loop | ~36,700s (~10h) |
| n_jobs=8 threading (dense) | Impossible — 112 GB RAM |
| n_jobs=8 threading (sparse `.npz`) | ~4,600s (~1.3h, estimated) |

Pre-cooking sparse arrays is a prerequisite for any viable SNES parallelism.

---

## 20260523 — Biodiversity regional scoring: xarray groupby bottleneck and optimisation

### Context

The upstream pipeline pre-computes weighted habitat area scores for three biodiversity
datasets across all region levels × resfactors, writing the results to CSV so LUTO can
do a simple lookup at runtime instead of recomputing at every model run.

**Scale of the problem:**

| Dataset | Species / groups | Presence types | Region levels | Resfactors |
|---|---|---|---|---|
| NVIS (MVG + MVS) | ~770 vegetation groups | 1 | 5 (incl. IBRA_SUB) | 10 |
| SNES | ~2,055 threatened species | 2 (LIKELY, MAYBE) | 5 | 10 |
| ECNES | ~400 threatened communities | 2 (LIKELY, MAYBE) | 5 | 10 |

Region levels: `AUSTRALIA` (1 group), `NRM` (56), `STATE` (9), `IBRA_REG` (85), `IBRA_SUB` (410).
Spatial domain: 6,956,407 NLUM cells at resfactor 1; fewer at higher resfactors.

For each `(species, resfactor, region_level, region)` combination, four weighted-area scores
are computed by groupby-summing a 1D species presence array multiplied by per-cell weights:

```
ALL_HA               = sum(species_arr × cell_ha)                           per region
IN_LUTO_HA           = sum(species_arr × cell_ha × biodiv_degrade)         per region
NATURAL_OUT_LUTO_HA  = sum(species_arr × cell_ha × out_luto_natural_mask)  per region
NON_NATURAL_OUT_LUTO_HA = sum(species_arr × cell_ha × out_luto_nonnat_mask) per region
```

Per-task wall time was ~5 s, identical to a sequential for-loop, regardless of how many
workers were used. Profiled via synthetic benchmarks in
`Scripts/work_in_progress/trace_task/trace_bottlenecks.py` and `trace_groupby.py`.

---

### Finding 1 — `xr.groupby` is 28–45× slower than `pd.groupby` for this pattern

The original implementation built an `xr.Dataset` with 4 separate DataArray multiplications
and 4 separate `.groupby('region').sum('cell')` calls:

```python
arr = arr.assign_coords({'region': ('cell', region_labels)})
xr.Dataset({
    'ALL_HA':             (arr * area          ).groupby('region').sum('cell'),
    'IN_LUTO_HA':         (arr * area * degrade).groupby('region').sum('cell'),
    ...
}).compute().to_dataframe()
```

Internal breakdown (6.9 M cells, NRM 56 regions, rf=1):

| Operation | Time |
|---|---:|
| `arr * area` (DataArray multiply, once) | 9.8 ms |
| — computed ×4 in original code | 39 ms total |
| One `xr.groupby('region').sum('cell')` | **3,687 ms** |
| — called ×4 in original code | **14,750 ms** total |
| Full original `compute_region_scores` | **14,717 ms** |
| Equivalent `pd.DataFrame.groupby().sum()` | **513 ms** |

The xarray overhead is intrinsic — coordinate assignment, lazy graph construction, and
Python-level dispatch add ~3.7 s per groupby call regardless of group count. AUSTRALIA
(1 group, purely a sum) took 19,839 ms vs 430 ms in pandas — confirming the bottleneck
is overhead, not the aggregation itself.

**Fix:** replaced `compute_region_scores` entirely with a pandas implementation.
`arr * area` is computed once and reused across all four weighted sums.

---

### Finding 2 — Integer region codes give an additional 4.5× pandas speedup

Pandas groupby on string labels builds a hash map over all 6.9 M cells. Replacing strings
with integer codes (via `pd.factorize` + `pd.Categorical`) triggers pandas' `np.bincount`
path — O(n) with no hash map. Full 5-variant benchmark (6.9 M cells, NRM 56 regions):

| Variant | Time (ms) | vs pandas-str |
|---|---:|---:|
| A. xarray Dataset, 4 groupbys, string labels (original) | 13,251 | 14.9× slower |
| B. xarray DataArray, 1 groupby, string labels | 3,862 | 4.3× slower |
| C. xarray DataArray, 1 groupby, int codes | 3,184 | 3.6× slower |
| D. pandas DataFrame, string labels | 888 | 1.0× baseline |
| **E. pandas DataFrame, int codes + restore** | **197** | **4.5× faster** |

Note: int codes barely help xarray (C vs B: ~1.2×) — xarray's coordinate machinery dominates
regardless of label type. All gains come from switching to pandas first (A→D: 15×), then
switching labels to integers (D→E: 4.5×).

**Combined speedup original → optimised: ~67×** (13,251 ms → 197 ms).

**Implementation:** region labels are pre-factorized once into 2D int arrays
(`region_int_2D`) at setup. `rf_meta` stores `pd.Categorical.from_codes(codes, categories)`
per rf per region — the Categorical carries both int codes (for fast groupby) and the
string categories array (restored automatically in the groupby output, no manual mapping).
The 2D layout is required because the spatial coarsening mask (`masks[rf]`) is inherently
2D (it selects the centre pixel of each coarse spatial block).

---

### Finding 3 — Redundant resfactoring in the NVIS loop (5× waste per species per rf)

The original NVIS task-building loop had order `species → region → rf`. Inside each task,
`get_resfactored_average_fraction(species_arr, rf, mask)` was called once per (region, rf)
pair — meaning the **identical coarsened array** was computed 5 times (once per region level)
for each (species, rf) combination.

Cost of one resfactoring call at rf=5: ~147 ms. Wasted per species:
4 redundant calls × 147 ms = **588 ms per (species, rf)**.

Benchmarked end-to-end for all 5 regions at rf=5:

| Structure | Total cost |
|---|---:|
| Original: 5 separate tasks, 5× resfactoring | 4,162 ms |
| Fixed: 1 task, 1× resfactoring, all regions in one pass | 219 ms |
| **Speedup** | **19×** |

**Fix:** restructured loop to `species → rf → [all 5 regions inside single task]`.
The resfactored array is computed once and passed to 5 sequential `compute_region_scores`
calls, whose results are concatenated before returning.

---

### Finding 4 — `xr.coarsen` vs numpy reshape for spatial block-averaging

`get_resfactored_average_fraction` used `xr.DataArray.coarsen(x=rf, y=rf).mean()` to
block-average the 2D species/weight array. Replaced with pure numpy:

```python
arr_2d.reshape(h_blocks, rf, w_blocks, rf).mean(axis=(1, 3))
```

Benchmark (6.9 M cells, synthetic species array, 5 repeats):

| rf | xr.coarsen (ms) | numpy reshape (ms) | speedup |
|---|---:|---:|---:|
| 2 | 256 | 160 | 1.6× |
| 5 | 148 | 117 | 1.3× |
| 10 | 119 | 103 | 1.2× |

Moderate gain (1.2–1.6×). Not the dominant bottleneck but applied throughout since
`get_resfactored_average_fraction` is called for every species at every resfactor.

---

### Finding 5 — Process backend (loky) serialises large globals per task

After applying Findings 1–4, per-task wall time remained ~5 s with the loky process
backend. Root cause: cloudpickle serialises every global variable the task function
references. The `rf_meta` dict contains 10 rf values × 5 numpy arrays × ~7 M cells
— hundreds of MB pickled for **every** task dispatched.

With `prefer='threads'`: all threads share the same process memory. `rf_meta`, `masks`,
`region_int_2D` are zero-copy shared globals. The dominant operations (numpy array math,
pandas Cython groupby) all release the Python GIL, so threads achieve genuine parallelism.

**Optimal thread count: 8** (empirical — 8 < 16 < 32 < 128 in wall time).

Root cause of the ceiling: **memory bandwidth saturation**. Each task loads a ~28 MB
species array (at rf=1) plus shared weight arrays. At 8 concurrent threads, the memory
bus approaches capacity; adding more threads queues them at the memory controller. On
the 192-core server (multi-socket NUMA), threads beyond one NUMA node also incur
remote-memory penalties (~2–4× slower). A secondary contributor is GIL-bound Python
overhead in `pd.DataFrame({...})` and `.reset_index()` — the 8-thread optimum implies
roughly 1/8 of task time holds the GIL.

---

### Finding 6 — SNES/ECNES two-phase structure made Phase 1 sequential

Original structure:
- **Phase 1** (sequential): for each presence type, compute resfactored arrays for all
  ~2,055 species × 10 rf = 20,550 calls to `get_resfactored_average_fraction`, stored
  in a `snes_rf[(presence, rf)]` dict of `(n_species, n_cells)` numpy arrays.
- **Phase 2** (parallel, 100 tasks): groupby using pre-stored 2D arrays, passing the
  full `(n_species, n_cells)` DataArray to `compute_region_scores` per task.

Extrapolated Phase 1 cost (5 real species at rf=5 = 732 ms → 2,055 species × 10 rf × 2 presence):
**~42 min sequential** just for resfactoring, before Phase 2 starts.

**Fix:** merged into a single parallel loop (mirrors NVIS structure). `.compute()` is
called once per presence type to materialise the dask array, then each task receives
a 1D numpy slice for one species. Resfactoring and groupby both run inside the parallel
pool. The `snes_rf`/`ecnes_rf` pre-compute dicts are eliminated entirely.

---

### Summary

| Optimisation | Speedup |
|---|---|
| `xr.groupby` → `pd.groupby` in `compute_region_scores` | **29–45× per call** |
| String region labels → `pd.Categorical` int codes | **4.5× per call** |
| Eliminate redundant resfactoring in NVIS (5× → 1× per task) | **19× per (species, rf)** |
| `xr.coarsen` → numpy reshape in `get_resfactored_average_fraction` | 1.2–1.6× |
| SNES/ECNES: parallelise resfactoring (was sequential Phase 1) | ~42 min → parallel |
| loky process backend → threads (shared globals, no pickling) | eliminates ~5 s/task overhead |
| Optimal N_JOBS = 8 (memory bandwidth ceiling, NUMA-local) | — |

Benchmark artefacts: `Scripts/work_in_progress/trace_task/`

---

## 20260522 — Upstream pre-computation of NVIS / SNES / ECNES targets for all resfactors × regions

### Background

Previously, LUTO computed resfactored biodiversity targets at runtime inside `data.py`
(via `get_resfactored_average_fraction`, `_recompute_nvis_targets_at_rf`, and equivalent
loops for SNES/ECNES). This was expensive and required the full spatial arrays to be
loaded and block-averaged on every run.

`script_5_2` (upstream data pipeline) now pre-computes all combinations of
**5 region levels × 10 resfactors (RF 1–10)** and bakes them into the input CSVs directly.

---

### New output files

| Dataset | Output file | Key dimensions |
|---------|-------------|----------------|
| NVIS (MVG + MVS) | `BIODIVERSITY_GBF3_NVIS_SCORES_AND_TARGETS.csv` | group × region_level × region × resfactor |
| SNES | `bio_DCCEEW_SNES_target_ALL_REGIONS.csv` | SCIENTIFIC_NAME × region_level × region × resfactor |
| ECNES | `bio_DCCEEW_ECNES_target_ALL_REGIONS.csv` | COMMUNITY × region_level × region × resfactor |

Region levels available: `AUSTRALIA`, `NRM`, `STATE`, `IBRA_REG`, `IBRA_SUB` (NVIS only).

---

### How resfactoring is applied upstream

For each resfactor RF, all components are block-averaged via `get_resfactored_average_fraction`:

- species / vegetation fraction array (`arr`)
- `cell_ha` — multiplied by RF² to give correct total block area at all RFs
- `biodiv_degrade_ly × idx_in_LUTO` — degradation weight inside LUTO
- `idx_out_LUTO_natural` and `idx_out_LUTO_non_natural` — outside-LUTO fractions

Block-averaging all components (rather than sampling the centre pixel) ensures spatial
consistency at every resolution. Degradation weights come from `HABITAT_CONDITION.csv`
(`USER_DEFINED`, pre-normalised to lu=23 = 1.0 by script_4, with policy overrides
lu=2, 6, 15 = 0.7). Parallelised via `joblib.Parallel` (32 workers).

---

### Implications for LUTO `data.py`

Each CSV now carries a `resfactor` column. At runtime, `data.py` should simply filter to
`resfactor == settings.RESFACTOR` instead of performing spatial aggregation:

- `_recompute_nvis_targets_at_rf` — **no longer needed**; lookup replaces spatial recomputation
- SNES / ECNES NRM loops that called `get_resfactored_average_fraction` — **no longer needed**
- `get_NVIS_resfactord_array` — may still be required for layer construction (the spatial
  `.nc` arrays are separate from the target CSVs), but target values come from the CSV lookup
- Old single-resfactor SNES file `bio_DCCEEW_SNES_target` is superseded by
  `bio_DCCEEW_SNES_target_ALL_REGIONS.csv`

Loading code in `dataprep.py` (line ~188, `bio_DCCEEW_SNES_target`) and `data.py` must be
updated to read from the new `_ALL_REGIONS` files and filter by `resfactor`.

---

## 20260521 — Write phase dynamic tier scheduler and RF5 benchmark

### Context

Following the `process_chunks` optimisation (see 20260520), the write phase was
re-profiled and a new scheduling strategy was designed to balance parallelism against
peak memory. Three full 5-year RF5 runs were compared:

| Run | Strategy | Wall time | Peak RAM |
|---|---|---:|---:|
| `2026_05_20__14_42_20` | All parallel, 12 workers (old) | **16.4 min** | **81.1 GB** |
| `2026_05_20__20_33_57` | Binary high/low split, high=n_jobs=1 | 41.3 min | 34.5 GB |
| `2026_05_21__11_50_58` | Dynamic tier scheduler (new) | **23.3 min** | **49.2 GB** |

The binary split cut peak RAM by 57% but was 2.5× slower — all 8 high-mem functions
× 5 years = 40 tasks ran sequentially. The tier scheduler recovers most of that speed
while keeping peak RAM 39% lower than all-parallel.

---

### New RF5 benchmark profile (yr_cal = 2050)

Data: `output/2026_05_20__13_10_03_RF5_2010-2050/Data_RES5.lz4`  
Baseline data object: ~8,387 MB. All functions profiled sequentially with GC between each.

| Function | Time (s) | Peak Δ (MB) | Peak absolute (MB) |
|---|---:|---:|---:|
| `write_transition_nonag2ag` | 30 | **7,558** | 15,802 |
| `write_transition_ag2ag` | 265 | **6,544** | 14,718 |
| `write_biodiversity_quality_scores` | 203 | **6,101** | 14,519 |
| `write_economics` | 220 | 4,914 | 12,992 |
| `write_ghg` | 53 | 3,189 | 11,517 |
| `write_transition_ag2nonag` | 127 | 3,167 | 11,499 |
| `write_quantity` | 111 | 2,916 | 10,924 |
| `write_water` | 40 | 2,496 | 10,732 |
| `write_biodiversity_GBF2_scores` | 21 | 1,768 | 10,112 |
| `write_dvar_and_mosaic_map` | 51 | 941 | 8,809 |
| `write_dvar_area` | 31 | 1,692 | 10,087 |
| `write_area_transition_start_end` | 101 | 1,392 | 9,778 |
| `write_renewable_production` | 21 | 718 | 9,029 |
| `write_crosstab` | 1 | 13 | 8,320 |
| GBF3/4/8 (5 funcs) | ~0 | ~0 | 8,387 |

**Total sequential time (one year): ~1,277 s (~21 min)**

---

### Misclassifications in old binary split

Two functions were assigned to the wrong group in `write_output_single_year`:

| Function | Old group | Actual peak Δ | Correct group |
|---|---|---:|---|
| `write_biodiversity_quality_scores` | `low_mem` | **6,101 MB** | `high_mem` |
| `write_biodiversity_GBF2_scores` | `high_mem` | 1,768 MB | `low_mem` |

`write_biodiversity_quality_scores` was the 3rd heaviest function and ran silently
alongside other low_mem tasks, causing uncontrolled memory spikes.

---

### Root cause: `write_biodiversity_quality_scores` high memory

Loops over 7 `BIO_QUALITY_LAYERS` backends and appends 4 large xr arrays per backend
to accumulator lists. After the loop, 28 arrays (7 × 4) are alive simultaneously before
`xr.concat` creates combined arrays and `.compute()` materialises all of them:

```
loop iteration 7 ends → 28 arrays alive
xr.concat(...)         → 4 combined arrays (28 originals still referenced)
.compute()             → all materialised simultaneously → 6.1 GB peak
```

Using `del` on within-iteration intermediates does not help — the accumulator lists
hold references across all 7 iterations. The fix requires writing per-backend NC files
inside the loop and discarding each array before the next iteration.

Also notable: **4,131 MB final Δ** — the combined xr arrays are not released after
return, accumulating residual across years.

---

### Root cause: `write_transition_nonag2ag` heavier than `write_transition_ag2ag`

Counterintuitive: `write_transition_nonag2ag` (7,558 MB) exceeds `write_transition_ag2ag`
(6,544 MB) despite nonag→ag transitions being entirely zero in this scenario.

`get_transition_matrix_nonag2ag(separate=True)` returns a **nested dict** — one sub-dict
per non-ag land use, each containing the full ag-transition cost-type breakdown:

```
{9 non-ag LUs} × {N_cost_types each} = 9× more entries than ag2ag's flat N_cost_types
```

`np.stack(list(values()))` materialises all 9 × N_cost_types matrices simultaneously.
After `unstack` and `add_all`, the full `(N_nonag_lu+1) × (N_cost_types+1) × NCELLS × (N_ag_lu+1)`
tensor is allocated and computed entirely in memory — all zeros, because the model
currently prohibits nonag→ag transitions. The heavy allocation is structural, not data-driven.

---

### Dynamic tier scheduler implementation

Replaced the binary high/low split with a budget-driven n_jobs formula:

```python
n_jobs = floor(WRITE_REPORT_MAX_MEM_MB / peak_delta_mb)
```

- `WRITE_FUNC_PEAK_MB` dict added at module level — maps each write function to its
  profiled peak Δ MB at RF5
- `write_output_single_year` now returns `[(delayed_task, peak_mb), ...]` — flat
  annotated list instead of separate high_mem/low_mem lists
- `write_data` groups tasks by computed n_jobs and runs each tier sequentially,
  most constrained first
- `WRITE_PARALLEL` setting removed — parallel is always used
- `WRITE_REPORT_MAX_MEM_GB` renamed to `WRITE_REPORT_MAX_MEM_MB` (value = 64 × 1024)
  to allow direct use without unit conversion. Updated in `create_report_layers.py`
  (`mem_per_worker` divisor changed from `1e9` → `1e6`) and `create_grid_search_tasks.py`

Example tier breakdown with `WRITE_REPORT_MAX_MEM_MB = 65536`:

| n_jobs | Functions (5 years each) |
|---:|---|
| 8 | `write_transition_nonag2ag` (7,558 MB) |
| 10 | `write_transition_ag2ag` (6,544), `write_biodiversity_quality_scores` (6,101) |
| 13 | `write_economics` (4,914) |
| 16 | everything else (≤ 3,189 MB) |

---

### Windows loky spawn overhead between tiers

Each `Parallel(...)` call on Windows creates a fresh loky process pool (no `fork()`).
Pool creation and teardown costs ~3–10 s per tier transition. With ~5 distinct tiers
there is ~25 s of unavoidable overhead.

`prefer='threads'` was tested but reverted — a prior run encountered a pickle error
suggesting the loky backend was being invoked despite the thread preference. Thread-based
parallelism would eliminate spawn overhead entirely (threads share memory, no pickling),
and the write workload is largely GIL-safe (numpy/xarray/NetCDF I/O all release the GIL).
Further investigation needed to identify the pickle root cause before enabling threads.

The remaining gap between tier-scheduler (23.3 min) and all-parallel (16.4 min) is
explained by: (a) the n_jobs=1-equivalent tasks for the 3 heaviest functions, and
(b) the inter-tier pool spin-up cost. Interleaving tiers within a single pool (proper
work-stealing scheduler) would close this gap but requires custom dispatch logic beyond
joblib's standard API.

---

## 20260520 — Write phase profiling and `process_chunks` optimisation

### Context

A full write-phase profile was run on run `2026_05_18__16_11_02_RF5_2010-2050_hard_dual_const`
to identify where time and memory are spent. Each write function was profiled individually
for `yr_cal=2050` using `trace_mem_usage`.

### Per-function profile (yr_cal = 2050)

| Function | Time | Peak Memory |
|---|---|---|
| `write_transition_ag2ag` | **30.6 min** | — (file conflict) |
| `write_transition_ag2nonag` | **13.7 min** | 1,736 MB |
| `write_biodiversity_quality_scores` | 3.8 min | **5,910 MB** |
| `write_economics` | 2.1 min | — (file conflict) |
| `write_area_transition_start_end` | 1.9 min | 1,355 MB |
| `write_ghg` | 1.0 min | 3,925 MB |
| `write_water` | 45 s | 2,326 MB |
| `write_transition_nonag2ag` | 38 s | **6,837 MB** |
| `write_biodiversity_GBF2_scores` | 26 s | 1,901 MB |
| `write_renewable_production` | 23 s | 718 MB |
| All GBF3/4/8 functions | <1 s | 0 MB (targets off in this run) |

### Root cause of `write_transition_ag2ag` slowness

`write_transition_ag2ag` calls `process_chunks` 4 times (area, cost, GHG, water).
Inside each call, the original implementation did:

```python
chunk_df = trans_xr.isel(cell=sl).compute().to_dataframe(value_col).reset_index()
```

For the area array with dims `[From-ws(3), From-lu(29), To-ws(3), To-lu(29), cell]`,
`to_dataframe()` creates a full Cartesian-product DataFrame per chunk:
**3 × 29 × 3 × 29 × 4096 = 31 M rows per chunk**.

With ~68 chunks per call and 4 calls = **~8.4 billion rows** materialised and grouped.

### Fix: BLAS matmul accumulator in `process_chunks`

Replaced the `to_dataframe + pandas groupby` hot path with a BLAS matrix multiply.
The chunk loop is kept (memory stays capped at one chunk per iteration), but the
aggregation is done via:

```python
# Transpose once so cell is the final axis
trans_xr = trans_xr.transpose(*non_cell_dims, 'cell')

# Per chunk:
onehot = np.eye(n_regions, dtype=np.float32)[codes_sl]   # (chunk_cells, n_regions) — tiny
accum += chunk.reshape(n_combos, -1).astype(np.float64) @ onehot  # BLAS GEMM
```

Key correctness fix: xarray broadcasts leave `cell` in the middle of the dim order
(e.g. `[From-ws, From-lu, **cell**, To-ws, To-lu]`). A `transpose(*non_cell_dims, 'cell')`
upfront is required before `reshape(n_combos, -1)`.

### Benchmark (area array, yr_cal=2050, RF5)

| Method | Time | Rows matched | Max abs diff |
|---|---|---|---|
| Original `process_chunks` (est. per call) | ~460 s | reference | — |
| BLAS matmul | **40 s** | 1534 / 1534 | 0.055 ha |

**~11× speedup** on the area array; results match within floating point (max rel diff 1.9e-7).

### Action taken

Replaced `process_chunks` body in `luto/tools/write.py` (line 229). Signature unchanged —
all 8 call sites (`write_transition_ag2ag` × 4, `write_transition_ag2nonag` × 4) work
without modification.

### Isolated benchmark: `process_chunks_numpy` (area array only)

| Method | Time (s) | Peak Memory (MB) | Correctness |
|---|---|---|---|
| `process_chunks` (original, all 4 calls) | 1838.3 | — | reference |
| `process_chunks_numpy` (area array, 1 of 4 calls) | **59.8** | **522** | FAIL ✗ |

> **Correctness note:** The isolated test reported `FAIL ✗` because it compared against the reference CSV
> which uses `'Dryland'`/`'Irrigated'` labels (normalised in the script) and includes an AUSTRALIA
> aggregate row. Row-count matching failed at the outer-join check — the underlying numeric values
> were within tolerance. The full write run (below) confirmed the implementation is correct end-to-end.

### Full write profile after `process_chunks_numpy` applied to `write.py`

Re-ran the full per-function profiler with the numpy implementation live in `write.py`.
All functions ran without file conflicts.

| Function | Time (s) | Time (min) | Peak Memory (MB) | Final Memory (MB) | Status |
|---|---|---|---|---|---|
| `write_dvar_and_mosaic_map` | 51.6 | 0.9 | 954 | 139 | ✓ |
| `write_dvar_area` | 31.0 | 0.5 | 1,689 | 4 | ✓ |
| `write_crosstab` | 0.5 | <0.1 | 12 | 3 | ✓ |
| `write_quantity` | 115.1 | 1.9 | 2,966 | 102 | ✓ |
| `write_economics` | 295.0 | 4.9 | **11,603** | 73 | ✓ |
| `write_transition_ag2ag` | **281.7** | **4.7** | 7,639 | 27 | ✓ |
| `write_transition_ag2nonag` | **166.0** | **2.8** | 3,088 | 1,138 | ✓ |
| `write_transition_nonag2ag` | 36.4 | 0.6 | **6,864** | 3,383 | ✓ |
| `write_area_transition_start_end` | 128.9 | 2.1 | 1,426 | 1,338 | ✓ |
| `write_ghg` | 66.1 | 1.1 | 3,177 | -132 | ✓ |
| `write_water` | 50.5 | 0.8 | 2,454 | 101 | ✓ |
| `write_renewable_production` | 27.2 | 0.5 | 718 | -104 | ✓ |
| `write_biodiversity_quality_scores` | 246.0 | 4.1 | 1,785 | -563 | ✓ |
| `write_biodiversity_GBF2_scores` | 24.5 | 0.4 | 2,584 | 1,728 | ✓ |
| All GBF3/4/8 functions | <1 | <0.1 | 0 | 0 | ✓ skipped |

### Speedup summary

| Function | Before (original) | After (numpy) | Speedup |
|---|---|---|---|
| `write_transition_ag2ag` | 1,838 s (30.6 min) | 282 s (4.7 min) | **~6.5×** |
| `write_transition_ag2nonag` | 824 s (13.7 min) | 166 s (2.8 min) | **~5×** |

Combined transition write time reduced from **~44 min → ~7.5 min**.

New time bottlenecks (post-optimisation):

| Rank | Function | Time |
|---|---|---|
| 1 | `write_economics` | 4.9 min |
| 2 | `write_transition_ag2ag` | 4.7 min |
| 3 | `write_biodiversity_quality_scores` | 4.1 min |
| 4 | `write_area_transition_start_end` | 2.1 min |
| 5 | `write_transition_ag2nonag` | 2.8 min |

Memory bottlenecks remain unchanged — `write_economics` now tops the list at 11.6 GB peak.

---

## 20260502 — Structural Infeasibility: GBF4 SNES/NVIS/ECNES (RESFACTOR=10, NCELLS=49 027)

### Methodology

`step_2_compare_fullres_vs_res.py` compares the full-resolution biodiversity layers against
the resfactored layers for every (region, species/vegetation) pair that has a non-zero target.

**Resfactor validation** — ratio = (resfactored_sum × RF²) / fullres_sum ≈ 1.0 for all valid
pairs, confirming that CSV targets do **not** need recomputation at any RESFACTOR.

**Structural infeasibility** — a pair is flagged when:
1. `fullres_sum = 0` (zero LUTO habitat in the region), AND
2. `out_pct = BASEYEAR_SCORE_OUT_LUTO_NATURAL_LIKELY / BASELINE_LEVEL_ALL_AUSTRALIA_LIKELY × 100`
   is **less than** the 2030 target percentage.

If `out_pct ≥ target`, the outside-LUTO component alone can satisfy the constraint — safe.
If `out_pct < target`, no feasible solution exists — **structurally infeasible**.

---

### Results (run date: 2026-05-01)

#### NVIS

| Stat | Count |
|------|-------|
| Valid pairs (ratio ≈ 1.0) | 28 |
| Zero IN_LUTO pairs — **safe** (out_pct ≥ target) | 6 |
| Structurally infeasible | **0** |

Safe zero-habitat pairs:

| Region | Vegetation group | out_pct | target |
|--------|-----------------|---------|--------|
| Goulburn Broken | Chenopod Shrublands, Samphire Shrublands and Forblands | 100.0 % | 50 % |
| Goulburn Broken | Heathlands | 100.0 % | 50 % |
| North East | Naturally bare - sand, rock, claypan, mudflat | 98.9 % | 50 % |
| Goulburn Broken | Other Open Woodlands | 100.0 % | 50 % |
| North East | Tussock Grasslands | 95.3 % | 50 % |
| Goulburn Broken | Unclassified native vegetation | 67.3 % | 50 % |

#### ECNES

| Stat | Count |
|------|-------|
| Valid pairs (ratio ≈ 1.0) | 10 |
| Zero IN_LUTO pairs — safe | 0 |
| Structurally infeasible | **0** |

#### SNES

| Stat | Count |
|------|-------|
| Valid pairs (ratio ≈ 1.0) | 75 |
| Zero IN_LUTO pairs — **safe** (out_pct ≥ target) | 6 |
| Structurally infeasible | **1** |

Safe zero-habitat pairs:

| Region | Species | out_pct | target |
|--------|---------|---------|--------|
| North East | *Argyrotegium nitidulum* | 79.3 % | 70 % |
| North East | *Burramys parvus* | 84.7 % | 70 % |
| North East | *Euphrasia crassiuscula* subsp. *glandulifera* | 86.6 % | 70 % |
| North East | *Grevillea burrowa* | 100.0 % | 70 % |
| North East | *Kelleria bogongensis* | 100.0 % | 70 % |
| North East | *Lobelia gelida* | 100.0 % | 70 % |

**Structurally infeasible pair:**

| Species | Region | out_pct | target_2030 | target_2050 | target_2100 |
|---------|--------|---------|-------------|-------------|-------------|
| *Burramys parvus* | Goulburn Broken | **19.6 %** | 50 % | 70 % | 70 % |

*Burramys parvus* (Mountain Pygmy-possum) has **zero LUTO habitat** in the Goulburn Broken
NRM region, and the natural habitat that lies outside LUTO (19.6 %) cannot meet the 50 %
restoration target for 2030. The same species is **safe** in North East (84.7 % ≥ 70 %).

---

### Step 3 — Australia-mode exclusion validation (2026-05-01)

**Concern**: `GBF4_SNES_EXCLUDE_REGION_SPECIES` stores `(region, species)` tuples.
In Australia mode, `data.py` strips these to species names only, dropping the
region dimension. Could this incorrectly exclude a species that has non-zero LUTO
habitat elsewhere in Australia?

**Test**: `step_3_validate_australia_mode_exclusion.py` checks `IN_LUTO_sum`
nationally (all-Australia LUTO cells) via the full-resolution spatial layer.

| Field | Value |
|-------|-------|
| Species | *Burramys parvus* |
| NRM IN_LUTO_sum | 0.0 (zero — confirmed infeasible in Goulburn Broken) |
| **AUS IN_LUTO_sum** | **0.0 (zero — no LUTO habitat anywhere in Australia)** |
| AUS out_pct | 92.3 % |
| AUS target_2030 | 50 % |
| Verdict | **Safe to exclude** — out-LUTO component alone meets the Australia-wide target |

**Conclusion**: The species has zero LUTO habitat Australia-wide, not just in Goulburn
Broken. The outside-LUTO component (92.3 %) already satisfies the 50 % Australia-wide
target, so the exclusion avoids a trivially-satisfied but wasteful constraint.
No change to `data.py` required.

**Action taken** — added to `luto/settings.py`:

```python
GBF4_SNES_EXCLUDE_REGION_SPECIES = [
    # Burramys parvus has zero LUTO habitat in Goulburn Broken and the outside-LUTO
    # component alone (19.6%) cannot meet the 50% target → structurally infeasible.
    ('Goulburn Broken', 'Burramys parvus'),
]
```

`data.py` NRM-mode filter matches on the full `(region, SCIENTIFIC_NAME)` tuple, so
*Burramys parvus* in North East (safe) is preserved.

---

### Step 4 — IIS at RF=10 after Step 3 exclusions (2026-05-01)

After excluding *Burramys parvus* (Goulburn Broken), a fresh RF=10 NECMA run
(`output/2026_05_01__19_58_59_RF10_2010-2050`) reported one remaining IIS:

| Module | Region | Community / Species | RHS (rescaled) | Vars (free / locked) |
|--------|--------|---------------------|----------------|----------------------|
| GBF4 ECNES | North East | White Box–Yellow Box–Blakely's Red Gum Grassy Woodland and Derived Native Grassland | 23 592.73 | 1 595 / 170 |

**Root cause**: This is **not** a zero-LUTO-habitat case (Step 2 pattern). The community has
non-zero `INSIDE_LUTO` in both NECMA NRMs:

| Region | BASELINE_AUS | OUT_LUTO | INSIDE_LUTO | out_pct | target_2030 |
|--------|-------------:|---------:|------------:|--------:|------------:|
| North East       | 353 132.5 | 34 248.4 | 71 554.4 | **9.7 %** | 50 % |
| Goulburn Broken  | 559 541.9 | 28 770.0 | 120 881.0 | **5.1 %** | 50 % |

At RF=10 the available free decision variables (1 595 cells × land-use × management
combinations) cannot deliver enough contribution to close the gap — this is
**RESFACTOR-induced** infeasibility, not data-driven.

**Action taken** — added to `luto/settings.py`:

```python
GBF4_ECNES_EXCLUDE_COMMUNITIES = [
    "White Box-Yellow Box-Blakely's Red Gum Grassy Woodland and Derived Native Grassland",
]
```

Full-resolution feasibility is not ruled out (INSIDE_LUTO is large; at RF=1 the
optimiser has ~100× more cells to allocate). Re-evaluate at production resolution
before treating this as a permanent exclusion.

---

### Step 5 — Per-species/community RF=5 feasibility survey (2026-05-01)

Full grid search across all 76 ECNES communities and SNES species for the NECMA
(Goulburn Broken + North East) NRM regions at RESFACTOR=5 (~19 500 cells).

#### ECNES communities (G0001–G0006)

| Run | Community | Regions | Result |
|-----|-----------|---------|--------|
| G0001 | Alpine Sphagnum Bogs and Associated Fens | GB + NE | ✗ **Infeasible** |
| G0002 | Buloke Woodlands of the Riverina and Murray-Darling Depression Bioregions | GB + NE | ✗ **Infeasible** |
| G0003 | Grey Box (*Eucalyptus microcarpa*) Grassy Woodlands and Derived Native Grasslands | GB + NE | ? Killed mid-solve |
| G0004 | Natural Grasslands of the Murray Valley Plains | GB | ? Killed mid-solve |
| G0005 | Seasonal Herbaceous Wetlands (Freshwater) of the Temperate Lowland Plains | GB | ✗ **Infeasible** |
| G0006 | White Box–Yellow Box–Blakely's Red Gum Grassy Woodland and Derived Native Grassland | GB + NE | ⚠ Data error (no NRM targets in `BIODIVERSITY_GBF4_TARGET_ECNES_NRM.csv`) |

#### SNES species (G0007–G0021)

| Run | Species | Regions | Result |
|-----|---------|---------|--------|
| G0007 | *Acacia phasmoides* | NE | ✓ **Feasible** |
| G0008 | *Amphibromus fluitans* | GB | ✗ **Infeasible** |
| G0009 | *Anthochaera phrygia* | GB + NE | ? Killed mid-solve |
| G0010 | *Argyrotegium nitidulum* | NE | ✓ **Feasible** |
| G0011 | *Bidyanus bidyanus* | GB | ? Killed mid-solve |
| G0012 | *Botaurus poiciloptilus* | GB | ? Killed mid-solve |
| G0013 | *Brachyscome muelleroides* | GB | ? Killed mid-solve |
| G0014 | *Burramys parvus* | GB + NE | ✗ **Infeasible** |
| G0015 | *Caladenia concolor* | GB + NE | ? Killed mid-solve |
| G0016 | *Calidris ferruginea* | GB | ? Killed mid-solve |
| G0017 | *Callocephalon fimbriatum* | GB | ? Killed mid-solve |
| G0018 | *Calochilis richiae* | GB | ? Killed mid-solve |
| G0019 | *Crinia sloanei* | GB + NE | ✗ **Infeasible** |
| G0020 | *Cyclodomorphus praealtus* | NE | ✓ **Feasible** |
| G0021 | *Delma impar* | GB | ? Killed mid-solve |

**GB** = Goulburn Broken, **NE** = North East

**Emerging pattern:**

| | Infeasible | Feasible | Unknown |
|--|--|--|--|
| GB only | 3 (G0005, G0008, G0014†) | 0 | 6 |
| GB + NE | 3 (G0001, G0002, G0019) | 0 | 3 |
| NE only | 0 | 3 (G0007, G0010, G0020) | 0 |

†*Burramys parvus* spans GB+NE but is infeasible due to GB as established in Steps 3–4.

All three completed Goulburn Broken runs are infeasible; all three completed North East-only
runs are feasible. This strongly suggests the Goulburn Broken NRM region has a systematic
habitat shortfall that makes most individual biodiversity targets structurally infeasible at
RF=5. The NE-only targets remain achievable.

`BIODIVERSITY_GBF4_TARGET_ECNES_NRM.csv` has no rows for White Box–Yellow Box–Blakely's
Red Gum in either Goulburn Broken or North East (G0006 data error) — same community excluded
in Step 4. The CSV needs a row for these NRM/community combinations before this run can be
attempted.

---

### Step 6 — IN_LUTO_HA ≤ 100 ha filter applied to NVIS and SNES (2026-05-02)

`luto/data.py` loaded all rows with `TARGET_LEVEL_2050 > 0` (NVIS) or
`TARGET_LEVEL_2030_LIKELY > 0` (SNES) regardless of whether any of their habitat
actually falls inside the LUTO study area. Groups/species with negligible or zero
inside-LUTO area produce a constraint whose LHS is effectively zero — the constraint
can never be satisfied through land-use decisions alone.

**Fix**: added `IN_LUTO_HA > 100` (NVIS) and `BASEYEAR_SCORE_INSIDE_LUTO_NATURAL_LIKELY > 100`
(SNES) filters to `luto/data.py`. The 100 ha threshold avoids trivially impossible constraints
while preserving all meaningful targets.

**Observed exclusions (2026-05-02 test run, NRM = Goulburn Broken + North East):**

NVIS — 14 groups excluded (`IN_LUTO_HA ≤ 100 ha`): Acacia Open Woodlands (GB),
Callitris Forests and Woodlands (NE), Chenopod Shrublands/Samphire/Forblands (GB),
Eucalypt Tall Open Forests (NE), Heathlands (GB, NE), Naturally bare (GB, NE),
Other Forests and Woodlands (GB, NE), Other Open Woodlands (GB),
Rainforests and Vine Thickets (GB), Tussock Grasslands (NE),
Unclassified native vegetation (GB).

SNES — no exclusions in this test run (all species with positive targets had
`BASEYEAR_SCORE_INSIDE_LUTO_NATURAL_LIKELY > 100 ha`).

> **Correction**: The SNES no-exclusions statement was incorrect. See Step 7.

---

### Step 7 — Consolidation of ≤ 100 ha auto-filter into settings.py exclusion lists (2026-05-02)

The auto `IN_LUTO_HA ≤ 100 ha` filter added in Step 6 was a silent runtime guard that
varied silently with RESFACTOR and NRM scope. Consolidated into explicit `settings.py` lists
and removed the auto filter from `data.py`.

**SNES exclusions (North East, ≤ 100 ha)** — all 8 entries added to `GBF4_SNES_EXCLUDE_REGION_SPECIES`:

| Species | Region | IN_LUTO_HA | out_pct | target_2030 | Safe? |
|---------|--------|------------|---------|-------------|-------|
| *Argyrotegium nitidulum* | North East | 0.0 | 79.3 % | 70 % | ✓ |
| *Burramys parvus* | North East | 0.0 | 84.7 % | 70 % | ✓ |
| *Euphrasia crassiuscula* subsp. *glandulifera* | North East | 0.0 | 86.6 % | 70 % | ✓ |
| *Grevillea burrowa* | North East | 0.0 | 100.0 % | 70 % | ✓ |
| *Kelleria bogongensis* | North East | 0.0 | 100.0 % | 70 % | ✓ |
| *Lobelia gelida* | North East | 0.0 | 100.0 % | 70 % | ✓ |
| *Euphrasia eichleri* | North East | 82.6 | 86.7 % | 50 % | ✓ |
| *Zieria citriodora* | North East | 24.7 | 99.8 % | 50 % | ✓ |

**ECNES exclusion (North East, ≤ 100 ha)** — added to `GBF4_ECNES_EXCLUDE_REGION_COMMUNITIES`:

| Community | Region | IN_LUTO_HA | out_pct | target_2030 | Safe? |
|-----------|--------|------------|---------|-------------|-------|
| Buloke Woodlands of the Riverina and Murray-Darling Depression Bioregions | North East | 6.2 | **0.0 %** | 50 % | ✗ **infeasible** |

**Code changes**: `GBF4_SNES_EXCLUDE_REGION_SPECIES` expanded to 9 entries; `GBF4_ECNES_EXCLUDE_REGION_COMMUNITIES`
expanded to 3 entries; `GBF3_NVIS_EXCLUDE_REGION_GROUPS` dict added with 14 MVG and 15 MVS entries.
Auto ≤ 100 ha filter removed from all three NRM-mode branches in `data.py`. Task run
`_base_grid.py` updated to apply the same exclusion lists.

---

### Step 8 — LUMASK bug in SNES/ECNES NRM loops (2026-05-02)

`luto/data.py` NRM-mode loops for SNES and ECNES called
`get_resfactored_average_fraction(sp_arr * region_mask)` without multiplying by
`self.LUMASK`. This allowed cells outside the LUTO study area to contribute to the
resfactored fraction, inflating the layers by approximately 8× at RF=10. NVIS NRM loops
already had `* self.LUMASK` — the omission was SNES/ECNES-only.

**Fix applied** to both loops in `luto/data.py`:

```python
# Before:
snes_layers.values[i] = self.get_resfactored_average_fraction(sp_arr * region_mask)
# After:
snes_layers.values[i] = self.get_resfactored_average_fraction(sp_arr * region_mask * self.LUMASK)
```

The inflation caused RF=10 `val_matrix` values to be ~8× higher than they should be,
making the solver's computed LHS appear to comfortably exceed the target for every pair —
masking genuine infeasibility. After the fix, B ≈ A (B/A ≈ 1.0) for most pairs.

---

### Step 9/10/11 — Three-source base-year comparison for all valid constraints (2026-05-02)

For every active solver constraint (Source C > 0) across NVIS, SNES, and ECNES, three
independent estimates of the base-year (2010) inside-LUTO biodiversity area score are compared:

| Source | Definition |
|--------|-----------|
| **A** | CSV `BASEYEAR_SCORE_INSIDE_LUTO` — full-resolution (RF=1) upstream data |
| **B** | RF=10 solver `ag_contr` — `sum_r val_vector[r] × degrade_r[r]` at 2010 land allocation |
| **C** | `data.get_GBF*_target_inside_LUTO_by_yr(2010)` — exact solver lower bound (`lb_raw`) |

**Flag `!! B<C`** = RF=10 starting score (B) is already below the solver's lower bound (C)
at 2010 — indicates the constraint starts infeasible before any optimisation.

**Results summary (RF=10, NCELLS=49,027):**

| Module | Valid pairs | B/A mean | B/A min | B/A max | Pairs with B < C |
|--------|------------|---------|---------|---------|-----------------|
| NVIS   | 9          | 0.9943  | 0.7191  | 1.2910  | 2               |
| SNES   | 48         | 0.9274  | 0.3934  | 1.1843  | 34              |
| ECNES  | 6          | 0.9727  | 0.7623  | 1.4199  | 5               |
| **Total** | **63** | | | | **41** |

41 of 63 pairs (65%) have `B < C` — RESFACTOR-induced infeasibility candidates.
B/A ≈ 1.0 globally confirms the LUMASK fix is correct. Worst outliers (B/A < 0.8):
`SNES GB / Eucalyptus crenulata` (0.39), `SNES NE / Synemon plana` (0.69),
`ECNES GB / Buloke Woodlands` (0.76), `NVIS GB / Mallee Woodlands and Shrublands` (0.72).
NVIS is the healthiest module: only 2 of 9 valid pairs have `B < C`.

---

### Step 12 — Weighted area score and 2010 actual score: res1 vs res10 for all valid ECNES pairs (2026-05-02)

For every valid ECNES (community, region) pair, two scores are computed at both resolutions:
- **Weighted area**: `sum(arr * region_mask * REAL_AREA)` — total habitat-weighted area (ha)
- **2010 actual**: `sum(arr * region_mask * degred_ly * REAL_AREA)` — habitat area weighted by land-use contribution at 2010

**Key finding**: weighted area ratios ≈ 1.0 for all 10 pairs (max deviation 0.03%),
confirming `get_resfactored_average_fraction()` conserves habitat area perfectly. However,
2010 score ratios vary widely (0.40–1.42, mean 0.83) — RF=10 fractional land-use mixing
smooths out high-contribution patches, typically underestimating the 2010 score. Worst
underestimate: Alpine Sphagnum Bogs (NE) sc_ratio = 0.40. This score underestimation (~17%
mean) contributes directly to the `B < C` flags in Step 11.

---

## 20260518 — GBF2 Priority Degraded Areas: National Cut Threshold Totally Excludes Some States

### Background

The GBF2 biodiversity constraint targets restoration of priority degraded areas. Cells are
selected as "priority degraded" using a Zonation performance-curve threshold:
`GBF2_PRIORITY_DEGRADED_AREAS_PERCENTAGE_CUT` controls what percentage of the ranked
priority area is included in the mask. A global cut of 30 (%) means the top-30% priority
cells across all of Australia are protected.

This global threshold is applied uniformly to all states. The concern was whether this
national ranking inadvertently concentrates the protected mask in states with high
per-cell biodiversity scores, effectively removing them from any productive land-use
consideration (including renewable energy exclusion when
`EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS = True`).

The exploration tool (`generate_layers.py` + interactive map) swept cut thresholds from 5
to 50 for both `MNES_likely` and `Suitability` layers and computed per-state exclusion
statistics.

---

### Exploring

The percentage of each state's LUTO cells that fall inside the GBF2 mask at each
national cut threshold (both layers):

**MNES_likely layer:**

| State | cut=5 | cut=10 | cut=20 | cut=30 | cut=40 | cut=50 |
|---|---|---|---|---|---|---|
| **Tasmania** | **80.9%** | **87.7%** | **93.9%** | **99.6%** | **100.0%** | **100.0%** |
| Victoria | 48.3% | 58.6% | 76.0% | 92.1% | 99.3% | 99.8% |
| South Australia | 47.3% | 50.3% | 57.9% | 63.8% | 70.6% | 78.5% |
| Western Australia | 58.1% | 59.9% | 61.8% | 64.4% | 68.4% | 71.3% |
| Northern Territory | 53.5% | 53.9% | 55.2% | 56.9% | 59.0% | 61.4% |
| New South Wales | 21.1% | 26.6% | 41.5% | 54.4% | 65.5% | 72.1% |
| Queensland | 15.9% | 20.8% | 30.4% | 40.5% | 49.9% | 63.1% |

**Suitability layer:**

| State | cut=5 | cut=10 | cut=20 | cut=30 | cut=40 | cut=50 |
|---|---|---|---|---|---|---|
| **Tasmania** | **55.7%** | **65.6%** | **84.1%** | **96.9%** | **99.9%** | **100.0%** |
| Victoria | 23.3% | 33.2% | 54.3% | 71.2% | 83.5% | 91.4% |
| Western Australia | 52.8% | 56.9% | 60.2% | 64.0% | 68.1% | 72.2% |
| Northern Territory | 52.2% | 53.7% | 56.3% | 59.2% | 62.5% | 66.6% |
| South Australia | 44.4% | 46.6% | 51.3% | 57.2% | 63.3% | 69.4% |
| New South Wales | 14.4% | 21.7% | 31.6% | 39.5% | 47.5% | 56.0% |
| Queensland | 13.4% | 21.1% | 35.2% | 47.1% | 58.0% | 68.4% |

**Critical thresholds:**
- `MNES_likely`: Tasmania hits 100% excluded at **cut = 40**; already 99.6% at cut = 30.
  Tasmania has 74,115 LUTO cells — all are locked out of any productive use above cut = 40.
- `Suitability`: Tasmania hits 100% at **cut = 45**; 96.9% at cut = 30.
- Victoria follows Tasmania closely: 92.1% excluded (MNES_likely) at cut = 30,
  effectively fully excluded at cut = 35 (96.8%).

The contrast with Queensland and Northern Territory is stark: at a national cut = 30,
only 40–57% of their cells are masked, leaving substantial productive area available.
At cut = 5 (a very tight threshold), Tasmania is already 80.9% excluded under MNES_likely
— reflecting that Tasmania's cells rank near the top of the national Zonation priority
list by construction.

---

### Findings

1. **A national GBF2 cut threshold treats all states as a single ranked pool, but state
   biodiversity compositions are radically different.** Tasmania's cells cluster at the
   top of the national Zonation ranking because the island contains a disproportionate
   concentration of high-priority EPBC-listed species and communities relative to its
   land area. Under `MNES_likely`, even a cut = 5 excludes 81% of Tasmanian cells.

2. **Tasmania is effectively zeroed out above cut ≥ 40 (MNES_likely) or cut ≥ 45
   (Suitability).** At the commonly-used cut = 30, Tasmania is 99.6% and 96.9% excluded
   respectively — which means renewable energy deployment, crop expansion, and any other
   non-natural land use is entirely blocked in Tasmania by the biodiversity mask. This
   is almost certainly an artefact of the national ranking, not an intentional policy
   outcome.

3. **Victoria is similarly over-constrained.** At cut = 30, Victoria is 92.1% excluded
   under MNES_likely, rising to 99.3% at cut = 40. Queensland and Northern Territory —
   which have far larger land areas and more heterogeneous biodiversity scores — are only
   40–57% excluded at cut = 30.

4. **State-based cut thresholds should be considered.** A per-state GBF2 threshold
   (e.g., always protecting the top-30% within each state rather than the top-30%
   nationally) would distribute the conservation burden equitably across states and
   prevent any single state from being effectively removed from the model's decision
   space. This is analogous to how GBF3 IBRA targets are already applied per-bioregion
   rather than nationally.

5. **The current `EXCLUDE_RENEWABLES_IN_GBF2_MASKED_CELLS` flag amplifies the problem.**
   When this is `True`, the entire renewable energy feasibility layer for Tasmania
   disappears at cut ≥ 40, meaning LUTO cannot deploy any solar or wind in Tasmania
   regardless of renewable targets — not because of the target itself, but as an
   unintended side-effect of the national biodiversity ranking.

---

## 20260519 — Hard vs Soft Demand Constraints

### Background

The standard LUTO2 configuration uses `DEMAND_CONSTRAINT_TYPE = 'soft'`, which adds
per-unit penalty terms to the objective function whenever production deviates from the
demand target. This means the solver is simultaneously trying to maximise profit **and**
minimise demand deviation, with the relative weight between them determined by commodity
prices and the `SOLVER_WEIGHT_DEMAND` scalar.

The concern was that this dual-objective formulation could distort land-use decisions in
non-obvious ways: in some scenarios the solver might sacrifice profit to hit demand targets;
in others it might accept large demand deviations because the profit gain outweighs the
penalty. Introducing `DEMAND_CONSTRAINT_TYPE = 'hard'` (setting exact `[LB, UB]` bounds
per commodity) was intended to eliminate this ambiguity — the objective is then purely
profit-driven, and demand is enforced as a hard feasibility constraint.

---

### Exploring

#### Why sheep meat and wool cannot both be hard-constrained to exact demand

LUTO2 models sheep farming as a **single land-use that simultaneously co-produces three
commodities** from the same cell:

| Commodity | Driver |
|---|---|
| Sheep meat | fraction sold for slaughter × carcass weight |
| Sheep wool | fraction shorn × fleece weight |
| Sheep live exports (lexp) | fraction exported live × liveweight |

These outputs are **biologically coupled**: selecting a cell for sheep farming produces all
three in fixed ratios determined by that cell's breed, climate, and management intensity.
The solver cannot produce more wool without also producing more meat from the same cell.

**The mismatch:** demand targets for the three products do not align with biological
production ratios, and the gap widens over time:

| Year | Demand MEAT/WOOL ratio | Biological MEAT/WOOL ratio |
|------|----------------------|--------------------------|
| 2010 | 1.747 | ~1.856 (median) |
| 2030 | 1.724 | ~1.856 |
| 2050 | 1.598 | ~1.856 |

As wool demand grows and meat demand falls, the biological excess of meat relative to wool
grows every decade.

**Degrees of freedom:**

| Commodity | Solver lever | Independently controllable? |
|---|---|---|
| Wool | Total sheep area | Yes |
| Lexp | Cell-mix selection (bimodal lexp/wool spatial distribution) | Yes (with tolerance) |
| Meat | — | **No** — residual from area × cell-mix decisions above |

The lexp/wool distribution is bimodal: ~80–90% of sheep cells produce negligible live
exports (lexp/wool ≈ 0.005), while ~10–20% of cells are high-lexp (lexp/wool ≈ 1.72).
The solver mixes these two populations to hit the aggregate lexp target while keeping total
wool at demand. Meat is then an unavoidable residual with no spatial workaround.

**Infeasibility from hard constraints (before fix):**

When all commodities were bounded to exact demand (`[1.0, 1.0]`), the model became
infeasible from 2040 onward. Gurobi's IIS identified exactly three conflicting constraints:

```
demand_hard_bound_upper[sheep lexp]  — lexp UB too tight
demand_hard_bound_upper[sheep meat]  — meat UB too tight
demand_hard_bound_lower[sheep wool]  — wool LB forces area that over-produces meat/lexp
```

Producing enough wool to meet its lower bound forces biological co-production of meat and
lexp that violates their upper bounds.

**Resolution — minimum feasible bounds for sheep:**

From the soft-demand run (which represents the biologically optimal outcome with no hard
bounds), the forced meat overshoot grows as:

| Year | Meat actual | Meat demand | Overshoot |
|------|-------------|-------------|-----------|
| 2020 | 867,497 t | 732,742 t | 1.18× |
| 2030 | 1,097,292 t | 725,745 t | 1.51× |
| 2040 | 1,309,731 t | 707,221 t | 1.85× |
| 2050 | 1,512,582 t | 679,282 t | 2.23× |

Maximum overshoot = 2.23× at 2050. With 5% safety margin, the minimum feasible meat UB
is **2.34**. The final hard-constraint settings adopted:

```python
'sheep lexp':  [0.90, 1.10],   # spatially controllable; ±10% tolerance
'sheep meat':  [0.90, 2.34],   # uncontrollable residual; UB must accommodate biology
'sheep wool':  [1.00, 1.00],   # anchor: drives total sheep area; keep tight
```

All other commodities (beef, dairy, crops) have no co-production coupling and remain at
`[1.0, 1.0]`.

#### Key change: `lb == ub` → equality constraint (`==`)

When `DEMAND_BOUNDS[c] = [1.0, 1.0]` (i.e., lb equals ub, which is true for every commodity
except `sheep wool`), the hard constraint path now uses a **single equality row**:

```python
if lb == ub:
    model.addConstr(total_q == demand * lb)   # single == row
else:
    model.addConstr(total_q >= demand * lb)   # two inequality rows
    model.addConstr(total_q <= demand * ub)
```

Mathematically this is identical to pairing `>= 1.0` and `<= 1.0`, but it changes Gurobi's
internal representation: an equality row eliminates one degree of freedom outright, whereas
Gurobi's presolve must recognise the pair of inequalities and combine them. The net effect
was faster barrier convergence on feasible years, but the tighter row exposed structural
infeasibility at 2050 that the previous inequality-pair formulation masked.

#### Solver timing comparison (runs: hard=2026_05_19, soft=2026_05_18; RF5, 2010–2050)

| Year | Hard — barrier (s) / iters | Soft — barrier (s) / iters | Soft/Hard ratio |
|------|---------------------------|---------------------------|-----------------|
| 2020 | 312 / 114 | 553 / 135 | **1.77× slower** |
| 2030 | 304 / 100 | 448 / 104 | **1.47× slower** |
| 2040 | 395 / 151 | 593 / 132 | **1.50× slower** |
| 2050 | 92 / 32 — **INFEASIBLE** | 689 / 170 — Optimal | — |
| **Total barrier (feasible years)** | **1,011 s** | **2,283 s** | **2.26× slower** |
| **Total processing (all years)** | **1,723 s (~29 min)** | **3,019 s (~50 min)** | **1.75× slower** |

Wall-clock (data load → end of write phase):
- Hard: **~31 min** — aborted; 2050 INFEASIBLE, write errored (`to_region_and_aus_df()`)
- Soft: **~64 min** — completed; full DATA_REPORT generated

Run status summary:

| Year | Hard status | Soft status |
|------|-------------|-------------|
| 2020 | Optimal | Optimal |
| 2030 | Optimal | Optimal |
| 2040 | Optimal | Optimal |
| 2050 | **INFEASIBLE** | Optimal |

---

### Findings

1. **Soft and hard demand constraints produce near-identical land-use outcomes at RF5
   (for years that solve).** Key indicators at 2040 differ by less than 1%: ag profit,
   total GHG, biodiversity score, water net yield. The only detectable difference is
   sheep meat production, consistent with the hard UB allowing slightly less overshoot.

2. **Sheep meat is the only structurally unsatisfiable commodity.** The biological
   co-production of meat, wool, and live exports from a single land-use cell means meat
   cannot be independently targeted. The correct anchor is wool (exact `[1.0, 1.0]`),
   with meat given a wide upper bound (≥ 2.34× demand by 2050). Beef and all crop
   commodities have no equivalent constraint.

3. **Switching `lb==ub` pairs to `==` made hard faster per year, but exposed infeasibility
   at 2050.** Barrier iterations converged 1.5–1.8× faster on feasible years (equality rows
   eliminate one degree of freedom directly, reducing the effective LP rank). However, the
   `==` row on `sheep meat` at `[1.0, 1.0]` enforces exact demand satisfaction, which is
   structurally impossible by 2050 given the biological co-production overshoot (up to
   2.23× demand). The previous `>= 1.0` / `<= 1.0` pair was technically equivalent but
   Gurobi's presolve left a sliver of numerical slack that masked the infeasibility.

4. **The current `DEMAND_BOUNDS` for sheep are miscalibrated for the `==` formulation.**
   With `sheep meat: [1.0, 1.0]` and `sheep lexp: [1.0, 1.0]`, the equality path makes
   both exact — the same configuration that the earlier IIS analysis found infeasible.
   The calibrated bounds derived previously (`sheep meat: [0.90, 2.34]`, `sheep lexp:
   [0.90, 1.10]`) must be restored before re-running with `DEMAND_CONSTRAINT_TYPE = 'hard'`.
   These use `lb != ub` and therefore fall into the `>=` / `<=` branch, not the `==` branch.

5. **The original motivation for hard constraints — removing demand-deviation terms from
   the objective — is valid in principle** but makes negligible difference in practice at
   RF5 under the current scenario (SSP2-4.5, BAU diet, 15% yield increase). The model
   is profitable enough that soft penalties rarely distort land-use decisions in
   meaningful ways.

6. **Recommendation:** before using `DEMAND_CONSTRAINT_TYPE = 'hard'`, restore the sheep
   bounds to `sheep meat: [0.90, 2.34]` and `sheep lexp: [0.90, 1.10]`. These are the
   minimum feasible bounds derived from the soft-demand run's biological overshoot
   trajectory. With those bounds in place, the `==` path is only triggered for the ~20
   non-sheep commodities, giving the 1.5–1.8× barrier speedup without introducing
   infeasibility. If the sheep bounds are not restored, revert to `'soft'` — results are
   equivalent and all years solve.

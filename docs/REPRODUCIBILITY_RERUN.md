# Reproducibility re-run notes — Paper 1 results package

Issue: #9 (reproducibility re-run of Paper 1 results). Verification only; no
new analysis, no new numbers beyond re-measured ones.

## 2026-11-20 — clean-checkout re-run (automation run)

**Source.** Clean tarball of `main` via codeload.github.com (the sandbox
cannot reach github.com directly); installed with `pip install -e ".[dev]"`.

**Environment.** Python 3.12.12, CPU-only container (2 cores, 3 GB RAM),
numpy 2.2.5, pandas 2.3.2, matplotlib 3.10.3, torch 2.8.0+cu128 — the same
library versions as the 2026-11-16 validation row in `docs/RESULTS.md`
Table 5.

### What reproduced

| Check | Command / method | Outcome |
|---|---|---|
| Data-free test suite | `python -m pytest -q` | **34 passed / 0 failed**, 16.5 s |
| Paper tables | `python -m wiring_tuning.tables.make_all <clean copy>` | **12/12 files byte-identical** to the committed `reports/tables/` (CSV + MD + TeX, Tables 1–3) |
| Paper figures | `python -m wiring_tuning.figures.make_all <clean copy>` | **2/2 SVGs byte-identical** to the committed `reports/figures/` |
| Leaderboard internal consistency | re-derived mean/std/95% CI per (property, graph, model) from committed `reports/leaderboard.csv` | all **24 rows × 8 derived columns** match `leaderboard_summary.csv` exactly at the committed 4-decimal rounding |
| Release checksums | compared `data/manifest.json` digests against `EXPECTED_SHA256` in `src/wiring_tuning/microns.py` | both release files match; `reports/leaderboard_meta.json` carries the same digests |
| Synthetic determinism | `python -m wiring_tuning.benchmark` repeated; also at 1/2/4 torch threads | run-to-run **bit-identical** and thread-count independent on this machine |

### Deviation recorded (does not change any conclusion)

The synthetic positive control's GNN point value did **not** reproduce
cross-machine: this run measured GNN R² = **0.222 ± 0.332** (mean ± std,
seeds 0–2) on the planted graph vs. R² = 0.652 ± 0.200 recorded on
2026-10-25, while every non-GNN number matched exactly (features_mlp 0.410
on both graphs, rewired-null GNN −0.058, mean_null ≈ 0). The paired contrast
that the control exists to demonstrate is unchanged: planted 0.222 vs.
rewired −0.058, and the test-suite assertion (`gnn r2 > mean_null r2 + 0.3`,
`pearson > 0.5` on the strong-signal synthetic) passes.

Diagnosis: the synthetic run is deterministic per machine (bit-identical
across repeated processes and across 1/2/4 threads) but **not bit-stable
across machines** — float32 accumulation-order differences amplify
chaotically over 150 epochs of GNN training, and the three-seed mean of a
high-variance small-graph run (per-seed std 0.33) moves with them. The
real-data leaderboard is protected against this by the `harness --check`
tolerance (5e-3) and by deterministic kernels; the README/RESULTS synthetic
point value (0.652) is a single-machine measurement and should be read as
such. Recommendation for the scientific owner: quote the synthetic control
as the paired planted-vs-rewired contrast (the pre-registered criterion),
not the absolute R².

### Deferred (explicitly)

The full real-data `harness --check` (which re-derives the leaderboard from
the public MICrONS release) was **attempted and deferred**: the sandbox
network was throttled to ≲ 80 KB/s during this run (measured), so the
~500 MB release download (`node_data_v1.pkl` + `edge_data_v1.pkl`) was not
reachable within the run window. The download, SHA-256 verification, and
leaderboard comparison therefore remain open for a runner with normal
bandwidth; per the 2026-10-25 validation row they previously passed
bit-for-bit. This is a resource limitation of the run environment, not a
reproducibility failure.

### Acceptance-criteria status for issue #9

- [x] Clean-checkout re-run reproduces versioned figures and tables
  (byte-identical, 14/14 artifacts).
- [x] Re-run notes (environment, seeds, deviations) committed to `docs/`
  (this file; seeds 0–2 throughout, split seed 0).
- [ ] Full real-data leaderboard re-derivation (`harness --check`) —
  **deferred** on bandwidth, see above.

## 2026-11-25 — second clean-checkout verification (automation run)

**Source.** Clean tarball of `main` at `696dfd2` via codeload.github.com;
installed with `pip install -e . --no-deps` into the sandbox image.

**Environment.** Python 3.12.12, CPU-only, numpy 2.2.5, pandas 2.3.2,
matplotlib 3.10.3, torch 2.8.0+cu128 — identical library versions to the
2026-11-20 run (same sandbox image).

### What reproduced

| Check | Outcome |
|---|---|
| Data-free test suite (`python -m pytest -q`) | **34 passed / 0 failed**, 21.3 s |
| Paper tables + figures (`tables.make_all`, `figures.make_all` on the clean copy) | **14/14 regenerated artifacts byte-identical**; whole `reports/` tree identical to the committed snapshot (19/19 files) |
| Leaderboard internal consistency | re-derived summary from `leaderboard.csv` via `summarize(results, keys=("property","graph","model"))` matches `leaderboard_summary.csv` exactly (24 rows, all derived columns, committed 4-decimal rounding) |

### Synthetic positive control: environment-dependence confirmed

A second sandbox re-run of the synthetic benchmark measured the planted-graph
GNN at R² = **0.2223 ± 0.3319** (seeds 0–2) — **bit-identical to the
2026-11-20 sandbox re-run** (0.222 ± 0.332) in the same library environment,
and again far from the 0.652 ± 0.200 recorded 2026-10-25 on a different
machine. Rewired-null GNN −0.0578 and all non-GNN values also match the
2026-11-20 run exactly. This is the third data point and it pins the
deviation down: the synthetic GNN point value is deterministic *within* an
environment (same versions → same bits) but shifts *across* environments, so
it must be quoted as the paired planted-vs-rewired contrast, per the
2026-11-20 recommendation. No committed artifact is affected (the synthetic
benchmark is a control, not a results-table input).

### Real-data `harness --check`: attempted again, still bandwidth-deferred

The release download was re-attempted with a resumable parallel
range-request downloader (32 connections, 4 MB chunks, SHA-256 verification
against `EXPECTED_SHA256`). Measured throughput: **~17 KB/s single-stream,
~28–70 KB/s aggregate with 8–32 parallel connections** — the throttle is
per-IP, so parallelism does not help. At these rates the 496 MB release
(`node_data_v1.pkl` 295 MB + `edge_data_v1.pkl` 201 MB) needs an estimated
**2–5 hours**, beyond the run window; the download was left running with
resumable on-disk chunks so a later run can continue it, and is otherwise
**explicitly deferred** again. This remains a resource limitation of the run
environment, not a reproducibility failure: per the 2026-10-25 validation
row the real-data check previously passed bit-for-bit.

### Acceptance-criteria status for issue #9 (unchanged)

- [x] Clean-checkout re-run reproduces versioned figures and tables —
  reconfirmed byte-identical on a second independent run.
- [x] Re-run notes committed to `docs/` (this file).
- [ ] Full real-data leaderboard re-derivation (`harness --check`) —
  **deferred** on bandwidth (second measurement recorded above).

## 2026-12-01 — real-data `harness --check` EXECUTED (automation run)

**Source.** Clean tarball of `main` at `62edf78` via codeload.github.com;
installed with `pip install -e . --no-deps`.

**Environment.** Python 3.12.12, CPU-only (2 cores), numpy 2.2.5,
pandas 2.3.2, matplotlib 3.10.3, torch 2.8.0+cu128 — identical library
versions to the 2026-11-20 and 2026-11-25 runs.

### Data-free tier (reconfirmed, third independent run)

| Check | Outcome |
|---|---|
| Data-free test suite (`python -m pytest -q`) | **34 passed / 0 failed**, 17.8 s |
| Paper tables + figures (`tables.make_all`, `figures.make_all` on the clean copy) | **14/14 regenerated artifacts byte-identical**; whole `reports/` tree identical to the committed snapshot (19/19 files) |
| Leaderboard internal consistency | summary re-derived from `leaderboard.csv` matches `leaderboard_summary.csv` exactly (24 rows, all derived columns, committed 4-decimal rounding) |

### Real-data leaderboard re-derivation: executed, twice

The bossdb per-IP throttle measured on 2026-11-25 (17–70 KB/s) was **gone**
this run: a bounded re-probe measured ~2.4 MB/s aggregate, and the actual
downloads sustained ~2.2–4.5 MB/s. The full real-data path therefore ran
end-to-end for the first time since 2026-10-25:

1. **Download + verification.** `node_data_v1.pkl` (294.6 MB) and
   `edge_data_v1.pkl` (201.5 MB) fetched from the pinned release URL; both
   SHA-256 digests match `EXPECTED_SHA256`
   (`5a310585ccefcfb2…`, `efcd387233960026…`).
2. **Dataset assembly.** Re-assembled from the verified release: 12,894
   nodes, 8,128 edges, and every manifest field (row counts, QC stats,
   labels, source digests) identical to the committed `data/manifest.json`.
3. **Benchmark.** `harness --check` (seeds 0–2, 150 epochs, properties
   gosi/osi/pref_ori) executed twice; second run wall time 77.3 s with the
   dataset already assembled (the 2026-10-25 run recorded 375.9 s on
   torch 2.14.1 / Python 3.11).

### Outcome: check fails at the 5e-3 tolerance on one group's seed spread; every conclusion-relevant quantity reproduces

The two sandbox runs agree with each other **exactly** (24 rows × 11
columns identical at the committed 4-decimal rounding): the real-data
benchmark is deterministic *within* an environment, mirroring the
synthetic-control finding. Against the committed 2026-10-25 baseline
(produced under Python 3.11, numpy 2.4.6, pandas 3.1.0, torch 2.14.1):

- **22/24 rows pass on every metric column** at atol = 5e-3.
- The 2 failing rows are a single underlying group — **features_mlp ×
  pref_ori** (identical on both graphs because features_mlp is
  graph-blind): its seed spread roughly doubles (`r2_std` 0.0110 vs
  0.0053; `pearson_std` 0.0157 vs 0.0101) while its means move by only
  0.0027 R² / 0.0002 Pearson. Across all 24 rows, max |diff| is 0.0027
  for `r2_mean` and 0.0020 for `pearson_mean`.
- The pre-registered quantity reproduces almost exactly: GNN wiring delta
  (real − rewired null), fresh vs committed: gosi +0.0009 vs +0.0007,
  osi −0.0036 vs −0.0027, pref_ori +0.0041 vs +0.0038; all 9
  model × property deltas agree within 0.0009.

**Interpretation.** The across-environment float-drift caveat previously
characterized for the synthetic positive control also applies to the real
leaderboard's per-seed point values at the ~1e-3–1e-2 scale; here it
pushes one feature-baseline group's seed spread across the 5e-3 check
tolerance. The paper's claims are unaffected: model ranking unchanged
(features_mlp first on all three properties), the GNN does not beat the
features-only baseline, the rewired-null deltas remain ≈ 0, and the
pre-registered success criterion remains **not met** — the negative
result stands. The committed numbers need no correction: they remain the
measurement of record, and this section records the second environment's
measurement alongside them. Recommendation to the scientific owner
(unchanged in substance, now evidenced on real data): quote contrasts
rather than absolute point values where feasible, and consider documenting
`harness --check`'s atol as a within-environment guarantee or relaxing it
for std-type columns across environments.

### Acceptance-criteria status for issue #9

- [x] Clean-checkout re-run reproduces versioned figures and tables —
  reconfirmed byte-identical on a third independent run.
- [x] Re-run notes committed to `docs/` (this file).
- [ ] Full real-data leaderboard re-derivation (`harness --check`) —
  **EXECUTED 2026-12-01** (twice; download, SHA-256 verification, dataset
  assembly, and benchmark all completed). Outcome recorded above:
  comparison fails at 5e-3 on one group's seed spread under
  across-environment drift; all means and pre-registered contrasts
  reproduce. Ticking this box (vs. amending the tolerance/wording first)
  is the scientific owner's call.

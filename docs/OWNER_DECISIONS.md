# Pending scientific-owner decisions — Paper 1 results package

This memo collects the **only two remaining gates** between the current
repository state and full paper-readiness (issues #1 and #9). Both are
scientific-owner calls; automation records the evidence and the options but
does not decide them. Every number quoted below is either a committed
artifact value or a measured re-run value recorded in
`docs/REPRODUCIBILITY_RERUN.md` and `docs/RESULTS.md` Table 5.

## D1 — Issue #9, acceptance box 3: real-data `harness --check`

**State.** The box "full real-data leaderboard re-derivation
(`harness --check`)" was **EXECUTED on 2026-12-01** (twice, after the
2026-11-25 bandwidth deferral lifted): release download with SHA-256
verification, dataset re-assembly identical to the committed manifest
(12,894 nodes / 8,128 edges), benchmark on seeds 0–2. It was executed
**again on 2026-12-05** in the same sandbox environment with the same
outcome (fourth measurement; see `docs/REPRODUCIBILITY_RERUN.md`).

**Measured outcome (2026-12-01, re-confirmed 2026-12-05).** The check
reports **MISMATCH at atol = 5e-3**:

- 22/24 leaderboard rows pass on every metric column.
- The 2 failing rows are one underlying group — features_mlp × pref_ori
  (identical on both graphs because features_mlp is graph-blind) — whose
  seed spread roughly doubles across environments (`r2_std` 0.0110 vs
  0.0053 committed; `pearson_std` 0.0157 vs 0.0101) while its means move
  by only 0.0027 R² / 0.0002 Pearson. Across all 24 rows the max |diff|
  is 0.0027 (`r2_mean`) / 0.0020 (`pearson_mean`).
- All 9 pre-registered GNN wiring deltas (real − rewired null) reproduce
  within 0.0009.
- Repeated runs within one environment are identical to each other at the
  committed 4-decimal rounding (measured 2026-12-01 ×2 and 2026-12-05):
  the benchmark is deterministic within an environment and drifts only
  across environments — the same phenomenon as the synthetic-control
  caveat (D2), now measured on real data.

**Why this is a decision and not a defect.** The committed numbers remain
the measurement of record and no conclusion moves (model ranking
unchanged, features_mlp first everywhere; the GNN does not beat the
features-only baseline; null deltas ≈ 0; the pre-registered success
criterion remains not met — the negative result stands). The open
question is only how the acceptance criterion should read.

**Options.**

- **(a) Tick box 3 as satisfied.** The re-derivation executed end-to-end
  and every conclusion-relevant quantity reproduced; the std-column drift
  is characterized and recorded in `docs/REPRODUCIBILITY_RERUN.md`.
- **(b) Amend the tolerance wording first, then tick.** Document the
  5e-3 atol as a *within-environment* guarantee in `docs/METHODS.md` and
  the `harness --check` docstring (the harness trains with deterministic
  kernels, so within-environment reproduction is bit-stable; the atol
  only bites across environments).
- **(c) Relax the check for std-type columns first, then tick.** Compare
  mean-type columns at 5e-3 across environments and std-type columns with
  a wider (or ratio-based) tolerance, since a 3-seed spread is the
  quantity most sensitive to float-accumulation drift. This changes check
  code, so it also changes what "PASS" means going forward.

Automation's non-binding note: (b) matches how the deviation has actually
been characterized since 2026-11-20 and changes no code.

## D2 — Issue #1: synthetic positive-control wording ("quote the contrast")

**State.** Two committed surfaces quote the synthetic positive control's
**absolute** GNN R² from the 2026-10-25 single-machine measurement:

- `README.md` (validation summary table): "GNN R² = 0.652 planted vs.
  −0.058 rewired".
- `docs/MANUSCRIPT_OUTLINE.md` §3.3: "GNN R² 0.652 vs −0.058 rewired".

**Measured evidence.** The absolute planted GNN R² is
environment-dependent: 0.652 ± 0.200 (Python 3.11, torch 2.14.1,
2026-10-25) vs. 0.222 ± 0.332 (Python 3.12.12, torch 2.8.0 sandbox,
measured 2026-11-20 and re-measured bit-identically on two further
independent runs). Within each environment the value is bit-stable; the
paired planted-vs-rewired **contrast** — the quantity the pre-registered
criterion uses — is stable across environments (planted ≫ 0, rewired
≈ 0: 0.652 vs −0.058 and 0.222 vs −0.058), and the features-only
baseline is graph-blind and identical on both graphs (0.410).

**Options** (wording would be applied to the two surfaces above and
carried into manuscript §3.3):

- **(a) Keep the absolute value, add an explicit single-environment
  caveat** next to each quote.
- **(b) Quote the paired contrast only** — e.g. "the GNN recovers the
  planted wiring signal (R² ≫ 0) and is blind to it after
  degree-preserving rewiring (R² ≈ 0); the features-only baseline is
  identical on both graphs". This is the scientific owner's own
  2026-11-20 recommendation recorded on issue #9.
- **(c) Quote both environments' measurements side by side** with their
  library versions, making the drift itself part of the report.

## What automation did *not* do

Neither option set was applied. D1 leaves issue #9's third box unticked
and D2 leaves `README.md` and `docs/MANUSCRIPT_OUTLINE.md` unchanged;
both wait on the scientific owner. This memo only assembles the measured
evidence so each decision is a one-line reply on the issue.

# Results

**Generated 2026-12-05 by executing this repository's own test suite against the
current `main`.**

## Verification run

| Metric | Value |
|---|---|
| Tests passed | **35** |
| Tests failed | 0 |
| Errors | 0 |
| Skipped | 0 |
| Wall clock | 18.1 s |
| Environment | Python 3.12.12, CPU-only, no GPU (numpy 2.2.5, pandas 2.3.2, matplotlib 3.10.3, torch 2.8.0) |

Reproduce with:

```bash
PYTHONPATH=$PWD:$PWD/src pytest -q
```

## What this establishes

- The code imports cleanly and **35 tests pass with 0 failures**.
- That is real evidence, and it is the kind of evidence this project previously
  lacked.
- The suite includes byte-parity guards: regenerated paper tables **and**
  figures must match the committed `reports/` artifacts byte-for-byte, so the
  results package cannot silently drift from the generators.

## What this does NOT establish

- **No scientific claim is verified by a passing unit test.** These tests check
  that functions behave as specified -- not that a biological or computational
  hypothesis holds.
- **No benchmark, metric, or comparative result was reproduced.** The unit tests
  are not experiments. (The real-data leaderboard re-derivation is a separate
  procedure — `python -m wiring_tuning.harness --check` — with its own record
  in `docs/REPRODUCIBILITY_RERUN.md`.)
- **Coverage was not measured.** A passing suite can still leave large areas
  untested.
- **Statistical significance was not assessed.** No experiment was run, so there
  is nothing to test.

## Negative and unverified results

Recorded explicitly, so they are not mistaken for successes:

- **No empirical result was reproduced for this repository by this run.** Any
  finding described in the README or `docs/` was not re-derived here.
- **The test suite passing is not evidence the research is correct.** It is
  evidence the code is internally consistent.

## History

This file records the most recent suite execution only. The full validation
history (all dated re-runs, environments, and outcomes) is Table 5 of
`docs/RESULTS.md`; the reproducibility re-run narrative is
`docs/REPRODUCIBILITY_RERUN.md`.

## Reproducing

```bash
PYTHONPATH=$PWD:$PWD/src pytest -q
```

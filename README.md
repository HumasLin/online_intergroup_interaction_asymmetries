# Replication: Online Intergroup Discourse Asymmetries

This package reproduces the main manuscript models M1–M4 (each a/b) and Figure 1 (H3). The progressive sampling/power analysis, supplemental uncontrolled and independent-slope models, predicted probabilities, Figure S3, and serialized model objects are not part of this reduced replication. If any of those quantities are still reported in the manuscript or supplement, their original replication code must be provided separately.

## Data and environment

Place the renamed `sociolect_data.parquet` (1,976,149 rows, 134 columns, 50 subreddits in the production data) in `data/`. The two Study 1 rating CSVs and exact 114-feature LIWC list are included. `demo_Other`, `op_demo_Other`, `labelled_Other`, and category `Other` replace the previous label; this is a naming change, not reclassification.

On Hyak, use a compute node. From the repository root under project scratch, not your home directory:

```bash
module load conda # only if conda is not already available/active
mkdir -p .conda-pkgs .conda-envs .tmp
export CONDA_PKGS_DIRS="$PWD/.conda-pkgs"
export CONDA_ENVS_PATH="$PWD/.conda-envs"
export TMPDIR="$PWD/.tmp"
conda env create --prefix "$PWD/.conda" --file environment.yml
conda activate "$PWD/.conda"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
```

If your existing repository-local environment passed the prior smoke test and TMB compatibility check, reuse it. Do not reinstall merely for this update. The launcher rejects glmmTMB/TMB binary-version mismatch warnings; restore a compatible TMB version or rebuild glmmTMB against the installed TMB if necessary. For the previous installation, glmmTMB expected TMB 1.9.17, not 1.9.23. Verify before the full run:

```bash
Rscript --vanilla -e 'library(glmmTMB); print(sessionInfo())'
python test_pipeline.py --static-only --data data/sociolect_data.parquet
python test_pipeline.py --cores 4 --workdir smoke_results_manuscript
```

The smoke test uses the actual Study 1 data and synthetic Study 2 threads with 40 thread and meta bootstrap replicates. It checks all main models, expected coefficient terms and covariance terms, and H3 coverage. It does not establish production numerical agreement. Review convergence/Hessian warnings.

## Full run (Hyak)

```bash
sbatch run_full_pipeline.sbatch
```

Default allocation: `comdata`, `cpu-g2`, one node, 32 cores, 640 GiB RAM, 72 hours. M3 uses at most 8 threads per fit; M4 is forced to use exactly one TMB/OpenMP thread; H3 uses eight independent workers, one CPU each. All eight models are executed sequentially in separate processes, never simultaneously. The resource allocation is a starting recommendation, not a measured memory bound. Even a single profiled covariance-enabled fit can exceed the allocation. M4a previously exceeded the memory limit with 20 threads. Single-threaded TMB may reduce per-thread memory use, but the model may still exceed the allocation. If so, inspect the Slurm log and MaxRSS and request more memory if supported; do not silently change the model specification. M4a and M4b remain in separate R processes.

The batch script activates the repo-local Conda environment (or the original, unmoved prefix specified by `REPLICATION_ENV`), clears inherited Python/R paths, restricts BLAS threads, checks dependencies, and runs the entire pipeline. Do not rename a directory containing an installed Conda environment. Logs are Slurm stdout/stderr files at the repo root (`sociolect_full_JOBID.out`, `.err`), not extra results. The environment/session configuration is printed in stdout. Monitor with `squeue -u "$USER"`, `tail -f sociolect_full_JOBID.out` and `sacct -j JOBID --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS`.

For an interactive run in an already allocated and activated environment:

```bash
python run_pipeline.py --dry-run --cores 32 --h3-workers 8
python -u run_pipeline.py --cores 32 --h3-workers 8 --output results
python test_pipeline.py --data data/sociolect_data.parquet --check-results results
```

**Resume is on by default.** Submit from the same repository with `sbatch run_full_pipeline.sbatch`, using the same data and output directory as the interrupted job (`results/` by default). No need to remove the directory or rerun M1–M3. If you used another output path, pass the same `REPLICATION_OUTPUT` as before. The runner checks each final summary for expected coefficient terms, fit and diagnostic rows, and M4 covariance/correlation rows. Missing or structurally invalid summaries are refitted and atomically replaced; structurally complete fits with convergence/Hessian or nonfinite-SE warnings are retained and flagged for review. Figure 1 is skipped only when the updated PDF/PNG/SVG, six-score CSV, and nine-row report validate against the requested bootstrap count and subreddit count. An old PDF-and-report-only result triggers a fresh Figure 1/H3 run. Otherwise H3 is recomputed. Previous unrelated files (e.g., logs) are left untouched and reported by the production checker. Figure 1 now writes PNG, SVG, PDF, and the six-score CSV in addition to the original H3 report.

Resume assumes identical inputs, statistical specifications and production/smoke settings; it cannot establish provenance of pre-existing summaries. Do not mix results from different datasets or models. Do not run two jobs writing the same output directory concurrently. For a clean run, use `REPLICATION_RESUME=0 REPLICATION_OUTPUT="$PWD/results_fresh" sbatch run_full_pipeline.sbatch` (or `--no-resume --output results_fresh` with the Python runner). The old `--resume` flag still works, but is redundant. For an isolated M4 run, use `python -u run_pipeline.py --steps M4a M4b --output results --cores 1` in an appropriately allocated compute session. All model summaries remain in the same folder. The production validation requires all ten expected files; it tolerates unrelated existing files, whereas the fresh smoke test requires exactly ten.

The `--h2b-cores` option is retained for compatibility, but only `1` is accepted; the batch launcher always supplies `1`, even if a prior shell exported `H2B_CORES=20`. M3 and H3 retain their previous parallel settings.

## Model specifications and memory handling

- M1a/b: Study 1 identity cue ratings, binary / three sociolect indicators. M2a/b: Study 1 ending ratings, same predictor structure. Preserve the original statsmodels mixed model (rater intercept and post variance component within rater, REML), the original t approximation and original Cohen's d denominators. The two denominators differ in the original analysis and are retained for numerical replication; do not interpret them as identical standardizations.
- M3a/b: controlled negative binomial NB1 with log link; response `num_init - 1`, subreddit random intercept, 114 standardized LIWC controls. LIWC standardization is across all posts before formula-specific complete-case deletion. No uncontrolled models.
- M4a/b: controlled binomial logit; response `end`, focal binary / three indicators, `position`, `op_demo_minority`, 114 standardized LIWC controls. Shared complete-case sample across focal indicators and controls, then LIWC standardization, as in the previous replication grid. M4a: `(1 + demo_minority | subreddit) + (1 | thread_global)`. M4b: `(1 + demo_African_American + demo_Hispanic + demo_Other | subreddit) + (1 | thread_global)`. `thread_global` is the interaction of subreddit and link_id_index. Only covariance-enabled models; no independent-slope models. The uploaded successful Task B script used independent slopes and unstandardized controls; those are not substituted for the manuscript models. Instead, this version adopts its `profile=TRUE`, `nlminb`, 2,000 iteration/evaluation limits and single-threaded configuration. If the optimizer hits the limit, inspect the summary and adjust deliberately rather than reporting a failed fit. The previous grid used 100,000 limits and did not profile; point estimates should be compared with previously reported numbers.
- Memory: Arrow filters by post/comment and projects necessary columns before collection; only one model's data is loaded into each fresh R process. Standardization replaces columns individually. Extract the summary, remove the fitted object/data, call `gc(full=TRUE)`, then exit R. No saved RDS, predictions, ANOVA, diagnostics that allocate additional large matrices, or simultaneous fits. Native allocations are released by process termination. M3 uses the previous optimizer settings; M4 uses the profiled approach. Changes address plausible causes of the observed OOM, not a guarantee that the remaining single model fits within RAM.
- H3: original six accommodation scores, three direct within-subreddit contrasts, 5,000 whole-thread bootstrap resamples per subreddit, original seed and REML routines. The first six pooled scores use the same second-stage percentile bootstrap algorithm/order/seed previously used in Figure S3 (5,000 meta replicates); contrasts retain their original REML normal-theory CIs. The H3 report uses the exact scores and intervals plotted in Figure 1, not the separate descriptive normal-theory pooling implementation. H3 requires temporary per-subreddit CSVs and bootstrap NPZs internally; these are stored under `.h3_work_*` next to the results directory and deleted automatically on normal completion/handled errors. A hard kill may leave temporary files; remove abandoned `.h3_work_*` directories only after verifying no job uses them.

## Results

Exactly thirteen analysis files are produced in a clean output directory (unrelated existing files are not removed when resuming):

```
M1a_summary.csv  M1b_summary.csv
M2a_summary.csv  M2b_summary.csv
M3a_summary.csv  M3b_summary.csv
M4a_summary.csv  M4b_summary.csv
Figure1.pdf  Figure1.png  Figure1.svg
H3_report.csv  h3_figure1_pooled_six_quantities.csv
```

Each model table includes fixed effects, SEs, p values, intervals, variance components (including M4 covariances and correlations), sample size and convergence diagnostics. M3 reports NB1 dispersion rather than a Gaussian residual variance; M3/M4 report IRR/OR and percentage change on the ratio scale. The H3 report contains six pooled scores and three contrasts, exact figure intervals, contrast SEs, p values, heterogeneity and direction counts. The pooled-six CSV records the six estimates actually plotted. No other persistent analysis outputs are generated. Production validation checks structure and coverage and flags convergence problems; it is not a numerical comparison to the published manuscript.

## Figure 1 plotting revision (December 2026)

`scripts/plot_h3_figure1.py` now follows the revised nine-column plotting design (`plot_h3_figure1_nine_columns_uniform_font.py`): a **34 × 24 in** canvas, consistent larger typography, larger points and error bars, compact two-decimal x-axis labels, two-line titles for the three contrasts, and the **Bootstrapped Estimates / Pooled Estimates** legend. Six accommodation scores and three contrast panels are otherwise unchanged. The bootstrap and REML procedures, seeds, raw statistical point estimates, and confidence intervals have not been changed by this styling update.

The regular pipeline runs it as the final stage. If you have the intermediate H3 results retained in a separate directory, you can regenerate the figure *without* resampling threads:

```bash
python scripts/plot_h3_figure1.py --indir /path/to/h3_intermediate --outdir results --prefix Figure1 --n-meta-boot 5000 --no-show
```

If you previously ran the slimmed replication runner, its temporary H3 bootstrap files were intentionally deleted. An old `Figure1.pdf` and `H3_report.csv` alone are insufficient to redraw the nine panels; rerun `python run_pipeline.py --steps Figure1` (on a compute node) to regenerate the H3 intermediate summaries and updated figure. The resume checker now detects and replaces that older figure output.

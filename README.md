# Online Intergroup Interaction Asymmetries

Replication code for our study titled *Online Intergroup Discourse Asymmetries: Effects of Sociolect Use on Discourse Initiation, Termination, and Linguistic Accommodation in Online Discussions*

This project examines how the use of sociolects is associated with **who enters a discussion, whose conversations continue, and how participants accommodate one another's language** on Reddit. It combines human judgments of sociolect-related cues with observational analyses of discussion threads.

This repository is a **replication package** covering the main manuscript models **M1–M4 (a/b specifications)** and **Figure 1 (H3: linguistic accommodation)**. It is designed both to reproduce these analyses and to make their implementation easier to inspect or adapt. It is **not** a complete archive of every manuscript and supplemental analysis; see [Scope and limitations](#scope-and-limitations).

## Analyses included

| Component | Research focus | Approach | Main output |
| --- | --- | --- | --- |
| **M1a / M1b** | Human judgments of sociolects as social identity cues | Mixed-effects models of identity-cue ratings | `M1a_summary.csv`, `M1b_summary.csv` |
| **M2a / M2b** | Human judgments of discourse ending | Mixed-effects models of ending ratings | `M2a_summary.csv`, `M2b_summary.csv` |
| **M3a / M3b** | Discourse initiation (H2a) | Controlled negative-binomial (NB1) mixed models | `M3a_summary.csv`, `M3b_summary.csv` |
| **M4a / M4b** | Discourse termination (H2b) | Controlled logistic mixed models | `M4a_summary.csv`, `M4b_summary.csv` |
| **Figure 1** | Linguistic accommodation and directional asymmetries (H3) | Whole-thread bootstrap and REML pooling | Figure exports and `H3_report.csv` |

For each model pair, specification **a** uses a binary sociolect indicator; specification **b** distinguishes African American, Hispanic, and Other sociolect categories. These are **language-based analytical classifications**, not verified identities of individual Reddit users.

## Repository structure

```text
.
├── data/
│   ├── H1_rating_results.csv        # Included: Study 1 identity-cue ratings
│   ├── H4_rating_results.csv        # Included: Study 1 ending ratings
│   ├── liwc_columns.txt            # Included: ordered 114 LIWC features
│   └── sociolect_data.parquet       # Required: supply separately (not included)
├── scripts/
│   ├── study1_models.py             # M1a/b and M2a/b
│   ├── h2_models.R                  # M3a/b and M4a/b
│   ├── h3_thread_bootstrap_corrected.py
│   └── plot_h3_figure1.py          # Revised Figure 1
├── run_pipeline.py                  # Main pipeline and resumable execution
├── test_pipeline.py                 # Static, smoke, and output checks
├── run_full_pipeline.sbatch         # Example Slurm/Hyak production job
├── environment.yml
├── requirements.txt
└── README.md
```

## Data requirements

The two human-rating CSVs and `liwc_columns.txt` are included in the repository. The **Reddit discussion dataset is hosted separately on Google Drive**, not in this GitHub repository.

**Download the dataset from Google Drive:** https://drive.google.com/file/d/1sBwERM1xLiZ97Kd9mNlH7WCR71WKFMcU/view?usp=sharing

Download the file as `sociolect_data.parquet`, then place it in the repository's `data/` directory:

The Reddit discussion dataset used by this pipeline contains **1,976,149 rows across 50 subreddits**. It must include thread and reply identifiers, sociolect indicators, discourse initiation/termination variables, and the **114 LIWC features** in the order recorded in `data/liwc_columns.txt`. The validation script checks the expected schema and category names. The code does **not** reconstruct the Reddit dataset or its linguistic labels from raw Reddit content.

Use only data you are authorized to access and share. If substituting your own dataset, review the variable definitions and model assumptions before interpreting results.

## Installation

The provided environment targets **Python 3.11** and **R 4.4**, with Python packages including pandas, NumPy, SciPy, PyArrow, Matplotlib, and statsmodels, and R packages including `glmmTMB`, `arrow`, and `dplyr`.

From the repository root:

```bash
conda env create --prefix "$PWD/.conda" --file environment.yml
conda activate "$PWD/.conda"
```

For university HPC systems, create the environment and run the analysis in project/scratch storage rather than on a login node. Ensure that `glmmTMB` and its TMB dependency are binary-compatible; a version-mismatch warning should be resolved before production fitting.

## Quick start

**1. Supply the analysis dataset** as `data/sociolect_data.parquet` (or use `--data`).

**2. Validate the code and inputs:**

```bash
python test_pipeline.py --static-only --data data/sociolect_data.parquet
```

**3. Run an end-to-end smoke test** using the included rating CSVs and *synthetic* Reddit threads:

```bash
python test_pipeline.py --cores 2 --workdir smoke_results_check
```

**4. Inspect the production commands before running:**

```bash
python run_pipeline.py --dry-run --cores 8 --h3-workers 4
```

**5. Run the production pipeline in an appropriately resourced compute session:**

```bash
python -u run_pipeline.py \
  --data data/sociolect_data.parquet \
  --output results \
  --cores 8 --h3-workers 4
```

The production pipeline runs the eight models **sequentially**, then performs H3 whole-thread bootstrapping and plots Figure 1. Default H3 settings use **5,000 bootstrap resamples per subreddit** and **5,000 second-stage bootstrap replicates** for pooled scores. The full run can be computationally expensive, and M4 may require substantial RAM.

### Running on Hyak / Slurm

An example job script is provided:

```bash
sbatch run_full_pipeline.sbatch
```

Its current defaults are specific to the original computing environment (`comdata`, `cpu-g2`, **32 CPUs, 640 GiB RAM, 72 hours**). **Edit the account, partition, and resource requests before submitting on another cluster.** The script expects a repository-local Conda environment at `.conda` unless `REPLICATION_ENV` is set.

### Running selected stages

```bash
# Human-rating models only
python run_pipeline.py --steps M1a M1b M2a M2b

# Discourse initiation and termination models only
python run_pipeline.py --steps M3a M3b M4a M4b --cores 8

# H3 bootstrap + revised Figure 1
python run_pipeline.py --steps Figure1 --cores 8 --h3-workers 4
```

Completed outputs are **reused by default** when their structure passes the pipeline checks. Resume interrupted work with the *same data, parameters, and output directory*. Use a fresh output directory or `--no-resume` for a clean run; never mix results from different datasets or specifications.

The Figure 1 stage recomputes H3 when valid outputs are absent. If you separately retain the required H3 intermediate bootstrap files, you can rerender the figure directly with `scripts/plot_h3_figure1.py`; the standard pipeline otherwise deletes those intermediate files after successful completion.

## Outputs and verification

The default output directory is `results/`. A clean full run produces:

```text
results/
├── M1a_summary.csv ... M4b_summary.csv  # Eight model summaries
├── Figure1.pdf
├── Figure1.png
├── Figure1.svg
├── H3_report.csv                         # Six scores and three contrasts
└── h3_figure1_pooled_six_quantities.csv
```

Each model summary includes coefficients and relevant fit/diagnostic information. Figure 1 displays six linguistic-accommodation scores and three directional contrasts. The score intervals use a second-stage percentile bootstrap; the contrast intervals use REML-based normal-theory intervals.

Check a completed production run without refitting:

```bash
python test_pipeline.py \
  --data data/sociolect_data.parquet \
  --check-results results
```

**Important:** passing a smoke test or output check establishes that the code runs and produces structurally valid files; it **does not establish numerical agreement with the published manuscript**. Check estimates, confidence intervals, and Figure 1 against the final reported results before claiming replication.

## Reusing the code

The scripts may be useful as examples of mixed-effects modeling, whole-thread bootstrapping, subreddit-level pooling, and visualization of asymmetric accommodation. To adapt them, first verify that your data have compatible units of analysis, variable definitions, and nesting structures. In particular, language-based sociolect labels should not be interpreted as self-reported racial or ethnic identities, and these observational associations should not be presented as causal effects.

## Scope and limitations

This **reduced** release includes M1–M4 (a/b) and Figure 1 only. It **does not include** the progressive sampling/power analysis, supplemental uncontrolled or independent-slope models, predicted-probability calculations, Figure S3, or serialized fitted-model objects. If those results are reported in the manuscript or supplement, their replication materials need to be archived separately. The large discussion dataset and upstream text-processing/labeling pipeline are also not provided here.

## Citation and license

If you use the analysis in published work, please cite the **associated manuscript** and identify the repository version or commit used. A formal paper citation and permanent archive link can be added here once available.

**License:** No `LICENSE` file is included in the supplied package. Reuse permissions should be clarified with the repository maintainers; an explicit open-source license should be added if third-party adaptation and redistribution are intended.

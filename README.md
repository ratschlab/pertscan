# pertscan

[![PyPI](https://img.shields.io/pypi/v/pertscan.svg)](https://pypi.org/project/pertscan/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ratschlab/pertscan/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.09.772780-b31b1b.svg)](https://doi.org/10.64898/2026.12.09.772780)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25022427-1682d4.svg)](https://doi.org/10.5281/zenodo.25022427)

**Authors**: Florian Hugi, Julius von Kügelgen, Yannik Collenberg, Antoine Argante,
Randall J. Platt, Gunnar Rätsch and Tanmay Tanna

pertscan finds the perturbations in a single-cell perturbation screen that change the
transcriptome. For each perturbation in each cell type, it measures how far the perturbed cells
are from the control cells on the perturbation's most responsive genes. It then calibrates that
distance against a label-permutation null into a z-score and a permutation q-value.

![The pertscan procedure](https://raw.githubusercontent.com/ratschlab/pertscan/main/docs/pertscan_schematic.png)

*The pertscan procedure (Fig. 1a of the [paper](https://doi.org/10.64898/2026.12.09.772780)). For each perturbation k, the top m genes by a
regularized Welch statistic form the gene set F_k, on which pertscan measures the ℓ2 distance Δ_k
between the means of the guide-labeled and the control cells. Permuting the guide and control
labels, with the genes selected anew in every permutation, gives the null. Each perturbation's
null turns Δ_k into a z-score, and an FDR calibration over the nulls pooled within each cell type,
as in significance analysis of microarrays (SAM), gives the q-value that labels the perturbation
as effect detected (ED) or not detected (ND).*

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
  - [Terms](#terms)
  - [The test](#the-test)
- [Input](#input)
- [Options](#options)
  - [Data and grouping](#data-and-grouping)
  - [Cell filters](#cell-filters)
  - [Feature selection](#feature-selection)
  - [Permutation null and calibration](#permutation-null-and-calibration)
  - [Output](#output)
  - [Performance](#performance)
  - [Config file](#config-file)
- [Outputs](#outputs)
- [Excluding genes from a perturbation's features](#excluding-genes-from-a-perturbations-features)
- [Blocking on nuisance covariates](#blocking-on-nuisance-covariates)
- [Simulating screens with known truth](#simulating-screens-with-known-truth)
- [Running on a cluster](#running-on-a-cluster)
- [Reproducibility](#reproducibility)
- [Tests](#tests)
- [Citation](#citation)
- [License](#license)

## Installation

pertscan needs Python 3.10 or later and no GPU. Install it from PyPI:

```bash
pip install pertscan
```

To run the tests or work on the code, install it from a clone of this repository:

```bash
git clone https://github.com/ratschlab/pertscan.git
cd pertscan
pip install -e ".[dev]"     # the pertscan command and Python package, plus pytest
```

To get the exact versions pertscan was tested with, use the conda environment in the clone instead:

```bash
conda env create -f environment.yml
conda activate pertscan
```

## Quick start

On the command line, write a config from your data, check what `init` prints (how many
perturbations pass the cell-count filters in each cell type), then run the test:

```bash
pertscan init --h5ad data.h5ad --partition-column cell_type --perturbation-column perturbation \
    --control control --out cfg.yaml
pertscan run --config cfg.yaml --n-jobs 32
```

In Python:

```python
from pertscan import run_permutation_test

res = run_permutation_test(
    "data.h5ad",
    partition_column="cell_type",
    perturbation_column="perturbation",
    control_condition="control",
)
res.sam_fdr_df      # z-score and q-value per (cell type, perturbation)
res.write(stats_dir="stats", significance_dir="significance")
```

A perturbation is called detected in a cell type when its q-value (`qval_l2_sam`) is below 0.05.

## How it works

### Terms

| term | meaning |
|---|---|
| partition level | a group of cells analyzed on its own, usually a cell type. The partition column holds it. |
| perturbation | a label of the perturbation column, usually the gene the cell's guide targets |
| control | the label that marks control cells, for example non-targeting guides |
| pair | one perturbation within one partition level, the unit pertscan tests |
| feature set | the N genes that respond most strongly to a perturbation, chosen per pair |
| distance Δ | the L2 distance between the mean expression of perturbed and control cells over the feature set |
| z-score | Δ standardized against its permutation null |
| q-value | the permutation false discovery rate at which the pair is called |

### The test

Each partition level is analyzed on its own, in four steps.

1. **Feature selection.** For perturbation k, every gene j gets the moderated statistic
   `d_j = (mean_j(k) − mean_j(control)) / (SE_j + ε)` on log-normalized expression. `SE_j` is the
   standard error of the difference in means and `ε` a small constant, by default the 5th
   percentile of the `SE_j` over genes. The N genes with the largest `|d_j|` form the feature set.
2. **Distance.** `Δ_k` is the L2 distance between the perturbed and the control mean expression
   over the feature set.
3. **Null.** The perturbation labels of the level's cells, control included, are shuffled
   `n_reps − 1` times. Steps 1 and 2 are repeated on every shuffle, feature selection included.
4. **Calibration.** `z_k = (Δ_k − mean of null Δ_k) / (SD of null Δ_k + s0)`, where s0 is by
   default the 5th percentile of the null SDs over the level's perturbations. The null z-scores
   are pooled over perturbations. For a threshold t, the false discovery rate is the mean number
   of null z-scores at or above t per shuffle, divided by the number of observed z-scores at or
   above t. The q-value of pair k is the smallest false discovery rate over thresholds t ≤ `z_k`.

Every level gets its own null and its own q-values, with no correction across levels. The
moderated statistics and the pooled false discovery rate follow significance analysis of
microarrays (SAM; Tusher et al., PNAS 98:5116, 2001). The q-values are defined as in Storey and
Tibshirani (PNAS 100:9440, 2003).

## Input

One `.h5ad` file whose `.obs` has a partition column (usually the cell type) and a perturbation
column, plus a label in the perturbation column that marks control cells. `.X` holds raw counts
or log-normalized expression. Raw counts are normalized to 10,000 counts per cell and
log-transformed (`log1p`). For log-normalized data, pass `--already-normalized` so that `.X` is
used as it is. `pertscan init` guesses which case applies and writes its guess into the config, so
check it.

Cells whose perturbation label is `NaN`, `nan`, `None`, `unassigned` or `multiple`, or contains a
`+` (read as a combination of perturbations), are dropped. Rename single-gene labels that contain
a `+` before running.

## Options

Every option can be set on the command line, in the config file and in Python. Flags given next
to `--config` override the file, and each override is printed.

### Data and grouping

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--h5ad` | `data.h5ad` | `adata` | required | the input file (in Python, a path or an AnnData) |
| `--partition-column` | `columns.cell_type` | `partition_column` | required | the column whose levels are analyzed separately (`--cell-type-column` and `cell_type_column` are accepted too) |
| `--perturbation-column` | `columns.perturbation` | `perturbation_column` | required | the column with the perturbation labels |
| `--control` | `columns.control` | `control_condition` | required | the label of control cells |
| `--cell-types` | `cell_types` | `cell_types` | all | the partition levels to test |
| `--perturbations` | `perturbations` | `perturbations` | all | test only these perturbations. The others are removed before anything is computed, so this changes the null and the q-values. To report a subset of a full run, filter its output instead. |
| `--already-normalized` | `data.already_normalized` | `already_normalized` | off | use `.X` as it is, without normalizing |

### Cell filters

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--min-cells-per-pert-per-ct` | `params.min_cells_per_pert_per_ct` | `min_cells_per_pert_per_ct` | 40 | the fewest cells a perturbation needs in a partition level to be tested there |
| `--min-cells-per-pert` | `params.min_cells_per_perturbation` | `min_cells_per_perturbation` | 40 | the fewest cells a perturbation needs over all tested levels |

The control is exempt from both filters.

### Feature selection

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--top-n` | `params.top_n_features` | `top_n_features` | 100 | genes in each feature set. Several values give one result per value, all from the same shuffles. |
| `--gene-s0` | `params.gene_s0_percentile` | `gene_s0_percentile` | 5 | ε as a percentile of the per-gene standard errors. `none` (config `null`, Python `None`) ranks genes by the unmoderated Welch t. |
| `--signed-selection` | `params.signed_selection` | `signed_selection` | off | rank genes by `d_j` instead of `|d_j|`, so that only increases are selected |
| `--exclude-target-gene` | `params.exclude_target_gene` | `exclude_target_gene` | off | remove each perturbation's own target gene from its candidate genes ([below](#excluding-genes-from-a-perturbations-features)) |
| `--exclude-genes-tsv` | `params.exclude_genes_tsv` | `exclude_genes` | none | remove listed genes from listed perturbations' candidate genes ([below](#excluding-genes-from-a-perturbations-features)) |

### Permutation null and calibration

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--n-reps` | `params.n_reps` | `n_reps` | 1000 | replicates: the observed labeling plus `n_reps − 1` shuffles |
| `--s0` | `params.s0_percentile` | `s0_percentile` | 5 | s0 of the z-score, as a percentile of the null SDs |
| `--no-control-in-shuffle` | `params.control_in_shuffle` | `control_in_shuffle` | on | by default control and perturbed cells are shuffled together. Off keeps the control cells fixed and shuffles only the other labels. |
| `--strata-column` | `params.strata_column` | `strata_column` | none | shuffle labels only within the levels of these columns ([below](#blocking-on-nuisance-covariates)) |

### Output

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--stats-dir` | `output.stats_dir` | `res.write(stats_dir=...)` | `./results/distance_stats` | folder for the z-scores, q-values and cell counts |
| `--significance-dir` | `output.significance_dir` | `res.write(significance_dir=...)` | `./results/significance` | folder for one result file per partition level |
| `--file-prefix` | `output.file_prefix` | `res.write(file_prefix=...)` | none | prefix of the file names in the stats folder |
| `--write-master` | | `res.write(write_master=True)` | off | also write every replicate's distances, so the false discovery rate can be recalibrated later without new shuffles |

### Performance

| command line | config | Python | default | meaning |
|---|---|---|---|---|
| `--n-jobs` | `params.n_jobs` | `n_jobs` | -1 (all CPUs) | parallel workers. The result does not depend on it. |
| `--low-memory` | `params.low_memory` | `low_memory` | off | keep `.X` sparse and stream it in blocks. With an h5ad path, only the cells that pass the filters are read, and `.X` must already be log-normalized. |
| `--block-size` | `params.block_size` | `block_size` | 8192 | rows per block in low-memory mode |

The default mode holds each partition level's matrix in memory as a dense array, so memory grows
with the cells and genes of the largest level. Low-memory mode is slower per replicate.

### Config file

`pertscan init` writes a config like this one, shown with every default:

```yaml
data:    { h5ad: data.h5ad, already_normalized: false }
columns: { cell_type: cell_type, perturbation: perturbation, control: control }
cell_types: all                    # or a list of partition levels
# perturbations: [P1, P2]          # optional, test only these
params:
  top_n_features: 100
  gene_s0_percentile: 5            # null for no moderation
  s0_percentile: 5
  control_in_shuffle: true
  strata_column: null              # a column name, or a list of names
  exclude_target_gene: false
  # exclude_genes_tsv: genes.tsv
  signed_selection: false
  min_cells_per_perturbation: 40
  min_cells_per_pert_per_ct: 40
  n_reps: 1000
  n_jobs: -1
  low_memory: false
  block_size: 8192
output:  { stats_dir: ./results/distance_stats, significance_dir: ./results/significance, file_prefix: "" }
```

`columns.cell_type` names the partition column, whatever it holds.

## Outputs

| file | contents |
|---|---|
| `<significance_dir>/pval_df_<level>.tsv` | **the main result**, one file per partition level: `perturbation` and `qval_l2_sam` for every tested pair |
| `<stats_dir>/sam_fdr_df.tsv` | per pair: `z_l2`, `z_no_s0_l2` (the z-score without s0), `null_mean_l2`, `null_std_l2`, `qval_l2_sam` |
| `<stats_dir>/cell_counts.tsv` | per pair: `n_pert_cells` |
| `<stats_dir>/master_df.parquet` | only with `--write-master`: `l2` for every pair and replicate (`rep` 1 is the observed labeling) |

Every file names the partition column as in the input. `detect_partition_column(df)` finds it in
a file. Every file also has a column `n_cells` that always holds `full_data`. The cell counts are
in `cell_counts.tsv`. In file names, spaces and slashes of a level become underscores.
`master_df` falls back to `master_df.tsv.gz` when neither pyarrow nor fastparquet is installed.

With several `--top-n` values, each N gets its own metric `l2_m<n>`: columns such as `z_l2_m<n>`
and `qval_l2_m<n>_sam`, and one file `pval_df_<level>__l2_m<n>.tsv` per level.

## Excluding genes from a perturbation's features

When a perturbation depletes its own transcript (CRISPRi directly, CRISPR knockout through
nonsense-mediated decay), that gene has one of the largest `|d_j|` and is almost always selected.
That gene's share of the distance then measures only that the guide worked.
`--exclude-target-gene` removes each perturbation's own gene from its candidate genes. It matches
the perturbation label exactly against `var_names`, so a label that names no gene (a non-targeting
control, a guide-level label such as `GENE-1`) removes nothing. The log reports how many
perturbations matched.

CRISPRi can also silence genes next to the target, for example through a shared bidirectional
promoter. `--exclude-genes-tsv` removes such genes for the perturbations they are listed for. The
file has a `perturbation` and a `gene` column, and an optional `partition` column limits a row to
one partition level:

```text
perturbation	gene
TARGET_A	NEIGHBOUR_1
TARGET_B	NEIGHBOUR_2
```

```bash
pertscan run --config cfg.yaml --exclude-target-gene --exclude-genes-tsv neighbours.tsv
```

In Python, `exclude_genes` also takes a mapping such as `{"TARGET_A": ["NEIGHBOUR_1"]}`. Both
options apply the same mask to every shuffle as well as to the observed labeling, so the null is
computed from the same statistic. Running with and without them shows which detections rest on
the depleted genes alone.

## Blocking on nuisance covariates

If one perturbation's cells come mostly from one animal, and that animal differs in expression,
an unrestricted null never reproduces the difference, and it is scored as a perturbation effect.
`--strata-column mouse` shuffles labels only within each animal, so the difference appears in
both the observed and the shuffled arms and cancels. Several columns block on the combination of
their levels (`--strata-column mouse batch`).

Blocking has a cost. A perturbation whose block holds no other cells cannot be shuffled, and
fewer possible shuffles limit how small a q-value can get. `pertscan diagnose` reads only `.obs`
and reports, for each partition level, whether the labels are confounded with the covariate,
which perturbations would become immovable, and how much shuffling space would remain:

```bash
pertscan diagnose --h5ad data.h5ad --partition-column cell_type \
    --perturbation-column perturbation --control control --strata-column mouse batch
```

The strata column is different from the partition column. Partition levels are tested
separately, each with its own q-values. Strata only restrict which labels can swap.

## Simulating screens with known truth

`pertscan.simulate` plants effects with exact ground truth into a pool of real control cells.
Cells are assigned to arms at random, so every gene is null unless an effect is planted. Effects
are planted by binomial thinning of raw counts before any normalization, so they pass through
normalization as a real effect would.

```python
from pertscan import run_permutation_test
from pertscan.simulate import Probe, simulate, validate_simulation

probes = [Probe(n_cells=n, n_affected_genes=100, log2fc=lam)
          for lam in (1.0, 2.0) for n in (80, 200)]
screen = simulate("examples/data/example_pool.h5ad",    # raw integer counts in .X
                  probes, master_seed=0, n_control=300,
                  null_probe_sizes=[100], filler_sizes=[55, 65, 75], n_strata=10)
report = validate_simulation(screen)       # checks that the planted effects match the design
res = run_permutation_test(screen.adata, **screen.pertscan_kwargs())
screen.perturbation_truth                  # which arms carry an effect
screen.gene_truth                          # which genes moved, and by how much
```

A `Probe` is one planted perturbation: its number of cells, number of affected genes, log2 fold
change and, optionally, the fraction of its cells that respond (`penetrance`, default 0.7).
`null_probe_sizes` and `filler_sizes` add arms without an effect, so false calls can be counted.
`pertscan simulate` does the same from the command line and writes the truth tables next to the
screen.

[`examples/simulate_and_score.ipynb`](https://github.com/ratschlab/pertscan/blob/main/examples/simulate_and_score.ipynb) walks through a whole
simulation. It plants effects, checks the construction, runs pertscan and scores the calls against
the truth. It uses `examples/data/example_pool.h5ad`, 1,800 cells and 1,500 genes from the public
PBMC 3k dataset of 10x Genomics. [`examples/make_example_pool.py`](https://github.com/ratschlab/pertscan/blob/main/examples/make_example_pool.py)
shows how that file was made. The notebook needs Jupyter, which pertscan does not install.

## Running on a cluster

pertscan runs in one process that uses all the CPUs it is given, so a single job on a compute
node is enough. A SLURM example:

```bash
#!/bin/bash
#SBATCH --job-name=pertscan
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G

export OMP_NUM_THREADS=1      # leave the parallelism to pertscan's workers
pertscan run --config cfg.yaml --n-jobs $SLURM_CPUS_PER_TASK
```

Two runs for scale. One cell type with 2,035 perturbations and 11,727 genes took about an hour
on 8 CPUs with 40 GB per CPU. A screen of 1.9 million cells, 8,235 genes and 9,771 perturbations
took 51 minutes on 32 CPUs with about 1.2 TB of memory. If memory is the limit, use
`--low-memory`.

On a cluster without internet access, copy the repository over (for example with `rsync`) and
install it with `pip install --no-build-isolation -e .` in an environment that has setuptools 77
or later.

## Reproducibility

Replicate r is shuffled with `numpy.random.default_rng(r)`, and replicate 1 is the observed
labeling. The same input, options, `n_reps` and numpy version therefore give the same q-values,
up to floating-point rounding, whatever `n_jobs` is. Low-memory mode and several `--top-n` values
sum in a different order and agree with a default run to rounding.

The simulator reproduces a seed exactly within one numpy version. numpy's `Generator.binomial`
can change between releases, so other versions give the same planted design (arms, genes, effect
sizes) but different counts. `environment.yml` pins numpy, and
`tests/test_simulate_determinism.py` checks a seed against stored digests.

## Tests

```bash
pytest
```

The suite runs on synthetic data in under a minute. GitHub runs it on every push, on Python 3.10
and 3.12 and with the pinned numpy.

## Citation

If you use pertscan, please cite:

> Hugi, F. et al. *Perturbation-specific gene prioritization improves effect detection and
> representation learning for heterogeneous CRISPR screens.* bioRxiv (2026).
> https://doi.org/10.64898/2026.12.09.772780

[`CITATION.cff`](https://github.com/ratschlab/pertscan/blob/main/CITATION.cff) has the entry in machine-readable form.

## License

MIT, see [LICENSE](https://github.com/ratschlab/pertscan/blob/main/LICENSE).

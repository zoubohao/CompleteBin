# CompleteBin

CompleteBin recovers metagenome-assembled genomes (MAGs) from a contig FASTA
file and one or more coordinate-sorted BAM files. It combines coverage and
k-mer features with a pretrained sequence model, dynamic contrastive learning,
and Leiden clustering, then polishes, dereplicates, and exports the final bins.

The method is described in *CompleteBin: A transformer-based framework unlocks
microbial dark matter through improved short contig binning*
([bioRxiv, doi:10.1101/2025.04.20.649691](https://doi.org/10.1101/2025.04.20.649691)).

- **Version:** 1.2.3.7
- **Python:** 3.9 or newer
- **Platform:** Linux
- **License:** MITNC-1.0

---

## Installation

CompleteBin is published on **anaconda.org as `csbhzou/completebin`**, so a single
`conda create` brings the code, the runtime stack and the five external programs.

### 1. Create an environment and install the package

```bash
conda create -n completebin \
  -c csbhzou -c conda-forge -c bioconda \
  "completebin=1.2.3.7=py_2"

conda activate completebin      # required: the launcher resolves "python" from PATH
completebin --version           # CompleteBin v1.2.3.7
```

To add it to an environment you already use, replace the first command with:

```bash
conda install -c csbhzou -c conda-forge -c bioconda "completebin=1.2.3.7=py_2"
```

`"completebin=1.2.3.7=py_2"` pins both the version and the build, which is what
makes the install reproducible. Drop the `=py_2` suffix to let conda take the
newest build of 1.2.3.7 instead. `py_2` is the current build of 1.2.3.7 (build 2)
and carries the SCG tie-rule and deduplication fixes described under
*What's new*; earlier builds `py_0` and `py_1` remain available.

The package requires `python >=3.9,<3.10` (a range, not an exact python pin), so
the three channels above are enough: the `defaults` channel is not needed.

The three channels are required, not optional:

| Channel | Provides |
|---|---|
| `csbhzou` | `completebin` itself |
| `conda-forge` | python 3.9, numpy, scipy, scikit-learn, pysam, hnswlib, tqdm |
| `bioconda` | prodigal, hmmer, fraggenescan, galah, skani |

### 2. Install the pip-side packages once

Five packages have no Python 3.9 conda build, so they are installed by a
companion command instead of by conda:

```bash
completebin-pip-deps
```

| Package | Version | Why not conda |
|---|---|---|
| `torch` | `2.8.0` | conda-forge builds pytorch >= 2.8 only for Python >= 3.10 |
| `python-igraph` | `1.0.0` | no cp39 conda build |
| `leidenalg` | `0.12.0` | no cp39 conda build |
| `psutil` | `7.2.2` | no cp39 conda build |
| `faiss-cpu` | `1.8.0` | no cp39 conda build |

For a specific PyTorch build, forward pip arguments:

```bash
completebin-pip-deps --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8
completebin-pip-deps --index-url https://download.pytorch.org/whl/cpu     # CPU only
```

`completebin --help`, `--version` and `--dry-run` work **before** this step; the
dependency check only runs when binning actually starts, and it prints the exact
command to run when something is missing.

### 3. Point CompleteBin at the database

The database is **not** part of the conda package (it is 322 MB and changes far
less often than the code). Download it once from Google Drive:
<https://drive.google.com/file/d/1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE/view?usp=sharing>

```bash
# gdown handles Google Drive's "file too large to scan" confirmation page
pip install gdown
gdown 1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE -O completebin-db-v1.2.3.6.tar.gz

sha256sum completebin-db-v1.2.3.6.tar.gz   # 193a0c123b60fccbb48fad133e7994b7f01f85af735b191e2ccb7802794256a4
tar -xzf completebin-db-v1.2.3.6.tar.gz
export CompleteBin_DB=$PWD/CompleteBin-DB-v1.2.3.6
```

Without `gdown`, the direct URL works as well:

```bash
wget -O completebin-db-v1.2.3.6.tar.gz \
  "https://drive.google.com/uc?export=download&confirm=t&id=1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE"
```

Always check the checksum: a Drive download that fetched the confirmation page
instead of the file produces a file of a few kilobytes, and the `sha256sum` step
above catches it.

Add that `export` line to `~/.bashrc` to make it permanent, or pass `--db` per
run. See the *Database* section for the directory layout.

### Verify the installation

```bash
completebin --version
completebin --help | grep "true (DEFAULT)"        # --ensemble-clustering defaults to true
completebin -c contigs.fasta -b sample.sorted.bam \
  -o out -temp tmp --db "$CompleteBin_DB" --dry-run
```

## Database

CompleteBin needs a data directory containing marker sets, HMM models, and the
pretrained weights. **The database is not part of the conda package**: the
pretrained checkpoint alone is 329 MB, and bundling it would add that to every
environment while the database changes far less often than the code. It is
published as a separate tarball on Google Drive.

### Download and unpack

Hosted on Google Drive:
<https://drive.google.com/file/d/1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE/view?usp=sharing>

```bash
# completebin-db-v1.2.3.6.tar.gz, 307 MiB (322 MB)
pip install gdown
gdown 1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE -O completebin-db-v1.2.3.6.tar.gz

# or, without gdown:
# wget -O completebin-db-v1.2.3.6.tar.gz "https://drive.google.com/uc?export=download&confirm=t&id=1kNFsv-DVWcdjOu3WF2mFZBDAWwucsTJE"

# Verify the archive (SHA-256 shown below)
sha256sum completebin-db-v1.2.3.6.tar.gz

tar -xzf completebin-db-v1.2.3.6.tar.gz
```

`SHA-256: 193a0c123b60fccbb48fad133e7994b7f01f85af735b191e2ccb7802794256a4`

### Expected layout

```text
CompleteBin-DB-v1.2.3.6/
├── CheckPoint/
│   └── pretrain_weight_ep127.pth              # 329 MB, epoch-127 pretrained weights
├── data/
│   ├── markersets.ms                          # marker gene sets per domain
│   └── pfam_file.dat                          # Pfam alignments (Stockholm)
└── HMM/
    ├── 40_marker.hmm                          # 40 single-copy marker HMMs
    ├── bac_arc_hmm_model_extended.hmm         # bacterial/archaeal HMM models
    └── get_40marker.pl                        # marker summary script
```

### Point CompleteBin at the database

Either export the path once:

```bash
export CompleteBin_DB=/path/to/CompleteBin-DB-v1.2.3.6
```

or pass it per command with `--db`. The CLI validates that the directory exists
before starting.

To confirm the pretrained weights are actually loaded, check the start of the
log for this line. If it reports `reinitialised 49` instead of
`loaded 49 tensors`, the weights did not load:

```text
--> pretrain_model: loaded 49 tensors, reinitialised 0 (shape/name mismatch): []
```

---

## Quick start

### Full workflow

```bash
completebin \
  --contigs assembly.contigs.fasta \
  --bams sample.sorted.bam \
  --output results/completebin \
  --temp-dir work/completebin \
  --device cuda:0 \
  --db "$CompleteBin_DB"
```

For multi-sample coverage, pass every BAM after `--bams`:

```bash
completebin \
  --contigs coassembly.contigs.fasta \
  --bams sample1.sorted.bam sample2.sorted.bam sample3.sorted.bam \
  --output results/completebin \
  --temp-dir work/completebin \
  --device cuda:0
```

Validate inputs and print the resolved configuration without binning:

```bash
completebin \
  --contigs assembly.contigs.fasta \
  --bams sample.sorted.bam \
  --output results/completebin \
  --temp-dir work/completebin \
  --dry-run
```

### Split CPU/GPU workflow

The temporary directory is resumable, so preparation and clustering can run on
CPU nodes while training runs on a GPU node. Use the **same** temporary
directory, inputs, output directory, and database for all three commands.

```bash
# Stage 1 - data preparation and coverage features (CPU)
completebin -c assembly.contigs.fasta -b sample.sorted.bam \
  -o results/completebin -temp work/completebin \
  --step-num 1 --device cpu --cpu-workers 64

# Stage 2 - model training and embedding generation (GPU)
completebin -c assembly.contigs.fasta -b sample.sorted.bam \
  -o results/completebin -temp work/completebin \
  --step-num 2 --device cuda:0

# Stage 3 - clustering, polishing, dereplication, export (CPU)
completebin -c assembly.contigs.fasta -b sample.sorted.bam \
  -o results/completebin -temp work/completebin \
  --step-num 3 --device cpu --cpu-workers 64
```

Cached artefacts from a completed stage are reused when the same temporary
directory is given again.

---

## Command-line options

`completebin --help` is authoritative. Underscore and hyphen spellings are
interchangeable.

| Option | Default | Description |
|---|---:|---|
| `-c`, `--contigs` | required | Input contig FASTA. Alias: `--contig_path`. |
| `-b`, `--bams` | required | One or more coordinate-sorted BAM files. Alias: `--sorted_bams_paths`. |
| `-o`, `--output` | required | Directory for final MAGs and `MetaInfo.tsv`. Alias: `--output_path`. |
| `-temp`, `--temp-dir` | required | Persistent working directory. Alias: `--temp_file_path`. |
| `-db`, `--db` | `CompleteBin_DB` | Database directory. |
| `--device` | `cpu` | Training device, e.g. `cpu` or `cuda:0`. |
| `--cpu-workers` | automatic | Workers for preprocessing, marker-gene calling, and clustering. Default is one third of the available cores plus one. |
| `--batch-size` | `544` | Training batch size. Reduce when GPU memory is short. |
| `--base-epoch` | `35` | Baseline number of training epochs. |
| `--dropout` | `0.15` | Dropout probability during training. |
| `--min-contig-length` | `850` | Initial minimum contig length in bp. Values below 768 are rejected; the effective threshold may be adjusted from input statistics. |
| `--leiden-mode` | `fast` | `fast` uses adaptive early stopping; `accurate` converges fully. |
| `--leiden-seed` | `42` | Random seed for the Leiden optimiser. Independent of the training seed, which is fixed at 2048. |
| `--ensemble-clustering` | `true` | `true` (default) runs the original chain: round-1 grid, round-2 SCG re-clustering, Galah consensus, contig deduplication, round-3 k-means. `false` switches to the improved single-partition scheme (one partition chosen from the round-1 grid, coarse + fine filtering, k-means on the discarded contigs). |
| `--reuse` | `false` | Post-Galah deduplication strategy (ensemble scheme only). `false` (default) uses `contig_level_dedup`, so each contig belongs to at most one bin; `true` runs `post_galah_dedup`, which considers all bins (`completeness <= 100%`, length >= 0 bp), merges bins with skani mutual containment >= 97.8%, keeps the best by the shared tie rule and rewrites `MetaInfo.tsv`; contigs may still be shared across bins. |
| `--multik-tokens` | `10` | Token layout of the contrastive model: `9` is the original 9-token layout; `10` (default) uses three whole-contig tokens (k=4/3/5), six segment tokens (k=4 and k=3 per segment) and the taxon token; `14` additionally adds three segment k=5 tokens and one pure-coverage token. |
| `--cpu-dataloader-workers` | `16` | DataLoader worker processes for CPU training. `0` keeps the previous behaviour of loading batches in the main process. |
| `--step-num` | all stages | Run only stage `1`, `2`, or `3`. |
| `--auto-disable-pretrain` | `true` | Skip the pretrained encoder automatically when input statistics suggest it would hurt. |
| `--pretrain-model-weight` | `<db>/CheckPoint/pretrain_weight_ep127.pth` | Override the pretrained checkpoint. |
| `--low-gap-extra-batches` | `3` | Extra mini-batches of short contigs pulled in when the training length threshold is lowered. |
| `--dry-run` | off | Validate inputs and print the resolved configuration. |
| `--version` | - | Print the version and exit. |

---

## Outputs

```text
results/completebin/
├── CompleteBin_1.fasta
├── CompleteBin_2.fasta
├── ...
└── MetaInfo.tsv
```

- `CompleteBin_<N>.fasta` - one FASTA per recovered MAG.
- `MetaInfo.tsv` - one row per MAG with five tab-separated columns: MAG name,
  the label `SCG_EVAL(Comp,Cont,Quality)`, completeness, contamination, and the
  quality category. Completeness and contamination are estimated from
  single-copy marker genes.

Quality categories follow the usual MIMAG convention: high quality means
completeness >= 90% with contamination <= 5%, medium quality means completeness
>= 50% with contamination <= 10%.

The temporary directory keeps coverage profiles, training features, embeddings,
marker-gene calls, and clustering intermediates. Keep it while resuming a split
run or investigating an intermediate result, and delete it once the run is
finished.

---

## Python API

The CLI is a thin wrapper around `binning_with_all_steps`:

```python
from CompleteBin.Binning_steps import binning_with_all_steps

binning_with_all_steps(
    contig_file_path="assembly.contigs.fasta",
    sorted_bam_file_list=["sample.sorted.bam"],
    temp_file_folder_path="work/completebin",
    bin_output_folder_path="results/completebin",
    db_folder_path="/path/to/CompleteBin-DB-v1.2.3.6",
    training_device="cuda:0",
)
```

The docstring covers the full parameter set, including the split-workflow
`step_num`, training hyperparameters, and clustering switches.

---

## Environment variables

| Variable | Meaning |
|---|---|
| `CompleteBin_DB` | Default database directory, used when `--db` is omitted. |

---

## What's new in 1.2.3.7

- **Multi-k token layout (`--multik-tokens {9,10,14}`, default `10`).** The
  contrastive model now builds its tokens from segment-level composition:
  three whole-contig tokens (k=4/3/5) and six segment tokens (each of the
  three segments carries its own k=4 and k=3 composition), followed by the
  taxon token (`10`). `14` additionally adds three segment k=5 tokens and one
  pure-coverage token; `9` keeps the original 9-token layout of 1.2.3.6. New
  module `CompleteBin/DataProcess/multik_features.py`; the model adds learned
  token pooling and a per-layer residual (`multik_pool`, `multik_alpha`).
- **CPU DataLoader workers (`--cpu-dataloader-workers`, default `16`).** CPU
  training now loads batches with 16 worker processes by default; `0` keeps
  the previous single-process loading.
- **Deduplication switch (`--reuse`, default `false`).** `false` uses
  `contig_level_dedup`, so each contig belongs to at most one bin; `true` runs
  `post_galah_dedup`, which considers all bins (`completeness <= 100%`,
  length >= 0 bp), merges bins with skani mutual containment >= 97.8% and
  rewrites `MetaInfo.tsv` (contigs may still be shared across bins).
- **Deterministic ordering.** The `os.listdir` calls that feed clustering and
  dereplication output are sorted before use (the round-2 method list is
  sorted before it is shuffled), so the same seed and inputs give the same
  partition. In build `py_2`, `run_galah` additionally writes the Galah
  candidate list in natural order (`CompleteBin_selected_2.fasta` before
  `CompleteBin_selected_10.fasta`), overwrites `files_path.txt` instead of
  appending, checks Galah's exit status and re-runs when `clusters.tsv` is
  missing or empty. Galah's `clusters.tsv` row order (and therefore the
  `CompleteBin_i` numbering) may still differ between runs, but group
  membership, tie-breaks and the final partition reproduce across filesystems.
- **SCG tie rule (`py_2`).** Ties are broken by `score -> effective
  contamination (cont < 1% treated as 0) -> completeness -> total size
  (shorter first) -> N50 (larger first) -> path`. The SHA1 metadata hash and
  the old `(score, path)` fallback are gone; missing `size`/`N50` metadata is
  an error. `getScore` itself is unchanged. The rule is shared by the Galah
  representative choice, `contig_level_dedup` (with natural filename
  fallback) and `post_galah_dedup`; `prefer_longer` keeps its evidence checks
  and tries longer candidates first, then higher N50.
- **`post_galah_dedup` fixes (`py_2`).** With `--reuse true` all bins now
  participate (`completeness = 100`, `mag_length_threshold = 0`); deleted bins
  are removed from `MetaInfo.tsv`, which is rewritten to match the remaining
  FASTAs; skani failures raise instead of silently skipping deduplication; and
  the documentation uses the code's 97.8% containment threshold.
- **Validation (`py_2`).** On CAMI2 marine samples 7-9 (stage 3 only, Leiden
  seed 42, cached 1.2.3.7 embeddings, no retraining): 133 NC and 214 MQ bins
  (vs 130/206 for the 1.2.3.7 path-rule baseline), F1 mean 0.4929. The
  default-path result equals the previous 1.2.3.7 build's 133/214, and two
  sample-7 runs on NFS and tmpfs match in group membership and final
  partition. This is a single-seed result.
- **Distribution.** `conda install -c csbhzou -c conda-forge -c bioconda
  "completebin=1.2.3.7=py_2"` is the supported install path, with 13 conda
  dependencies (`python >=3.9,<3.10` plus 12 exact pins) and the companion
  `completebin-pip-deps` command for the five pip-side packages. `py_2` is
  build 2 of 1.2.3.7: `py_0` pinned `python ==3.9.25` (only available from
  Anaconda's `defaults` channel, issue #1), `py_1` relaxed it to
  `>=3.9,<3.10`, and `py_2` adds the SCG tie rule and deduplication fixes.
  The reference database is unchanged (`CompleteBin-DB-v1.2.3.6`).

---

## Citation

> Zou B, Zhang Z, Wang X, Tao R, Gu N, Kristiansen K, Li S, Han M, Zhang L.
> CompleteBin: A transformer-based framework unlocks microbial dark matter
> through improved short contig binning. *bioRxiv* 2025.04.20.649691 (2025).
> https://doi.org/10.1101/2025.04.20.649691

```bibtex
@article{Zou2025CompleteBin,
  author  = {Zou, Bohao and Zhang, Zhenmiao and Wang, Xiaohan and Tao, Rong and
             Gu, Nianzhen and Kristiansen, Karsten and Li, ShuaiCheng and
             Han, Mo and Zhang, Lu},
  title   = {CompleteBin: A transformer-based framework unlocks microbial dark
             matter through improved short contig binning},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.04.20.649691},
  url     = {https://doi.org/10.1101/2025.04.20.649691}
}
```

This is a preprint; the citation will be updated when the peer-reviewed
version is published.

---

## License

MIT + NO CLAUDE License (MITNC-1.0). See `LICENSE`.

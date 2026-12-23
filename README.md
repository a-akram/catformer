# The Belle II CDC AI Track (CAT) Finder

[![License: LGPL v3 or later](https://img.shields.io/badge/License-LGPL%20v3%20or%20later-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14181606.svg)](https://doi.org/10.5281/zenodo.14181606)

This repository contains the training code used in the paper "End-to-End Multi-Track Reconstruction using Graph Neural Networks at Belle II" (https://arxiv.org/abs/2411.13596). 

CatFormer started from that code ([leareuter/catfinder](https://github.com/leareuter/catfinder)) and is developed as a separate project. It adds swappable per-hit feature extractors (GravNet, HEPT, EggNet) for a like-for-like comparison, a staged data pipeline, and basf2 data generation.

Step-by-step commands for every stage, and what to change on another machine (e.g. KEKCC): [RUN.md](RUN.md).

## Installation
This project requires **Python 3.9** or higher. Set up the environment and install this package in editable mode:
```
source packages_install.sh
pip install -e . --no-deps
```

## Generating data with basf2

`generation/generate_data.py` simulates one job of events with basf2 (particle
gun → Geant4 → CDC digitisation) and writes them as one CSV in the
`paper_dataset/cdchits.csv` format, ready for `prepare_data.py`. The gun follows
the paper (Sec. 4): muons from the origin, displaced along their direction,
displaced and angled, and opposite-charge pairs from a common vertex. All
settings are in `config/generation.yaml`. `gun.vertex_smear` shifts each whole
event by a random amount (Gaussian, 1 cm per axis), so that no track starts at
exactly the origin; "prompt" then means a start point within 5 cm of it.

```bash
source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20
basf2 generation/generate_data.py -- --job 42          # or: python3 generation/generate_data.py --job 42
```

- One job writes `dataset/input_data/cdchits_job000042.csv` with
  `events_per_job` events (`evt_id` = basf2 event number, 1..N) and a `.json`
  beside it with the job's settings and counts. Event 512 of job 42 is
  `source = cdchits_job000042.csv, evt_id = 512` after preparation.
- The job number seeds everything, so a failed job is rerun with the same
  number and reproduces its file exactly. The CSV appears under its final name
  only once all events are written (`.part` until then).
- Local test run, 10 jobs of 1,000 events in parallel:
  `seq 1 10 | xargs -P 10 -I{} basf2 generation/generate_data.py -- --job {} --events 1000`
- Beam background is added only with `--background`
  (`basf2 generation/generate_data.py -- --job 42 --background`), from the files
  matching `simulation.background_files` (default `${BELLE2_BACKGROUND_DIR}/*.root`).
  They exist on KEKCC, not locally; without the flag only CDC noise hits are background.
- Cluster (KEKCC, LSF): `generation/generate_lsf.sh` runs one job per array index,
  with background. From the repository root:

  ```bash
  mkdir -p dataset/logs                                 # LSF does not create the log directory
  bsub < generation/generate_lsf.sh                     # jobs 1-100
  bsub -J "gen[101-200]" < generation/generate_lsf.sh   # more jobs
  bsub -J "gen[5,17]" < generation/generate_lsf.sh      # rerun failed jobs (they left a .part)
  ```
- Check a production against the example data (pandas + matplotlib, e.g. basf2's python3):
  `python3 generation/analyze_data.py dataset/input_data/ --reference paper_dataset/cdchits.csv --output_dir plots/`

### What counts as a track

A particle is a signal track (`is_signal = 1`, `objidx` = 1..N within the event) if it

1. is primary, i.e. fired by the particle gun,
2. is charged, and
3. has at least 7 CDC hits (`truth.min_signal_hits`).

All other hits are background (`is_signal = 0`, `objidx = 0`):

- beam background, even where it looks like a track;
- electronic noise;
- primary particles with fewer than 7 hits;
- secondaries, i.e. particles created in the simulation (mostly slow electrons
  from material or muon decays), however many hits they have. The example data
  labels them the same way. Without beam background they are under 1% of the
  particles with 7 or more hits.

Each hit belongs to the particle that reached the wire first. Secondaries too
faint for basf2 to store count as hits of the particle that made them.

The gun gives about 6 signal tracks per event (0-16), as in the example data.
For that, the particle counts in `config/generation.yaml` are higher than in
the paper; raise the upper limits of `n` for busier events.

To train on the generated data, set `dataset.input_dir: ./dataset/input_data/`
and `dataset.data_dir: ./dataset/` in `config/config.yaml`; `prepare_data.py`
then writes `train/`, `val/`, `test/` and `manifest.json` next to `input_data/`.

## Data, training and evaluation

The workflow has three stages that only share files on disk and
`config/config.yaml`. Run every command from the repository root.

```
prepare_data.py   CSVs (dataset.input_dir) ─► dataset.data_dir/{manifest.json, train/, val/, test/}
train_cat.py      train/ + val/ ─► results/<run>/ (best_model.pt, config.yaml, data_manifest.json)
eval_cat.py       test/ ─► results/<run>/evaluation_results*.csv
```

Training logs to Weights & Biases (project `CAT_Finder`): run `wandb login` once and set
`export WANDB_ENTITY=<team or user>`, or `export WANDB_MODE=offline` to log locally only.

### 1. Prepare the data

```bash
python3 training/prepare_data.py --config config/config.yaml
```

Reads every `.csv` in `dataset.input_dir` and writes ready-to-use events to
`dataset.data_dir`: features and truth selected, clipped and scaled, events
filtered (`min_hits`, no signal track) and split into train/val/test with
`split` and `seed`. Everything in the `dataset` section of the config is baked
in. After changing that section or the CSVs, rerun with `--overwrite`;
training and evaluation refuse data prepared with different settings.
`--input_dir` and `--data_dir` override the config's paths.

### 2. Train

```bash
python3 training/train_cat.py --config config/config.yaml --run hept_v1
```

The backbone is `model.backbone` in the config (`gravnet`, `hept` or
`eggnet`), with its arguments in `model.<backbone>_kwargs`. `--backbone`
overrides it for one run, so several backbones can train from the same config,
even at the same time (each run saves the config it used). Other useful flags:
`--epochs N`, `--data_dir <prepared dir>`, `--output_dir <dir>`. For long runs
that should survive logging out:

```bash
nohup python3 training/train_cat.py --config config/config.yaml --run hept_v1 > results/hept_v1.log 2>&1 &
```

Use a new `--run` name for each run; an existing run directory is reused.

Two backbones in parallel on one GPU (each run is slower than alone, but both
finish sooner than one after the other, if they fit in GPU memory):

```bash
nohup python3 training/train_cat.py --config config/config.yaml --backbone gravnet --run gravnet_v1 > results/gravnet_v1.log 2>&1 &
nohup python3 training/train_cat.py --config config/config.yaml --backbone hept --run hept_v1 > results/hept_v1.log 2>&1 &
```

### 3. Evaluate

```bash
python3 training/eval_cat.py --trainings_dir results/hept_v1/
```

Rebuilds the model from the run's `config.yaml` and `best_model.pt` and
evaluates all test events, prints a summary and writes to the run directory
(in CSV units):

- `evaluation_results_summary.csv`: track efficiency, fake and clone rate, hit
  purity and efficiency, pt, vertex and charge errors
- `evaluation_results.csv`: every predicted track with its purity, efficiency,
  parameters and match status
- `evaluation_results_truth.csv`: every true track, found or not

A predicted track matches a true one with hit purity >= 0.66 and hit efficiency
> 0.05 (`--min_purity`, `--min_efficiency`).
`--dataset <prepared dir>` evaluates the test events of other data prepared
with the same settings.

### Tests

```bash
python3 test_dataset.py              # data stage: equivalence with the original CDCDataset, split, guards, loaders
python3 test_evaluation.py           # evaluation: padding, all events, matching, summary
python3 test_backbones.py            # all three backbones run forward and backward
python3 test_gravnet_regression.py   # GravNet output is bit-identical to upstream CDCNet
```

### Notes

- The example data (`paper_dataset/cdchits.csv`, 12 events, split 9/1/2)
  only shows that the pipeline runs; it says nothing about which backbone is
  better.
- Each run's `config.yaml` and `data_manifest.json` record exactly which
  settings and data it used. Evaluation refuses a data directory that was
  prepared again after the run was trained, since its test events could then
  overlap the training events.

We do not provide trained models.

## Acknowledgments
It is a great pleasure to thank (in alphabetical order) Isabel Haide, Jan Kieseler, and Yannis Kluegl for discussions.

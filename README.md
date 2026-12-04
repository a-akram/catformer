# The Belle II CDC AI Track (CAT) Finder

[![License: LGPL v3 or later](https://img.shields.io/badge/License-LGPL%20v3%20or%20later-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14181606.svg)](https://doi.org/10.5281/zenodo.14181606)

This repository contains the training code used in the paper "End-to-End Multi-Track Reconstruction using Graph Neural Networks at Belle II" (https://arxiv.org/abs/2411.13596). 

This fork extends it with swappable per-hit feature extractors (GravNet, HEPT, EggNet) for a like-for-like comparison, and a staged data pipeline.

## Installation
This project requires **Python 3.9** or higher. Set up the environment and install this package in editable mode:
```
source packages_install.sh
pip install -e . --no-deps
```

## Data, training and evaluation

The workflow has three stages that only share files on disk and
`config/config.yaml`. Run every command from the repository root.

```
prepare_data.py   CSVs (dataset.input_dir) ─► dataset.data_dir/{manifest.json, train/, val/, test/}
train_cat.py      train/ + val/ ─► results/<run>/ (best_model.pt, config.yaml, data_manifest.json)
eval_cat.py       test/ ─► results/<run>/evaluation_results.csv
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
`eggnet`), with its arguments in `model.<backbone>_kwargs`; edit it there
before each run. Useful flags: `--epochs N`, `--data_dir <prepared dir>`,
`--output_dir <dir>`. For long runs that should survive logging out:

```bash
nohup python3 training/train_cat.py --config config/config.yaml --run hept_v1 > results/hept_v1.log 2>&1 &
```

Use a new `--run` name for each run; an existing run directory is reused.

### 3. Evaluate

```bash
python3 training/eval_cat.py --trainings_dir results/hept_v1/
```

Rebuilds the model from the run's `config.yaml` and `best_model.pt` and
evaluates the test events, writing `evt_id`, `source_file`, purity,
efficiency and the predicted momentum, vertex and charge in CSV units.
`--dataset <prepared dir>` evaluates the test events of other data prepared
with the same settings.

### Tests

```bash
python3 test_dataset.py              # data stage: equivalence with the original CDCDataset, split, guards, loaders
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

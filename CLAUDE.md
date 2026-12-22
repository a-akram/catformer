# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Training code for the Belle II CDC AI Track (CAT) Finder (arXiv:2411.13596): an object-condensation network that takes CDC hits of one event as a point cloud and predicts, per hit, a condensation score, latent clustering coordinates and track parameters. CatFormer started as a fork of upstream CATFinder (leareuter/catfinder) and is now a standalone project (detached from the GitHub fork network); the `develop` branch adds swappable backbones (GravNet / HEPT / EggNet) for A/B comparison.

## Purpose of the extension

Upstream CATFinder uses GravNet as the per-hit feature extractor and object condensation (OC) as the loss. This project tests two other extractors as drop-in replacements for GravNet, with everything else held fixed so the comparison is like for like:

- **Task 1 — HEPT** (LSH-based point transformer, arXiv:2402.12535). Wired through training and evaluation; current focus.
- **Task 2 — EggNet** (iterative k-NN graph network, arXiv:2407.13925). Wired through training and evaluation and learns on the example data; slower to converge than the other two and not yet tuned.

No merge request to upstream will be made: the project is expected to diverge too far for one to be accepted. Upstream compatibility is therefore not a goal; prefer the better, more robust design (the upstream `CDCDataset` was replaced for this reason), and keep the code clean and tested for its own sake. No edge-classification pipeline goes inside OC. Names used in discussion: CatFinder = GravNet-OC, CatFormer = HEPT-OC, EggNet-OC = EggNet. Order: HEPT vs GravNet first, then EggNet; later, port HEPT to our own tracklab.

The rule for the comparison: only the backbone changes. The prepared data, the `CDCNet` input BatchNorm, `dense_cat`, the five output heads, the OC loss, the training loop and the evaluation are the same for every backbone, and GravNet must keep reproducing upstream exactly, since it is the published baseline the other backbones are compared against (`test_gravnet_regression.py` guards this). Put backbone-specific code behind the `BACKBONES` registry rather than branching elsewhere in the pipeline.

## Open items

1. **Data production for ~1M events.** `generation/generate_data.py` (basf2 release-09-00-20) writes one CSV per job in the `cdchits.csv` format; tested locally (see README). `--background` adds beam background from `simulation.background_files` (KEKCC only; no BG files locally); `generation/generate_lsf.sh` submits LSF job arrays with it. Still open: a first KEKCC run (background path, queue, run time per job untested), and the sample weights in `config/generation.yaml` (an assumption; the paper lists categories, not a mix). The particle counts there are raised above the paper's to give ~6.1 signal tracks per event, like the example data.
2. **Truth definitions**, decided 2026-12-22 and described in README ("What counts as a track"); confirmation from the original data author is still welcome. Implemented in `generation/cdc_csv_writer.py`: signal = primary + charged + ≥ 7 hits; secondaries and beam background are always background; each hit belongs to the particle of the first simulated hit in time (the CDC digitiser's relation); negative-weight relations (unsaved secondaries) count for their ancestor; one hit per wire.
3. **Production output format:** CSV (what the pipeline reads), possibly plus a minimal DataStore RootOutput as insurance.
4. **Disk at 1M events:** CSV at ~97 B/row and ~621 hits/event is ~60 GB; the prepared data (7 features + 9 truth as float32) roughly another 40 GB. Training reads it from disk chunk by chunk; loading speed with data larger than the page cache is unmeasured.
5. **Benchmark harness**, HEPT vs GravNet and then EggNet: parameter count, latency, throughput, and tracking efficiency/purity on the same prepared test set. Only GPU-step throughput is measured so far.
6. **Tuning:** HEPT `num_regions` / `block_size` (see Gotchas); EggNet convergence (`embedding_norm`).
7. **Licences and upstream checkpoints:** the code stays LGPL-3.0-or-later (inherited from CATFinder; keep `COPYING`, `LICENSE.md` and the paper/DOI credit), and the HEPT (MIT) and EggNet (Apache-2.0) attributions must be kept. The `backbone.` key prefix stops upstream CATFinder checkpoints from loading without remapping the keys, should one ever be needed as a reference.

## Commands

All commands run from the repo root; config and dataset paths are relative to it.

```bash
# Environment: always use the conda env `catfinder` (torch 2.2.2+cu121, PyG 2.4, einops).
# The default shell python does not have torch. If a package is missing, install it
# into this env (`pip install <pkg>` with the env active); do not create a venv or use another env.
conda activate catfinder
# Non-interactive shells: call /home/aakram/anaconda3/envs/catfinder/bin/python directly.
# Rebuilding the env elsewhere (Python >= 3.9): source packages_install.sh

# cat_finder is installed editable in the env (`pip install -e . --no-deps`), so imports
# work without PYTHONPATH=src; setting it as well does no harm.

# 1. Data stage: CSVs -> ready train/val/test events in dataset.data_dir
#    (--overwrite after the CSVs or the dataset section of the config changed)
python3 training/prepare_data.py --config config/config.yaml [--overwrite]

# 2. Train (writes results/<run>/best_model.pt, a copy of the config and data_manifest.json)
WANDB_MODE=offline python3 training/train_cat.py --config config/config.yaml --run pretraining

# 3. Evaluate on the test events (prints a summary, writes evaluation_results*.csv into the run dir)
python3 training/eval_cat.py --trainings_dir results/pretraining/

# README.md is the user-facing how-to for these three stages; RUN.md is the runbook
# (all commands, machine-specific TODOs, KEKCC/LSF). Keep it in step when commands change.

# 0. Data generation (basf2 environment, not the catfinder env): one job -> one CSV
source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20
basf2 generation/generate_data.py -- --job 42           # settings: config/generation.yaml; --background on KEKCC
bsub < generation/generate_lsf.sh                       # KEKCC job array (mkdir -p dataset/logs first)
python3 generation/analyze_data.py dataset/input_data/ --reference paper_dataset/cdchits.csv --output_dir plots/

# Tests: plain scripts, no pytest; each is run on its own
python3 test_backbones.py            # forward/backward smoke test of all three backbones on synthetic hits
python3 test_gravnet_regression.py   # refactored GravNet backbone is bit-identical to upstream CDCNet
python3 test_dataset.py              # data stage + dataset: equivalence with the original CDCDataset, split, guards, loaders, errors
python3 test_evaluation.py           # evaluation: padding, all events, matching, summary
```

`train_cat.py` calls `wandb.init` unconditionally; set `WANDB_MODE=offline` (or `wandb login`) or it blocks on an API-key prompt. CLI flags in `training_parser.py` (`--epochs`, `--batch`, `--data_dir`, `--output_dir`, ...) override the YAML via `utils.get_config`. All settings belong in `config/config.yaml`; there is one config, and the backbone is switched by editing `model.backbone` or, for one run, with `--backbone` (each run saves its resolved config, so runs stay traceable; this is how backbones train in parallel from one config).

To switch backbone, set `model.backbone` to `gravnet`, `hept` or `eggnet` in the config (or pass `--backbone`); its arguments come from `model.<backbone>_kwargs`. Evaluation picks the backbone up from the run directory's saved `config.yaml`.

Every script (`training/*.py`, `test_*.py`) has the same shape, so it can be imported and reused (notebooks, tests, later packaging) without side effects:

```python
"""What the script does, and how to run it."""
imports

def parse_args(argv=None):   # only if the script takes arguments
    ...
    return ap.parse_args(argv)

def main(args):              # main() for scripts without arguments
    ...

if __name__ == "__main__":
    main(parse_args())
```

Keep `main` thin: logic meant for reuse belongs in `src/cat_finder/` with explicit parameters (e.g. `dataset.prepare`).

There is no linter or formatter configuration. `mypy.ini` only tells the editor's Mypy where the package lives.

## Architecture

### Data flow

Three stages that share nothing but files on disk and the config:

```
prepare_data.py   CSVs (dataset.input_dir) ─► dataset.data_dir/{manifest.json, train/, val/, test/}
train_cat.py      data_dir/train + val ─► CDCEvents ─► DataLoader ─► CDCNet ─► losses.average_gnn_loss
eval_cat.py       data_dir/test ─► CDCEvents ─► CDCNet ─► evaluation_results*.csv
```

All of it lives in `training/dataset.py`:

- **`prepare`** (data stage) is the only code that reads CSVs. Every `.csv` in `input_dir`, one row per hit, grouped by `evt_id`. It selects `input_features` / `truth`, clips, scales (`[divisor, shift]` applied as `(v - shift) / divisor`), derives `positive_charge` from `cdchit_mc_charge`, drops events without a signal track (they make the OC loss NaN) and below `min_hits`, caps at `max_events`, and splits by event with `split` and `seed`. Output per split: `events.csv` (source, evt_id, n_hits, chunk, row) and `.pt` chunks of up to `events_per_file` events, each a dict of tensors `x`, `y`, `ptr`, `evt_id`, `file_idx`. Chunks never span CSVs. CSVs run in parallel (`prepare_workers`). `manifest.json` is written last and records the settings.
- **`CDCEvents(data_dir, split, dataset_cfg)`** serves one split as `Data(x, y, evt_id, file_idx)` and does no processing. It loads chunks with `torch.load(mmap=True, weights_only=True)` and refuses data whose manifest settings differ from the config's `dataset` section.
- The result is bit-identical to the original upstream `CDCDataset` (removed); `test_dataset.py` checks this against `test_data/cdcdataset_reference.npz`, saved from `CDCDataset` before its removal.
- `train.max_hits_per_batch`, if set, replaces `batch_size` with a cap on total hits per batch.
- Graphs carry no edges. The backbones build their own neighbourhoods.
- Measured with the earlier `.npy` store on 20,000 synthetic events: a GPU step at batch 16 handles 145 (HEPT), 163 (EggNet) and 31 (GravNet) events/s, well below the loading rate. Loading speed of the `.pt` chunks has not been measured yet.

### Positional contracts

The model, loss and inference all index tensors by fixed column position, so column order in the config is load-bearing. `prepare` checks the truth layout.

- **Truth `y`**: `[is_signal, objidx, p(3), vertex(3), positive_charge]`. `objidx` 0 = background, 1..N = track index. Decoded in `losses.create_gnn_dict`.
- **Prediction**: `[beta(1), ccoords(coord_dim), p(3), vertex(3), charge(1)]`, assembled at the end of `CDCNet.forward`. `coord_dim` must be passed consistently to model, loss and inference.
- **Features `x`**: the first two columns must be `cdchit_middle_x`, `cdchit_middle_y`. `HEPTBackbone` slices `x[:, :2]` as its LSH region coordinates.

### Model and backbones

`CDCNet` (`training/gnn_model.py`) is input BatchNorm → backbone → `dense_cat` → five linear heads. Always construct it with `gnn_model.build_model(config)`; training and evaluation both do, which is what keeps them in agreement on backbone and arguments. Backbones live in `training/backbones.py` behind the `BACKBONES` registry and share one contract: `forward(x, batch) -> Tensor[N_hits, dim2 * nblocks]`.

- `gravnet`: the upstream block loop, moved verbatim. It takes `k`, `dim1`, `dim2`, `blocks`, `space_dimensions`, `momentum` from the `model:` section. Its `state_dict` keys gained a `backbone.` prefix relative to upstream checkpoints.
- `hept`: adapter around vendored code in `training/hept_backend/` (Graph-COM/HEPT, MIT), kept unmodified apart from import paths. Its random LSH projections and region sizes are non-trainable parameters stored in the `state_dict`, so a loaded checkpoint reproduces the hashing it was trained with.
- `eggnet`: adapter around `training/eggn_backend/` (exatrkx/EggNet, Apache-2.0). The docstring of `eggnet_core.py` lists the deviations from upstream, which the licence requires to be kept.

The `hept_patch` and `eggn_patch` symlinks point to sibling directories outside the repo holding the original patch sets; they are gitignored.

### Loss

`losses.py` implements object condensation (arXiv:2002.03605) on dense tensors from `to_dense_batch`. The total is an unweighted sum of seven terms: repulsion, attraction, beta, noise suppression, momentum, vertex, charge. It loops over object indices up to the batch maximum of `objidx`.

### Training loop and checkpoints

`train_cat.py` wraps the net in `torch.nn.DataParallel`, uses Adam with `ReduceLROnPlateau`, and stops early only when validation has not improved for 10 epochs **and** the LR has dropped below 1e-6. Two checkpoint formats come out:

- `best_model.pt`: dict with `model_state_dict`, `optimizer_state_dict`, `epoch`. Keys carry the `module.` prefix; load it with `utils.load_model`, which strips it.
- `model_<epoch>.pt`, `model_early_stopping.pt`, `model_<n>_epoch.pt`: bare `state_dict`, also `module.`-prefixed.

### Evaluation

`evaluation/gnn_evaluation.py` rebuilds the net from the run directory's `config.yaml` via `build_model` and evaluates the `test` split of that config's `data_dir` (or of `--dataset <prepared dir>`), writing `evt_id`, `source_file` and momentum/vertex in CSV units. `inference.InfDicts.get_betamask` picks condensation points (beta above threshold, greedily separated by a latent-space distance), then hits within `hit_radius` of each point are matched to truth for purity and efficiency. `evaluation/metrics.py` matches predicted to true tracks (hit purity >= 0.66, hit efficiency > 0.05: our choice, to confirm against the paper) and summarises: track efficiency, fake and clone rate, parameter errors. `InfDicts.t_hit` masks the padding of `to_dense_batch`; anything counting hits must use it. Predicted tracks need more than `min_hit_num` (7) matched hits, so a true track with exactly 7 hits cannot be found. It runs on CPU.

## Gotchas

- **Prepared data is tied to the config.** Changing anything in the `dataset` section (features, truth, scaling, clipping, filters, split, seed, `events_per_file`) needs `prepare_data.py --overwrite`; training and evaluation refuse mismatched data. Training saves the manifest as `data_manifest.json` in the run dir, and evaluation refuses a `data_dir` prepared again since, because its test events could then overlap the run's training events.
- **The example data is a smoke test only.** The config reads `./dataset/input_data/` (basf2 production); `paper_dataset/cdchits.csv` has 12 events, split 9/1/2. Validation loss rises after about 40 epochs while training loss keeps falling, as expected from 9 training events. Loss curves and evaluation numbers from it say the pipeline runs, nothing about which backbone is better.
- **basf2 scripts** (`generation/`) run in the basf2 environment, not in `catfinder` (which lacks basf2 and matplotlib); nothing in `src/` imports basf2. The `basf2` launcher defines no `__file__` (hence `sys.argv[0]` in `generate_data.py`), and script arguments go after `--`. `add_simulation(components=...)` only selects which detectors are digitised; geometry and material are always the full detector. CDC wire midpoints are `(wireForwardPosition + wireBackwardPosition) / 2` of the nominal geometry, so `cdchit_middle_z` is 12–43 cm, not 0.
- **HEPT `block_size` vs. event size.** The vendored padding assumes every event has at least `block_size` hits; a smaller event would be padded with hits from another event in the batch. `HEPTBackbone.forward` raises a `ValueError` in that case, so the vendored code stays untouched. The example events have 454–865 hits against `block_size: 100`. `num_regions` and `block_size` are still the upstream TrackML-tuned defaults, not tuned for CDC hit densities.
- **`DataParallel` on more than one GPU** splits the concatenated hit tensor by row, which cuts events across devices. This is upstream behaviour and harmless on a single GPU.
- **`--pretrained`** is a boolean: the bare flag or `1`/`true` enables it, `0`/`false` disables it. It needs `--pretrained_model <path to best_model.pt>`; the optimiser and learning rate start fresh.
- Config keys `dataset.stereo`, `model.n_objects`, `train.early_stopping` and `train.optimiser` are not read by any code. They are kept on purpose because they may be needed later; do not remove them.
- **EggNet needs `layer_norm: true`** (the default). Without normalisation in its MLPs the node features become identical for every hit after the first message-passing iteration, and the loss sits at attraction 0 and charge ln 2. `embedding_norm: true` (L2-normalising the backbone output) slows convergence here; it is an upstream choice made for a contrastive loss and is worth revisiting when tuning.
- **Pinned stack.** The code runs on torch 2.2.2 / PyG 2.4 / numpy 1.26. Newer versions break it in known places: `ReduceLROnPlateau(verbose=True)` in `train_cat.py` (argument removed), `torch.load` in `utils.load_model` (default `weights_only=True` from torch 2.6; the data chunks already load with `weights_only=True`), and PyG >= 2.7 `GravNetConv` needs pyg-lib >= 0.6, which has wheels for only some torch versions.
- `DisplacedParticleGun.py` (untracked, root) is the original gun the generation was built from; `generation/particle_gun.py` supersedes it. Not deleted, as the user asked that nothing be removed; delete it once no longer wanted.

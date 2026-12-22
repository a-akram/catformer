# Running CatFormer: generation, data preparation, training, evaluation

All commands run from the repository root. Two environments are involved:

- **basf2** (cvmfs) for data generation and `generation/analyze_data.py`
- **`catfinder`** (conda) for data preparation, training, evaluation and tests

Open a new terminal when switching between them; do not activate both in one shell.

Items marked **TODO** depend on the machine you run on. Check them before the
first run on a new machine. The values shown are the ones used on the local
workstation (RTX A2000 12 GB, 32 cores, 31 GB RAM).

---

## 0. One-time setup

```bash
# basf2: nothing to install, it comes from cvmfs
source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20

# catfinder: Python >= 3.9 (3.11 is used locally), torch 2.2.2 + CUDA 12.1, PyG 2.4
conda create -n catfinder python=3.11
conda activate catfinder
source packages_install.sh          # pinned packages; newer torch/PyG break known places (CLAUDE.md, Gotchas)
pip install -e . --no-deps          # makes `import cat_finder` work everywhere

# W&B: once per machine; stores the key in ~/.netrc
wandb login
```

- **TODO (machine):** `packages_install.sh` installs the CUDA 12.1 build of
  torch. The machine's NVIDIA driver must support CUDA 12.1 (driver >= 530).
  Check with `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`.
- **TODO (machine):** without internet access on the machine, run W&B offline
  (see section 3).

Checks after setup (each takes seconds):

```bash
python3 test_backbones.py
python3 test_gravnet_regression.py
python3 test_dataset.py
python3 test_evaluation.py
```

---

## 1. Generate events (basf2)

```bash
source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20
mkdir -p dataset/logs

# local: 10 jobs x 1000 events in parallel (~3 min on 10 cores)
seq 1 10 | xargs -P 10 -I{} sh -c \
  "basf2 generation/generate_data.py -- --job {} --events 1000 > dataset/logs/gen_local_{}.log 2>&1"

# one job, with the config's events_per_job (10000, ~13 min without background)
basf2 generation/generate_data.py -- --job 42
```

- Settings: `config/generation.yaml` (gun, simulation, truth, output naming).
- Output: `dataset/input_data/cdchits_job<NNNNNN>.csv` plus a `.json` with
  the job's seed, counts and settings.
- The job number is the seed. A rerun of a job reproduces its file exactly.
  Use new job numbers for new events.
- A failed or killed job leaves only `<csv>.part`; rerun that job number.
- **Beam background is added only with `--background`.** The background files
  exist on KEKCC, not on a workstation (see the KEKCC section). Without
  background an event has ~170 hits instead of ~620, and the TDC/ADC
  distributions differ from the paper's data.
- **TODO (machine):** `-P 10` = parallel jobs. Keep it at or below the number of CPU cores.

Check a production against the example data:

```bash
python3 generation/analyze_data.py dataset/input_data/ --reference paper_dataset/cdchits.csv --output_dir plots/
# -> plots/summary.csv, plots/distributions.png, plots/hits_vs_pt.png
```

---

## 2. Prepare the data (catfinder)

```bash
conda activate catfinder
python3 training/prepare_data.py --config config/config.yaml            # first time
python3 training/prepare_data.py --config config/config.yaml --overwrite # after new CSVs or a changed dataset: section
```

- Reads `dataset.input_dir` (`./dataset/input_data/`), writes
  `manifest.json`, `train/`, `val/`, `test/` into `dataset.data_dir` (`./dataset/`).
- **Do not prepare again while a training run uses `dataset/`.** It replaces the
  events the run reads, and evaluation of that run is refused afterwards.
- `min_hits: 100` drops smaller events. HEPT needs at least `block_size` (100)
  hits per event. Without background this drops ~30% of events, mostly
  ones with 1–2 tracks.
- **TODO (machine):** `dataset.prepare_workers: 8` (CSV files in parallel).
  Each worker holds one CSV in memory; with background a 10k-event CSV is ~1 GB.

---

## 3. Train (catfinder)

One config for all backbones; `--backbone` picks one for a run. Each run saves
the config it used to `results/<run>/config.yaml`.

```bash
conda activate catfinder
mkdir -p results
export WANDB_ENTITY=aakram-uppsala-university   # TODO (user): team or personal W&B entity

# one backbone, in the foreground
python3 training/train_cat.py --config config/config.yaml --backbone hept --run hept_10k

# two backbones in parallel on one GPU, surviving logout
nohup python3 training/train_cat.py --config config/config.yaml --backbone gravnet --run gravnet_10k > results/gravnet_10k.log 2>&1 &
nohup python3 training/train_cat.py --config config/config.yaml --backbone hept    --run hept_10k    > results/hept_10k.log 2>&1 &
```

- Backbones: `gravnet`, `hept`, `eggnet`. Their settings are in `model:` and
  `model.<backbone>_kwargs` of `config/config.yaml`.
- **Use a new `--run` name for each run.** An existing name reuses
  `results/<run>/` and overwrites its checkpoints.
- Useful flags: `--epochs N`, `--batch N`, `--data_dir <prepared dir>`, `--output_dir <dir>`.
- Outputs in `results/<run>/`: `best_model.pt` (best validation loss),
  `model_<epoch>.pt` every 100 epochs, `config.yaml`, `data_manifest.json`.
- Run length: up to `train.epochs` (1000). Early stopping needs 10 epochs
  without improvement **and** a learning rate below 1e-6, so expect several hundred epochs.
  Locally, sharing one GPU: ~80 s/epoch (GravNet) and ~105 s/epoch (HEPT) on 5,578 training events.

### W&B

- Online: https://wandb.ai/aakram-uppsala-university/CAT_Finder. Each run is
  named after `--run` and tagged with its backbone; one row per epoch:
  `train/<term> loss`, `val/<term> loss`, `learning rate`, against `epoch`.
- Compare backbones on `val/full loss`, then `val/attraction`,
  `val/repulsion` and `val/beta loss` (track finding), then momentum, vertex
  and charge.
- Without internet: `export WANDB_MODE=offline`, then later, from a machine with
  internet and the same files: `wandb sync wandb/offline-run-*`.

### Watching and stopping

```bash
pgrep -fa train_cat.py            # main processes plus data-loader workers (num_workers each)
tail -f results/hept_10k.log      # progress bar and errors
watch -n 30 nvidia-smi            # GPU memory and load
pkill -f "run hept_10k"           # stop one run
```

### Machine-specific settings

- **TODO (machine): GPU memory.** Locally both runs together use ~8.4 of
  12 GB: GravNet ~6.7 GB, HEPT ~1.7 GB. GravNet grows with the largest batch it
  meets. If a run stops with `CUDA out of memory`:
  - run the backbones one after the other, or
  - set `train.max_hits_per_batch` (e.g. 10000), the same value for all backbones, or
  - lower `train.batch_size` / `val.batch_size` (16).
- **TODO (machine):** `train.num_workers` / `val.num_workers` (4 each, per
  run): CPU processes that load batches. Two runs = 16 processes. Lower them
  on a machine with few cores or a CPU-slot limit.
- **TODO (machine):** more than one GPU: `DataParallel` would split events
  across GPUs (see CLAUDE.md, Gotchas). Pin each run to one GPU with
  `CUDA_VISIBLE_DEVICES=0` / `=1`; this also runs two backbones on two GPUs.

---

## 4. Evaluate (catfinder)

```bash
python3 training/eval_cat.py --trainings_dir results/gravnet_10k/
python3 training/eval_cat.py --trainings_dir results/hept_10k/
```

- Loads the run's `best_model.pt` and saved `config.yaml`, evaluates all
  test events, prints a summary and writes to `results/<run>/`:
  `evaluation_results_summary.csv` (compare backbones on this),
  `evaluation_results.csv` (predicted tracks) and
  `evaluation_results_truth.csv` (true tracks, found or not).
- Runs on CPU.
- Refused if `dataset/` was prepared again after the run was trained.

---

## Running on KEKCC

KEKCC uses LSF (`bsub`). Login nodes are for editing and submitting only:
run generation and training as batch jobs, not with `nohup` on a login node.

### Paths and storage

- **TODO (KEKCC):** clone the repository and put `dataset/` on group disk,
  not in your home directory, which has a small quota. Each 10k-event job
  with background writes ~1.1 GB of CSV, so 1M events need ~110 GB of CSV
  plus ~40 GB prepared. For example:

  ```bash
  # TODO: your group-disk directory
  export CATDATA=/group/belle2/users2022/<user>/catformer_data
  mkdir -p $CATDATA/input_data $CATDATA/logs
  ln -s $CATDATA dataset          # in the repository root: the configs keep ./dataset/
  ```

  The symlink keeps `config/generation.yaml` (`output_dir: ./dataset/input_data/`)
  and `config/config.yaml` (`input_dir`, `data_dir`) unchanged. Alternatively,
  edit those three paths to absolute group-disk paths.
- **TODO (KEKCC):** also put `results/` and `wandb/` on group disk if
  checkpoints and W&B files will be large: `ln -s $CATDATA/results results`, same for `wandb`.

### Generation with background

```bash
source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20
mkdir -p dataset/logs                                 # LSF does not create the log directory
bsub < generation/generate_lsf.sh                     # jobs 1-100, each with --background
bsub -J "gen[101-200]" < generation/generate_lsf.sh   # more jobs
ls dataset/input_data/*.part                          # failed jobs, to rerun:
bsub -J "gen[5,17]" < generation/generate_lsf.sh
```

- **TODO (KEKCC): background files.** `simulation.background_files` in
  `config/generation.yaml` is `${BELLE2_BACKGROUND_DIR}/*.root`. Check that it
  finds files on KEKCC:

  ```bash
  echo $BELLE2_BACKGROUND_DIR; ls ${BELLE2_BACKGROUND_DIR}/*.root | head
  ```

  If the variable is empty, replace the glob with the path of the official
  background files for release-09 (ask the data-production contact). Keep
  `background_overlay: true` for BGOverlay files (the usual kind). A job fails
  at the start, with a clear message, when no files match, when the files are
  meant for mixing instead of overlay, or when their experiment number differs
  from `experiment` in the config (0; run-independent MC also uses 1003 and 1004).
- **TODO (KEKCC): job settings** in the `#BSUB` header of
  `generation/generate_lsf.sh`:
  - queue `-q l`: check the time per job on a first small array, e.g.
    `bsub -J "gen[1-2]"`, and use `s` if it fits;
  - memory 4 GB (`rusage[mem=4096]`, `-M 4096`): check with background on the first jobs;
  - group `-G b2_belle2`; add `-P <project>` and `-u <email> -N` if needed.
- **TODO (KEKCC):** submit from the repository root. The job runs in the
  submission directory and uses relative paths.
- Run a quick test first: `bsub -J "gen[1]" < generation/generate_lsf.sh`.
  Then compare it with `generation/analyze_data.py` against the example
  data; background hits per event should be close to its ~340.

### Data preparation

Run it as a batch job too; it reads all CSVs and is CPU- and memory-heavy at 1M events.

```bash
# TODO (KEKCC): queue, cores (= dataset.prepare_workers), memory
bsub -q l -n 8 -R "span[hosts=1] rusage[mem=4096]" -o dataset/logs/prepare_%J.out \
  "source ~/miniconda3/etc/profile.d/conda.sh && conda activate catfinder && python3 training/prepare_data.py --config config/config.yaml"
```

### Training

- **TODO (KEKCC): GPU access.** Find out which LSF queue has GPUs and how to
  request one (`bqueues -l`, `bhosts -gpu`, or the KEKCC user guide). The
  example below assumes `-q <gpu queue> -gpu "num=1"`.
- **TODO (KEKCC): conda.** Install miniconda in your group directory (home
  quota) and create `catfinder` as in section 0. Check that the GPU nodes'
  driver supports CUDA 12.1.
- **TODO (KEKCC): W&B.** Batch nodes may have no internet access. Then train with
  `WANDB_MODE=offline` and, after the job, run `wandb sync wandb/offline-run-*`
  on a login node. Run `wandb login` once on a login node first.
- **TODO (KEKCC): run length.** Check the queue's wall-time limit. Training
  for hundreds of epochs may exceed it; then use `--epochs` per job. Note that
  `--pretrained` restarts the optimiser and learning rate, so a long run cannot
  yet be continued exactly across jobs.

One job per backbone, from the repository root:

```bash
mkdir -p results
for b in gravnet hept; do
  bsub -q <gpu queue> -gpu "num=1" -n 4 -R "rusage[mem=8192]" \
       -J train_$b -o results/${b}_%J.out -e results/${b}_%J.err \
       "source ~/miniconda3/etc/profile.d/conda.sh && conda activate catfinder && \
        export WANDB_ENTITY=aakram-uppsala-university WANDB_MODE=offline && \
        python3 training/train_cat.py --config config/config.yaml --backbone $b --run ${b}_1M"
done
```

- `-n 4` = `train.num_workers`; the job is killed if it uses more CPU slots
  than requested on some queues.
- **TODO (KEKCC):** replace `~/miniconda3` with your conda installation.

### Evaluation

CPU only; as a normal batch job:

```bash
bsub -q l -n 1 -o results/eval_%J.out \
  "source ~/miniconda3/etc/profile.d/conda.sh && conda activate catfinder && \
   python3 training/eval_cat.py --trainings_dir results/hept_1M/"
```

---

## Summary of what is machine-specific

| Setting | Where | Local value | KEKCC |
|---|---|---|---|
| Data location | symlink `dataset/` or paths in both configs | `./dataset/` in the repo | group disk (TODO) |
| Background files | `config/generation.yaml: simulation.background_files` | none (no `--background`) | `${BELLE2_BACKGROUND_DIR}/*.root` or official path (TODO) |
| Generation parallelism | `xargs -P` / LSF array | 10 | array size |
| LSF job settings | `#BSUB` header of `generation/generate_lsf.sh` | — | queue, memory, group (TODO) |
| CSV workers | `config/config.yaml: dataset.prepare_workers` | 8 | cores requested |
| Loader workers | `train.num_workers`, `val.num_workers` | 4 | cores requested |
| GPU memory | `train.batch_size`, `train.max_hits_per_batch` | 16, null | depends on GPU |
| GPU choice | `CUDA_VISIBLE_DEVICES` | single GPU | LSF assigns |
| W&B | `WANDB_ENTITY`, `WANDB_MODE` | online | likely offline + `wandb sync` (TODO) |
| conda | env `catfinder` | `~/anaconda3` | your installation (TODO) |

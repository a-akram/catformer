"""Data stage and the dataset the training and evaluation stages read.

``prepare`` (run by training/prepare_data.py) is the only code that reads CSVs.
It turns the hit CSVs into ready-to-use events: feature and truth columns
selected, clipped and scaled as the ``dataset`` section of the config says,
events filtered and split into train/val/test with a fixed seed. Output in
``data_dir``:

    manifest.json           settings it was made with, source CSVs, event counts
    train/ val/ test/
        events.csv          one row per event: source, evt_id, n_hits, chunk, row
        <source>_0000.pt    chunks of up to ``events_per_file`` events

A chunk is a dict of tensors: ``x`` and ``y`` (hits of all its events
concatenated), ``ptr`` (event i is rows ptr[i]:ptr[i+1]), ``evt_id`` and
``file_idx`` (index into the manifest's source list). Chunks never span CSVs.

``CDCEvents`` serves one split as PyG ``Data(x, y, evt_id, file_idx)`` and does
no processing; it refuses to load if the config's dataset settings differ from
the manifest's.
"""

import json
import os
import shutil
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

MANIFEST = "manifest.json"
EVENTS = "events.csv"
RUN_MANIFEST = "data_manifest.json"  # copy kept in each run directory
SPLITS = ("train", "val", "test")

# config keys of the dataset section baked into the data; changing one needs a new prepare
SETTINGS = (
    "input_features",
    "truth",
    "scaling",
    "clipping",
    "min_hits",
    "max_events",
    "split",
    "seed",
    "events_per_file",
)
DEFAULTS = {"min_hits": 0, "max_events": None, "split": [0.8, 0.1, 0.1], "seed": None, "events_per_file": 1000}
# chunks kept open per process
MAX_OPEN_CHUNKS = 8


def settings_of(dataset_cfg):
    """The baked-in settings from the ``dataset`` section of a config."""
    return {k: dataset_cfg.get(k, DEFAULTS.get(k)) for k in SETTINGS}


def data_dir_of(config):
    return config["dataset"]["data_dir"]


# --------------------------------------------------------------------------
# Data stage: CSV -> ready events
# --------------------------------------------------------------------------


def _check_columns(name, columns, settings):
    available = set(columns) | {"positive_charge"}
    for key in ("input_features", "truth", "scaling", "clipping"):
        unknown = [c for c in settings[key] or [] if c not in available]
        if unknown:
            raise ValueError(f"{name}: {key} names column(s) {unknown} that are not in the CSV")
    for column in ("evt_id", "objidx", "cdchit_mc_charge"):
        if column not in columns:
            raise ValueError(f"{name}: required column '{column}' is missing")


def _scan(path):
    """Pass 1: per event of one CSV, its hit count and number of signal tracks."""
    frame = pd.read_csv(path, usecols=["evt_id", "objidx"])
    if frame.isna().any().any():
        raise ValueError(f"{os.path.basename(path)}: evt_id or objidx has missing values")
    groups = frame.groupby("evt_id", sort=False)["objidx"]
    return pd.DataFrame(
        {
            "evt_id": groups.size().index.astype(np.int64),
            "n_hits": groups.size().to_numpy(),
            # distinct objidx > 0: events without any make the OC loss NaN
            "n_tracks": groups.agg(lambda o: o[o > 0].nunique()).to_numpy(),
        }
    )


def _transform(frame, settings):
    """Clip, scale and derive columns, the same way the original CDCDataset did."""
    for column, (low, high) in (settings["clipping"] or {}).items():
        frame[column] = frame[column].clip(low, high)
    for column, (divisor, shift) in (settings["scaling"] or {}).items():
        frame[column] = (frame[column] - shift) / divisor
    frame["positive_charge"] = frame["cdchit_mc_charge"] > 0
    return frame


def _write_file(path, file_idx, assignment, settings, data_dir):
    """Pass 2: build the selected events of one CSV and write them as chunks."""
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    frame = pd.read_csv(path)
    _check_columns(name, frame.columns, settings)
    frame = _transform(frame, settings)
    features, truth = settings["input_features"], settings["truth"]
    per_split = {s: [] for s in SPLITS}
    for evt_id, hits in frame.groupby("evt_id", sort=False):
        split = assignment.get(int(evt_id))
        if split is None:
            continue
        x = hits[features].to_numpy(dtype=np.float64)
        y = hits[truth].to_numpy(dtype=np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{name}: non-finite value in event {evt_id}")
        per_split[split].append((int(evt_id), x.astype(np.float32), y.astype(np.float32)))

    rows = []
    size = settings["events_per_file"]
    for split, events in per_split.items():
        for k, start in enumerate(range(0, len(events), size)):
            part = events[start : start + size]
            chunk = f"{stem}_{k:04d}.pt"
            torch.save(
                {
                    "x": torch.from_numpy(np.concatenate([e[1] for e in part])),
                    "y": torch.from_numpy(np.concatenate([e[2] for e in part])),
                    "ptr": torch.tensor(np.cumsum([0] + [len(e[1]) for e in part])),
                    "evt_id": torch.tensor([e[0] for e in part]),
                    "file_idx": torch.full((len(part),), file_idx),
                },
                os.path.join(data_dir, split, chunk),
            )
            rows += [(split, name, e[0], len(e[1]), chunk, r) for r, e in enumerate(part)]
    return rows


def _split_counts(split, n):
    """Event counts for train/val/test from fractions or integer counts."""
    if len(split) != 3 or any(s < 0 for s in split):
        raise ValueError(f"split must be three non-negative numbers, got {split}")
    if all(float(s).is_integer() for s in split) and sum(split) > 1:
        counts = [int(s) for s in split]
        if sum(counts) > n:
            raise ValueError(f"split {split} asks for {sum(counts)} events, only {n} available")
    else:
        if sum(split) > 1 + 1e-9:
            raise ValueError(f"split fractions {split} sum to more than 1")
        counts = [int(np.floor(s * n)) for s in split]
        if abs(sum(split) - 1) < 1e-9:
            counts[2] = n - counts[0] - counts[1]  # rounding remainder goes to test
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError(
            f"split {split} of {n} events leaves train or validation empty "
            f"(train, val, test = {counts}); use counts or more events"
        )
    return counts


def prepare(dataset_cfg, workers=1, overwrite=False, log=print):
    """Turn the CSVs in ``input_dir`` into ready events in ``data_dir``."""
    settings = settings_of(dataset_cfg)
    input_dir, data_dir = dataset_cfg["input_dir"], dataset_cfg["data_dir"]
    if settings["truth"][:2] != ["is_signal", "objidx"] or len(settings["truth"]) != 9:
        raise ValueError(
            "truth must be [is_signal, objidx, p(3), vertex(3), charge(1)] "
            f"(9 columns, in that order); got {settings['truth']}"
        )
    csvs = sorted(f for f in os.listdir(input_dir) if f.endswith(".csv"))
    if not csvs:
        raise FileNotFoundError(f"No .csv files found in '{input_dir}'")
    paths = [os.path.join(input_dir, f) for f in csvs]

    # data_dir may hold other things too (e.g. the CSVs in data_dir/input_data/);
    # only this stage's own outputs count, and only they are ever removed
    existing = [e for e in (MANIFEST, *SPLITS) if os.path.exists(os.path.join(data_dir, e))]
    if existing:
        if not overwrite:
            raise FileExistsError(f"'{data_dir}' already holds prepared data {existing}; pass --overwrite to replace it")
        for entry in existing:
            target = os.path.join(data_dir, entry)
            if os.path.isdir(target):
                shutil.rmtree(target)
            elif os.path.exists(target):
                os.remove(target)
    for split in SPLITS:
        os.makedirs(os.path.join(data_dir, split), exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        # pass 1: which events exist
        scans = list(pool.map(_scan, paths))
        table = pd.concat(
            [s.assign(file_idx=i) for i, s in enumerate(scans)], ignore_index=True
        )
        total = len(table)
        table = table[table.n_tracks > 0]
        log(f"{total} events in {len(csvs)} file(s); {total - len(table)} without a signal track dropped")
        if settings["min_hits"]:
            kept = table.n_hits >= settings["min_hits"]
            log(f"{(~kept).sum()} with fewer than {settings['min_hits']} hits dropped")
            table = table[kept]
        if settings["max_events"] is not None:
            table = table.iloc[: settings["max_events"]]
        if len(table) == 0:
            raise ValueError("No events left after filtering")

        # seeded split by event
        counts = _split_counts(settings["split"], len(table))
        order = np.random.default_rng(settings["seed"]).permutation(len(table))
        bounds = np.cumsum([0] + counts)
        labels = np.full(len(table), None, dtype=object)  # None: left out by a count split
        for k, split in enumerate(SPLITS):
            labels[order[bounds[k] : bounds[k + 1]]] = split
        assignments = [{} for _ in csvs]  # per CSV: evt_id -> split
        for file_idx, evt_id, split in zip(table.file_idx, table.evt_id, labels):
            if split is not None:
                assignments[file_idx][int(evt_id)] = split

        # pass 2: build and write the events
        jobs = [
            pool.submit(_write_file, path, i, assignments[i], settings, data_dir)
            for i, path in enumerate(paths)
            if assignments[i]
        ]
        rows = [row for job in jobs for row in job.result()]

    events = pd.DataFrame(rows, columns=["split", "source", "evt_id", "n_hits", "chunk", "row"])
    for split in SPLITS:
        part = events[events.split == split].drop(columns="split")
        part.to_csv(os.path.join(data_dir, split, EVENTS), index=False)
    manifest = {
        "settings": settings,
        "input_dir": os.path.abspath(input_dir),
        "sources": csvs,
        "events": {s: int((events.split == s).sum()) for s in SPLITS},
        "hits": {s: int(events.n_hits[events.split == s].sum()) for s in SPLITS},
    }
    # written last: its presence marks the data as complete
    with open(os.path.join(data_dir, MANIFEST), "w") as handle:
        json.dump(manifest, handle, indent=1)
    log("Events: " + ", ".join(f"{s} {manifest['events'][s]}" for s in SPLITS))
    return manifest


# --------------------------------------------------------------------------
# Training and evaluation stages: read ready events
# --------------------------------------------------------------------------


def load_manifest(data_dir, dataset_cfg=None):
    """The manifest of ``data_dir``, checked against a config's dataset settings."""
    path = os.path.join(data_dir, MANIFEST)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No prepared data at '{data_dir}'. Run training/prepare_data.py first.")
    with open(path) as handle:
        manifest = json.load(handle)
    if dataset_cfg is not None:
        wanted = settings_of(dataset_cfg)
        differ = [k for k in SETTINGS if manifest["settings"].get(k) != wanted[k]]
        if differ:
            raise RuntimeError(
                f"'{data_dir}' was prepared with different {differ} than the config asks for. "
                f"Run training/prepare_data.py --overwrite, or point dataset.data_dir elsewhere."
            )
    return manifest


class CDCEvents(Dataset):
    """One split of prepared data, as PyG ``Data(x, y, evt_id, file_idx)``."""

    def __init__(self, data_dir, split, dataset_cfg=None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
        self.manifest = load_manifest(data_dir, dataset_cfg)
        self.split_dir = os.path.join(data_dir, split)
        events = pd.read_csv(os.path.join(self.split_dir, EVENTS))
        self._chunk_names = sorted(events.chunk.unique())
        self._chunk = events.chunk.map({c: i for i, c in enumerate(self._chunk_names)}).to_numpy()
        self._row = events.row.to_numpy()
        self._n_hits = events.n_hits.to_numpy()
        self._open = OrderedDict()
        super().__init__(root=None)

    def len(self):
        return len(self._row)

    def get(self, idx):
        chunk = self._load(self._chunk[idx])
        row = self._row[idx]
        start, stop = chunk["ptr"][row], chunk["ptr"][row + 1]
        # clone: a view would drag the whole mapped chunk into loader workers' messages
        return Data(
            x=chunk["x"][start:stop].clone(),
            y=chunk["y"][start:stop].clone(),
            evt_id=chunk["evt_id"][row : row + 1].clone(),
            file_idx=chunk["file_idx"][row : row + 1].clone(),
        )

    def _load(self, i):
        chunk = self._open.get(i)
        if chunk is None:
            path = os.path.join(self.split_dir, self._chunk_names[i])
            chunk = torch.load(path, mmap=True, weights_only=True)
            self._open[i] = chunk
            if len(self._open) > MAX_OPEN_CHUNKS:
                self._open.popitem(last=False)
        else:
            self._open.move_to_end(i)
        return chunk

    def __getstate__(self):
        # memory maps are per process; loader workers open their own
        state = self.__dict__.copy()
        state["_open"] = OrderedDict()
        return state

    @property
    def n_hits(self):
        """Hit count per event of this dataset (or a slice of it), without reading data."""
        return self._n_hits[np.asarray(self.indices())]

    @property
    def source_files(self):
        return self.manifest["sources"]

    def unscale(self, column, values):
        """Invert the scaling of ``column`` (back to the CSV's units)."""
        divisor, shift = (self.manifest["settings"]["scaling"] or {}).get(column, (1.0, 0.0))
        return values * divisor + shift


class HitBudgetBatchSampler(torch.utils.data.Sampler):
    """Batches of whole events holding at most ``max_hits`` hits in total.

    Uses the hit counts from events.csv, so building batches reads no event
    data. An event larger than the budget gets a batch of its own.
    """

    def __init__(self, n_hits, max_hits, shuffle=True):
        self.n_hits = np.asarray(n_hits)
        self.max_hits = int(max_hits)
        self.shuffle = shuffle

    def __iter__(self):
        n = len(self.n_hits)
        order = torch.randperm(n).tolist() if self.shuffle else range(n)
        batch, total = [], 0
        for i in order:
            hits = int(self.n_hits[i])
            if batch and total + hits > self.max_hits:
                yield batch
                batch, total = [], 0
            batch.append(i)
            total += hits
        if batch:
            yield batch

    def __len__(self):
        # estimate; the exact number depends on the shuffled order
        return max(1, int(np.ceil(self.n_hits.sum() / self.max_hits)))


def make_loader(dataset, config, section, training):
    """``DataLoader`` with the settings of ``config[section]``."""
    workers = config[section].get("num_workers", 0)
    kwargs = dict(pin_memory=True, num_workers=workers, persistent_workers=workers > 0)
    max_hits = config["train"].get("max_hits_per_batch")
    if max_hits:
        sampler = HitBudgetBatchSampler(dataset.n_hits, max_hits, shuffle=training)
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)
    batch_size = config[section]["batch_size"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        # a short last batch disturbs BatchNorm; keep it if it is the only one
        drop_last=training and len(dataset) > batch_size,
        **kwargs,
    )
